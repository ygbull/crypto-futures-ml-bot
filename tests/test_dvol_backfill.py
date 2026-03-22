"""
Tests for fetch_dvol() backfill and return trimming logic.
"""
import os
import asyncio
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, AsyncMock, MagicMock

from data.cache import CACHE_DIR


def _make_dvol_cache(n, start="2025-09-01", freq="1h"):
    """Create a synthetic DVOL cache DataFrame."""
    timestamps = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({
        "timestamp": timestamps,
        "dvol": np.random.uniform(30, 70, n),
    })


@pytest.mark.asyncio
async def test_return_trimmed_to_limit():
    """fetch_dvol(limit=500) must return exactly tail(500) rows from cache."""
    cache_df = _make_dvol_cache(5000, start="2024-01-01")

    # Use CACHE_ONLY mode to avoid network calls
    with patch("data.external._load_cache_async", new_callable=AsyncMock, return_value=cache_df):
        from data.external import fetch_dvol
        # Create a mock self with _cache_only=True
        mock_self = MagicMock()
        mock_self._cache_only = True

        result = await fetch_dvol(mock_self, currency="BTC", limit=500)

    assert len(result) == 500, f"Expected 500 rows, got {len(result)}"
    # Should be the most recent 500 rows
    expected_last_ts = cache_df.sort_values("timestamp").iloc[-1]["timestamp"]
    assert result.iloc[-1]["timestamp"] == expected_last_ts, \
        "Last row should match cache's last timestamp"


@pytest.mark.asyncio
async def test_return_trimmed_full_cache_smaller_than_limit():
    """When cache has fewer rows than limit, return all rows."""
    cache_df = _make_dvol_cache(100, start="2025-01-01")

    with patch("data.external._load_cache_async", new_callable=AsyncMock, return_value=cache_df):
        from data.external import fetch_dvol
        mock_self = MagicMock()
        mock_self._cache_only = True

        result = await fetch_dvol(mock_self, currency="BTC", limit=500)

    assert len(result) == 100, f"Expected 100 rows (full cache), got {len(result)}"


@pytest.mark.asyncio
async def test_backfill_when_cache_starts_late():
    """fetch_dvol should prepend older data when cache starts after target.

    Verifies that the returned DataFrame actually contains rows before the
    original cache start — not just that a backfill API call happened.
    """
    # Cache starts Sep 2025 (recent, only 100 rows)
    cache_df = _make_dvol_cache(100, start="2025-09-01")
    cache_start = cache_df["timestamp"].min()

    async def mock_fetch_range(currency, resolution, start_ms, end_ms, sleep_s):
        cache_start_ms = int(cache_start.timestamp() * 1000)
        if end_ms <= cache_start_ms:
            # Backfill path: return 10 rows of older data
            ts = start_ms
            rows = []
            for i in range(10):
                rows.append([ts + i * resolution * 1000, 42.0 + i])
            return rows
        # Forward path: return nothing new
        return []

    with patch("data.external._load_cache_async", new_callable=AsyncMock, return_value=cache_df), \
         patch("data.external._save_cache_async", new_callable=AsyncMock), \
         patch("data.external._fetch_dvol_range", side_effect=mock_fetch_range):
        from data.external import fetch_dvol
        mock_self = MagicMock()
        mock_self._cache_only = False

        # limit=38000 → target_start is ~4.3 years ago, well before Sep 2025
        result = await fetch_dvol(mock_self, currency="BTC", limit=38000)

    # Result must contain rows before the original cache start
    assert result["timestamp"].min() < cache_start, \
        f"Backfill failed: earliest row {result['timestamp'].min()} >= cache start {cache_start}"
    # Result must also contain the original cache rows
    assert len(result) >= 110, f"Expected >=110 rows (100 cache + 10 backfill), got {len(result)}"


@pytest.mark.asyncio
async def test_no_backfill_when_cache_covers_target():
    """fetch_dvol should NOT backfill when cache already covers target range."""
    # Cache starts 2020 — well before any reasonable target
    cache_df = _make_dvol_cache(50000, start="2020-01-01")

    ranges_requested = []

    async def mock_fetch_range(currency, resolution, start_ms, end_ms, sleep_s):
        ranges_requested.append((start_ms, end_ms))
        return []

    cache_start_ms = int(cache_df["timestamp"].min().timestamp() * 1000)

    with patch("data.external._load_cache_async", new_callable=AsyncMock, return_value=cache_df), \
         patch("data.external._save_cache_async", new_callable=AsyncMock), \
         patch("data.external._fetch_dvol_range", side_effect=mock_fetch_range):
        from data.external import fetch_dvol
        mock_self = MagicMock()
        mock_self._cache_only = False

        await fetch_dvol(mock_self, currency="BTC", limit=5000)

    # Should only have forward fetch, no backfill (no request before cache start)
    for start_ms, end_ms in ranges_requested:
        assert start_ms >= cache_start_ms, \
            f"Unexpected backfill request: start={start_ms} < cache_start={cache_start_ms}"


@pytest.mark.asyncio
async def test_backfill_preserves_existing_cache():
    """Backfill must not remove or modify existing cached data."""
    cache_df = _make_dvol_cache(100, start="2025-09-01")
    original_values = cache_df.copy()

    saved_df = None

    async def capture_save(df, path):
        nonlocal saved_df
        saved_df = df.copy()

    # Backfill returns some older data
    async def mock_fetch_range(currency, resolution, start_ms, end_ms, sleep_s):
        # Return 5 rows of synthetic older data
        ts_start = pd.Timestamp(start_ms, unit="ms", tz="UTC")
        rows = []
        for i in range(5):
            ts = int((ts_start + pd.Timedelta(hours=i)).timestamp() * 1000)
            rows.append([ts, 45.0 + i])
        return rows

    with patch("data.external._load_cache_async", new_callable=AsyncMock, return_value=cache_df), \
         patch("data.external._save_cache_async", new_callable=AsyncMock, side_effect=capture_save), \
         patch("data.external._fetch_dvol_range", side_effect=mock_fetch_range):
        from data.external import fetch_dvol
        mock_self = MagicMock()
        mock_self._cache_only = False

        await fetch_dvol(mock_self, currency="BTC", limit=38000)

    # The saved cache should contain all original rows
    if saved_df is not None:
        for _, row in original_values.iterrows():
            match = saved_df[saved_df["timestamp"] == row["timestamp"]]
            assert len(match) == 1, f"Original cache row at {row['timestamp']} missing after backfill"
            assert abs(match.iloc[0]["dvol"] - row["dvol"]) < 1e-10, \
                f"Original cache value modified at {row['timestamp']}"


@pytest.mark.asyncio
async def test_backfill_deduplicates_overlapping_rows():
    """Backfill + cache must not produce duplicate timestamps even with overlap."""
    # Cache with 50 rows starting at a known time
    cache_df = _make_dvol_cache(50, start="2025-06-01")
    cache_start_ms = int(cache_df["timestamp"].min().timestamp() * 1000)

    async def mock_fetch_range(currency, resolution, start_ms, end_ms, sleep_s):
        if end_ms <= cache_start_ms:
            # Backfill: return rows that OVERLAP with the first 5 cache rows
            rows = []
            for i in range(10):
                # Last 5 of these overlap with first 5 cache rows
                ts = cache_start_ms - (10 - i) * resolution * 1000
                rows.append([ts, 40.0 + i])
            # Add duplicates of the first 5 cache timestamps
            for i in range(5):
                ts = int(cache_df["timestamp"].iloc[i].timestamp() * 1000)
                rows.append([ts, 99.0])  # different value — dedup should keep one
            return rows
        return []

    saved_df = None

    async def capture_save(df, path):
        nonlocal saved_df
        saved_df = df.copy()

    with patch("data.external._load_cache_async", new_callable=AsyncMock, return_value=cache_df), \
         patch("data.external._save_cache_async", new_callable=AsyncMock, side_effect=capture_save), \
         patch("data.external._fetch_dvol_range", side_effect=mock_fetch_range):
        from data.external import fetch_dvol
        mock_self = MagicMock()
        mock_self._cache_only = False

        result = await fetch_dvol(mock_self, currency="BTC", limit=38000)

    # No duplicate timestamps in saved cache
    if saved_df is not None:
        assert saved_df["timestamp"].is_unique, \
            f"Saved cache has {saved_df['timestamp'].duplicated().sum()} duplicate timestamps"
    # No duplicate timestamps in returned result
    assert result["timestamp"].is_unique, \
        f"Returned result has {result['timestamp'].duplicated().sum()} duplicate timestamps"

    # Verify new data overwrites stale cache (keep='last')
    if saved_df is not None:
        for i in range(5):
            ts = cache_df["timestamp"].iloc[i]
            row = saved_df[saved_df["timestamp"] == ts]
            assert len(row) == 1
            # Backfill mock returned 99.0 for these overlapping timestamps (line 186)
            # With keep='last' and concat([cached_df, new_df]), new value wins
            assert row.iloc[0]["dvol"] == 99.0, \
                f"Expected corrected value 99.0 at {ts}, got {row.iloc[0]['dvol']}"