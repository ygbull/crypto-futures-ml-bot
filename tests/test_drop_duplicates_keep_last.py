"""Tests that drop_duplicates(keep='last') preserves exchange corrections.

When pd.concat([old_cache, new_data]) produces duplicate timestamps,
the corrected (new) value must survive deduplication.
"""
import asyncio
import pandas as pd
import numpy as np
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ---------------------------------------------------------------------------
# Test 1: fetch_ohlcv_full
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ohlcv_dedup_keeps_corrected_value():
    """When gap-fill OHLCV data overlaps with cached data at the same timestamp,
    the new (corrected) value must be kept via keep='last' dedup."""
    tf_seconds = 900
    bar_ms = tf_seconds * 1000

    # Cache: bars 100-109 (10 bars). Bar 100 has stale close=100.0
    cache_start = 100
    cache_ts = [(cache_start + i) * bar_ms for i in range(10)]
    overlap_ts = cache_ts[0]  # first cached timestamp
    cached_df = pd.DataFrame({
        "timestamp": pd.to_datetime(cache_ts, unit="ms", utc=True),
        "open": [100.0] * 10,
        "high": [101.0] * 10,
        "low": [99.0] * 10,
        "close": [100.0] * 10,  # stale value at bar 100
        "volume": [1000.0] * 10,
    })

    # Gap fill returns bars 90-104: overlaps with cache at bars 100-104
    # Bar 100 has corrected close=105.0
    async def mock_fetch(symbol, timeframe, since=None, limit=None):
        start_bar = since // bar_ms
        rows = []
        for i in range(min(limit, 15)):
            ts = (start_bar + i) * bar_ms
            close = 105.0 if ts == overlap_ts else 100.0
            rows.append([ts, 100.0, 101.0, 99.0, close, 1000.0])
        return rows

    mock_exchange = MagicMock()
    mock_exchange.fetch_ohlcv = AsyncMock(side_effect=mock_fetch)
    mock_exchange.parse_timeframe = MagicMock(return_value=tf_seconds)
    mock_exchange.milliseconds = MagicMock(return_value=200 * bar_ms)

    saved_df = None

    async def capture_save(df, path):
        nonlocal saved_df
        saved_df = df.copy()

    from data.market import fetch_ohlcv_full
    exec_ = MagicMock()
    exec_.exchange = mock_exchange

    # since_ms = bar 90, creating a leading gap (cache starts at bar 100)
    since_ms = 90 * bar_ms

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=cached_df.copy()), \
         patch("data.market._save_cache_async", new_callable=AsyncMock,
               side_effect=capture_save), \
         patch("data.market.CACHE_ONLY", False):
        await fetch_ohlcv_full(exec_, "TEST/USDT", "15m", since_ms=since_ms, limit=20)

    assert saved_df is not None, "Cache was not saved"

    overlap_row = saved_df[saved_df["timestamp"] == pd.Timestamp(overlap_ts, unit="ms", tz="UTC")]
    assert len(overlap_row) == 1, f"Expected 1 row at overlap ts, got {len(overlap_row)}"
    assert overlap_row.iloc[0]["close"] == 105.0, \
        f"Expected corrected close=105.0, got {overlap_row.iloc[0]['close']} (stale cache kept)"


# ---------------------------------------------------------------------------
# Test 2: fetch_dvol
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dvol_dedup_keeps_corrected_value():
    """When new DVOL data overlaps with cache, the corrected value must be kept."""
    resolution = 3600  # 1h
    bar_ms = resolution * 1000

    # Cache: 20 rows, first 5 have dvol=40.0
    cache_ts = pd.date_range("2025-01-01", periods=20, freq="1h", tz="UTC")
    cached_df = pd.DataFrame({
        "timestamp": cache_ts,
        "dvol": [40.0] * 20,
    })
    cache_start_ms = int(cache_ts[0].timestamp() * 1000)

    # Backfill returns 5 rows that overlap with first 5 cache rows,
    # with corrected dvol=42.0
    async def mock_fetch_range(currency, resolution, start_ms, end_ms, sleep_s):
        rows = []
        for i in range(5):
            ts = cache_start_ms + i * bar_ms
            rows.append([ts, 42.0])  # corrected value
        return rows

    saved_df = None

    async def capture_save(df, path):
        nonlocal saved_df
        saved_df = df.copy()

    with patch("data.external._load_cache_async", new_callable=AsyncMock,
               return_value=cached_df.copy()), \
         patch("data.external._save_cache_async", new_callable=AsyncMock,
               side_effect=capture_save), \
         patch("data.external._fetch_dvol_range", side_effect=mock_fetch_range):
        from data.external import fetch_dvol
        mock_self = MagicMock()
        mock_self._cache_only = False

        await fetch_dvol(mock_self, currency="BTC", limit=38000)

    assert saved_df is not None, "Cache was not saved"

    # Check the first 5 rows: with keep='last', corrected value (42.0) should win
    for i in range(5):
        ts = cache_ts[i]
        row = saved_df[saved_df["timestamp"] == ts]
        assert len(row) == 1, f"Expected 1 row at {ts}, got {len(row)}"
        assert row.iloc[0]["dvol"] == 42.0, \
            f"Expected corrected dvol=42.0 at {ts}, got {row.iloc[0]['dvol']} (stale cache kept)"


# ---------------------------------------------------------------------------
# Test 3: fetch_funding_rates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_funding_dedup_keeps_corrected_value():
    """When new funding rate data overlaps with cache, corrected value must be kept."""
    # Cache: 10 funding rates, last one has rate=0.0001
    interval_ms = 8 * 3600 * 1000  # 8h in ms
    cache_ts = [i * interval_ms for i in range(10)]
    overlap_ts = cache_ts[-1]

    cached_df = pd.DataFrame({
        "timestamp": pd.to_datetime(cache_ts, unit="ms", utc=True),
        "funding_rate": [0.0001] * 10,  # stale value
    })

    # API returns rates: first overlaps with cache's last, rest are new
    # Overlap has corrected rate=0.00015
    mock_rates = []
    for i in range(5):
        ts = overlap_ts + i * interval_ms
        rate = 0.00015 if i == 0 else 0.0001
        mock_rates.append({"timestamp": ts, "fundingRate": rate})

    mock_exchange = MagicMock()
    mock_exchange.fetch_funding_rate_history = AsyncMock(
        side_effect=[mock_rates, []]  # first call returns data, second returns empty (stop)
    )
    mock_exchange.milliseconds = MagicMock(return_value=20 * interval_ms)

    saved_df = None

    async def capture_save(df, path):
        nonlocal saved_df
        saved_df = df.copy()

    from data.market import fetch_funding_rates
    exec_ = MagicMock()
    exec_.exchange = mock_exchange
    exec_._cache_only = False

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=cached_df.copy()), \
         patch("data.market._save_cache_async", new_callable=AsyncMock,
               side_effect=capture_save):
        await fetch_funding_rates(exec_, "BTC/USDT", limit=20, since_ms=0)

    assert saved_df is not None, "Cache was not saved"

    overlap_row = saved_df[saved_df["timestamp"] == pd.Timestamp(overlap_ts, unit="ms", tz="UTC")]
    assert len(overlap_row) == 1, f"Expected 1 row at overlap ts, got {len(overlap_row)}"
    assert overlap_row.iloc[0]["funding_rate"] == 0.00015, \
        f"Expected corrected rate=0.00015, got {overlap_row.iloc[0]['funding_rate']} (stale cache kept)"