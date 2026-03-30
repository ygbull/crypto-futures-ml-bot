"""
Bug 2 regression: fetch_macro_data() must shift timestamps +1 day so daily
close values (~21:00 UTC) are only available from the NEXT day (00:00 UTC),
preventing same-day timing bias.

Tests cover:
  2a: Fresh fetch (empty cache) — timestamps shifted +1 day
  2b: Incremental fetch with pre-shifted cache — no double-shifting
  2c: Cache file rename auto-invalidation (macro_daily.csv → macro_daily_v2.csv)
"""
import asyncio
import os
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock, AsyncMock


def _make_yfinance_result(dates, vix_values):
    """Create a DataFrame mimicking yfinance.download() output."""
    idx = pd.DatetimeIndex(dates)
    df = pd.DataFrame({"Close": vix_values}, index=idx)
    df.index.name = "Date"
    return df


@pytest.fixture
def mock_executor():
    """Create a minimal mock of AsyncExecutor for calling fetch_macro_data."""
    mock = MagicMock()
    mock._cache_only = False
    return mock


def test_macro_shift_fresh_fetch(mock_executor):
    """2a: With empty cache, returned timestamps must be shifted +1 day."""
    from data.external import fetch_macro_data

    raw_dates = ["2024-01-03", "2024-01-04", "2024-01-05"]
    vix_values = [20.0, 21.0, 22.0]
    yf_result = _make_yfinance_result(raw_dates, vix_values)

    saved_dfs = []

    async def _run():
        # yfinance is imported inside fetch_macro_data as `import yfinance as yf`
        mock_yf = MagicMock()

        def mock_download(ticker, **kwargs):
            if ticker == "^VIX":
                return yf_result
            return pd.DataFrame()

        mock_yf.download = mock_download

        with patch("data.external._load_cache_async", new_callable=AsyncMock,
                    return_value=pd.DataFrame()), \
             patch("data.external._save_cache_async", new_callable=AsyncMock,
                    side_effect=lambda df, path: saved_dfs.append(df.copy())), \
             patch.dict("sys.modules", {"yfinance": mock_yf}):

            result = await fetch_macro_data(mock_executor)
            return result

    result = asyncio.run(_run())

    assert not result.empty, "Expected non-empty result"
    assert "timestamp" in result.columns

    # The raw date 2024-01-05 should become 2024-01-06 after +1 day shift
    ts_values = result["timestamp"].tolist()
    expected_shifted = [
        pd.Timestamp("2024-01-04", tz="UTC"),
        pd.Timestamp("2024-01-05", tz="UTC"),
        pd.Timestamp("2024-01-06", tz="UTC"),
    ]
    for expected in expected_shifted:
        assert expected in ts_values, (
            f"Expected shifted timestamp {expected} not found in {ts_values}. "
            f"Shift +1 day not applied?"
        )

    # Verify the saved cache also has shifted timestamps
    assert len(saved_dfs) == 1, "Expected exactly one cache save"
    saved_ts = saved_dfs[0]["timestamp"].tolist()
    for expected in expected_shifted:
        assert expected in saved_ts, (
            f"Cache should store shifted timestamps. {expected} not in saved cache."
        )


def test_macro_no_double_shift_with_existing_cache(mock_executor):
    """2b: With pre-shifted cache, cached rows must NOT be double-shifted."""
    from data.external import fetch_macro_data

    # Simulate a prior correct run: cache has shifted timestamps
    cached_df = pd.DataFrame({
        "timestamp": [
            pd.Timestamp("2024-01-04", tz="UTC"),  # was Jan 3
            pd.Timestamp("2024-01-05", tz="UTC"),  # was Jan 4
            pd.Timestamp("2024-01-06", tz="UTC"),  # was Jan 5
        ],
        "vix": [19.0, 20.0, 21.0],
    })

    # Fresh yfinance data overlapping the cache + one new day
    raw_dates = ["2024-01-04", "2024-01-05", "2024-01-06"]
    vix_values = [20.5, 21.5, 22.5]  # slightly different values
    yf_result = _make_yfinance_result(raw_dates, vix_values)

    saved_dfs = []

    async def _run():
        mock_yf = MagicMock()

        def mock_download(ticker, **kwargs):
            if ticker == "^VIX":
                return yf_result
            return pd.DataFrame()

        mock_yf.download = mock_download

        with patch("data.external._load_cache_async", new_callable=AsyncMock,
                    return_value=cached_df), \
             patch("data.external._save_cache_async", new_callable=AsyncMock,
                    side_effect=lambda df, path: saved_dfs.append(df.copy())), \
             patch.dict("sys.modules", {"yfinance": mock_yf}):
            return await fetch_macro_data(mock_executor)

    result = asyncio.run(_run())

    # The original cached Jan 4 row should still be at Jan 4 (NOT shifted to Jan 5)
    ts_values = result["timestamp"].tolist()

    # Cached Jan 4 (shifted from Jan 3) should still be present
    assert pd.Timestamp("2024-01-04", tz="UTC") in ts_values, (
        "Cached row at Jan 4 was double-shifted. The shift must happen BEFORE cache merge."
    )

    # New data for raw Jan 6 should appear as Jan 7 (shifted +1)
    assert pd.Timestamp("2024-01-07", tz="UTC") in ts_values, (
        "New raw Jan 6 data should be shifted to Jan 7."
    )


def test_macro_cache_file_renamed_to_v2():
    """2c: fetch_macro_data must use macro_daily_v2.csv, not macro_daily.csv."""
    from data import external
    import inspect

    source = inspect.getsource(external.fetch_macro_data)
    assert "macro_daily_v2.csv" in source, (
        "fetch_macro_data should use macro_daily_v2.csv for cache auto-invalidation"
    )
    # The old filename should NOT be referenced
    # (count occurrences — the only "macro_daily" should be "macro_daily_v2")
    lines = [l for l in source.split("\n") if "macro_daily" in l and "v2" not in l]
    assert len(lines) == 0, (
        f"fetch_macro_data still references old 'macro_daily.csv': {lines}"
    )