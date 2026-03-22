"""Tests for OHLCV cache gap handling and two-pass backfill."""
import asyncio
import logging
import pandas as pd
import numpy as np
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


def _make_ohlcv_df(timestamps_ms, base_price=100.0):
    """Create an OHLCV DataFrame from a list of millisecond timestamps."""
    n = len(timestamps_ms)
    return pd.DataFrame({
        "timestamp": pd.to_datetime(timestamps_ms, unit="ms", utc=True),
        "open": [base_price] * n,
        "high": [base_price + 1] * n,
        "low": [base_price - 1] * n,
        "close": [base_price] * n,
        "volume": [1000.0] * n,
    })


@pytest.mark.asyncio
async def test_backfill_leading_gap_fetches_enough_rows():
    """Bug 5a: When cache has a leading gap larger than remaining_needed,
    the fetch loop must retrieve enough rows to bridge the gap."""
    tf_seconds = 900  # 15m bars
    bar_ms = tf_seconds * 1000

    # Cache has 100 bars starting at bar 200 (gap of 200 bars at the front)
    cache_start = 200
    cache_bars = 100
    cache_ts = [i * bar_ms for i in range(cache_start, cache_start + cache_bars)]
    cached_df = _make_ohlcv_df(cache_ts)

    # Request from bar 0 with limit=150 (remaining_needed = 150-100 = 50, but gap = 200)
    since_ms = 0
    limit = 150

    # Mock exchange to return bars sequentially from since_ms
    async def mock_fetch_ohlcv(symbol, timeframe, since=None, limit=None):
        start_bar = since // bar_ms
        return [[start_bar * bar_ms + i * bar_ms, 100, 101, 99, 100, 1000]
                for i in range(min(limit, 500))]

    mock_exchange = MagicMock()
    mock_exchange.fetch_ohlcv = AsyncMock(side_effect=mock_fetch_ohlcv)
    mock_exchange.parse_timeframe = MagicMock(return_value=tf_seconds)
    mock_exchange.milliseconds = MagicMock(return_value=int(pd.Timestamp.now("UTC").timestamp() * 1000))

    from data.market import fetch_ohlcv_full
    exec_ = MagicMock()
    exec_.exchange = mock_exchange

    with patch("data.market._load_cache_async", new_callable=AsyncMock, return_value=cached_df), \
         patch("data.market._save_cache_async", new_callable=AsyncMock), \
         patch("data.market.CACHE_ONLY", False):
        df = await fetch_ohlcv_full(exec_, "TEST/USDT", "15m", since_ms=since_ms, limit=limit)

    # The result should have no gaps
    if len(df) > 1:
        gaps = df["timestamp"].diff().dropna()
        expected_delta = pd.Timedelta(seconds=tf_seconds)
        n_gaps = int((gaps > expected_delta * 1.5).sum())
        assert n_gaps == 0, f"Result has {n_gaps} mid-series gaps after backfill"


@pytest.mark.asyncio
async def test_mid_series_gap_warning(caplog):
    """Bug 5b: Mid-series gaps in cached data should produce a warning after merge."""
    tf_seconds = 900
    bar_ms = tf_seconds * 1000

    # Cache with a gap: bars 0-4, then bars 10-14 (missing 5-9)
    cache_ts = [i * bar_ms for i in range(5)] + [i * bar_ms for i in range(10, 15)]
    cached_df = _make_ohlcv_df(cache_ts)

    mock_exchange = MagicMock()
    mock_exchange.fetch_ohlcv = AsyncMock(return_value=[])
    mock_exchange.parse_timeframe = MagicMock(return_value=tf_seconds)
    mock_exchange.milliseconds = MagicMock(return_value=int(pd.Timestamp.now("UTC").timestamp() * 1000))

    from data.market import fetch_ohlcv_full
    exec_ = MagicMock()
    exec_.exchange = mock_exchange

    with caplog.at_level(logging.WARNING), \
         patch("data.market._load_cache_async", new_callable=AsyncMock, return_value=cached_df), \
         patch("data.market._save_cache_async", new_callable=AsyncMock), \
         patch("data.market.CACHE_ONLY", False):
        df = await fetch_ohlcv_full(exec_, "TEST/USDT", "15m", since_ms=0, limit=20)

    gap_warnings = [r for r in caplog.records if "mid-series gap" in r.message.lower() or "gap" in r.message.lower()]
    assert len(gap_warnings) > 0, "Expected a warning about mid-series gaps in cache"


@pytest.mark.asyncio
async def test_cache_not_truncated_when_limit_smaller():
    """Bug 1: fetch_ohlcv_full with small limit must NOT truncate saved cache."""
    tf_seconds = 900
    bar_ms = tf_seconds * 1000

    cache_bars = 1000
    cached_df = _make_ohlcv_df([i * bar_ms for i in range(cache_bars)])

    limit = 50
    new_bar_ts = cache_bars * bar_ms

    async def mock_fetch(symbol, timeframe, since=None, limit=None):
        return [[new_bar_ts, 100, 101, 99, 100, 1000]]

    mock_exchange = MagicMock()
    mock_exchange.fetch_ohlcv = AsyncMock(side_effect=mock_fetch)
    mock_exchange.parse_timeframe = MagicMock(return_value=tf_seconds)
    mock_exchange.milliseconds = MagicMock(return_value=(cache_bars + 1) * bar_ms)

    saved_dfs = []

    async def capture_save(df, path):
        saved_dfs.append(df.copy())

    from data.market import fetch_ohlcv_full
    exec_ = MagicMock()
    exec_.exchange = mock_exchange

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=cached_df.copy()), \
         patch("data.market._save_cache_async", new_callable=AsyncMock,
               side_effect=capture_save), \
         patch("data.market.CACHE_ONLY", False):
        result = await fetch_ohlcv_full(exec_, "TEST/USDT", "15m", limit=limit)

    assert len(result) <= limit
    assert len(saved_dfs) == 1, "Cache should be saved once"
    assert len(saved_dfs[0]) == cache_bars + 1, \
        f"Cache truncated from {cache_bars} to {len(saved_dfs[0])}!"


# ---- Two-pass backfill tests ----

@pytest.mark.asyncio
async def test_two_pass_both_gaps():
    """Transition scenario: cache has BOTH leading gap AND tail gap.
    Gap pass fills the front, tail pass fills the end."""
    tf_seconds = 900
    bar_ms = tf_seconds * 1000

    # Cache covers bars 100-199 (100 bars). Gap at front (0-99) and tail (200+).
    cache_start, cache_end = 100, 200
    cache_ts = [i * bar_ms for i in range(cache_start, cache_end)]
    cached_df = _make_ohlcv_df(cache_ts)

    since_ms = 0
    limit = 250  # need bars 0-249

    fetched_sinces = []

    async def mock_fetch_ohlcv(symbol, timeframe, since=None, limit=None):
        fetched_sinces.append(since)
        start_bar = since // bar_ms
        return [[start_bar * bar_ms + i * bar_ms, 100, 101, 99, 100, 1000]
                for i in range(min(limit, 500))]

    mock_exchange = MagicMock()
    mock_exchange.fetch_ohlcv = AsyncMock(side_effect=mock_fetch_ohlcv)
    mock_exchange.parse_timeframe = MagicMock(return_value=tf_seconds)
    mock_exchange.milliseconds = MagicMock(return_value=300 * bar_ms)

    from data.market import fetch_ohlcv_full
    exec_ = MagicMock()
    exec_.exchange = mock_exchange

    with patch("data.market._load_cache_async", new_callable=AsyncMock, return_value=cached_df), \
         patch("data.market._save_cache_async", new_callable=AsyncMock), \
         patch("data.market.CACHE_ONLY", False):
        df = await fetch_ohlcv_full(exec_, "TEST/USDT", "15m", since_ms=since_ms, limit=limit)

    # Should have data covering the full range without gaps
    assert len(df) > 0
    assert df["timestamp"].min() <= pd.Timestamp(since_ms, unit="ms", tz="UTC") + pd.Timedelta(seconds=tf_seconds)
    # Should have fetched from both since_ms (gap) and after cache end (tail)
    assert any(s == 0 for s in fetched_sinces), "Gap pass should start from since_ms=0"
    assert any(s >= cache_end * bar_ms for s in fetched_sinces), "Tail pass should start from cache end"


@pytest.mark.asyncio
async def test_late_listing_gap_pass_preserves_tail_budget():
    """Late listing: since_ms before exchange data exists. Gap pass returns rows
    starting at/after cache start, which are filtered out. Tail pass still runs."""
    tf_seconds = 900
    bar_ms = tf_seconds * 1000

    # Cache covers bars 1000-1099. since_ms = 0 (before listing).
    cache_start, cache_end = 1000, 1100
    cache_ts = [i * bar_ms for i in range(cache_start, cache_end)]
    cached_df = _make_ohlcv_df(cache_ts)

    since_ms = 0
    limit = 150  # budget = 150 - 100 = 50

    call_count = 0

    async def mock_fetch_ohlcv(symbol, timeframe, since=None, limit=None):
        nonlocal call_count
        call_count += 1
        # Exchange only has data starting at bar 1000 (the cache start)
        start = max(since // bar_ms, cache_start)
        return [[start * bar_ms + i * bar_ms, 100, 101, 99, 100, 1000]
                for i in range(min(limit, 200))]

    mock_exchange = MagicMock()
    mock_exchange.fetch_ohlcv = AsyncMock(side_effect=mock_fetch_ohlcv)
    mock_exchange.parse_timeframe = MagicMock(return_value=tf_seconds)
    mock_exchange.milliseconds = MagicMock(return_value=(cache_end + 100) * bar_ms)

    from data.market import fetch_ohlcv_full
    exec_ = MagicMock()
    exec_.exchange = mock_exchange

    with patch("data.market._load_cache_async", new_callable=AsyncMock, return_value=cached_df), \
         patch("data.market._save_cache_async", new_callable=AsyncMock), \
         patch("data.market.CACHE_ONLY", False):
        df = await fetch_ohlcv_full(exec_, "TEST/USDT", "15m", since_ms=since_ms, limit=limit)

    # Should have data beyond the original cache (tail pass ran)
    assert df["timestamp"].max() > cached_df["timestamp"].max(), \
        "Tail data should be present — gap pass filtering should not consume budget"


@pytest.mark.asyncio
async def test_return_filtered_to_since_ms():
    """Return DataFrame must not contain pre-anchor rows from cache."""
    tf_seconds = 900
    bar_ms = tf_seconds * 1000

    # Cache covers bars 0-199 (200 bars)
    cached_df = _make_ohlcv_df([i * bar_ms for i in range(200)])

    # Request from bar 50 with limit=100 — should NOT include bars 0-49
    since_ms = 50 * bar_ms

    mock_exchange = MagicMock()
    mock_exchange.fetch_ohlcv = AsyncMock(return_value=[])
    mock_exchange.parse_timeframe = MagicMock(return_value=tf_seconds)
    mock_exchange.milliseconds = MagicMock(return_value=300 * bar_ms)

    from data.market import fetch_ohlcv_full
    exec_ = MagicMock()
    exec_.exchange = mock_exchange

    with patch("data.market._load_cache_async", new_callable=AsyncMock, return_value=cached_df), \
         patch("data.market._save_cache_async", new_callable=AsyncMock), \
         patch("data.market.CACHE_ONLY", False):
        df = await fetch_ohlcv_full(exec_, "TEST/USDT", "15m", since_ms=since_ms, limit=100)

    min_ts_ms = int(df["timestamp"].min().timestamp() * 1000)
    assert min_ts_ms >= since_ms, f"Result contains pre-anchor rows: min={min_ts_ms}, since={since_ms}"