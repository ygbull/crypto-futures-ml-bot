"""Tests for fetch_taker_volume() incremental fetch logic.

Covers:
- Bug: large pre-seeded cache suppresses API fetches (remaining=0)
- Full cache preservation on save
- Return tail(limit) trim
- since_ms=None computes target start from limit
- No-progress page breaks loop
"""
import asyncio
import pandas as pd
import numpy as np
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


def _make_taker_vol_cache(n, start="2024-01-01", freq="15min"):
    """Create a synthetic taker volume cache DataFrame."""
    timestamps = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({
        "timestamp": timestamps,
        "taker_buy_vol": np.random.uniform(100, 1000, n),
        "total_vol": np.random.uniform(200, 2000, n),
    })


def _make_klines(start_ms, count, bar_ms=900_000):
    """Create synthetic Binance klines (list of lists) starting at start_ms."""
    klines = []
    for i in range(count):
        ts = start_ms + i * bar_ms
        # [open_time, open, high, low, close, volume, close_time, quote_vol,
        #  trades, taker_buy_base, ...]
        klines.append([
            ts, "100", "101", "99", "100", "500",
            ts + bar_ms - 1, "50000", "100", "250",
        ])
    return klines


@pytest.mark.asyncio
async def test_fetches_new_data_when_cache_exceeds_limit():
    """When cache has more rows than limit, fetch_taker_volume must still
    fetch new data after the cache's last timestamp."""
    bar_ms = 900_000  # 15m

    # Cache: 6000 rows ending well before "now"
    cache_df = _make_taker_vol_cache(6000, start="2024-01-01")
    cache_last_ts = cache_df["timestamp"].max()
    cache_last_ms = int(cache_last_ts.timestamp() * 1000)

    # "Now" is 100 bars past cache end
    now_ms = cache_last_ms + 100 * bar_ms

    # API returns 50 new klines after cache end
    new_klines = _make_klines(cache_last_ms + bar_ms, 50)

    mock_exchange = MagicMock()
    mock_exchange.parse_timeframe = MagicMock(return_value=900)
    mock_exchange.milliseconds = MagicMock(return_value=now_ms)
    mock_exchange.fapiPublicGetKlines = AsyncMock(return_value=new_klines)

    from data.market import fetch_taker_volume
    exec_ = MagicMock()
    exec_.exchange = mock_exchange
    exec_._cache_only = False

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=cache_df.copy()), \
         patch("data.market._save_cache_async", new_callable=AsyncMock):
        result = await fetch_taker_volume(exec_, "BTC/USDT", "15m", limit=2500)

    # The API must have been called (currently fails: remaining=0)
    assert mock_exchange.fapiPublicGetKlines.call_count > 0, \
        "fetch_taker_volume never called API — remaining was 0 due to unfiltered cache"

    # Result should include data newer than the cache
    assert result["timestamp"].max() > cache_last_ts, \
        "Result does not contain any data newer than cache"


@pytest.mark.asyncio
async def test_full_cache_preserved_on_save():
    """Full cache (old + new) must be saved to disk, not truncated to filtered window."""
    bar_ms = 900_000

    cache_df = _make_taker_vol_cache(10000, start="2022-01-01")
    cache_last_ms = int(cache_df["timestamp"].max().timestamp() * 1000)
    now_ms = cache_last_ms + 50 * bar_ms

    new_klines = _make_klines(cache_last_ms + bar_ms, 5)

    mock_exchange = MagicMock()
    mock_exchange.parse_timeframe = MagicMock(return_value=900)
    mock_exchange.milliseconds = MagicMock(return_value=now_ms)
    mock_exchange.fapiPublicGetKlines = AsyncMock(return_value=new_klines)

    saved_df = None

    async def capture_save(df, path):
        nonlocal saved_df
        saved_df = df.copy()

    from data.market import fetch_taker_volume
    exec_ = MagicMock()
    exec_.exchange = mock_exchange
    exec_._cache_only = False

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=cache_df.copy()), \
         patch("data.market._save_cache_async", new_callable=AsyncMock,
               side_effect=capture_save):
        await fetch_taker_volume(exec_, "BTC/USDT", "15m", limit=500)

    assert saved_df is not None, "Cache was not saved"
    # Full cache (10000) + new rows (5) should be preserved
    assert len(saved_df) >= 10000, \
        f"Saved cache truncated: expected >= 10000 rows, got {len(saved_df)}"


@pytest.mark.asyncio
async def test_returns_tail_limit_rows():
    """Returned DataFrame should be trimmed to tail(limit) rows."""
    bar_ms = 900_000

    cache_df = _make_taker_vol_cache(5000, start="2023-01-01")
    cache_last_ms = int(cache_df["timestamp"].max().timestamp() * 1000)
    now_ms = cache_last_ms + 50 * bar_ms

    new_klines = _make_klines(cache_last_ms + bar_ms, 10)

    mock_exchange = MagicMock()
    mock_exchange.parse_timeframe = MagicMock(return_value=900)
    mock_exchange.milliseconds = MagicMock(return_value=now_ms)
    mock_exchange.fapiPublicGetKlines = AsyncMock(return_value=new_klines)

    from data.market import fetch_taker_volume
    exec_ = MagicMock()
    exec_.exchange = mock_exchange
    exec_._cache_only = False

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=cache_df.copy()), \
         patch("data.market._save_cache_async", new_callable=AsyncMock):
        result = await fetch_taker_volume(exec_, "BTC/USDT", "15m", limit=500)

    assert len(result) <= 500, \
        f"Returned {len(result)} rows, expected <= 500 (tail trim)"


@pytest.mark.asyncio
async def test_empty_cache_computes_since_from_limit():
    """With empty cache and since_ms=None, startTime should be ~now - limit*900s*1000."""
    bar_ms = 900_000
    now_ms = int(pd.Timestamp("2026-04-06", tz="UTC").timestamp() * 1000)
    limit = 1000
    expected_start = now_ms - (limit * bar_ms)

    new_klines = _make_klines(expected_start, 10)

    mock_exchange = MagicMock()
    mock_exchange.parse_timeframe = MagicMock(return_value=900)
    mock_exchange.milliseconds = MagicMock(return_value=now_ms)
    # Return klines on first call, empty on subsequent (avoid infinite loop)
    mock_exchange.fapiPublicGetKlines = AsyncMock(
        side_effect=[new_klines, []]
    )

    from data.market import fetch_taker_volume
    exec_ = MagicMock()
    exec_.exchange = mock_exchange
    exec_._cache_only = False

    empty_cache = pd.DataFrame(columns=["timestamp", "taker_buy_vol", "total_vol"])

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=empty_cache), \
         patch("data.market._save_cache_async", new_callable=AsyncMock):
        await fetch_taker_volume(exec_, "BTC/USDT", "15m", limit=limit)

    # Verify the first API call used a startTime near the expected value
    call_list = mock_exchange.fapiPublicGetKlines.call_args_list
    assert len(call_list) > 0, "fapiPublicGetKlines was never called"
    actual_start = int(call_list[0][0][0]["startTime"])
    assert abs(actual_start - expected_start) < bar_ms, \
        f"startTime {actual_start} too far from expected {expected_start}"


@pytest.mark.asyncio
async def test_no_progress_page_breaks_loop():
    """If API returns only stale rows (all < cur_since), loop must break after one page."""
    bar_ms = 900_000

    # Cache with 100 rows
    cache_df = _make_taker_vol_cache(100, start="2026-03-01")
    cache_last_ms = int(cache_df["timestamp"].max().timestamp() * 1000)
    now_ms = cache_last_ms + 200 * bar_ms

    # API returns stale klines (timestamps all before cache end)
    stale_klines = _make_klines(cache_last_ms - 10 * bar_ms, 10)

    mock_exchange = MagicMock()
    mock_exchange.parse_timeframe = MagicMock(return_value=900)
    mock_exchange.milliseconds = MagicMock(return_value=now_ms)
    mock_exchange.fapiPublicGetKlines = AsyncMock(return_value=stale_klines)

    from data.market import fetch_taker_volume
    exec_ = MagicMock()
    exec_.exchange = mock_exchange
    exec_._cache_only = False

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=cache_df.copy()), \
         patch("data.market._save_cache_async", new_callable=AsyncMock):
        # Timeout after 5s — without the no-progress guard, this hangs forever
        try:
            result = await asyncio.wait_for(
                fetch_taker_volume(exec_, "BTC/USDT", "15m", limit=200),
                timeout=5.0,
            )
        except asyncio.TimeoutError:
            pytest.fail("fetch_taker_volume hung on stale pages — no-progress guard missing")

    # Loop should break after first non-advancing page, not loop forever
    assert mock_exchange.fapiPublicGetKlines.call_count == 1, \
        f"Expected 1 API call (break on stale), got {mock_exchange.fapiPublicGetKlines.call_count}"


# ---- Two-pass backfill tests ----

@pytest.mark.asyncio
async def test_taker_vol_leading_gap_backfill():
    """When cache starts after since_ms, leading gap should be filled."""
    bar_ms = 900_000

    # Cache starts at bar 100, but since_ms is bar 0
    cache_start_bar = 100
    cache_df = _make_taker_vol_cache(50, start=pd.Timestamp(cache_start_bar * bar_ms, unit="ms", tz="UTC"))
    since_ms = 0

    # API returns bars from wherever we ask
    def make_klines_from(start_ms, count):
        return _make_klines(start_ms, count, bar_ms)

    call_sinces = []

    async def mock_fapi(params):
        start = int(params["startTime"])
        call_sinces.append(start)
        return make_klines_from(start, min(int(params["limit"]), 100))

    mock_exchange = MagicMock()
    mock_exchange.parse_timeframe = MagicMock(return_value=900)
    mock_exchange.milliseconds = MagicMock(return_value=(cache_start_bar + 200) * bar_ms)
    mock_exchange.fapiPublicGetKlines = AsyncMock(side_effect=mock_fapi)

    from data.market import fetch_taker_volume
    exec_ = MagicMock()
    exec_.exchange = mock_exchange
    exec_._cache_only = False

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=cache_df.copy()), \
         patch("data.market._save_cache_async", new_callable=AsyncMock):
        result = await fetch_taker_volume(exec_, "BTC/USDT", "15m", limit=200, since_ms=since_ms)

    # Should have fetched from since_ms (gap pass)
    assert any(s == 0 or s < cache_start_bar * bar_ms for s in call_sinces), \
        f"Gap pass should start before cache: calls at {call_sinces}"


@pytest.mark.asyncio
async def test_taker_vol_both_gaps():
    """Transition: cache has both leading gap and tail gap. Both passes should run."""
    bar_ms = 900_000

    # Cache covers bars 100-199 (100 bars)
    cache_start_bar = 100
    cache_df = _make_taker_vol_cache(100, start=pd.Timestamp(cache_start_bar * bar_ms, unit="ms", tz="UTC"))
    cache_end_ms = int(cache_df["timestamp"].max().timestamp() * 1000)

    since_ms = 0
    limit = 250

    call_sinces = []

    async def mock_fapi(params):
        start = int(params["startTime"])
        call_sinces.append(start)
        return _make_klines(start, min(int(params["limit"]), 200), bar_ms)

    mock_exchange = MagicMock()
    mock_exchange.parse_timeframe = MagicMock(return_value=900)
    mock_exchange.milliseconds = MagicMock(return_value=(cache_start_bar + 300) * bar_ms)
    mock_exchange.fapiPublicGetKlines = AsyncMock(side_effect=mock_fapi)

    from data.market import fetch_taker_volume
    exec_ = MagicMock()
    exec_.exchange = mock_exchange
    exec_._cache_only = False

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=cache_df.copy()), \
         patch("data.market._save_cache_async", new_callable=AsyncMock):
        result = await fetch_taker_volume(exec_, "BTC/USDT", "15m", limit=limit, since_ms=since_ms)

    # Should have fetched from gap start AND from cache end
    has_gap_pass = any(s < cache_start_bar * bar_ms for s in call_sinces)
    has_tail_pass = any(s > cache_end_ms for s in call_sinces)
    assert has_gap_pass, f"Gap pass missing: calls at {call_sinces}"
    assert has_tail_pass, f"Tail pass missing: calls at {call_sinces}"


@pytest.mark.asyncio
async def test_taker_vol_cache_only_filters_since_ms():
    """CACHE_ONLY mode must filter by since_ms and tail(limit), not return raw cache."""
    bar_ms = 900_000

    # Cache has 1000 rows starting from bar 0
    cache_df = _make_taker_vol_cache(1000, start=pd.Timestamp(0, unit="ms", tz="UTC"),
                                      freq=pd.Timedelta(milliseconds=bar_ms))

    # Request since bar 500 with limit=100
    since_ms = 500 * bar_ms

    from data.market import fetch_taker_volume
    exec_ = MagicMock()
    exec_.exchange = MagicMock()
    exec_.exchange.parse_timeframe = MagicMock(return_value=900)
    exec_.exchange.milliseconds = MagicMock(return_value=1100 * bar_ms)
    exec_._cache_only = True

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=cache_df.copy()):
        result = await fetch_taker_volume(exec_, "BTC/USDT", "15m", limit=100, since_ms=since_ms)

    assert len(result) <= 100, f"Result should be <= 100 rows, got {len(result)}"
    if not result.empty:
        min_ts_ms = int(result["timestamp"].min().timestamp() * 1000)
        assert min_ts_ms >= since_ms, \
            f"CACHE_ONLY result includes pre-since_ms rows: min={min_ts_ms}, since={since_ms}"