"""Tests for BTC OHLCV fetch resilience (Bug 2)."""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, AsyncMock, patch

import config


def _make_btc_df(n_bars=10, hours_ago=1):
    """Create a BTC OHLCV DataFrame with timestamps ending hours_ago from now."""
    end = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    freq = timedelta(minutes=config.BAR_MINUTES)
    timestamps = [end - freq * (n_bars - 1 - i) for i in range(n_bars)]
    return pd.DataFrame({
        "timestamp": timestamps,
        "open": np.full(n_bars, 50000.0),
        "high": np.full(n_bars, 50100.0),
        "low": np.full(n_bars, 49900.0),
        "close": np.full(n_bars, 50050.0),
        "volume": np.full(n_bars, 100.0),
    })


@pytest.mark.asyncio
async def test_btc_fetch_failure_reuses_previous():
    """Bug 2: BTC fetch failure should reuse previous cycle's data, not crash."""
    from live.bot import _fetch_btc_safe

    prev_df = _make_btc_df(n_bars=5, hours_ago=0.5)

    mock_exec = MagicMock()
    mock_exec.fetch_ohlcv_full = AsyncMock(side_effect=ConnectionError("timeout"))

    result = await _fetch_btc_safe(mock_exec, prev_df, 3000, config.TIMEFRAME)
    assert result is not None
    assert len(result) == len(prev_df)


@pytest.mark.asyncio
async def test_btc_fetch_failure_first_cycle_returns_none():
    """Bug 2: First cycle BTC failure with no fallback should return None."""
    from live.bot import _fetch_btc_safe

    mock_exec = MagicMock()
    mock_exec.fetch_ohlcv_full = AsyncMock(side_effect=ConnectionError("timeout"))

    result = await _fetch_btc_safe(mock_exec, None, 3000, config.TIMEFRAME)
    assert result is None


@pytest.mark.asyncio
async def test_btc_fetch_success_returns_processed():
    """Bug 2: Successful BTC fetch returns processed data."""
    from live.bot import _fetch_btc_safe

    # Use timestamps old enough that _drop_incomplete_bar won't depend on wall-clock
    fresh_df = _make_btc_df(n_bars=10, hours_ago=2)

    mock_exec = MagicMock()
    mock_exec.fetch_ohlcv_full = AsyncMock(return_value=fresh_df)

    result = await _fetch_btc_safe(mock_exec, None, 3000, config.TIMEFRAME)
    assert result is not None
    # All bars are old enough, so _drop_incomplete_bar should keep them all
    assert len(result) == len(fresh_df)


@pytest.mark.asyncio
async def test_btc_fetch_stale_fallback_returns_none():
    """Bug 2: Stale fallback data (>2h old) should return None instead of trading on it."""
    from live.bot import _fetch_btc_safe

    # Fallback data from 3 hours ago
    stale_df = _make_btc_df(n_bars=5, hours_ago=3)

    mock_exec = MagicMock()
    mock_exec.fetch_ohlcv_full = AsyncMock(side_effect=ConnectionError("timeout"))

    result = await _fetch_btc_safe(mock_exec, stale_df, 3000, config.TIMEFRAME)
    assert result is None