"""Tests for backtest_portfolio.py bug fixes."""
import asyncio
import os
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd

import config


def test_gap_days_do_not_produce_zero_returns():
    """Bug 5: The daily return tracking loop must NOT update prev_day_equity
    inside the while loop, which would produce artificial zero-return entries
    on gap days, diluting vol estimates and inflating position sizes up to 2x."""
    portfolio_path = os.path.join(os.path.dirname(__file__), '..', 'backtesting', 'portfolio.py')
    with open(portfolio_path) as f:
        src = f.read()

    # The buggy pattern is: while loop with prev_day_equity = equity INSIDE the loop
    # After fix: prev_day_equity should only be updated ONCE per gap, outside the while
    # Check that there's no while loop containing both daily_portfolio_returns.append
    # and prev_day_equity = equity (which causes zero returns on subsequent days)
    lines = src.split('\n')
    in_while_loop = False
    has_append_in_while = False
    has_prev_update_in_while = False
    while_indent = 0

    for line in lines:
        stripped = line.strip()
        if stripped.startswith('while day') and 'current_day' in stripped:
            in_while_loop = True
            while_indent = len(line) - len(line.lstrip())
            has_append_in_while = False
            has_prev_update_in_while = False
            continue

        if in_while_loop:
            # Check if we've left the while block (dedented)
            if stripped and not stripped.startswith('#'):
                current_indent = len(line) - len(line.lstrip())
                if current_indent <= while_indent:
                    in_while_loop = False
                    continue

            if 'daily_portfolio_returns.append' in stripped:
                has_append_in_while = True
            if 'prev_day_equity' in stripped and '=' in stripped and 'equity' in stripped:
                has_prev_update_in_while = True

    assert not (has_append_in_while and has_prev_update_in_while), (
        "Bug 5: backtest_portfolio.py has prev_day_equity = equity INSIDE the "
        "while day loop. This produces artificial zero-return entries on gap days, "
        "diluting vol estimates and inflating position sizes up to 2x."
    )


def test_btc_regime_non_unknown_when_btc_not_in_symbols():
    """precompute_candidates must classify regimes via btc_ds even when
    BTC is not in config.SYMBOLS."""
    from backtest_portfolio import precompute_candidates

    assert "BTC/USDT" not in config.SYMBOLS, "Test assumes BTC removed from SYMBOLS"

    n = 200
    dates = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    close = np.linspace(100, 120, n).astype(float)
    ds = pd.DataFrame({
        "timestamp": dates,
        "open": close * 0.999, "high": close * 1.01,
        "low": close * 0.99, "close": close,
        "atr14": np.full(n, 1.5), "adx14": np.full(n, 30.0),
        "ema200": close * 0.95, "vol_regime_pct": np.full(n, 0.5),
    })
    # BTC in steady uptrend -> euphoria regime (dd > -0.05)
    btc_close = np.linspace(40000, 50000, n).astype(float)
    btc_ds = pd.DataFrame({"timestamp": dates, "close": btc_close})

    prob = np.full(n, 0.7)
    base_rates = np.full(n, 0.45)
    test_start = 50

    candidates = precompute_candidates(
        "SOL/USDT", ds, prob, base_rates, test_start, btc_ds=btc_ds,
    )
    assert len(candidates) > 0, "Should produce at least one candidate"
    regimes = {c["regime"] for c in candidates}
    assert regimes != {"unknown"}, (
        f"All regimes are 'unknown' — BTC regime data not wired. Got: {regimes}"
    )


def test_prepare_main_prepares_btc_when_not_in_symbols(monkeypatch):
    """prepare.main() must fetch and prepare BTC/USDT for regime data
    even when BTC is not in config.SYMBOLS."""
    import prepare

    assert "BTC/USDT" not in config.SYMBOLS, "Test assumes BTC removed from SYMBOLS"

    prepared_symbols = []

    def tracking_prepare(symbol, *args, **kwargs):
        prepared_symbols.append(symbol)

    n = 300
    stub_ohlcv = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC"),
        "open": np.ones(n), "high": np.ones(n),
        "low": np.ones(n), "close": np.ones(n), "volume": np.ones(n),
    })
    stub_data = {
        "ohlcv": stub_ohlcv, "funding": pd.DataFrame(), "oi": pd.DataFrame(),
        "cross": {}, "taker_vol": pd.DataFrame(), "ls_ratio": pd.DataFrame(),
        "htf": {}, "dvol": pd.DataFrame(), "liq": pd.DataFrame(),
    }

    async def mock_fetch_sym(exec_, sym, btc_df):
        return stub_data

    mock_exec = AsyncMock()
    mock_exec.fetch_ohlcv_full = AsyncMock(return_value=stub_ohlcv)

    monkeypatch.setattr(prepare, "prepare_symbol", tracking_prepare)
    monkeypatch.setattr(prepare, "fetch_symbol_data", mock_fetch_sym)
    monkeypatch.setattr(prepare, "fetch_macro", AsyncMock(return_value=pd.DataFrame()))
    monkeypatch.setattr(prepare, "fetch_alt_data",
                        AsyncMock(return_value=(pd.DataFrame(), pd.DataFrame(), {})))
    monkeypatch.setattr(prepare, "AsyncExecutor", lambda *a, **kw: mock_exec)

    asyncio.run(prepare.main())

    assert "BTC/USDT" in prepared_symbols, (
        f"BTC/USDT not prepared. Prepared: {prepared_symbols}"
    )