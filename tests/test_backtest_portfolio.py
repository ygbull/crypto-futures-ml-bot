"""Tests for backtest_portfolio.py bug fixes."""
import asyncio
import os
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd

import config


def test_gap_days_produce_correct_zero_returns():
    """F1: Gap days with no exits should have 0.0 return; days with exits should be non-zero."""
    from backtesting.portfolio import run_portfolio_backtest

    candidates = [
        {"symbol": "SOL/USDT", "signal_time": pd.Timestamp("2024-01-01"),
         "exit_time": pd.Timestamp("2024-01-03T10:00:00"),
         "direction": 1, "edge": 0.1, "net_r": 0.02, "mae": 0.0,
         "exit_reason": "TP", "bars_held": 24, "bar_mtm": {}, "daily_mtm": {}},
        {"symbol": "ADA/USDT", "signal_time": pd.Timestamp("2024-01-10"),
         "exit_time": pd.Timestamp("2024-01-10T06:00:00"),
         "direction": 1, "edge": 0.1, "net_r": 0.005, "mae": 0.0,
         "exit_reason": "TP", "bars_held": 24, "bar_mtm": {}, "daily_mtm": {}},
    ]
    result = run_portfolio_backtest(candidates, sizing="fractional")
    rets = result["_daily_portfolio_returns"]
    nonzero = [i for i, r in enumerate(rets) if r != 0.0]
    assert any(i <= 3 for i in nonzero), f"Exit PnL should settle by day 3, nonzero at {nonzero}"
    zero_count = sum(1 for r in rets if r == 0.0)
    assert zero_count >= 5, f"Gap days 4-9 should be 0.0, got {zero_count} zeros"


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
        "taker_vol": pd.DataFrame(),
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


# ── F1: Vol targeting must use one-return-per-calendar-day ──

def test_daily_returns_one_per_calendar_day():
    """F1: Vol targeting deque must have one entry per calendar day, including gap days."""
    from backtesting.portfolio import run_portfolio_backtest

    candidates = []
    for day_offset in [0, 5, 10]:
        ts = pd.Timestamp("2024-01-01") + pd.Timedelta(days=day_offset)
        candidates.append({
            "symbol": "SOL/USDT", "signal_time": ts,
            "exit_time": ts + pd.Timedelta(hours=6),
            "direction": 1, "edge": 0.1, "net_r": 0.005,
            "mae": 0.0, "exit_reason": "TP", "bars_held": 24,
            "bar_mtm": {}, "daily_mtm": {},
        })
    result = run_portfolio_backtest(candidates, sizing="fractional")
    daily_rets = result.get("_daily_portfolio_returns", [])
    assert len(daily_rets) >= 10, f"Expected ~10 daily returns (days 1-10), got {len(daily_rets)}"


def test_exact_daily_return_vector():
    """F1: Deterministic test verifying exact daily return sequence."""
    from backtesting.portfolio import run_portfolio_backtest

    candidates = [
        {"symbol": "SOL/USDT", "signal_time": pd.Timestamp("2024-01-01T09:00"),
         "exit_time": pd.Timestamp("2024-01-03T15:00"),
         "direction": 1, "edge": 0.1, "net_r": 0.02, "mae": 0.0,
         "exit_reason": "TP", "bars_held": 24, "bar_mtm": {}, "daily_mtm": {}},
        {"symbol": "ADA/USDT", "signal_time": pd.Timestamp("2024-01-07T10:00"),
         "exit_time": pd.Timestamp("2024-01-07T16:00"),
         "direction": 1, "edge": 0.1, "net_r": 0.01, "mae": 0.0,
         "exit_reason": "TP", "bars_held": 24, "bar_mtm": {}, "daily_mtm": {}},
    ]
    result = run_portfolio_backtest(candidates, initial_equity=1000.0, sizing="fractional")
    rets = result["_daily_portfolio_returns"]
    # Expected: [0.0, 0.0, nonzero, 0.0, 0.0, 0.0, nonzero]
    #            day1  day2  day3    day4  day5  day6  day7
    assert len(rets) == 7, f"Expected 7 daily returns (days 1-7), got {len(rets)}"
    assert rets[0] == 0.0, f"Day 1 (entry only, no exit): {rets[0]}"
    assert rets[1] == 0.0, f"Day 2 (position open): {rets[1]}"
    assert rets[2] != 0.0, f"Day 3 (SOL exit): should be nonzero, got {rets[2]}"
    assert rets[3] == 0.0, f"Day 4 (no activity): {rets[3]}"
    assert rets[4] == 0.0, f"Day 5 (no activity): {rets[4]}"
    assert rets[5] == 0.0, f"Day 6 (no activity): {rets[5]}"
    assert rets[6] != 0.0, f"Day 7 (ADA exit): should be nonzero, got {rets[6]}"


# ── F5: Dynamic correlation guard ──

def test_dynamic_corr_rejects_high_correlation():
    """F5: Entry rejected when avg correlation with open positions > threshold."""
    from backtesting.portfolio import _check_dynamic_corr
    corr_df = pd.DataFrame([
        {"timestamp": pd.Timestamp("2024-01-01"), "symbol_a": "ADA/USDT",
         "symbol_b": "SOL/USDT", "correlation": 0.95},
    ])
    active = [{"symbol": "SOL/USDT"}]
    assert not _check_dynamic_corr("ADA/USDT", active, corr_df,
                                    pd.Timestamp("2024-01-02"))


def test_dynamic_corr_allows_low_correlation():
    """F5: Entry allowed when correlation is below threshold."""
    from backtesting.portfolio import _check_dynamic_corr
    corr_df = pd.DataFrame([
        {"timestamp": pd.Timestamp("2024-01-01"), "symbol_a": "ADA/USDT",
         "symbol_b": "DOGE/USDT", "correlation": 0.3},
    ])
    active = [{"symbol": "DOGE/USDT"}]
    assert _check_dynamic_corr("ADA/USDT", active, corr_df,
                                pd.Timestamp("2024-01-02"))


def test_dynamic_corr_fallback_when_no_data():
    """F5: Missing correlation data should allow entry (fallback to static buckets)."""
    from backtesting.portfolio import _check_dynamic_corr
    assert _check_dynamic_corr("ADA/USDT", [{"symbol": "SOL/USDT"}], None,
                                pd.Timestamp("2024-01-02"))


def test_dynamic_corr_no_active_positions():
    """F5: No active positions should allow entry."""
    from backtesting.portfolio import _check_dynamic_corr
    corr_df = pd.DataFrame([
        {"timestamp": pd.Timestamp("2024-01-01"), "symbol_a": "ADA/USDT",
         "symbol_b": "SOL/USDT", "correlation": 0.95},
    ])
    assert _check_dynamic_corr("ADA/USDT", [], corr_df,
                                pd.Timestamp("2024-01-02"))


def test_dynamic_corr_all_nan_allows_entry():
    """F5: All-NaN correlations → no usable data → entry allowed."""
    from backtesting.portfolio import _check_dynamic_corr
    corr_df = pd.DataFrame([
        {"timestamp": pd.Timestamp("2024-01-01"), "symbol_a": "ADA/USDT",
         "symbol_b": "SOL/USDT", "correlation": float("nan")},
    ])
    active = [{"symbol": "SOL/USDT"}]
    # After NaN filtering, corrs is empty → falls through to allow
    assert _check_dynamic_corr("ADA/USDT", active, corr_df,
                                pd.Timestamp("2024-01-02"))


def test_dynamic_corr_mixed_nan_high_blocks():
    """F5: [NaN, 0.95] → mean of finite = 0.95 → blocks entry."""
    from backtesting.portfolio import _check_dynamic_corr
    corr_df = pd.DataFrame([
        {"timestamp": pd.Timestamp("2024-01-01"), "symbol_a": "ADA/USDT",
         "symbol_b": "SOL/USDT", "correlation": float("nan")},
        {"timestamp": pd.Timestamp("2024-01-01"), "symbol_a": "ADA/USDT",
         "symbol_b": "DOGE/USDT", "correlation": 0.95},
    ])
    active = [{"symbol": "SOL/USDT"}, {"symbol": "DOGE/USDT"}]
    # Verify the expected mean exceeds threshold (breaks if filter removed or threshold changed)
    assert np.mean([0.95]) > config.CORR_ENTRY_THRESHOLD
    assert not _check_dynamic_corr("ADA/USDT", active, corr_df,
                                    pd.Timestamp("2024-01-02"))


def test_dynamic_corr_mixed_nan_low_allows():
    """F5: [NaN, 0.3, 0.2] → mean of finite = 0.25 → entry allowed."""
    from backtesting.portfolio import _check_dynamic_corr
    corr_df = pd.DataFrame([
        {"timestamp": pd.Timestamp("2024-01-01"), "symbol_a": "ADA/USDT",
         "symbol_b": "SOL/USDT", "correlation": float("nan")},
        {"timestamp": pd.Timestamp("2024-01-01"), "symbol_a": "ADA/USDT",
         "symbol_b": "DOGE/USDT", "correlation": 0.3},
        {"timestamp": pd.Timestamp("2024-01-01"), "symbol_a": "ADA/USDT",
         "symbol_b": "LINK/USDT", "correlation": 0.2},
    ])
    active = [{"symbol": "SOL/USDT"}, {"symbol": "DOGE/USDT"}, {"symbol": "LINK/USDT"}]
    # Verify the expected mean is below threshold (breaks if filter removed or threshold changed)
    assert np.mean([0.3, 0.2]) <= config.CORR_ENTRY_THRESHOLD
    assert _check_dynamic_corr("ADA/USDT", active, corr_df,
                                pd.Timestamp("2024-01-02"))


def test_dynamic_corr_no_matching_pairs_allows_entry():
    """F5: corr_df exists but no pair rows match → empty corrs → entry allowed."""
    from backtesting.portfolio import _check_dynamic_corr
    corr_df = pd.DataFrame([
        {"timestamp": pd.Timestamp("2024-01-01"), "symbol_a": "BNB/USDT",
         "symbol_b": "XRP/USDT", "correlation": 0.95},
    ])
    active = [{"symbol": "SOL/USDT"}]
    assert _check_dynamic_corr("ADA/USDT", active, corr_df,
                                pd.Timestamp("2024-01-02"))


def test_bar_mtm_non_exit_includes_funding():
    """Bug 5 (audit): Non-exit bar MTM must include accumulated funding cost.
    Compares two datasets: one with high funding, one with zero funding."""
    from backtesting.candidates import precompute_candidates

    n = 200
    dates = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    close = np.full(n, 100.0)

    def _make_ds(funding_val):
        return pd.DataFrame({
            "timestamp": dates,
            "open": close, "high": close * 1.001, "low": close * 0.999,
            "close": close, "volume": np.ones(n) * 1e6,
            "atr14": np.full(n, 5.0),
            "vol_regime_pct": np.full(n, 0.5),
            "adx14": np.full(n, 30.0),
            "ema200": close * 0.95,
            "funding_rate": np.full(n, funding_val),
        })

    prob = np.full(n, 0.3)
    prob[10] = 0.8
    base_rates = np.full(n, 0.4)

    cands_funded = precompute_candidates(
        "TEST/USDT", _make_ds(0.001), prob, base_rates, test_start=5)
    cands_zero = precompute_candidates(
        "TEST/USDT", _make_ds(0.0), prob, base_rates, test_start=5)

    if not cands_funded or not cands_zero:
        pytest.skip("No candidate generated (config-dependent)")

    mtm_funded = cands_funded[0]["bar_mtm"]
    mtm_zero = cands_zero[0]["bar_mtm"]
    exit_ts = cands_funded[0]["exit_time"]

    common = sorted(set(mtm_funded.keys()) & set(mtm_zero.keys()) - {exit_ts})
    if len(common) < 2:
        pytest.skip("Trade too short to compare")

    late = common[-1]
    assert mtm_funded[late] < mtm_zero[late] - 1e-7, \
        f"Funded bar_mtm ({mtm_funded[late]:.6f}) should be < zero-funded ({mtm_zero[late]:.6f})"


def test_frac_per_trade_not_hardcoded():
    """Bug 4: portfolio.py must use config.FRAC_PER_TRADE, not a local constant."""
    import inspect
    from backtesting import portfolio
    source = inspect.getsource(portfolio)
    assert "FRAC_PER_TRADE = 0.02" not in source, \
        "FRAC_PER_TRADE is hardcoded; should use config.FRAC_PER_TRADE"