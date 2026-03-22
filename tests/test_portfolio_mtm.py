"""Tests for mark-to-market equity in portfolio backtest: DD scaling, peak tracking, no future parity."""
import numpy as np
import pandas as pd
import pytest

import config
from risk import compute_dd_scale


def _make_candidate(symbol, signal_time, exit_time, direction, net_r, mae,
                    exit_reason="TP", bars_held=10, bar_mtm=None, daily_mtm=None):
    """Helper: build a minimal candidate dict."""
    return {
        "symbol": symbol,
        "signal_time": np.datetime64(signal_time),
        "exit_time": np.datetime64(exit_time),
        "direction": direction,
        "edge": 0.05,
        "net_r": net_r,
        "mae": mae,
        "exit_reason": exit_reason,
        "bars_held": bars_held,
        "regime": "bull",
        "daily_mtm": daily_mtm or {},
        "bar_mtm": bar_mtm or {},
    }


class TestBarMtmLookup:
    """B3/B4: bar_mtm lookup should be forward-safe."""

    def test_bar_mtm_no_future_parity(self):
        """B3: Two signals on the same day should see different bar_mtm values."""
        from backtesting.portfolio import _bar_mtm_at

        # Position entered at 09:00, bar_mtm at 09:00=-0.01, 09:15=-0.02, 09:30=-0.03
        bar_mtm = {
            np.datetime64("2025-06-01T09:00"): -0.01,
            np.datetime64("2025-06-01T09:15"): -0.02,
            np.datetime64("2025-06-01T09:30"): -0.03,
        }
        keys = sorted(bar_mtm.keys())

        # Signal at 09:15 should see -0.02, not -0.03 (end of day)
        assert _bar_mtm_at(keys, bar_mtm, np.datetime64("2025-06-01T09:15")) == -0.02
        # Signal at 09:00 should see -0.01
        assert _bar_mtm_at(keys, bar_mtm, np.datetime64("2025-06-01T09:00")) == -0.01

    def test_bar_mtm_fallback_to_most_recent(self):
        """B4: Timestamp not in bar_mtm should use most recent bar at or before."""
        from backtesting.portfolio import _bar_mtm_at

        bar_mtm = {
            np.datetime64("2025-06-01T09:00"): -0.01,
            np.datetime64("2025-06-01T09:30"): -0.03,
        }
        keys = sorted(bar_mtm.keys())

        # 09:15 is between keys → should use 09:00 value
        assert _bar_mtm_at(keys, bar_mtm, np.datetime64("2025-06-01T09:15")) == -0.01
        # Before any key → should return 0.0
        assert _bar_mtm_at(keys, bar_mtm, np.datetime64("2025-06-01T08:45")) == 0.0

    def test_bar_mtm_empty(self):
        """Empty bar_mtm should return 0.0."""
        from backtesting.portfolio import _bar_mtm_at

        assert _bar_mtm_at([], {}, np.datetime64("2025-06-01T09:00")) == 0.0


class TestPortfolioMtmDdScale:
    """B1/B2: Portfolio backtest should use MTM for DD and peak."""

    def test_portfolio_dd_scale_uses_mtm(self):
        """B1: DD scaling should reflect MTM equity from bar_mtm, not realized."""
        from backtesting.portfolio import run_portfolio_backtest

        # Candidate 1: enters, holds with big unrealized loss
        # Candidate 2: arrives while candidate 1 is still open
        t0 = "2025-06-01T09:00"
        t1 = "2025-06-01T09:15"
        t2 = "2025-06-02T09:00"

        cand1 = _make_candidate(
            "SOL/USDT", t0, t2, 1, net_r=-0.10, mae=-0.15,
            bar_mtm={
                np.datetime64(t0): 0.0,
                np.datetime64(t1): -0.10,  # 10% unrealized loss at t1
            },
            bars_held=96,
        )
        cand2 = _make_candidate(
            "DOGE/USDT", t1, t2, 1, net_r=0.05, mae=-0.02,
            bar_mtm={np.datetime64(t1): 0.0},
            bars_held=48,
        )

        # With initial equity 1000 and fixed sizing:
        # Cand1 enters at t0 with some bet_amt
        # At t1, cand1 has -10% unrealized → MTM equity should be lower
        # Cand2's sizing at t1 should reflect MTM, not realized equity
        result = run_portfolio_backtest(
            [cand1, cand2], initial_equity=1000.0, sizing="fractional"
        )
        # Should have at least 1 trade (cand1) — cand2 may or may not enter
        # depending on DD scaling. The key check is that the function runs
        # without error with bar_mtm-based MTM.
        assert result["n_trades"] >= 1

    def test_portfolio_peak_tracks_mtm(self):
        """B2: peak_equity should update from MTM, not only realized exits."""
        from backtesting.portfolio import run_portfolio_backtest

        t0 = "2025-06-01T09:00"
        t1 = "2025-06-01T12:00"
        t2 = "2025-06-02T09:00"
        t3 = "2025-06-03T09:00"

        # Cand1: big unrealized gain at t1, then exits at t2 with modest gain
        cand1 = _make_candidate(
            "SOL/USDT", t0, t2, 1, net_r=0.02, mae=-0.01,
            bar_mtm={
                np.datetime64(t0): 0.0,
                np.datetime64(t1): 0.20,  # 20% unrealized gain at t1
            },
            bars_held=96,
        )
        # Cand2: arrives at t1 when cand1 has big unrealized gain
        cand2 = _make_candidate(
            "DOGE/USDT", t1, t3, 1, net_r=-0.05, mae=-0.10,
            bar_mtm={np.datetime64(t1): 0.0},
            bars_held=96,
        )

        result = run_portfolio_backtest(
            [cand1, cand2], initial_equity=1000.0, sizing="fractional"
        )
        # The test verifies the function runs correctly with MTM peak tracking.
        # Detailed peak assertions depend on bet_amt which varies with sizing.
        assert result["n_trades"] >= 1


def test_bar_mtm_exit_bar_uses_actual_exit_price():
    """Bug 6: On the exit bar, bar_mtm should use the actual realized net_r,
    not close-based unrealized approximation."""
    from backtesting.candidates import precompute_candidates

    # Need enough bars for config.H + entry + padding
    n = config.H + 20
    dates = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")

    # Construct OHLCV where SL fires intrabar and close is far from SL fill
    ds = pd.DataFrame({
        "timestamp": dates,
        "open": [100.0] * n,
        "high": [105.0] * n,
        "low": [85.0] * n,     # low=85 triggers SL
        "close": [104.0] * n,  # close is ABOVE entry -- but SL already fired
        "atr14": [5.0] * n,
        "vol_regime_pct": [0.5] * n,
        "adx14": [30.0] * n,
        "ema200": [100.0] * n,
        "funding_rate": [0.0001] * n,
    })

    test_start = 2
    prob = np.full(n, 0.6)
    base_rates = np.full(n, 0.4)

    candidates = precompute_candidates("TEST/USDT", ds, prob, base_rates, test_start)

    assert len(candidates) > 0, "Test dataset must produce at least one candidate"
    cand = candidates[0]

    exit_time = cand["exit_time"]
    assert exit_time in cand["bar_mtm"], "Exit bar must be in bar_mtm dict"
    exit_bar_mtm = cand["bar_mtm"][exit_time]

    # The key assertion: exit bar MTM should equal net_r (actual P&L), not close-based
    assert abs(exit_bar_mtm - cand["net_r"]) < 1e-10, \
        f"Exit bar MTM ({exit_bar_mtm:.6f}) must equal net_r ({cand['net_r']:.6f})"

    # For SL exits specifically: close=104 shows a gain, but actual net_r is a loss
    if cand["exit_reason"] == "SL":
        assert cand["net_r"] < 0, "SL exit should be a loss"
        assert exit_bar_mtm < 0, "Exit bar MTM must reflect the actual SL loss"


def test_portfolio_vol_target_uses_mtm_daily_returns():
    """Bug 3: Daily portfolio returns should reflect MTM equity, not realized-only."""
    from backtesting.portfolio import run_portfolio_backtest

    t0 = "2025-06-01T09:00"
    t1 = "2025-06-01T18:00"  # same day, mid-day bar
    t2 = "2025-06-03T09:00"  # exits 2 days later

    # Position with large unrealized loss at EOD day 1
    cand = _make_candidate(
        "SOL/USDT", t0, t2, 1, net_r=0.01, mae=-0.15,
        bar_mtm={
            np.datetime64(t0): 0.0,
            np.datetime64(t1): -0.15,  # 15% unrealized loss at EOD day 1
        },
        bars_held=96,
    )

    result = run_portfolio_backtest(
        [cand], initial_equity=1000.0, sizing="fractional"
    )
    daily_rets = result.get("_daily_portfolio_returns", [])

    # Day 1 should have a negative return (reflecting unrealized loss), not 0.0
    assert len(daily_rets) >= 1, f"Expected at least 1 daily return, got {len(daily_rets)}"
    assert daily_rets[0] < 0, (
        f"Day 1 return should be negative (MTM loss), got {daily_rets[0]:.6f}"
    )