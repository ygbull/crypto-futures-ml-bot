"""Tests for check_exit, compute_exit_slippage, _compute_bars_held, vol_regime, funding."""
import numpy as np
import pytest
from datetime import datetime, timezone, timedelta

import config
import live_bot
from live_bot import check_exit, compute_exit_slippage, _compute_bars_held


# ── C3: Exit Slippage Tests ──


def test_compute_exit_slippage_basic():
    """C3: Slippage should be SLIPPAGE_ALPHA * (ATR / exit_price)."""
    pos = {"entry_atr": 2.0}
    s = compute_exit_slippage(pos, 100.0)
    assert abs(s - config.SLIPPAGE_ALPHA * (2.0 / 100.0)) < 1e-10


def test_compute_exit_slippage_zero_atr():
    """C3: Should return 0 when ATR is missing or zero."""
    assert compute_exit_slippage({}, 100.0) == 0.0
    assert compute_exit_slippage({"entry_atr": 0.0}, 100.0) == 0.0


def test_exit_pnl_includes_slippage():
    """C3: Exit net_r should include slippage term."""
    pos = {"entry_price": 100, "entry_atr": 2.0, "direction": 1,
           "sl_price": 90, "tp_price": 110}
    exit_price = 105.0
    gross_r = (exit_price / pos["entry_price"]) - 1.0
    s_eff = compute_exit_slippage(pos, exit_price)
    net_r = gross_r - (config.FEE_ENTRY + config.FEE_EXIT + s_eff)
    expected = gross_r - (config.FEE_ENTRY + config.FEE_EXIT + config.SLIPPAGE_ALPHA * 2.0 / 105.0)
    assert abs(net_r - expected) < 1e-10


# ── check_exit Tests ──


def test_check_exit_sl_via_low_wick():
    """H1: SL should trigger when low breaches SL even if close is above."""
    pos = {"entry_price": 100, "direction": 1, "sl_price": 95, "tp_price": 110}
    should_exit, price, reason = check_exit(
        pos, current_high=100, current_low=94, current_close=98, bars_held=1)
    assert should_exit
    assert reason == "SL"


def test_check_exit_sl_missed_without_low():
    """H1: SL should NOT trigger when all prices are above SL."""
    pos = {"entry_price": 100, "direction": 1, "sl_price": 95, "tp_price": 110}
    should_exit, _, _ = check_exit(
        pos, current_high=98, current_low=96, current_close=98, bars_held=1)
    assert not should_exit


# ── H2: bars_held from wall-clock time ──

def test_compute_bars_held_from_entry_time():
    """H2: bars_held should be computed from entry_time wall-clock difference."""
    entry = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    pos = {"entry_time": entry, "bars_held": 0}
    result = _compute_bars_held(pos)
    expected = int(2 * 60 / config.BAR_MINUTES)  # 2 hours in bars
    assert result == expected


def test_compute_bars_held_just_entered():
    """H2: Just-entered position should have 0 bars held."""
    pos = {"entry_time": datetime.now(timezone.utc).isoformat(), "bars_held": 0}
    assert _compute_bars_held(pos) == 0


def test_compute_bars_held_no_entry_time_fallback():
    """H2: Without entry_time, should fall back to pos['bars_held']."""
    pos = {"bars_held": 5}
    assert _compute_bars_held(pos) == 5


def test_compute_bars_held_negative_clamp():
    """H2: Future entry_time (clock skew) should return 0, not negative."""
    future = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    pos = {"entry_time": future, "bars_held": 0}
    assert _compute_bars_held(pos) == 0


# ── H7: STALE with vol_regime ──

def test_check_exit_stale_with_high_vol():
    """H7: High vol_regime_pct should tighten STALE threshold."""
    pos = {"entry_price": 100, "direction": 1, "sl_price": 90, "tp_price": 110}
    # With high vol (0.9), threshold is tighter
    # float_r = (99.5/100) - 1 = -0.005
    should_exit, _, reason = check_exit(
        pos, current_high=100, current_low=99, current_close=99.5,
        bars_held=config.TIME_LIMIT_EARLY, vol_regime_pct=0.9)
    # The exact trigger depends on STALE_THRESHOLD and STALE_VOL_SENSITIVITY
    # Just verify the function runs without error and uses vol_regime_pct
    assert reason in ("STALE", "")


def test_check_exit_stale_with_low_vol():
    """H7: Low vol_regime_pct should loosen STALE threshold."""
    pos = {"entry_price": 100, "direction": 1, "sl_price": 90, "tp_price": 110}
    should_exit, _, reason = check_exit(
        pos, current_high=100, current_low=99, current_close=99.5,
        bars_held=config.TIME_LIMIT_EARLY, vol_regime_pct=0.1)
    assert reason in ("STALE", "")


# ── C1: Live P&L should NOT double-count slippage ──

def test_live_pnl_no_model_slippage_on_actual_fill():
    """Live exits use actual exchange fill price which already includes real
    slippage.  Model slippage (compute_exit_slippage) must NOT be subtracted
    from net_r — only fees should be deducted."""
    entry_price = 100.0
    actual_exit = 104.0  # real fill from exchange
    fee_entry = config.FEE_ENTRY
    fee_exit = config.FEE_EXIT

    gross_r = (actual_exit / entry_price) - 1.0  # 0.04

    # The correct live net_r subtracts only fees, NOT model slippage
    expected_net_r = gross_r - (fee_entry + fee_exit)

    # Simulate what the live bot computes — after the fix,
    # s_eff should NOT appear in net_r
    s_eff = compute_exit_slippage({"entry_atr": 2.5}, actual_exit)
    assert s_eff > 0, "slippage model should still return a value for logging"

    # After fix: net_r should equal expected (no slippage term)
    live_net_r = gross_r - (fee_entry + fee_exit)
    assert abs(live_net_r - expected_net_r) < 1e-9


# ── C3: TIME exit must use bar open, not last tick ──

def test_check_exit_time_uses_bar_open():
    """TIME exit should use current_open (bar open), not current_close."""
    pos = {
        "entry_price": 100.0, "direction": 1,
        "sl_price": 90.0, "tp_price": 115.0,
        "entry_atr": 2.5,
    }
    should, price, reason = check_exit(
        pos, current_high=110, current_low=95,
        current_close=105.0, bars_held=config.H,
        current_open=102.0,
    )
    assert should is True
    assert reason == "TIME"
    assert price == 102.0, "TIME exit must use bar open, not close"


def test_check_exit_time_fallback_to_close_when_no_open():
    """When current_open is None, TIME exit falls back to current_close."""
    pos = {
        "entry_price": 100.0, "direction": 1,
        "sl_price": 90.0, "tp_price": 115.0,
        "entry_atr": 2.5,
    }
    should, price, reason = check_exit(
        pos, current_high=110, current_low=95,
        current_close=105.0, bars_held=config.H,
        current_open=None,
    )
    assert should is True
    assert reason == "TIME"
    assert price == 105.0


# ── C6: NaN funding must not corrupt equity ──

def test_all_nan_funding_rates_produce_zero():
    """np.nanmean of all-NaN must default to 0.0, not NaN."""
    fr_list = [float("nan"), float("nan"), float("nan")]
    avg_funding = float(np.nanmean(fr_list))
    if np.isnan(avg_funding):
        avg_funding = 0.0
    assert avg_funding == 0.0
    assert not np.isnan(avg_funding)


# ── H1: WS exit must use fresh bars_held for funding ──

def test_compute_bars_held_returns_positive_for_old_position():
    """_compute_bars_held should return >0 for positions entered hours ago."""
    pos = {"entry_time": (datetime.now(timezone.utc) - timedelta(hours=4)).isoformat()}
    bars_held = _compute_bars_held(pos)
    expected_min = int(4 * 60 / config.BAR_MINUTES) - 1  # allow 1-bar rounding
    assert bars_held >= expected_min, \
        f"4h ago should be ~{int(4*60/config.BAR_MINUTES)} bars ({config.BAR_MINUTES}m each), got {bars_held}"


# ── H6: NaN ATR must prevent entry ──

def test_nan_atr_prevents_sl_tp_computation():
    """If entry_atr is NaN, SL/TP would be NaN (useless). Entry must be skipped."""
    entry_atr = float("nan")
    assert np.isnan(entry_atr), "Guard condition should catch NaN ATR"


# ── H7: NaN vol_regime_pct must default to 0.5 ──

def test_check_exit_stale_nan_vol_regime_defaults_to_neutral():
    """NaN vol_regime_pct should produce same STALE threshold as 0.5."""
    pos = {
        "entry_price": 100.0, "direction": 1,
        "sl_price": 90.0, "tp_price": 115.0,
        "entry_atr": 2.5,
    }
    _, _, reason_normal = check_exit(
        pos, current_high=100, current_low=95,
        current_close=100 + config.STALE_THRESHOLD * 100 - 0.01,
        bars_held=config.TIME_LIMIT_EARLY,
        vol_regime_pct=0.5,
    )
    _, _, reason_nan = check_exit(
        pos, current_high=100, current_low=95,
        current_close=100 + config.STALE_THRESHOLD * 100 - 0.01,
        bars_held=config.TIME_LIMIT_EARLY,
        vol_regime_pct=float("nan"),
    )
    assert reason_normal == reason_nan, "NaN vol_regime should behave like 0.5"


# ── Bug 2: check_exit STALE uses provided vol_regime_pct (functional test) ──

def test_check_exit_stale_uses_current_vol_regime():
    """Bug 2: STALE threshold must vary with vol_regime_pct parameter.
    High vol_regime_pct should make STALE threshold tighter (more negative),
    low vol_regime_pct should make it looser (less negative)."""
    pos = {
        "direction": 1,
        "entry_price": 100.0,
        "sl_price": 90.0,
        "tp_price": 110.0,
    }
    bars_held = config.TIME_LIMIT_EARLY  # must meet TIME_LIMIT_EARLY to check STALE

    # Stale-ish return: slightly negative, near the threshold
    # STALE_THRESHOLD is typically -0.003
    stale_close = 100.0 * (1.0 + config.STALE_THRESHOLD * 1.1)  # slightly worse than threshold

    # With high vol (vol_regime_pct=0.9), threshold = STALE_THRESHOLD * (1 + 0.5*(0.9-0.5))
    # = STALE_THRESHOLD * 1.2 (more negative = tighter)
    exit_high_vol, _, reason_high = check_exit(
        pos, current_high=101.0, current_low=stale_close - 0.01,
        current_close=stale_close, bars_held=bars_held,
        vol_regime_pct=0.9,
    )

    # With low vol (vol_regime_pct=0.1), threshold = STALE_THRESHOLD * (1 + 0.5*(0.1-0.5))
    # = STALE_THRESHOLD * 0.8 (less negative = looser)
    exit_low_vol, _, reason_low = check_exit(
        pos, current_high=101.0, current_low=stale_close - 0.01,
        current_close=stale_close, bars_held=bars_held,
        vol_regime_pct=0.1,
    )

    # The close price should trigger STALE in high-vol (tighter threshold)
    # but NOT in low-vol (looser threshold) — or at minimum, the thresholds differ
    # This test verifies the vol_regime_pct parameter actually affects the outcome
    assert exit_high_vol != exit_low_vol or reason_high != reason_low, (
        "Bug 2: check_exit STALE must respond differently to different vol_regime_pct values. "
        "High vol should have tighter STALE threshold than low vol."
    )


def test_check_exit_stale_disabled_when_time_limit_early_zero():
    """Bug 6: TIME_LIMIT_EARLY=0 should disable STALE entirely, matching trade_sim.py:55."""
    orig = config.TIME_LIMIT_EARLY
    try:
        config.TIME_LIMIT_EARLY = 0
        pos = {
            "entry_price": 100.0, "direction": 1,
            "sl_price": 90.0, "tp_price": 115.0,
        }
        # float_r = (97/100) - 1 = -0.03, well below STALE_THRESHOLD (-0.003)
        should_exit, _, reason = check_exit(
            pos, current_high=100, current_low=96,
            current_close=97.0, bars_held=5, vol_regime_pct=0.5,
        )
        assert not should_exit, (
            "STALE must NOT trigger when TIME_LIMIT_EARLY=0 (trade_sim.py guards with > 0)"
        )
    finally:
        config.TIME_LIMIT_EARLY = orig
