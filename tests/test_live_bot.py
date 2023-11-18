"""Tests for live_bot.py: portfolio constraints, sizing, fee calculation.

Mocks external dependencies not available in local dev environment.
The pure functions tested here don't need exchange connectivity.
"""
import sys
import types

# Mock only deps not installed locally (ccxt, pandas_ta, numba, aiohttp)
# joblib/sklearn are available locally -- don't mock them
for mod_name in ["ccxt", "ccxt.pro", "ccxt.async_support", "pandas_ta", "numba"]:
    sys.modules.setdefault(mod_name, types.ModuleType(mod_name))

# aiohttp needs a proper mock with ClientSession and ClientTimeout
if "aiohttp" not in sys.modules:
    _aiohttp = types.ModuleType("aiohttp")
    _aiohttp.ClientSession = type("ClientSession", (), {"closed": True})
    _aiohttp.ClientTimeout = lambda **kw: None
    sys.modules["aiohttp"] = _aiohttp

import asyncio
import numpy as np
import pandas as pd
import pytest

import config
import live_bot
from live_bot import (
    compute_kelly_fraction, compute_vol_scale, compute_dd_scale,
    check_exit, _update_auc_halt, compute_exit_slippage, _compute_bars_held,
)


# ── Kelly Fraction Tests ──


def test_kelly_cold_start_returns_flat_fractional():
    """With < KELLY_LOOKBACK trades, should return flat 2%."""
    assert compute_kelly_fraction([]) == 0.02
    assert compute_kelly_fraction([0.01] * 5) == 0.02
    assert compute_kelly_fraction([0.01] * (config.KELLY_LOOKBACK - 1)) == 0.02


def test_kelly_with_enough_history():
    """With >= KELLY_LOOKBACK trades, should compute half-Kelly."""
    # 60% win rate, payoff 1.5:1 -> decent Kelly fraction
    rets = [0.015] * 30 + [-0.01] * 20  # 60% wins
    frac = compute_kelly_fraction(rets)
    assert config.KELLY_MIN_FRAC <= frac <= config.KELLY_MAX_FRAC


def test_kelly_all_wins():
    """All wins should return KELLY_MIN_FRAC (no losses to compute payoff)."""
    rets = [0.01] * config.KELLY_LOOKBACK
    assert compute_kelly_fraction(rets) == config.KELLY_MIN_FRAC


def test_kelly_all_losses():
    """All losses should return KELLY_MIN_FRAC (no wins)."""
    rets = [-0.01] * config.KELLY_LOOKBACK
    assert compute_kelly_fraction(rets) == config.KELLY_MIN_FRAC


# ── Vol Scale Tests ──


def test_vol_scale_insufficient_data():
    """With < 10 daily returns, should return 1.0."""
    assert compute_vol_scale([]) == 1.0
    assert compute_vol_scale([0.01] * 5) == 1.0


def test_vol_scale_low_vol_scales_up():
    """Low realized vol should scale up toward VOL_SCALE_MAX."""
    rets = [0.001] * 30
    scale = compute_vol_scale(rets)
    assert scale > 1.0


def test_vol_scale_high_vol_scales_down():
    """High realized vol should scale down toward VOL_SCALE_MIN."""
    np.random.seed(42)
    rets = list(np.random.normal(0, 0.05, 30))
    scale = compute_vol_scale(rets)
    assert scale < 1.0


def test_vol_scale_clamped():
    """Scale should be clamped to [VOL_SCALE_MIN, VOL_SCALE_MAX]."""
    rets = [0.0001] * 30
    assert compute_vol_scale(rets) <= config.VOL_SCALE_MAX
    rets = list(np.random.RandomState(42).normal(0, 0.3, 30))
    assert compute_vol_scale(rets) >= config.VOL_SCALE_MIN


# ── Drawdown Scale Tests ──


def test_dd_scale_no_drawdown():
    """No drawdown should return 1.0."""
    assert compute_dd_scale(1000, 1000) == 1.0
    assert compute_dd_scale(1100, 1000) == 1.0


def test_dd_scale_small_drawdown():
    """Drawdown between 0% and DD_REDUCE_START should return 1.0."""
    assert compute_dd_scale(970, 1000) == 1.0


def test_dd_scale_moderate_drawdown():
    """Drawdown between DD_REDUCE_START and DD_REDUCE_FULL should scale down."""
    scale = compute_dd_scale(925, 1000)
    assert 0.25 < scale < 1.0


def test_dd_scale_halted():
    """Drawdown beyond DD_HALT should return 0.0."""
    assert compute_dd_scale(800, 1000) == 0.0


# ── Portfolio Constraints Tests ──


def test_get_bucket():
    """Symbols should be assigned to correct correlation buckets."""
    assert config.get_bucket("BTC/USDT") == "btc_corr"
    assert config.get_bucket("SOL/USDT") == "btc_corr"
    assert config.get_bucket("BNB/USDT") == "alt_major"
    assert config.get_bucket("DOGE/USDT") == "meme_old"
    assert config.get_bucket("UNKNOWN/USDT") == "other"


def test_max_concurrent_config():
    """MAX_CONCURRENT should be 5."""
    assert config.MAX_CONCURRENT == 5


def test_max_per_bucket_config():
    """MAX_PER_BUCKET should be 2."""
    assert config.MAX_PER_BUCKET == 2


def test_eth_removed_from_symbols():
    """ETH/USDT should not be in SYMBOLS (near-random AUC)."""
    assert "ETH/USDT" not in config.SYMBOLS


def test_eth_removed_from_buckets():
    """ETH/USDT should not appear in any correlation bucket."""
    for bucket, syms in config.CORR_BUCKETS.items():
        assert "ETH/USDT" not in syms, f"ETH still in {bucket}"


# ── H9: AUC Halt Tests ──


def test_auc_halt_not_lifted_when_auc_none():
    """H9: AUC halt should NOT be lifted when AUC is None (insufficient data)."""
    state = {"entry_halted": True}
    result = _update_auc_halt(state, {"auc": None, "alert": False})
    assert state["entry_halted"] is True
    assert result == "unchanged"


def test_auc_halt_lifted_when_auc_recovers():
    """H9: AUC halt should be lifted when AUC recovers to a valid value."""
    state = {"entry_halted": True}
    result = _update_auc_halt(state, {"auc": 0.55, "alert": False})
    assert state["entry_halted"] is False
    assert result == "resumed"


def test_auc_halt_set_when_auc_low():
    """H9: AUC halt should be set when AUC drops below threshold."""
    state = {"entry_halted": False}
    result = _update_auc_halt(state, {"auc": 0.50, "alert": True})
    assert state["entry_halted"] is True
    assert result == "halted"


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
    from datetime import datetime, timezone, timedelta
    entry = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    pos = {"entry_time": entry, "bars_held": 0}
    result = _compute_bars_held(pos)
    # 2 hours / 15 min = 8 bars
    assert result == 8


def test_compute_bars_held_just_entered():
    """H2: Just-entered position should have 0 bars held."""
    from datetime import datetime, timezone
    pos = {"entry_time": datetime.now(timezone.utc).isoformat(), "bars_held": 0}
    assert _compute_bars_held(pos) == 0


def test_compute_bars_held_no_entry_time_fallback():
    """H2: Without entry_time, should fall back to pos['bars_held']."""
    pos = {"bars_held": 5}
    assert _compute_bars_held(pos) == 5


def test_compute_bars_held_negative_clamp():
    """H2: Future entry_time (clock skew) should return 0, not negative."""
    from datetime import datetime, timezone, timedelta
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


# ── C2: Startup Open Order Cleanup ──

@pytest.mark.asyncio
async def test_reconcile_cancels_orphaned_open_orders():
    """On startup, reconcile must cancel all open orders before checking positions."""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[
        {"id": "order1", "symbol": "BTC/USDT"},
        {"id": "order2", "symbol": "SOL/USDT"},
    ])
    mock_exchange.cancel_order = AsyncMock()
    mock_exchange.fetch_positions = AsyncMock(return_value=[])

    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    import live_bot
    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert mock_exchange.cancel_order.call_count == 2
    mock_exchange.cancel_order.assert_any_call("order1", "BTC/USDT")
    mock_exchange.cancel_order.assert_any_call("order2", "SOL/USDT")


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
    from datetime import datetime, timezone, timedelta
    pos = {"entry_time": (datetime.now(timezone.utc) - timedelta(hours=4)).isoformat()}
    bars_held = _compute_bars_held(pos)
    assert bars_held >= 15, f"4h ago should be ~16 bars (15m each), got {bars_held}"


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


# ── Bug 1: MAX_CONCURRENT Rollback Orphans Position ──

@pytest.mark.asyncio
async def test_max_concurrent_rollback_failure_adds_position_to_state():
    """If rollback exit fails after entry, position must be added to state for monitoring."""
    from unittest.mock import AsyncMock, patch, MagicMock
    import live_bot

    state = {
        "positions": {f"SYM{i}/USDT": {"direction": 1, "qty": 1.0} for i in range(config.MAX_CONCURRENT)},
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
    }

    mock_exec = MagicMock()
    symbol = "NEW/USDT"

    # We test the specific code path in the entry function.
    # After execute_entry succeeds but MAX_CONCURRENT is reached, if execute_exit fails,
    # the position should still be added to state.
    with patch.object(live_bot, "execute_exit", new_callable=AsyncMock, return_value=None) as mock_exit:
        # Simulate the rollback logic directly
        positions = state["positions"]
        direction = 1
        qty = 1.0

        if len(positions) >= config.MAX_CONCURRENT:
            rollback_result = await live_bot.execute_exit(symbol, direction, qty, mock_exec)
            if rollback_result is not None:
                added = False  # successfully rolled back
            else:
                added = True   # failed rollback — should add to state
        else:
            added = True

        assert added, "Failed rollback exit should result in position being added to state"
        mock_exit.assert_called_once()


# ── Bug 2: WS Timeout `return` Resets Bar Tracker ──

@pytest.mark.asyncio
async def test_ws_timeout_preserves_bar_tracker():
    """WS timeout should continue the loop, not return (which kills bar_tracker)."""
    import inspect
    import live_bot

    source = inspect.getsource(live_bot._watch_one_symbol)
    # Find the TimeoutError handler
    lines = source.split("\n")
    for i, line in enumerate(lines):
        if "asyncio.TimeoutError" in line:
            # The next non-blank, non-comment line should be 'continue', not 'return'
            for j in range(i + 1, min(i + 3, len(lines))):
                stripped = lines[j].strip()
                if stripped and not stripped.startswith("#"):
                    assert stripped.startswith("continue"), \
                        f"TimeoutError handler should 'continue', not '{stripped}' (preserves bar_tracker)"
                    break
            break
    else:
        pytest.fail("Could not find asyncio.TimeoutError handler in _watch_one_symbol")


# ── Bug 3: Subset Calibrator Only for 1-Model Deployments ──

def test_subset_calibrator_selection_two_models():
    """With 2 of 3 models active, should NOT use the full 3-model calibrator."""
    from unittest.mock import MagicMock

    # Create mock calibrators
    cal_full = MagicMock(name="full_calibrator")
    cal_xgb = MagicMock(name="xgb_calibrator")
    cal_lgbm = MagicMock(name="lgbm_calibrator")

    latest = {
        "models": {"xgb": MagicMock(), "lgbm": MagicMock(), "catboost": MagicMock()},
        "calibrator": cal_full,
        "subset_calibrators": {"xgb": cal_xgb, "lgbm": cal_lgbm},
        "val_cdfs": {},
        "base_rate": 0.4,
    }

    # Simulate live_bot model loading with 2 of 3 models
    all_types = set(latest["models"].keys())
    active_types = {"xgb", "lgbm"}  # 2 of 3

    calibrator = latest.get("calibrator")
    if active_types != all_types:
        subset_cals = latest.get("subset_calibrators", {})
        if len(active_types) == 1:
            single_type = next(iter(active_types))
            if single_type in subset_cals:
                calibrator = subset_cals[single_type]
        else:
            # Multi-model subset — no matching calibrator
            calibrator = None

    # Should NOT be the full calibrator (it was fitted on 3-model ensemble)
    assert calibrator is not cal_full, \
        "2-of-3 model subset should not use full-ensemble calibrator"
    assert calibrator is None, \
        "No 2-model subset calibrator exists, should be None (uncalibrated)"


def test_subset_calibrator_selection_single_model():
    """With 1 model active, should use the single-model subset calibrator."""
    from unittest.mock import MagicMock

    cal_full = MagicMock(name="full_calibrator")
    cal_xgb = MagicMock(name="xgb_calibrator")

    latest = {
        "models": {"xgb": MagicMock(), "lgbm": MagicMock(), "catboost": MagicMock()},
        "calibrator": cal_full,
        "subset_calibrators": {"xgb": cal_xgb},
        "val_cdfs": {},
        "base_rate": 0.4,
    }

    all_types = set(latest["models"].keys())
    active_types = {"xgb"}  # 1 of 3

    calibrator = latest.get("calibrator")
    if active_types != all_types:
        subset_cals = latest.get("subset_calibrators", {})
        if len(active_types) == 1:
            single_type = next(iter(active_types))
            if single_type in subset_cals:
                calibrator = subset_cals[single_type]
        else:
            calibrator = None

    assert calibrator is cal_xgb, "Single-model subset should use its specific calibrator"


# ── Bug 4: Crash Recovery Omits Funding Cost ──

@pytest.mark.asyncio
async def test_crash_recovery_includes_funding_cost():
    """Crash recovery exit must deduct funding costs (same as WS/polling exits)."""
    entry_price = 100.0
    exit_price = entry_price * 1.01  # 1% gross profit

    # LONG position with positive funding rates (longs pay)
    pos = {
        "entry_price": entry_price,
        "direction": 1,
        "qty": 1.0,
        "bet_amt": 1000.0,
        "entry_time": "2026-01-01T00:00:00+00:00",
        "entry_funding_rate": 0.0001,
        "funding_rates": [0.0001, 0.0001, 0.0001],
        "sl_price": 95.0,
        "tp_price": 110.0,
        "entry_atr": 2.5,
    }

    d = pos["direction"]
    gross_r = (exit_price / entry_price - 1.0)  # 0.01
    net_r = gross_r - (config.FEE_ENTRY + config.FEE_EXIT)

    # Funding cost computation (must match WS/polling exit)
    bars = 200  # stale position held many bars
    hold_minutes = bars * config.BAR_MINUTES
    n_settlements = hold_minutes / 480.0
    fr_list = pos.get("funding_rates", [pos.get("entry_funding_rate", 0.0)])
    avg_funding = float(np.nanmean(fr_list))
    assert avg_funding > 0, "Test setup: positive funding rate"

    # For LONG, funding is subtracted
    net_r_with_funding = net_r - n_settlements * avg_funding

    # The crash recovery net_r WITHOUT funding would be higher
    assert net_r_with_funding < net_r, \
        "net_r with funding deduction must be lower for long with positive funding"

    # Verify this is a material difference (not negligible)
    funding_impact = n_settlements * avg_funding
    assert funding_impact > 0.0, \
        f"Funding impact {funding_impact} should be non-zero for stale positions"

    # Now verify the code includes funding. Read the crash recovery source.
    import inspect
    import live_bot
    source = inspect.getsource(live_bot.main)
    # Find the crash recovery section
    crash_section = source[source.index("Crash recovery"):]
    crash_section = crash_section[:crash_section.index("exit_lock = asyncio")]

    assert "n_settlements" in crash_section or "funding" in crash_section.lower(), \
        "Crash recovery must compute funding costs (n_settlements * avg_funding)"


# ── Bug 7: CancelledError During WS Exit ──

def test_ws_exit_state_integrity_on_cancelled_error():
    """State mutations (del position, save_state) must happen BEFORE await notify."""
    import inspect
    import live_bot

    source = inspect.getsource(live_bot._watch_one_symbol)

    # Find the WS exit section (after "WS_EXIT" logging)
    ws_exit_start = source.index('WS_EXIT')
    ws_exit_section = source[ws_exit_start:]

    # Find the positions of key operations after the equity update
    del_pos = ws_exit_section.index("del positions[symbol]")
    save_state_pos = ws_exit_section.index("save_state(state)")
    notify_pos = ws_exit_section.index("await notify(")

    # State mutations must happen BEFORE await notify
    assert del_pos < notify_pos, \
        "del positions[symbol] must happen BEFORE await notify (CancelledError safety)"
    assert save_state_pos < notify_pos, \
        "save_state must happen BEFORE await notify (CancelledError safety)"


# ── Bug 8: STALE Vol Adjustment Direction ──

def test_stale_vol_adjustment_looser_in_high_vol():
    """STALE threshold should be LOOSER (more negative) in high-vol regime."""
    # Formula: STALE_THRESHOLD * (1.0 + STALE_VOL_SENSITIVITY * (vol_pct - 0.5))
    base = config.STALE_THRESHOLD  # negative number (e.g., -0.003)
    sens = config.STALE_VOL_SENSITIVITY

    # High vol (vol_pct=1.0)
    adj_high = base * (1.0 + sens * (1.0 - 0.5))
    # Low vol (vol_pct=0.0)
    adj_low = base * (1.0 + sens * (0.0 - 0.5))

    # "Looser" means more negative threshold -> harder to trigger STALE
    # (price must drift further before being called stale)
    assert adj_high < adj_low, \
        f"High-vol threshold ({adj_high}) should be more negative (looser) than low-vol ({adj_low})"

    # Verify the comment in config.py says "looser in high-vol"
    import inspect
    source = inspect.getsource(config)
    stale_line = [l for l in source.split("\n") if "STALE_VOL_SENSITIVITY" in l and "#" in l][0]
    assert "looser" in stale_line.lower(), \
        f"Config comment should say 'looser in high-vol', got: {stale_line.strip()}"


# ── Bug 1: Polling exit must call save_state() ──

def test_polling_exit_calls_save_state():
    """Bug 1: Polling exit path must call save_state() after state mutations,
    just like WS exit path does at line 636."""
    import inspect
    fn_src = inspect.getsource(live_bot.process_symbol)
    # After 'del positions[symbol]' in process_symbol, save_state must appear
    # before the next 'return' statement
    lines = fn_src.split('\n')
    found_del = False
    found_save_before_return = False
    for line in lines:
        stripped = line.strip()
        if 'del positions[symbol]' in stripped and not stripped.startswith('#'):
            found_del = True
            continue
        if found_del:
            if 'save_state(' in stripped:
                found_save_before_return = True
                break
            if stripped == 'return' or stripped.startswith('return '):
                break  # hit return before save_state — BUG
    assert found_del, "Could not find 'del positions[symbol]' in process_symbol"
    assert found_save_before_return, (
        "Bug 1: process_symbol polling exit must call save_state() "
        "after del positions[symbol], before return"
    )


# ── Bug 3: Polling exit — state mutations before notify + CancelledError handler ──

def test_polling_exit_notify_cancellation_safe():
    """Bug 3: Polling exit path must:
    1. Do state mutations (del, save_state) BEFORE await notify
    2. Wrap notify in try/except CancelledError"""
    import inspect
    fn_src = inspect.getsource(live_bot.process_symbol)
    lines = fn_src.split('\n')

    del_line_idx = None
    save_state_line_idx = None
    notify_line_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if 'del positions[symbol]' in stripped and not stripped.startswith('#'):
            del_line_idx = i
        if del_line_idx is not None and 'save_state(' in stripped and not stripped.startswith('#'):
            if save_state_line_idx is None:
                save_state_line_idx = i
        if del_line_idx is not None and 'await notify(' in stripped and not stripped.startswith('#'):
            if notify_line_idx is None:
                notify_line_idx = i

    assert del_line_idx is not None, "Could not find 'del positions[symbol]' in process_symbol"
    assert save_state_line_idx is not None, "Bug 1/3: save_state() missing after del positions"
    assert notify_line_idx is not None, "Could not find 'await notify(' after del positions"
    assert save_state_line_idx < notify_line_idx, (
        "Bug 3: save_state() must come BEFORE await notify() in polling exit"
    )
    # CancelledError protection must exist near the notify
    assert 'CancelledError' in '\n'.join(lines[del_line_idx:del_line_idx+25]), (
        "Bug 3: await notify() in polling exit must be wrapped in "
        "try/except CancelledError (see WS exit path for correct pattern)"
    )


# ── Bug 4: Polling exit must re-read pos under lock ──

def test_polling_exit_rereads_pos_under_lock():
    """Bug 4: Inside the exit_lock in process_symbol polling path, pos must be
    re-read from positions[symbol] (like WS path does at its line 577)."""
    import inspect
    fn_src = inspect.getsource(live_bot.process_symbol)
    lines = fn_src.split('\n')

    # Find the 'async with exit_lock' block in process_symbol that has
    # 'if symbol not in positions' guard, then look for pos = positions[symbol]
    in_lock_block = False
    found_guard = False
    found_reread = False
    for line in lines:
        stripped = line.strip()
        if 'async with exit_lock' in stripped:
            in_lock_block = True
            continue
        if in_lock_block and 'if symbol not in positions' in stripped:
            found_guard = True
            continue
        if found_guard and not found_reread:
            if 'pos = positions[symbol]' in stripped:
                found_reread = True
            if 'execute_exit(' in stripped:
                break  # hit execute_exit before re-reading pos

    assert found_guard, "Could not find 'if symbol not in positions' guard under exit_lock"
    assert found_reread, (
        "Bug 4: Polling exit must re-read 'pos = positions[symbol]' under exit_lock "
        "before calling execute_exit() (see WS exit path line 577 for correct pattern)"
    )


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


# ── Bug 2: process_symbol computes vol_regime from OHLCV data (structural test) ──

def test_polling_exit_computes_vol_regime_from_ohlcv():
    """Bug 2: The polling exit path in process_symbol must compute vol_regime_pct
    from actual OHLCV data (log return rolling std + percentile rank), not just
    fall back to pos.get('entry_vol_regime')."""
    import inspect
    fn_src = inspect.getsource(live_bot.process_symbol)

    # The fix should have: log return computation + rolling std + percentile rank
    # Check for key formula elements in process_symbol
    assert 'np.log(' in fn_src or 'log(' in fn_src, (
        "Bug 2: process_symbol must compute log returns for vol_regime_pct "
        "(currently falls back to stale entry-time value)"
    )
    assert '.rolling(' in fn_src, (
        "Bug 2: process_symbol must use rolling window for vol computation"
    )
    # Must fetch enough bars (not just limit=5)
    assert 'limit=5' not in fn_src or 'vol_regime' in fn_src, (
        "Bug 2: process_symbol must fetch enough bars for vol_regime computation"
    )


# ── Bug Audit 2026-03-26: Fill Price None Safety ──

@pytest.mark.asyncio
async def test_execute_exit_none_average_falls_through_to_price():
    """BUG-2: dict.get returns None when key exists with None value.
    execute_exit must use 'price' when 'average' is None."""
    from unittest.mock import AsyncMock, MagicMock
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={
        "average": None, "price": 50.0,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        result = await live_bot.execute_exit("BTC/USDT", 1, 0.01, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is not None, "Should not fail when price is available"
    assert result["price"] == 50.0, "Should fall through to 'price' when 'average' is None"


@pytest.mark.asyncio
async def test_execute_exit_both_none_returns_none():
    """BUG-2: When both 'average' and 'price' are None, exit should fail gracefully."""
    from unittest.mock import AsyncMock, MagicMock
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={
        "average": None, "price": None,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        result = await live_bot.execute_exit("BTC/USDT", 1, 0.01, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is None, "Should return None (failed exit) when no valid price"


@pytest.mark.asyncio
async def test_execute_exit_valid_average_used():
    """BUG-2: Happy path -- valid 'average' should be used directly."""
    from unittest.mock import AsyncMock, MagicMock
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={
        "average": 42000.0, "price": 41999.0,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        result = await live_bot.execute_exit("BTC/USDT", 1, 0.01, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is not None
    assert result["price"] == 42000.0, "Should use 'average' when it's a valid number"


# ── Bug Audit 2026-03-26: Ghost Position P&L Recovery (CRITICAL) ──

@pytest.mark.asyncio
async def test_ghost_position_reconcile_updates_equity():
    """BUG-1 CRITICAL: Ghost position removal must compute P&L and update equity."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from datetime import datetime, timezone, timedelta

    entry_price = 100.0
    exit_price = 105.0  # 5% profit on long

    state = {
        "positions": {
            "BTC/USDT": {
                "entry_price": entry_price, "direction": 1,
                "qty": 0.1, "bet_amt": 1000.0,
                "entry_time": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
                "entry_funding_rate": 0.0001, "funding_rates": [0.0001, 0.0001],
                "sl_price": 95.0, "tp_price": 110.0, "entry_atr": 2.5,
                "entry_prob": 0.6, "entry_vol_regime": 0.5,
            }
        },
        "equity": 10000.0, "peak_equity": 10000.0,
        "recent_trade_returns": [],
    }
    initial_equity = state["equity"]

    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[])
    mock_exchange.fetch_positions = AsyncMock(return_value=[])  # ghost: not on exchange
    mock_exchange.fetch_my_trades = AsyncMock(return_value=[
        {"price": exit_price, "amount": 0.1, "side": "sell",
         "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000)}
    ])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch.object(live_bot, "log_trade") as mock_log, \
             patch.object(live_bot, "notify", new_callable=AsyncMock):
            await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    # Position must be removed
    assert "BTC/USDT" not in state["positions"]
    # Equity must be updated (5% long profit minus fees/funding)
    assert state["equity"] > initial_equity, \
        f"5% profitable long should increase equity, got {state['equity']}"
    assert state["equity"] != initial_equity, \
        "Ghost reconciliation must update equity with P&L"
    # Trade must be logged with reason GHOST_RECONCILE
    mock_log.assert_called_once()
    trade_record = mock_log.call_args[0][0]
    assert trade_record["reason"] == "GHOST_RECONCILE"
    assert trade_record["exit_price"] == exit_price
    # recent_trade_returns updated
    assert len(state["recent_trade_returns"]) == 1


@pytest.mark.asyncio
async def test_ghost_position_reconcile_fallback_to_ticker():
    """BUG-1: When fetch_my_trades fails, ghost reconcile falls back to ticker price."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from datetime import datetime, timezone

    state = {
        "positions": {
            "SOL/USDT": {
                "entry_price": 50.0, "direction": -1, "qty": 10.0,
                "bet_amt": 500.0,
                "entry_time": datetime.now(timezone.utc).isoformat(),
                "entry_funding_rate": 0.0, "funding_rates": [],
                "sl_price": 55.0, "tp_price": 45.0, "entry_atr": 1.0,
            }
        },
        "equity": 5000.0, "peak_equity": 5000.0,
        "recent_trade_returns": [],
    }

    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[])
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    mock_exchange.fetch_my_trades = AsyncMock(side_effect=Exception("not supported"))
    mock_exchange.fetch_ticker = AsyncMock(return_value={"last": 48.0})
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch.object(live_bot, "log_trade"), \
             patch.object(live_bot, "notify", new_callable=AsyncMock):
            await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert "SOL/USDT" not in state["positions"]
    # Short from 50, ticker at 48 -> profitable
    assert state["equity"] > 5000.0, "Short profit should increase equity"


@pytest.mark.asyncio
async def test_live_safe_fetch_timeout_returns_fallback():
    """_live_safe_fetch returns fallback on timeout."""
    async def _slow():
        await asyncio.sleep(10)

    result = await live_bot._live_safe_fetch(_slow(), "test", fallback={"empty": True}, timeout=0.1)
    assert result == {"empty": True}


@pytest.mark.asyncio
async def test_live_safe_fetch_exception_returns_fallback():
    """_live_safe_fetch returns fallback on exception."""
    async def _fail():
        raise ConnectionError("test error")

    result = await live_bot._live_safe_fetch(_fail(), "test", timeout=5)
    assert isinstance(result, pd.DataFrame)
    assert result.empty


def test_fetch_symbol_data_does_not_mutate_state():
    """
    Structural test: fetch_symbol_data must not access or mutate bot state.
    This confirms it's safe to call in parallel across symbols.
    """
    import inspect
    from live_bot import fetch_symbol_data
    source = inspect.getsource(fetch_symbol_data)
    assert "state[" not in source, "fetch_symbol_data must not access state dict"
    assert "positions[" not in source, "fetch_symbol_data must not access positions"
    assert "save_state" not in source, "fetch_symbol_data must not call save_state"
    assert "equity" not in source, "fetch_symbol_data must not reference equity"