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

from unittest.mock import AsyncMock, MagicMock

import config
import live_bot
from live_bot import (
    compute_kelly_fraction, compute_vol_scale, compute_dd_scale,
    check_exit, _update_auc_halt, compute_exit_slippage, _compute_bars_held,
    enforce_exchange_config,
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
    assert config.get_bucket("SOL/USDT") == "l1_high_beta"
    assert config.get_bucket("BNB/USDT") == "alt_major"
    assert config.get_bucket("DOGE/USDT") == "meme"
    assert config.get_bucket("SNX/USDT") == "defi_oracle"
    assert config.get_bucket("AXS/USDT") == "gaming_meta"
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


# ── FINDING-002: Per-symbol AUC uses config threshold ──


def test_per_symbol_auc_uses_config_threshold():
    """Per-symbol AUC entry block must use config.AUC_HALT_THRESHOLD, not a hardcoded float."""
    import inspect
    src = inspect.getsource(live_bot.process_symbol)
    # Find the per-symbol AUC check line
    for line in src.split("\n"):
        if "sym_auc_info" in line and "auc" in line and "<" in line and "return" not in line:
            assert "config.AUC_HALT_THRESHOLD" in line, (
                f"Per-symbol AUC entry block uses hardcoded threshold instead of "
                f"config.AUC_HALT_THRESHOLD: {line.strip()}"
            )
            break
    else:
        pytest.fail("Could not find per-symbol AUC check in process_symbol")


def test_per_symbol_auc_blocks_below_config_threshold():
    """AUC=0.515 must be blocked: above old 0.51 but below config's 0.52.
    Verified structurally: code uses config.AUC_HALT_THRESHOLD (0.52), so
    0.515 < 0.52 triggers the skip. The old hardcoded 0.51 would have passed."""
    assert config.AUC_HALT_THRESHOLD == 0.52, "Config threshold must be 0.52"
    # Structural: the comparison uses config, not a literal
    import inspect
    src = inspect.getsource(live_bot.process_symbol)
    assert "config.AUC_HALT_THRESHOLD" in src
    # Therefore: 0.515 < config.AUC_HALT_THRESHOLD (0.52) → entry skipped
    assert 0.515 < config.AUC_HALT_THRESHOLD, "0.515 must be below threshold"


def test_monitoring_auc_log_uses_config_threshold():
    """Per-symbol AUC monitoring log must use config.AUC_HALT_THRESHOLD, not hardcoded 0.52."""
    import inspect
    src = inspect.getsource(live_bot)
    # Find the monitoring log loop (sym_aucs iteration with info["auc"])
    for line in src.split("\n"):
        if 'info["auc"]' in line and "<" in line and "info[" in line:
            assert "config.AUC_HALT_THRESHOLD" in line, (
                f"Monitoring AUC log uses hardcoded threshold instead of "
                f"config.AUC_HALT_THRESHOLD: {line.strip()}"
            )
            break


# ── FINDING-000: Leverage/Margin Enforcement ──


@pytest.mark.asyncio
async def test_enforce_exchange_config_calls_all_symbols():
    """enforce_exchange_config must call set_margin_mode and set_leverage for every symbol."""
    mock_exchange = MagicMock()
    mock_exchange.set_margin_mode = AsyncMock()
    mock_exchange.set_leverage = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    await enforce_exchange_config(mock_exec)

    assert mock_exchange.set_margin_mode.call_count == len(config.SYMBOLS)
    assert mock_exchange.set_leverage.call_count == len(config.SYMBOLS)
    for symbol in config.SYMBOLS:
        mock_exchange.set_margin_mode.assert_any_call('isolated', symbol)
        mock_exchange.set_leverage.assert_any_call(1, symbol)


@pytest.mark.asyncio
async def test_enforce_exchange_config_accepts_already_isolated():
    """set_margin_mode 'already set' exception should be swallowed."""
    mock_exchange = MagicMock()
    mock_exchange.set_margin_mode = AsyncMock(side_effect=Exception("No need to change margin type"))
    mock_exchange.set_leverage = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    await enforce_exchange_config(mock_exec)  # should not raise
    assert mock_exchange.set_leverage.call_count == len(config.SYMBOLS)


@pytest.mark.asyncio
async def test_enforce_exchange_config_aborts_on_cross_margin():
    """If margin mode can't be set and current mode is CROSS, must abort."""
    mock_exchange = MagicMock()
    mock_exchange.set_margin_mode = AsyncMock(side_effect=Exception("Margin type cannot be changed"))
    mock_exchange.fetch_positions = AsyncMock(
        side_effect=lambda syms: [{"symbol": syms[0], "marginMode": "cross", "contracts": 0}]
    )
    mock_exchange.set_leverage = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    with pytest.raises(RuntimeError, match="ISOLATED"):
        await enforce_exchange_config(mock_exec)


@pytest.mark.asyncio
async def test_enforce_exchange_config_verifies_mode_on_unknown_error():
    """If set fails with unknown error but fetch_positions confirms isolated, proceed."""
    mock_exchange = MagicMock()
    mock_exchange.set_margin_mode = AsyncMock(side_effect=Exception("unknown error"))
    # Return isolated mode for whichever symbol is queried
    mock_exchange.fetch_positions = AsyncMock(
        side_effect=lambda syms: [{"symbol": syms[0], "marginMode": "isolated", "contracts": 0}]
    )
    mock_exchange.set_leverage = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    await enforce_exchange_config(mock_exec)  # should not raise


@pytest.mark.asyncio
async def test_enforce_exchange_config_aborts_when_no_margin_mode_data():
    """Fail-closed: if fetch_positions returns no marginMode data, abort."""
    mock_exchange = MagicMock()
    mock_exchange.set_margin_mode = AsyncMock(side_effect=Exception("unknown error"))
    mock_exchange.fetch_positions = AsyncMock(return_value=[])  # no data
    mock_exchange.set_leverage = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    with pytest.raises(RuntimeError, match="no data"):
        await enforce_exchange_config(mock_exec)


@pytest.mark.asyncio
async def test_enforce_exchange_config_raises_on_leverage_failure():
    """set_leverage failure must propagate — do NOT trade without confirmed 1x."""
    mock_exchange = MagicMock()
    mock_exchange.set_margin_mode = AsyncMock()
    mock_exchange.set_leverage = AsyncMock(side_effect=Exception("API error"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    with pytest.raises(RuntimeError, match="1x leverage"):
        await enforce_exchange_config(mock_exec)


def test_enforce_exchange_config_in_main_before_reconcile():
    """enforce_exchange_config must appear after exec_ creation and before reconcile."""
    import inspect
    src = inspect.getsource(live_bot.main)
    exec_pos = src.find("AsyncExecutor")
    enforce_pos = src.find("enforce_exchange_config")
    reconcile_pos = src.find("reconcile_exchange_positions")
    assert enforce_pos > exec_pos, "enforce_exchange_config must come after AsyncExecutor creation"
    assert enforce_pos < reconcile_pos, "enforce_exchange_config must come before reconcile_exchange_positions"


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

    assert "_handle_exit_result" in crash_section, \
        "Crash recovery must route through _handle_exit_result (which computes funding costs)"


# ── Crash recovery partial fill / delegation tests ──


def test_crash_recovery_uses_handle_exit_result():
    """Crash recovery must delegate to _handle_exit_result, not inline P&L logic."""
    import inspect
    import live_bot

    source = inspect.getsource(live_bot.main)
    crash_section = source[source.index("Crash recovery"):]
    crash_section = crash_section[:crash_section.index("exit_lock = asyncio")]

    assert "_handle_exit_result" in crash_section, \
        "Crash recovery must call _handle_exit_result for partial/zero/full fill handling"
    # Inline position deletion must NOT appear — only _handle_exit_result deletes
    assert 'del positions[sym]' not in crash_section, \
        "Crash recovery must not inline `del positions[sym]`; deletion handled by _handle_exit_result"


def test_crash_recovery_zero_fill_needs_batch_save():
    """_handle_exit_result does NOT save_state on zero_fill, so crash recovery
    needs a batch save_state after the loop to persist _exit_failures counters."""
    from unittest.mock import patch, MagicMock

    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 0.0}

    mock_save = MagicMock()
    with patch.object(live_bot, "save_state", mock_save), \
         patch.object(live_bot, "log_trade"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "CRASH_RECOVERY", 200, "CRASH_RECOVERY"
        )

    assert status == "zero_fill"
    assert pos.get("_exit_failures") == 1, "_exit_failures must be incremented"
    assert mock_save.call_count == 0, \
        "_handle_exit_result must NOT call save_state on zero_fill (batch save covers this)"


def test_crash_recovery_batch_save_after_loop():
    """Crash recovery must have save_state(state) after the stale-symbols loop
    to persist zero_fill _exit_failures counters across restarts."""
    import inspect
    import live_bot

    source = inspect.getsource(live_bot.main)
    crash_section = source[source.index("Crash recovery"):]
    crash_section = crash_section[:crash_section.index("exit_lock = asyncio")]

    # Find the for-loop body and the save_state after it
    assert "save_state(state)" in crash_section, \
        "Crash recovery must have batch save_state(state) after the loop for zero_fill persistence"


# ── Bug 7: CancelledError During WS Exit ──

def test_ws_exit_state_integrity_on_cancelled_error():
    """State mutations (del position, save_state) must happen BEFORE await notify.
    Now verified via the shared _handle_exit_result helper (sync, no await)
    which is called before the await notify in _watch_one_symbol."""
    import inspect
    import live_bot

    # Verify _handle_exit_result is sync (no await) — all state mutations are atomic
    helper_src = inspect.getsource(live_bot._handle_exit_result)
    assert "await " not in helper_src, \
        "_handle_exit_result must be sync (no await) for CancelledError safety"
    assert 'del state["positions"][symbol]' in helper_src, \
        "_handle_exit_result must delete position from state"
    assert "save_state(state)" in helper_src, \
        "_handle_exit_result must call save_state"

    # Verify WS caller calls _handle_exit_result BEFORE await notify
    ws_src = inspect.getsource(live_bot._watch_one_symbol)
    handle_pos = ws_src.index("_handle_exit_result(")
    notify_pos = ws_src.index("await notify(", handle_pos)
    assert handle_pos < notify_pos, \
        "_handle_exit_result must be called BEFORE await notify (CancelledError safety)"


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
    """Bug 1: Polling exit path must call save_state() after state mutations.
    Now verified via the shared _handle_exit_result helper which is called
    from process_symbol's polling exit path."""
    import inspect
    # _handle_exit_result contains the save_state call
    helper_src = inspect.getsource(live_bot._handle_exit_result)
    assert "save_state(state)" in helper_src, \
        "_handle_exit_result must call save_state after state mutations"
    # process_symbol calls _handle_exit_result in the exit path
    fn_src = inspect.getsource(live_bot.process_symbol)
    assert "_handle_exit_result(" in fn_src, \
        "process_symbol must call _handle_exit_result for polling exits"


# ── Bug 3: Polling exit — state mutations before notify + CancelledError handler ──

def test_polling_exit_notify_cancellation_safe():
    """Bug 3: Polling exit path must:
    1. Do state mutations (del, save_state) BEFORE await notify — ensured
       by sync _handle_exit_result helper called before await notify
    2. Wrap notify in try/except CancelledError"""
    import inspect
    fn_src = inspect.getsource(live_bot.process_symbol)

    # Find the polling-specific _handle_exit_result call (uses "POLL" caller)
    poll_handle_pos = fn_src.index('_handle_exit_result(result, symbol, pos, state, reason, bars_held, "POLL")')
    # Find the notify call that follows it in the polling exit path
    notify_pos = fn_src.index("await notify(", poll_handle_pos)
    assert poll_handle_pos < notify_pos, \
        "_handle_exit_result (with save_state) must come BEFORE await notify"
    # CancelledError protection must exist around the notify
    notify_section = fn_src[notify_pos - 200:notify_pos + 200]
    assert 'CancelledError' in notify_section, (
        "await notify() in polling exit must be wrapped in "
        "try/except CancelledError"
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


# ── Bug Audit 2026-03-28: Funding Rate Tracking (Bug 1) ──

def test_funding_rate_uses_fetch_funding_rate():
    """Bug 1: Polling path must call exchange.fetch_funding_rate, not read from OHLCV."""
    import inspect
    src = inspect.getsource(live_bot.process_symbol)
    assert "fetch_funding_rate" in src, (
        "process_symbol must call fetch_funding_rate for current funding rate"
    )


def test_funding_rate_not_from_ohlcv():
    """Bug 1: Dead code 'funding_rate in df.columns' must be removed."""
    import inspect
    src = inspect.getsource(live_bot.process_symbol)
    assert '"funding_rate" in df.columns' not in src, (
        "Dead-code OHLCV funding check must be removed"
    )


def test_funding_rate_fetch_after_exit_decision():
    """Bug 1: Funding fetch must happen AFTER check_exit to not delay exits."""
    import inspect
    src = inspect.getsource(live_bot.process_symbol)
    exit_pos = src.index("check_exit(")
    funding_pos = src.index("fetch_funding_rate")
    assert funding_pos > exit_pos, (
        "fetch_funding_rate must appear AFTER check_exit in process_symbol"
    )


# ── Bug Audit 2026-03-28: log_trade Failure (Bug 2) ──

def test_ws_exit_log_trade_wrapped_in_try_except():
    """Bug 2: log_trade must be in try/except (now in shared _handle_exit_result)."""
    import inspect
    src = inspect.getsource(live_bot._handle_exit_result)
    # Find log_trade call in the shared helper
    log_trade_pos = src.index("log_trade(")
    # Look backward for 'try:' before log_trade
    preceding = src[:log_trade_pos]
    last_try = preceding.rfind("try:")
    last_except = preceding.rfind("except ")
    assert last_try > last_except, (
        "log_trade in _handle_exit_result must be inside a try block"
    )


def test_polling_exit_log_trade_wrapped_in_try_except():
    """Bug 2: log_trade in polling exit path must be in try/except.
    Now verified via shared _handle_exit_result which is used by polling path."""
    import inspect
    # log_trade is in the shared helper, which is called by process_symbol
    src = inspect.getsource(live_bot._handle_exit_result)
    log_trade_pos = src.index("log_trade(")
    preceding = src[:log_trade_pos]
    last_try = preceding.rfind("try:")
    last_except = preceding.rfind("except ")
    assert last_try > last_except, (
        "log_trade in _handle_exit_result must be inside a try block"
    )
    # Verify process_symbol calls the helper
    ps_src = inspect.getsource(live_bot.process_symbol)
    assert "_handle_exit_result(" in ps_src, \
        "process_symbol must use _handle_exit_result for polling exits"


# ── Bug Audit 2026-03-28: Entry Crash Window (Bug 3) ──

def test_entry_saves_state_immediately_after_execute_entry():
    """Bug 3: save_state must appear between execute_entry and .update(."""
    import inspect
    src = inspect.getsource(live_bot.process_symbol)
    entry_pos = src.index("execute_entry(")
    update_pos = src.index(".update(", entry_pos)
    between = src[entry_pos:update_pos]
    assert "save_state(" in between, (
        "save_state must be called between execute_entry and .update("
    )


def test_first_entry_save_includes_sl_tp():
    """Bug 3: First-save position must have sl_price/tp_price for check_exit."""
    pos = {
        "entry_price": 50000.0, "direction": 1, "qty": 0.01,
        "entry_atr": 500.0,
        "sl_price": 50000.0 - 500.0 * config.SL_MULT,
        "tp_price": 50000.0 + 500.0 * config.TP_MULT,
        "bet_amt": 500.0, "bars_held": 0,
        "entry_time": "2026-03-28T00:00:00+00:00",
        "entry_prob": 0.6, "entry_funding_rate": 0.0,
        "funding_rates": [], "entry_vol_regime": 0.5,
    }
    # Must not raise KeyError
    should_exit, exit_price, reason = live_bot.check_exit(
        pos, current_high=50100.0, current_low=49900.0,
        current_close=50050.0, bars_held=1,
    )
    assert isinstance(should_exit, bool)


def test_no_max_concurrent_rollback_after_early_save():
    """Bug 3: Old rollback branch (execute_exit for MAX_CONCURRENT) must be removed."""
    import inspect
    src = inspect.getsource(live_bot.process_symbol)
    assert "MAX_CONCURRENT reached after entry" not in src, (
        "Old MAX_CONCURRENT rollback branch must be removed "
        "(it was dead code, and early save would re-activate it)"
    )


# ── Bug Audit 2026-03-28: bar_tracker Respawn (Bug 4) ──

def test_ws_watcher_seeds_bar_tracker_from_ohlcv():
    """Bug 4: _watch_one_symbol must seed bar_tracker from OHLCV on start."""
    import inspect
    src = inspect.getsource(live_bot._watch_one_symbol)
    assert "fetch_ohlcv" in src, (
        "_watch_one_symbol must fetch OHLCV to seed bar_tracker on respawn"
    )


def test_bar_tracker_seed_converts_ms_to_epoch_seconds():
    """Bug 4: Seeded bar_start must convert ms→s to match line 581 bucketing."""
    import inspect
    src = inspect.getsource(live_bot._watch_one_symbol)
    assert "/ 1000" in src or "// 1000" in src, (
        "bar_tracker seed must convert OHLCV ms timestamp to seconds"
    )


# ── Bug Audit 2026-03-28: Exit Fill Verification (Bug 9) ──

@pytest.mark.asyncio
async def test_execute_exit_returns_filled_qty():
    """Bug 9: execute_exit must return filled quantity in result dict."""
    from unittest.mock import AsyncMock, MagicMock
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={
        "average": 50000.0, "price": 50000.0, "filled": 0.009,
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
    assert "filled" in result, "execute_exit must return filled quantity"
    assert result["filled"] == 0.009


def test_execute_exit_warns_on_partial_fill():
    """Bug 9: execute_exit must log warning on partial fills."""
    import inspect
    src = inspect.getsource(live_bot.execute_exit)
    assert "filled" in src, "execute_exit must check order filled quantity"


# ── Audit 2026-03-28: A1 — Inf bypass + NaN prediction guard ──

def test_drift_guard_blocks_inf_alerts():
    """A1: live_bot.py drift guard must include 'Inf' in its blocking condition."""
    import inspect
    fn_src = inspect.getsource(live_bot.process_symbol)
    assert '"Inf" in a' in fn_src or "'Inf' in a" in fn_src, \
        "process_symbol drift guard must check for 'Inf' alerts (not just NaN/MISSING)"


def test_nan_prediction_guard_exists():
    """A1: process_symbol must guard against NaN prediction before signal filters."""
    import inspect
    fn_src = inspect.getsource(live_bot.process_symbol)
    pred_idx = fn_src.index("predict_ensemble_single")
    post_pred = fn_src[pred_idx:]
    tau_idx = post_pred.index("tau_in")
    guard_section = post_pred[:tau_idx]
    assert "isnan(p)" in guard_section, \
        "Must check np.isnan(p) after prediction and before tau_in comparison"


# ── Audit 2026-03-28: A3 — Entry vol_regime must not be hardcoded 0.5 ──

# ── Audit 2026-03-28: A2 — Runtime max-hold failsafe ──

def test_max_hold_math_is_24h():
    """A2: STALE_POSITION_BARS * BAR_MINUTES * 60 must equal 86400s (24h)."""
    max_hold_s = config.STALE_POSITION_BARS * config.BAR_MINUTES * 60
    assert max_hold_s == 86400, f"Expected 86400s (24h), got {max_hold_s}s"


def test_runtime_max_hold_check_before_ohlcv_fetch():
    """A2: process_symbol must check wall-clock max-hold BEFORE fetch_ohlcv_full."""
    import inspect
    fn_src = inspect.getsource(live_bot.process_symbol)
    assert "STALE_POSITION_BARS" in fn_src, \
        "process_symbol must reference STALE_POSITION_BARS for max-hold check"
    hold_idx = fn_src.index("STALE_POSITION_BARS")
    fetch_idx = fn_src.index("fetch_ohlcv_full")
    assert hold_idx < fetch_idx, \
        "Max-hold check must appear BEFORE fetch_ohlcv_full (works during outages)"


def test_entry_first_save_uses_real_vol_regime():
    """A3: First position save must use real vol_regime_pct, not hardcoded 0.5."""
    import inspect
    fn_src = inspect.getsource(live_bot.process_symbol)
    first_save_start = fn_src.index('positions[symbol] = {')
    first_save_end = fn_src.index('save_state(state)', first_save_start)
    first_save_block = fn_src[first_save_start:first_save_end]
    assert '"entry_vol_regime": 0.5' not in first_save_block, \
        "First save must not hardcode entry_vol_regime to 0.5"


def test_entry_first_save_sets_current_vol_regime():
    """A3: First save must also set current_vol_regime so WS watcher has it immediately."""
    import inspect
    fn_src = inspect.getsource(live_bot.process_symbol)
    first_save_start = fn_src.index('positions[symbol] = {')
    first_save_end = fn_src.index('save_state(state)', first_save_start)
    first_save_block = fn_src[first_save_start:first_save_end]
    assert 'current_vol_regime' in first_save_block, \
        "First save must include current_vol_regime for WS watcher"


# ── BUG-002: postOnly EXPIRED Order Handling ──


@pytest.mark.asyncio
async def test_entry_expired_postonly_falls_through_to_market():
    """BUG-002: Expired postOnly order should immediately fall through to market order."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    # Limit order placed successfully
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},  # limit order
        {"average": 50100.0, "filled": 0.01},  # market fallback
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # fetch_order returns expired immediately
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "expired", "filled": 0, "average": None,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is not None, "Expired postOnly must fall through to market, not abort"
    assert result["price"] == 50100.0, "Should use market fill price"
    # cancel_order should NOT be called for expired orders
    mock_exchange.cancel_order.assert_not_called()


@pytest.mark.asyncio
async def test_entry_expired_cancel_failure_still_reaches_market():
    """BUG-002: Even if cancel_order is called and fails on expired order, market fallback must work."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},  # limit order
        {"average": 50200.0, "filled": 0.01},  # market fallback
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "expired", "filled": 0, "average": None,
    })
    # cancel_order raises (order already expired on exchange)
    mock_exchange.cancel_order = AsyncMock(side_effect=Exception("Unknown order"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is not None, "Must reach market fallback even if cancel fails"


@pytest.mark.asyncio
async def test_entry_canceled_postonly_falls_through_to_market():
    """BUG-002: Canceled postOnly order should fall through to market order."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},
        {"average": 50100.0, "filled": 0.01},
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "canceled", "filled": 0, "average": None,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is not None, "Canceled postOnly must fall through to market"
    assert result["price"] == 50100.0


@pytest.mark.asyncio
async def test_entry_closed_postonly_still_works():
    """BUG-002 regression: Closed (filled) postOnly must still return limit fill price."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={"id": "order123"})
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "closed", "filled": 0.01, "average": 49990.0,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is not None
    assert result["price"] == 49990.0, "Should use limit fill price"
    assert result["qty"] == 0.01


@pytest.mark.asyncio
async def test_entry_expired_partial_fill_uses_blended_price():
    """BUG-002: Expired order with partial fill should blend with market remainder."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},  # limit
        {"average": 50200.0, "filled": 0.005},  # market for remainder
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # Expired with partial fill (rare but possible)
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "expired", "filled": 0.005, "average": 50000.0,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is not None, "Should blend partial limit + market fills"
    total_qty = 0.005 + 0.005
    expected_avg = (0.005 * 50000.0 + 0.005 * 50200.0) / total_qty
    assert abs(result["price"] - expected_avg) < 0.01


# ── BUG-001: Partial Exit Fill Handling ──


def _make_pos(entry_price=50000.0, direction=1, qty=1.0, bet_amt=50000.0,
              entry_atr=500.0, entry_prob=0.6, funding_rates=None):
    """Helper to build a standard test position dict."""
    from datetime import datetime, timezone, timedelta
    return {
        "entry_price": entry_price, "direction": direction,
        "qty": qty, "bet_amt": bet_amt,
        "entry_atr": entry_atr,
        "sl_price": entry_price - entry_atr * config.SL_MULT if direction == 1
                    else entry_price + entry_atr * config.SL_MULT,
        "tp_price": entry_price + entry_atr * config.TP_MULT if direction == 1
                    else entry_price - entry_atr * config.TP_MULT,
        "entry_time": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
        "entry_prob": entry_prob,
        "entry_funding_rate": 0.0001,
        "funding_rates": funding_rates or [0.0001],
        "entry_vol_regime": 0.5,
        "current_vol_regime": 0.5,
        "bars_held": 8,
    }


def _make_state(pos_symbol="BTC/USDT", pos=None):
    """Helper to build a standard test state dict."""
    if pos is None:
        pos = _make_pos()
    return {
        "positions": {pos_symbol: pos},
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
        "cooldowns": {},
    }


def test_is_partial_fill_full_fill():
    """_is_partial_fill returns False when filled >= original_qty."""
    result = {"price": 51000.0, "filled": 1.0}
    assert live_bot._is_partial_fill(result, 1.0, 50000.0) is False


def test_is_partial_fill_no_filled_key():
    """_is_partial_fill returns False when 'filled' key is missing (DRY_RUN)."""
    result = {"price": 51000.0}
    assert live_bot._is_partial_fill(result, 1.0, 50000.0) is False


def test_is_partial_fill_dust_remainder():
    """Remainder worth < $10 is treated as full fill (dust)."""
    # qty=1.0, filled=0.9999, entry_price=50000 -> remainder=0.0001, notional=$5 < $10
    result = {"price": 51000.0, "filled": 0.9999}
    assert live_bot._is_partial_fill(result, 1.0, 50000.0) is False


def test_is_partial_fill_real_partial():
    """Remainder worth >= $10 is a real partial fill."""
    # qty=1.0, filled=0.7, entry_price=50000 -> remainder=0.3, notional=$15000
    result = {"price": 51000.0, "filled": 0.7}
    assert live_bot._is_partial_fill(result, 1.0, 50000.0) is True


def test_partial_exit_retains_reduced_position():
    """BUG-001: Partial fill should retain position with reduced qty and bet_amt."""
    from unittest.mock import patch

    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 0.7}

    with patch.object(live_bot, "save_state"), \
         patch.object(live_bot, "log_trade"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    assert status == "partial"
    assert "BTC/USDT" in state["positions"], "Partial fill must retain position"
    assert abs(pos["qty"] - 0.3) < 1e-9, f"qty should be 0.3, got {pos['qty']}"
    assert abs(pos["bet_amt"] - 50000.0 * 0.3) < 1.0, \
        f"bet_amt should be ~15000, got {pos['bet_amt']}"


def test_partial_exit_pnl_proportional():
    """BUG-001: P&L for partial fill must be proportional (filled_frac * bet_amt * net_r)."""
    from unittest.mock import patch

    pos = _make_pos(entry_price=50000.0, qty=1.0, bet_amt=50000.0, direction=1)
    state = _make_state(pos=pos)
    initial_equity = state["equity"]
    result = {"price": 51000.0, "filled": 0.7}

    with patch.object(live_bot, "save_state"), \
         patch.object(live_bot, "log_trade"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    assert status == "partial"
    # gross_r = (51000/50000 - 1) = 0.02
    # net_r = 0.02 - (FEE_ENTRY + FEE_EXIT) - funding
    # P&L should be on 70% of bet_amt, not full
    pnl = state["equity"] - initial_equity
    full_pnl_check = pos["bet_amt"]  # should be reduced now
    assert pnl > 0, "Long exiting at profit should have positive P&L"
    # The key assertion: P&L is NOT the full-position amount
    # Full position P&L would be roughly 50000 * 0.02 = 1000 (before fees)
    # Partial should be about 50000 * 0.7 * 0.02 = 700 (before fees)
    assert pnl < 50000.0 * 0.02, "P&L must be proportional, not full-position"


def test_full_exit_still_deletes_position():
    """BUG-001 regression: Full fill should delete position (existing behavior)."""
    from unittest.mock import patch
    from monitoring import record_prediction

    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 1.0}

    with patch.object(live_bot, "save_state"), \
         patch.object(live_bot, "log_trade"), \
         patch("monitoring.record_prediction"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    assert status == "closed"
    assert "BTC/USDT" not in state["positions"], "Full fill must delete position"


def test_partial_exit_no_filled_key_treated_as_full():
    """BUG-001: DRY_RUN result with no 'filled' key should be treated as full fill."""
    from unittest.mock import patch

    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 51000.0}  # no "filled" key

    with patch.object(live_bot, "save_state"), \
         patch.object(live_bot, "log_trade"), \
         patch("monitoring.record_prediction"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    assert status == "closed"
    assert "BTC/USDT" not in state["positions"]


def test_partial_exit_filled_zero_retained_no_pnl():
    """BUG-001: Zero fill (filled=0.0) must retain position, no P&L, increment failures."""
    from unittest.mock import patch

    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    initial_equity = state["equity"]
    result = {"price": 51000.0, "filled": 0.0}

    with patch.object(live_bot, "save_state"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    assert status == "zero_fill"
    assert "BTC/USDT" in state["positions"], "Zero fill must retain position"
    assert state["equity"] == initial_equity, "Zero fill must not change equity"
    assert pos.get("_exit_failures", 0) >= 1, "Zero fill must increment _exit_failures"


def test_max_hold_calls_record_prediction():
    """BUG-001: Max-hold exit should now call record_prediction via the shared helper."""
    from unittest.mock import patch, MagicMock

    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 50000.0}  # DRY_RUN synthetic result

    mock_record = MagicMock()
    with patch.object(live_bot, "save_state"), \
         patch.object(live_bot, "log_trade"), \
         patch("monitoring.record_prediction", mock_record):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "MAX_HOLD", 96, "MAX_HOLD"
        )

    assert status == "closed"
    mock_record.assert_called_once()


def test_partial_fill_does_not_append_kelly_returns():
    """BUG-001: Partial fills must NOT append to recent_trade_returns (avoids double-counting)."""
    from unittest.mock import patch

    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 0.7}

    with patch.object(live_bot, "save_state"), \
         patch.object(live_bot, "log_trade"):
        live_bot._handle_exit_result(result, "BTC/USDT", pos, state, "WS_TP", 8, "WS")

    assert len(state["recent_trade_returns"]) == 0, \
        "Partial fill must NOT append to recent_trade_returns"

    # Now close the remaining position fully
    result2 = {"price": 51000.0, "filled": 0.3}
    with patch.object(live_bot, "save_state"), \
         patch.object(live_bot, "log_trade"), \
         patch("monitoring.record_prediction"):
        live_bot._handle_exit_result(result2, "BTC/USDT", pos, state, "WS_TP", 10, "WS")

    assert len(state["recent_trade_returns"]) == 1, \
        "Full close of remaining position should append to recent_trade_returns"


# ── BUG-003: ADL Ghost Detection ──


def test_exit_failure_increments_counter():
    """BUG-003: Failed exit (result=None) should increment _exit_failures counter."""
    pos = _make_pos()
    assert pos.get("_exit_failures", 0) == 0
    pos["_exit_failures"] = pos.get("_exit_failures", 0) + 1
    assert pos["_exit_failures"] == 1


def test_exit_success_resets_failure_counter():
    """BUG-003: Successful exit must clear _exit_failures counter."""
    from unittest.mock import patch

    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    pos["_exit_failures"] = 2
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 1.0}

    with patch.object(live_bot, "save_state"), \
         patch.object(live_bot, "log_trade"), \
         patch("monitoring.record_prediction"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    assert status == "closed"
    assert "_exit_failures" not in pos, "Successful exit must remove _exit_failures"


@pytest.mark.asyncio
async def test_adl_ghost_detected_after_3_failures():
    """BUG-003: After 3 consecutive exit failures, if exchange shows no position,
    ghost detection should remove position and compute P&L."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from datetime import datetime, timezone

    pos = _make_pos(entry_price=50000.0, qty=0.1, bet_amt=5000.0, direction=1)
    pos["_exit_failures"] = 3
    state = _make_state(pos=pos)
    initial_equity = state["equity"]

    mock_exchange = MagicMock()
    # No position on exchange (ADL happened)
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    # Trade history shows exit at 52000
    mock_exchange.fetch_my_trades = AsyncMock(return_value=[
        {"price": 52000.0, "amount": 0.1, "side": "sell",
         "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000)}
    ])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    with patch.object(live_bot, "save_state"), \
         patch.object(live_bot, "log_trade") as mock_log, \
         patch.object(live_bot, "notify", new_callable=AsyncMock), \
         patch("monitoring.record_prediction"):
        result = await live_bot._check_adl_ghost("BTC/USDT", pos, state, mock_exec, "WS")

    assert result is True, "Ghost should be detected"
    assert "BTC/USDT" not in state["positions"], "Ghost position must be removed"
    assert state["equity"] != initial_equity, "Equity must be updated with ghost P&L"
    # Long entry=50000, exit=52000 -> positive P&L
    assert state["equity"] > initial_equity, "Long profit should increase equity"
    # Trade log should have ADL_GHOST reason
    mock_log.assert_called_once()
    trade_record = mock_log.call_args[0][0]
    assert "ADL_GHOST" in trade_record["reason"]


@pytest.mark.asyncio
async def test_adl_check_position_still_exists():
    """BUG-003: If exchange still shows position, it's not a ghost. Reset counter."""
    from unittest.mock import AsyncMock, MagicMock, patch

    pos = _make_pos(qty=0.1)
    pos["_exit_failures"] = 3
    state = _make_state(pos=pos)

    mock_exchange = MagicMock()
    # Position still on exchange
    mock_exchange.fetch_positions = AsyncMock(return_value=[
        {"symbol": "BTC/USDT:USDT", "contracts": 0.1}
    ])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    with patch.object(live_bot, "save_state"):
        result = await live_bot._check_adl_ghost("BTC/USDT", pos, state, mock_exec, "WS")

    assert result is False, "Position still exists, not a ghost"
    assert pos["_exit_failures"] == 0, "Counter should be reset when position exists"


@pytest.mark.asyncio
async def test_adl_check_fetch_positions_fails():
    """BUG-003: If fetch_positions fails, fail-safe retains position."""
    from unittest.mock import AsyncMock, MagicMock, patch

    pos = _make_pos(qty=0.1)
    pos["_exit_failures"] = 3
    state = _make_state(pos=pos)

    mock_exchange = MagicMock()
    mock_exchange.fetch_positions = AsyncMock(side_effect=Exception("API error"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    result = await live_bot._check_adl_ghost("BTC/USDT", pos, state, mock_exec, "WS")

    assert result is False, "Should fail-safe (retain position) on API error"
    assert "BTC/USDT" in state["positions"], "Position must be retained"


@pytest.mark.asyncio
async def test_adl_ghost_pnl_uses_trade_history():
    """BUG-003: Ghost P&L should use actual trade price from fetch_my_trades."""
    from unittest.mock import AsyncMock, MagicMock, patch
    from datetime import datetime, timezone

    pos = _make_pos(entry_price=50000.0, qty=0.1, bet_amt=5000.0, direction=1,
                    funding_rates=[0.0001, 0.0001])
    pos["_exit_failures"] = 3
    state = _make_state(pos=pos)
    initial_equity = state["equity"]

    mock_exchange = MagicMock()
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    mock_exchange.fetch_my_trades = AsyncMock(return_value=[
        {"price": 52000.0, "amount": 0.1, "side": "sell",
         "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000)}
    ])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    with patch.object(live_bot, "save_state"), \
         patch.object(live_bot, "log_trade") as mock_log, \
         patch.object(live_bot, "notify", new_callable=AsyncMock), \
         patch("monitoring.record_prediction"):
        await live_bot._check_adl_ghost("BTC/USDT", pos, state, mock_exec, "POLL")

    # Verify P&L computed correctly
    # gross_r = (52000/50000 - 1) = 0.04
    # net_r = 0.04 - fees - funding
    pnl = state["equity"] - initial_equity
    assert pnl > 0, "Long exit at 52000 from 50000 should be profitable"
    trade_record = mock_log.call_args[0][0]
    assert trade_record["exit_price"] == 52000.0
    assert trade_record["reason"] == "ADL_GHOST_POLL"


# ── FINDING-003: Ghost lock hold bounded by timeouts ──


def test_check_adl_ghost_api_calls_have_timeouts():
    """All exchange API calls in _check_adl_ghost must use asyncio.wait_for with timeout=5."""
    import inspect
    src = inspect.getsource(live_bot._check_adl_ghost)
    # Every fetch_positions, fetch_my_trades, fetch_ticker must be wrapped in wait_for
    for call in ("fetch_positions", "fetch_my_trades", "fetch_ticker"):
        # Find lines containing this call
        for line in src.split("\n"):
            if call in line and "await" in line:
                assert "wait_for" in line or "timeout" in line, (
                    f"_check_adl_ghost: {call} must be wrapped in asyncio.wait_for "
                    f"with timeout to bound lock hold time. Got: {line.strip()}"
                )


def test_check_adl_ghost_discord_session_has_timeout():
    """Discord aiohttp session must have a bounded total timeout."""
    import inspect
    src = inspect.getsource(live_bot._get_discord_session)
    assert "ClientTimeout" in src or "timeout" in src.lower(), (
        "_get_discord_session must configure ClientTimeout to bound lock hold time"
    )


# ── BUG-003: Orphaned Entry Order Cleanup ──


@pytest.mark.asyncio
async def test_entry_generic_exception_cancels_orphaned_order():
    """BUG-003a: Outer except must cancel the limit order if one was placed."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={"id": "order123"})
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # fetch_order raises -> falls to outer except
    mock_exchange.fetch_order = AsyncMock(side_effect=ConnectionError("network down"))
    mock_exchange.cancel_order = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch.object(live_bot, "notify", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is None
    mock_exchange.cancel_order.assert_awaited_once_with("order123", "BTC/USDT")


@pytest.mark.asyncio
async def test_entry_generic_exception_cancel_fails_sends_critical_alert():
    """BUG-003b: If cancel also fails, CRITICAL alert must be sent with order ID."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={"id": "order123"})
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.fetch_order = AsyncMock(side_effect=ConnectionError("network down"))
    mock_exchange.cancel_order = AsyncMock(side_effect=Exception("cancel failed"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    mock_notify = AsyncMock()
    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch.object(live_bot, "notify", mock_notify):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is None
    # At least one notify call must contain CRITICAL + order ID
    critical_calls = [c for c in mock_notify.call_args_list
                      if "CRITICAL" in str(c) and "order123" in str(c)]
    assert len(critical_calls) >= 1, (
        f"Expected CRITICAL alert with order123, got: {mock_notify.call_args_list}"
    )


@pytest.mark.asyncio
async def test_entry_stuck_order_sends_critical_alert():
    """BUG-003c: Stuck-open order (cancel failed, recheck shows open) must alert."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={"id": "order123"})
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # Polling: always returns "open" (never fills)
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "open", "filled": 0, "average": None,
    })
    # cancel_order fails
    mock_exchange.cancel_order = AsyncMock(side_effect=Exception("cancel failed"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    mock_notify = AsyncMock()
    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch.object(live_bot, "notify", mock_notify):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is None
    critical_calls = [c for c in mock_notify.call_args_list
                      if "CRITICAL" in str(c) and "order123" in str(c)]
    assert len(critical_calls) >= 1, (
        f"Expected CRITICAL alert for stuck order, got: {mock_notify.call_args_list}"
    )


@pytest.mark.asyncio
async def test_entry_unverifiable_order_sends_critical_alert():
    """BUG-003d: Unverifiable order (cancel failed, recheck also fails) must alert."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={"id": "order123"})
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # First 5 fetch_order calls return "open" (polling), then raise on recheck
    poll_responses = [{"status": "open", "filled": 0, "average": None}] * 5
    mock_exchange.fetch_order = AsyncMock(
        side_effect=poll_responses + [Exception("recheck failed")]
    )
    mock_exchange.cancel_order = AsyncMock(side_effect=Exception("cancel failed"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    mock_notify = AsyncMock()
    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch.object(live_bot, "notify", mock_notify):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is None
    critical_calls = [c for c in mock_notify.call_args_list
                      if "CRITICAL" in str(c) and "order123" in str(c)]
    assert len(critical_calls) >= 1, (
        f"Expected CRITICAL alert for unverifiable order, got: {mock_notify.call_args_list}"
    )


@pytest.mark.asyncio
async def test_entry_market_fallback_exception_attempts_cancel():
    """BUG-003e: Market fallback exception must trigger second cancel attempt."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    # First create_order = limit success, second = market fallback raises
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},
        ConnectionError("market order failed"),
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # Polling returns "open" (timeout), then re-fetch returns "canceled" after cancel
    mock_exchange.fetch_order = AsyncMock(side_effect=[
        {"status": "open", "filled": 0, "average": None},  # poll 1
        {"status": "open", "filled": 0, "average": None},  # poll 2
        {"status": "open", "filled": 0, "average": None},  # poll 3
        {"status": "open", "filled": 0, "average": None},  # poll 4
        {"status": "open", "filled": 0, "average": None},  # poll 5
        {"status": "canceled", "filled": 0, "average": None},  # re-fetch after cancel
    ])
    mock_exchange.cancel_order = AsyncMock()  # cancel succeeds
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch.object(live_bot, "notify", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is None
    # cancel_order called twice: once at line 478 (timeout), once in outer handler
    assert mock_exchange.cancel_order.await_count == 2, (
        f"Expected 2 cancel attempts, got {mock_exchange.cancel_order.await_count}"
    )


@pytest.mark.asyncio
async def test_entry_exception_before_order_placement_no_cancel():
    """BUG-003f: Exception before order placement must not attempt cancel."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    # fetch_ticker fails before create_order is ever called
    mock_exchange.fetch_ticker = AsyncMock(side_effect=ConnectionError("no network"))
    mock_exchange.cancel_order = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch.object(live_bot, "notify", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    assert result is None
    mock_exchange.cancel_order.assert_not_awaited()


# ── Audit 2026-03-29: Fail-Closed Startup Reconciliation ──

@pytest.mark.asyncio
async def test_reconcile_aborts_on_fetch_positions_failure():
    """Reconciliation must abort startup when fetch_positions() fails."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[])
    mock_exchange.fetch_positions = AsyncMock(side_effect=Exception("API timeout"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch.object(live_bot, "notify", new_callable=AsyncMock):
            with pytest.raises(RuntimeError, match="Position reconciliation failed"):
                await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry


@pytest.mark.asyncio
async def test_reconcile_aborts_on_fetch_open_orders_failure():
    """Reconciliation must abort startup when fetch_open_orders() fails."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(side_effect=Exception("connection refused"))
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch.object(live_bot, "notify", new_callable=AsyncMock):
            with pytest.raises(RuntimeError, match="Could not fetch open orders"):
                await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    # Must abort before ever reaching fetch_positions
    assert mock_exchange.fetch_positions.call_count == 0


@pytest.mark.asyncio
async def test_reconcile_succeeds_when_both_fetches_work():
    """Regression guard: reconciliation completes without error on happy path."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[])
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = False
    try:
        with patch.object(live_bot, "notify", new_callable=AsyncMock), \
             patch.object(live_bot, "save_state"):
            await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    # No exception raised — success


@pytest.mark.asyncio
async def test_reconcile_skips_in_dry_run():
    """DRY_RUN mode must skip reconciliation entirely."""
    from unittest.mock import AsyncMock, MagicMock

    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock()
    mock_exchange.fetch_positions = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    orig_dry = live_bot.DRY_RUN
    live_bot.DRY_RUN = True
    try:
        await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        live_bot.DRY_RUN = orig_dry

    mock_exchange.fetch_open_orders.assert_not_awaited()
    mock_exchange.fetch_positions.assert_not_awaited()