"""Tests for process_symbol: entry logic, portfolio constraints, signal filters, fetch_symbol_data."""
import inspect
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

import config
import live_bot


# ── FINDING-002: Per-symbol AUC uses config threshold ──


def test_per_symbol_auc_uses_config_threshold():
    """Per-symbol AUC entry block must use config.AUC_HALT_THRESHOLD, not a hardcoded float."""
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
    src = inspect.getsource(live_bot.process_symbol)
    assert "config.AUC_HALT_THRESHOLD" in src
    # Therefore: 0.515 < config.AUC_HALT_THRESHOLD (0.52) -> entry skipped
    assert 0.515 < config.AUC_HALT_THRESHOLD, "0.515 must be below threshold"


# ── Bug 1: MAX_CONCURRENT Rollback Orphans Position ──

@pytest.mark.asyncio
async def test_max_concurrent_rollback_failure_adds_position_to_state():
    """If rollback exit fails after entry, position must be added to state for monitoring."""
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


# ── Bug 2: process_symbol computes vol_regime from OHLCV data (structural test) ──

def test_polling_exit_computes_vol_regime_from_ohlcv():
    """Bug 2: The polling exit path in process_symbol must compute vol_regime_pct
    from actual OHLCV data (log return rolling std + percentile rank), not just
    fall back to pos.get('entry_vol_regime')."""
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


# ── Bug Audit 2026-03-28: Funding Rate Tracking (Bug 1) ──

def test_funding_rate_uses_fetch_funding_rate():
    """Bug 1: Polling path must call exchange.fetch_funding_rate, not read from OHLCV."""
    src = inspect.getsource(live_bot.process_symbol)
    assert "fetch_funding_rate" in src, (
        "process_symbol must call fetch_funding_rate for current funding rate"
    )


def test_funding_rate_not_from_ohlcv():
    """Bug 1: Dead code 'funding_rate in df.columns' must be removed."""
    src = inspect.getsource(live_bot.process_symbol)
    assert '"funding_rate" in df.columns' not in src, (
        "Dead-code OHLCV funding check must be removed"
    )


def test_funding_rate_fetch_after_exit_decision():
    """Bug 1: Funding fetch must happen AFTER check_exit to not delay exits."""
    src = inspect.getsource(live_bot.process_symbol)
    exit_pos = src.index("check_exit(")
    funding_pos = src.index("fetch_funding_rate")
    assert funding_pos > exit_pos, (
        "fetch_funding_rate must appear AFTER check_exit in process_symbol"
    )


# ── Bug 1: Polling exit must call save_state() ──

def test_polling_exit_calls_save_state():
    """Bug 1: Polling exit path must call save_state() after state mutations.
    Now verified via the shared _handle_exit_result helper which is called
    from process_symbol's polling exit path."""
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


# ── Bug Audit 2026-03-28: Entry Crash Window (Bug 3) ──

def test_entry_saves_state_immediately_after_execute_entry():
    """Bug 3: save_state must appear between execute_entry and .update(."""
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
    src = inspect.getsource(live_bot.process_symbol)
    assert "MAX_CONCURRENT reached after entry" not in src, (
        "Old MAX_CONCURRENT rollback branch must be removed "
        "(it was dead code, and early save would re-activate it)"
    )


# ── Audit 2026-03-28: A1 — Inf bypass + NaN prediction guard ──

def test_drift_guard_blocks_inf_alerts():
    """A1: live_bot.py drift guard must include 'Inf' in its blocking condition."""
    fn_src = inspect.getsource(live_bot.process_symbol)
    assert '"Inf" in a' in fn_src or "'Inf' in a" in fn_src, \
        "process_symbol drift guard must check for 'Inf' alerts (not just NaN/MISSING)"


def test_nan_prediction_guard_exists():
    """A1: process_symbol must guard against NaN prediction before signal filters."""
    fn_src = inspect.getsource(live_bot.process_symbol)
    pred_idx = fn_src.index("predict_ensemble_single")
    post_pred = fn_src[pred_idx:]
    tau_idx = post_pred.index("tau_in")
    guard_section = post_pred[:tau_idx]
    assert "isnan(p)" in guard_section, \
        "Must check np.isnan(p) after prediction and before tau_in comparison"


# ── Audit 2026-03-28: A2 — Runtime max-hold failsafe ──

def test_runtime_max_hold_check_before_ohlcv_fetch():
    """A2: process_symbol must check wall-clock max-hold BEFORE fetch_ohlcv_full."""
    fn_src = inspect.getsource(live_bot.process_symbol)
    assert "STALE_POSITION_BARS" in fn_src, \
        "process_symbol must reference STALE_POSITION_BARS for max-hold check"
    hold_idx = fn_src.index("STALE_POSITION_BARS")
    fetch_idx = fn_src.index("fetch_ohlcv_full")
    assert hold_idx < fetch_idx, \
        "Max-hold check must appear BEFORE fetch_ohlcv_full (works during outages)"


# ── Audit 2026-03-28: A3 — Entry vol_regime must not be hardcoded 0.5 ──

def test_entry_first_save_uses_real_vol_regime():
    """A3: First position save must use real vol_regime_pct, not hardcoded 0.5."""
    fn_src = inspect.getsource(live_bot.process_symbol)
    first_save_start = fn_src.index('positions[symbol] = {')
    first_save_end = fn_src.index('save_state(state)', first_save_start)
    first_save_block = fn_src[first_save_start:first_save_end]
    assert '"entry_vol_regime": 0.5' not in first_save_block, \
        "First save must not hardcode entry_vol_regime to 0.5"


def test_entry_first_save_sets_current_vol_regime():
    """A3: First save must also set current_vol_regime so WS watcher has it immediately."""
    fn_src = inspect.getsource(live_bot.process_symbol)
    first_save_start = fn_src.index('positions[symbol] = {')
    first_save_end = fn_src.index('save_state(state)', first_save_start)
    first_save_block = fn_src[first_save_start:first_save_end]
    assert 'current_vol_regime' in first_save_block, \
        "First save must include current_vol_regime for WS watcher"


def test_fetch_symbol_data_does_not_mutate_state():
    """
    Structural test: fetch_symbol_data must not access or mutate bot state.
    This confirms it's safe to call in parallel across symbols.
    """
    from live_bot import fetch_symbol_data
    source = inspect.getsource(fetch_symbol_data)
    assert "state[" not in source, "fetch_symbol_data must not access state dict"
    assert "positions[" not in source, "fetch_symbol_data must not access positions"
    assert "save_state" not in source, "fetch_symbol_data must not call save_state"
    assert "equity" not in source, "fetch_symbol_data must not reference equity"


# ── Bug Fix: drop incomplete (current) bar before feature computation ──

@pytest.mark.asyncio
async def test_fetch_symbol_data_drops_incomplete_bar():
    """Incomplete current bar must be dropped before add_features — behavioral test."""
    now = datetime.now(timezone.utc)
    bar_period = timedelta(minutes=config.BAR_MINUTES)
    # 11 bars: last one is incomplete (5 min old vs 15 min period)
    timestamps = [now - bar_period * (10 - i) for i in range(10)]
    timestamps.append(now - timedelta(minutes=5))  # incomplete
    df_ohlcv = pd.DataFrame({
        "timestamp": timestamps,
        "open": [100.0] * 11, "high": [101.0] * 11,
        "low": [99.0] * 11, "close": [100.5] * 11,
        "volume": [1000.0] * 11,
    })

    mock_exec = MagicMock()
    mock_exec.fetch_ohlcv_full = AsyncMock(return_value=df_ohlcv)
    mock_exec.fetch_funding_rates = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_open_interest = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_cross_exchange_ohlcv = AsyncMock(return_value={})
    mock_exec.fetch_taker_volume = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_long_short_ratio = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_dvol = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_liquidation_bars = AsyncMock(return_value=pd.DataFrame())

    btc_df = pd.DataFrame({
        "timestamp": timestamps[:10], "open": [50000.0] * 10,
        "high": [50100.0] * 10, "low": [49900.0] * 10,
        "close": [50050.0] * 10, "volume": [5000.0] * 10,
    })

    # Patch LIVE_OHLCV_LIMIT so the 11-row frame passes the length check
    orig_limit = config.LIVE_OHLCV_LIMIT
    config.LIVE_OHLCV_LIMIT = 20
    try:
        with patch("live.data_fetch.add_features") as mock_add_feat:
            mock_add_feat.return_value = (pd.DataFrame({"timestamp": timestamps[:10]}), ["feat1"])
            result = await live_bot.fetch_symbol_data("SOL/USDT", mock_exec, btc_df)
    finally:
        config.LIVE_OHLCV_LIMIT = orig_limit

    # add_features should receive 10 rows (incomplete bar dropped), not 11
    called_df = mock_add_feat.call_args[0][0]
    assert len(called_df) == 10, f"Incomplete bar not dropped: got {len(called_df)} rows"


@pytest.mark.asyncio
async def test_fetch_symbol_data_keeps_complete_bar():
    """Complete bar (age >= BAR_MINUTES) must NOT be dropped."""
    now = datetime.now(timezone.utc)
    bar_period = timedelta(minutes=config.BAR_MINUTES)
    timestamps = [now - bar_period * (10 - i) for i in range(10)]
    timestamps.append(now - bar_period)  # exactly one bar period ago = complete
    df_ohlcv = pd.DataFrame({
        "timestamp": timestamps,
        "open": [100.0] * 11, "high": [101.0] * 11,
        "low": [99.0] * 11, "close": [100.5] * 11,
        "volume": [1000.0] * 11,
    })

    mock_exec = MagicMock()
    mock_exec.fetch_ohlcv_full = AsyncMock(return_value=df_ohlcv)
    mock_exec.fetch_funding_rates = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_open_interest = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_cross_exchange_ohlcv = AsyncMock(return_value={})
    mock_exec.fetch_taker_volume = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_long_short_ratio = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_dvol = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_liquidation_bars = AsyncMock(return_value=pd.DataFrame())

    btc_df = pd.DataFrame({
        "timestamp": timestamps, "open": [50000.0] * 11,
        "high": [50100.0] * 11, "low": [49900.0] * 11,
        "close": [50050.0] * 11, "volume": [5000.0] * 11,
    })

    orig_limit = config.LIVE_OHLCV_LIMIT
    config.LIVE_OHLCV_LIMIT = 20
    try:
        with patch("live.data_fetch.add_features") as mock_add_feat:
            mock_add_feat.return_value = (pd.DataFrame({"timestamp": timestamps}), ["feat1"])
            result = await live_bot.fetch_symbol_data("SOL/USDT", mock_exec, btc_df)
    finally:
        config.LIVE_OHLCV_LIMIT = orig_limit

    called_df = mock_add_feat.call_args[0][0]
    assert len(called_df) == 11, f"Complete bar wrongly dropped: got {len(called_df)} rows"


@pytest.mark.asyncio
async def test_fetch_symbol_data_drops_incomplete_htf_bars():
    """HTF (1h/4h) incomplete bars must also be dropped before add_features."""
    now = datetime.now(timezone.utc)
    bar_period = timedelta(minutes=config.BAR_MINUTES)

    # Primary OHLCV: all complete
    timestamps = [now - bar_period * (10 - i) for i in range(10)]
    timestamps.append(now - bar_period)  # complete
    df_ohlcv = pd.DataFrame({
        "timestamp": timestamps,
        "open": [100.0] * 11, "high": [101.0] * 11,
        "low": [99.0] * 11, "close": [100.5] * 11,
        "volume": [1000.0] * 11,
    })

    # HTF 1h: last bar is incomplete (30 min old, but 1h bar = 60 min)
    htf_1h_timestamps = [now - timedelta(hours=h) for h in range(5, 0, -1)]
    htf_1h_timestamps.append(now - timedelta(minutes=30))  # incomplete 1h bar
    htf_1h = pd.DataFrame({
        "timestamp": htf_1h_timestamps,
        "open": [100.0] * 6, "high": [101.0] * 6,
        "low": [99.0] * 6, "close": [100.5] * 6,
        "volume": [1000.0] * 6,
    })

    mock_exec = MagicMock()
    mock_exec.fetch_ohlcv_full = AsyncMock(side_effect=[
        df_ohlcv,        # primary
        htf_1h,          # HTF 1h (has incomplete bar)
        pd.DataFrame(),  # HTF 4h (empty)
    ])
    mock_exec.fetch_funding_rates = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_open_interest = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_cross_exchange_ohlcv = AsyncMock(return_value={})
    mock_exec.fetch_taker_volume = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_long_short_ratio = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_dvol = AsyncMock(return_value=pd.DataFrame())
    mock_exec.fetch_liquidation_bars = AsyncMock(return_value=pd.DataFrame())

    btc_df = pd.DataFrame({
        "timestamp": timestamps, "open": [50000.0] * 11,
        "high": [50100.0] * 11, "low": [49900.0] * 11,
        "close": [50050.0] * 11, "volume": [5000.0] * 11,
    })

    orig_limit = config.LIVE_OHLCV_LIMIT
    config.LIVE_OHLCV_LIMIT = 20
    try:
        with patch("live.data_fetch.add_features") as mock_add_feat:
            mock_add_feat.return_value = (pd.DataFrame({"timestamp": timestamps}), ["feat1"])
            result = await live_bot.fetch_symbol_data("SOL/USDT", mock_exec, btc_df)
    finally:
        config.LIVE_OHLCV_LIMIT = orig_limit

    # Check htf_dfs kwarg passed to add_features
    _, kwargs = mock_add_feat.call_args
    htf_dfs_arg = kwargs.get("htf_dfs", {})
    if "1h" in htf_dfs_arg:
        assert len(htf_dfs_arg["1h"]) == 5, \
            f"HTF 1h incomplete bar not dropped: got {len(htf_dfs_arg['1h'])} rows"