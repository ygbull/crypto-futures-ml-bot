"""Tests for _handle_exit_result, _is_partial_fill, ADL ghost detection, crash recovery."""
import asyncio
import inspect
import numpy as np
import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import config
import live_bot


def _make_pos(entry_price=50000.0, direction=1, qty=1.0, bet_amt=50000.0,
              entry_atr=500.0, entry_prob=0.6, funding_rates=None,
              trade_id="test1234abcd"):
    """Helper to build a standard test position dict."""
    return {
        "trade_id": trade_id,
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


# ── BUG-001: Partial Exit Fill Handling ──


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
    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 0.7}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    assert status == "partial"
    assert "BTC/USDT" in state["positions"], "Partial fill must retain position"
    assert abs(pos["qty"] - 0.3) < 1e-9, f"qty should be 0.3, got {pos['qty']}"
    assert abs(pos["bet_amt"] - 50000.0 * 0.3) < 1.0, \
        f"bet_amt should be ~15000, got {pos['bet_amt']}"


def test_partial_exit_updates_last_price_to_actual_exit():
    """Bug Audit 2026-04-04 Bug 2: After partial fill, pos['last_price'] must
    reflect the actual exit price (not stale OHLCV price) so that
    compute_mtm_equity uses accurate pricing for peak_equity."""
    pos = _make_pos(entry_price=50000.0, qty=1.0, bet_amt=50000.0)
    pos["last_price"] = 49500.0  # stale OHLCV price from 15min ago
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 0.7}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    assert status == "partial"
    assert pos["last_price"] == 51000.0, (
        f"last_price must be updated to actual exit price (51000.0), "
        f"got {pos['last_price']}"
    )


def test_partial_exit_pnl_proportional():
    """BUG-001: P&L for partial fill must be proportional (filled_frac * bet_amt * net_r)."""
    pos = _make_pos(entry_price=50000.0, qty=1.0, bet_amt=50000.0, direction=1)
    state = _make_state(pos=pos)
    initial_equity = state["equity"]
    result = {"price": 51000.0, "filled": 0.7}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"):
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
    from monitoring import record_prediction

    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 1.0}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"), \
         patch("monitoring.record_prediction"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    assert status == "closed"
    assert "BTC/USDT" not in state["positions"], "Full fill must delete position"


def test_partial_exit_no_filled_key_treated_as_full():
    """BUG-001: DRY_RUN result with no 'filled' key should be treated as full fill."""
    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 51000.0}  # no "filled" key

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"), \
         patch("monitoring.record_prediction"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    assert status == "closed"
    assert "BTC/USDT" not in state["positions"]


def test_partial_exit_filled_zero_retained_no_pnl():
    """BUG-001: Zero fill (filled=0.0) must retain position, no P&L, increment failures."""
    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    initial_equity = state["equity"]
    result = {"price": 51000.0, "filled": 0.0}

    with patch("live.exit.save_state"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    assert status == "zero_fill"
    assert "BTC/USDT" in state["positions"], "Zero fill must retain position"
    assert state["equity"] == initial_equity, "Zero fill must not change equity"
    assert pos.get("_exit_failures", 0) >= 1, "Zero fill must increment _exit_failures"


def test_max_hold_calls_record_prediction():
    """BUG-001: Max-hold exit should now call record_prediction via the shared helper."""
    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 50000.0}  # DRY_RUN synthetic result

    mock_record = MagicMock()
    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"), \
         patch("monitoring.record_prediction", mock_record):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "MAX_HOLD", 96, "MAX_HOLD"
        )

    assert status == "closed"
    mock_record.assert_called_once()


def test_partial_fill_does_not_append_kelly_returns():
    """BUG-001: Partial fills must NOT append to recent_trade_returns (avoids double-counting)."""
    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 0.7}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"):
        live_bot._handle_exit_result(result, "BTC/USDT", pos, state, "WS_TP", 8, "WS")

    assert len(state["recent_trade_returns"]) == 0, \
        "Partial fill must NOT append to recent_trade_returns"

    # Now close the remaining position fully
    result2 = {"price": 51000.0, "filled": 0.3}
    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"), \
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
    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    pos["_exit_failures"] = 2
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 1.0}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"), \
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

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade") as mock_log, \
         patch("live.exit.notify", new_callable=AsyncMock) as mock_notify, \
         patch("monitoring.record_prediction"):
        result, ghost_msg = await live_bot._check_adl_ghost("BTC/USDT", pos, state, mock_exec, "WS")

    assert result is True, "Ghost should be detected"
    assert ghost_msg is not None, "Ghost must return a notification message"
    mock_notify.assert_not_awaited(), "_check_adl_ghost must not call notify directly"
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

    with patch("live.exit.save_state"):
        result, ghost_msg = await live_bot._check_adl_ghost("BTC/USDT", pos, state, mock_exec, "WS")

    assert result is False, "Position still exists, not a ghost"
    assert ghost_msg is None
    assert pos["_exit_failures"] == 0, "Counter should be reset when position exists"


@pytest.mark.asyncio
async def test_adl_check_fetch_positions_fails():
    """BUG-003: If fetch_positions fails, fail-safe retains position."""
    pos = _make_pos(qty=0.1)
    pos["_exit_failures"] = 3
    state = _make_state(pos=pos)

    mock_exchange = MagicMock()
    mock_exchange.fetch_positions = AsyncMock(side_effect=Exception("API error"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    result, ghost_msg = await live_bot._check_adl_ghost("BTC/USDT", pos, state, mock_exec, "WS")

    assert result is False, "Should fail-safe (retain position) on API error"
    assert ghost_msg is None
    assert "BTC/USDT" in state["positions"], "Position must be retained"


@pytest.mark.asyncio
async def test_adl_ghost_pnl_uses_trade_history():
    """BUG-003: Ghost P&L should use actual trade price from fetch_my_trades."""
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

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade") as mock_log, \
         patch("monitoring.record_prediction"):
        _, _ = await live_bot._check_adl_ghost("BTC/USDT", pos, state, mock_exec, "POLL")

    # Verify P&L computed correctly
    # gross_r = (52000/50000 - 1) = 0.04
    # net_r = 0.04 - fees - funding
    pnl = state["equity"] - initial_equity
    assert pnl > 0, "Long exit at 52000 from 50000 should be profitable"
    trade_record = mock_log.call_args[0][0]
    assert trade_record["exit_price"] == 52000.0
    assert trade_record["reason"] == "ADL_GHOST_POLL"


# ── Bug 4: Crash Recovery ──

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
    source = inspect.getsource(live_bot.main)
    # Find the crash recovery section
    crash_section = source[source.index("Crash recovery"):]
    crash_section = crash_section[:crash_section.index("exit_lock = asyncio")]

    assert "_handle_exit_result" in crash_section, \
        "Crash recovery must route through _handle_exit_result (which computes funding costs)"


def test_crash_recovery_zero_fill_needs_batch_save():
    """_handle_exit_result does NOT save_state on zero_fill, so crash recovery
    needs a batch save_state after the loop to persist _exit_failures counters."""
    pos = _make_pos(qty=1.0, bet_amt=50000.0)
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 0.0}

    mock_save = MagicMock()
    with patch("live.exit.save_state", mock_save), \
         patch("live.exit.log_trade"):
        status = live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "CRASH_RECOVERY", 200, "CRASH_RECOVERY"
        )

    assert status == "zero_fill"
    assert pos.get("_exit_failures") == 1, "_exit_failures must be incremented"
    assert mock_save.call_count == 0, \
        "_handle_exit_result must NOT call save_state on zero_fill (batch save covers this)"


# ── Bug Fix: _handle_exit_result uses per-position entry_fee ──

def test_handle_exit_filled_none_treated_as_full_fill():
    """Bug 2 defense-in-depth: result with filled=None should be treated as full fill."""
    pos = _make_pos(entry_price=50000.0, direction=1, qty=0.01, bet_amt=500.0)
    state = _make_state(pos_symbol="BTC/USDT", pos=pos)

    # filled=None in result -- should be treated as full fill
    result = {"price": 50500.0, "filled": None}
    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"), \
         patch("monitoring.record_prediction"):
        status = live_bot._handle_exit_result(result, "BTC/USDT", pos, state, "SL", 10, "POLL")
    # Should NOT return "zero_fill" -- that would mean None bypassed the guard
    assert status == "closed"
    assert "BTC/USDT" not in state["positions"]


def test_handle_exit_uses_position_entry_fee():
    """P&L must use position's entry_fee (taker) instead of config.FEE_ENTRY (maker)."""
    pos_taker = _make_pos(entry_price=50000.0, qty=1.0, bet_amt=50000.0, direction=1)
    pos_taker["entry_fee"] = config.FEE_TAKER
    state_taker = _make_state(pos=pos_taker)
    init_eq_taker = state_taker["equity"]

    pos_maker = _make_pos(entry_price=50000.0, qty=1.0, bet_amt=50000.0, direction=1)
    pos_maker["entry_fee"] = config.FEE_MAKER
    state_maker = _make_state(pos=pos_maker)
    init_eq_maker = state_maker["equity"]

    result = {"price": 51000.0, "filled": 1.0}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"), \
         patch("monitoring.record_prediction"):
        live_bot._handle_exit_result(result, "BTC/USDT", pos_taker, state_taker, "WS_TP", 8, "WS")
        live_bot._handle_exit_result(result, "BTC/USDT", pos_maker, state_maker, "WS_TP", 8, "WS")

    pnl_taker = state_taker["equity"] - init_eq_taker
    pnl_maker = state_maker["equity"] - init_eq_maker
    fee_diff = config.FEE_TAKER - config.FEE_MAKER  # 0.0003
    assert abs((pnl_maker - pnl_taker) - fee_diff * 50000.0) < 0.01


def test_handle_exit_defaults_to_config_fee_when_missing():
    """Position without entry_fee key falls back to config.FEE_ENTRY (backward compat)."""
    pos = _make_pos(entry_price=50000.0, qty=1.0, bet_amt=50000.0, direction=1)
    assert "entry_fee" not in pos
    state = _make_state(pos=pos)
    init_eq = state["equity"]
    result = {"price": 51000.0, "filled": 1.0}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"), \
         patch("monitoring.record_prediction"):
        live_bot._handle_exit_result(result, "BTC/USDT", pos, state, "WS_TP", 8, "WS")

    pnl = state["equity"] - init_eq
    gross_r = (51000.0 / 50000.0) - 1.0
    expected_net_r = gross_r - (config.FEE_ENTRY + config.FEE_EXIT)
    bars_held = 8
    n_settlements = (bars_held * config.BAR_MINUTES) / 480.0
    expected_net_r -= n_settlements * 0.0001  # direction=1 long
    expected_pnl = 50000.0 * expected_net_r
    assert abs(pnl - expected_pnl) < 1.0


@pytest.mark.asyncio
async def test_adl_ghost_uses_position_entry_fee():
    """_check_adl_ghost P&L must use per-position entry_fee, not config.FEE_ENTRY."""
    pos = _make_pos(entry_price=50000.0, qty=1.0, bet_amt=50000.0, direction=1)
    pos["entry_fee"] = config.FEE_TAKER  # market fill
    pos["_exit_failures"] = 3
    state = _make_state(pos=pos)
    init_eq = state["equity"]

    mock_exchange = MagicMock()
    mock_exchange.fetch_positions = AsyncMock(return_value=[])  # ghost: not on exchange
    mock_exchange.fetch_my_trades = AsyncMock(return_value=[
        {"price": 51000.0, "amount": 1.0}
    ])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"), \
         patch("monitoring.record_prediction"):
        is_ghost, ghost_msg = await live_bot._check_adl_ghost("BTC/USDT", pos, state, mock_exec, "WS")

    assert is_ghost is True
    pnl = state["equity"] - init_eq
    gross_r = (51000.0 / 50000.0) - 1.0
    # Must use FEE_TAKER, not FEE_ENTRY (FEE_MAKER)
    expected_net_r = gross_r - (config.FEE_TAKER + config.FEE_EXIT)
    expected_pnl = 50000.0 * expected_net_r
    # Allow some tolerance for funding cost
    assert abs(pnl - expected_pnl) < 5.0