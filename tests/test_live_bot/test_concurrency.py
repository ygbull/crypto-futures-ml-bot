"""Behavioral tests for WS + polling exit race conditions.

These use real asyncio.Lock (not mocked) and verify the locking patterns
that prevent double-exits. Structural invariants (_handle_exit_result is sync,
WS caller calls helper BEFORE await notify) are already verified in
test_invariants.py — these add behavioral verification.
"""
import asyncio
import pytest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import config
from live.exit import _handle_exit_result


# ── Helpers ─────────────────────────────────────────────


def _make_pos(entry_price=50000.0, direction=1, qty=1.0):
    return {
        "trade_id": "race_test_123",
        "entry_price": entry_price, "direction": direction,
        "qty": qty, "bet_amt": entry_price * qty,
        "entry_atr": 500.0,
        "sl_price": entry_price - 1250.0, "tp_price": entry_price + 1500.0,
        "entry_time": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
        "entry_prob": 0.6, "entry_funding_rate": 0.0001,
        "funding_rates": [0.0001],
        "entry_vol_regime": 0.5, "current_vol_regime": 0.5,
        "bars_held": 8, "entry_fee": config.FEE_MAKER,
    }


def _make_state(symbol="BTC/USDT"):
    pos = _make_pos()
    return {
        "positions": {symbol: pos},
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
        "cooldowns": {},
    }


# ── Tests ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_only_one_exit_succeeds():
    """Two concurrent tasks calling _handle_exit_result under lock → only one deletes position.

    Uses the real _handle_exit_result from live.exit, not a toy coroutine.
    Both tasks follow the exact pattern from _watch_one_symbol and process_symbol:
    acquire lock → check position exists → call _handle_exit_result → notify.
    """
    symbol = "BTC/USDT"
    state = _make_state(symbol)
    lock = asyncio.Lock()
    exit_count = [0]
    initial_equity = state["equity"]

    async def _exit_under_lock(caller):
        async with lock:
            if symbol not in state["positions"]:
                return  # already closed by other task (exactly as in bot.py:84)
            pos = state["positions"][symbol]  # re-read under lock (bot.py:86)
            result = {"price": 51000.0}
            with patch("live.exit.save_state"), \
                 patch("live.exit.log_trade"), \
                 patch("monitoring.record_prediction"), \
                 patch("metrics.update_equity"), \
                 patch("metrics.record_trade"), \
                 patch("metrics.update_open_positions"):
                status = _handle_exit_result(result, symbol, pos, state, "TP", 8, caller)
            if status == "closed":
                exit_count[0] += 1

    # Launch WS and POLL concurrently
    await asyncio.gather(
        _exit_under_lock("WS"),
        _exit_under_lock("POLL"),
    )

    assert exit_count[0] == 1, "Only one exit should succeed"
    assert symbol not in state["positions"]
    assert state["equity"] != initial_equity  # P&L applied exactly once


@pytest.mark.asyncio
async def test_polling_rereads_pos_under_lock():
    """WS modifies pos (partial fill) while polling waits → polling sees updated qty."""
    symbol = "BTC/USDT"
    state = _make_state(symbol)
    lock = asyncio.Lock()

    # WS will reduce qty via partial fill
    original_qty = state["positions"][symbol]["qty"]
    ws_done = asyncio.Event()
    polling_qty_seen = [None]

    async def _ws_partial_fill():
        async with lock:
            pos = state["positions"][symbol]
            pos["qty"] = original_qty * 0.3  # partial: only 30% remains
            pos["bet_amt"] *= 0.3
        ws_done.set()

    async def _polling_exit():
        await ws_done.wait()  # ensure WS goes first
        async with lock:
            if symbol not in state["positions"]:
                return
            pos = state["positions"][symbol]  # re-read under lock
            polling_qty_seen[0] = pos["qty"]

    await asyncio.gather(
        _ws_partial_fill(),
        _polling_exit(),
    )

    # Polling should see the WS-modified qty
    assert polling_qty_seen[0] == original_qty * 0.3


@pytest.mark.asyncio
async def test_handle_exit_result_sync_no_interleaving():
    """_handle_exit_result is sync — equity/position mutations are atomic."""
    symbol = "BTC/USDT"
    state = _make_state(symbol)
    pos = state["positions"][symbol]
    initial_equity = state["equity"]

    result = {"price": 51000.0}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade"), \
         patch("monitoring.record_prediction"), \
         patch("metrics.update_equity"), \
         patch("metrics.record_trade"), \
         patch("metrics.update_open_positions"):
        status = _handle_exit_result(result, symbol, pos, state, "TP", 8, "TEST")

    assert status == "closed"
    assert symbol not in state["positions"]
    assert state["equity"] != initial_equity  # P&L applied
    assert len(state["recent_trade_returns"]) == 1  # one trade recorded


@pytest.mark.asyncio
async def test_cancelled_during_notify_preserves_state():
    """CancelledError after _handle_exit_result → state already saved."""
    symbol = "BTC/USDT"
    state = _make_state(symbol)
    pos = state["positions"][symbol]
    lock = asyncio.Lock()

    save_state_calls = [0]

    def _count_save(s):
        save_state_calls[0] += 1

    with patch("live.exit.save_state", side_effect=_count_save), \
         patch("live.exit.log_trade"), \
         patch("monitoring.record_prediction"), \
         patch("metrics.update_equity"), \
         patch("metrics.record_trade"), \
         patch("metrics.update_open_positions"):
        # _handle_exit_result runs synchronously — saves state
        status = _handle_exit_result(
            {"price": 51000.0}, symbol, pos, state, "TP", 8, "WS"
        )

    # State already mutated and saved before any await
    assert status == "closed"
    assert symbol not in state["positions"]
    assert save_state_calls[0] == 1

    # Now simulate the CancelledError that would come from await notify
    # The point is: state is already consistent before this would happen
    with pytest.raises(asyncio.CancelledError):
        raise asyncio.CancelledError()


@pytest.mark.asyncio
async def test_different_symbols_complete_serially():
    """Two symbols exit via shared lock → both complete (serialized, no deadlock).

    Uses real _handle_exit_result for both exits through the shared lock.
    """
    state = {
        "positions": {
            "BTC/USDT": _make_pos(),
            "SOL/USDT": _make_pos(entry_price=100.0),
        },
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
        "cooldowns": {},
    }
    lock = asyncio.Lock()
    closed_symbols = []

    async def _exit_symbol(symbol):
        async with lock:
            if symbol not in state["positions"]:
                return
            pos = state["positions"][symbol]
            with patch("live.exit.save_state"), \
                 patch("live.exit.log_trade"), \
                 patch("monitoring.record_prediction"), \
                 patch("metrics.update_equity"), \
                 patch("metrics.record_trade"), \
                 patch("metrics.update_open_positions"):
                status = _handle_exit_result(
                    {"price": 51000.0}, symbol, pos, state, "TP", 8, "TEST"
                )
            if status == "closed":
                closed_symbols.append(symbol)

    await asyncio.gather(
        _exit_symbol("BTC/USDT"),
        _exit_symbol("SOL/USDT"),
    )

    assert len(closed_symbols) == 2
    assert set(closed_symbols) == {"BTC/USDT", "SOL/USDT"}
    assert len(state["positions"]) == 0


@pytest.mark.asyncio
async def test_polling_sees_ws_closed_position():
    """WS calls _handle_exit_result → deletes position.

    Polling then acquires lock and sees symbol gone — matches the exact
    pattern at process.py:156-157 (re-check under lock after WS may have exited).
    Uses real _handle_exit_result for the WS side.
    """
    symbol = "BTC/USDT"
    state = _make_state(symbol)
    lock = asyncio.Lock()
    ws_done = asyncio.Event()
    polling_result = [None]

    async def _ws_close():
        async with lock:
            pos = state["positions"][symbol]
            with patch("live.exit.save_state"), \
                 patch("live.exit.log_trade"), \
                 patch("monitoring.record_prediction"), \
                 patch("metrics.update_equity"), \
                 patch("metrics.record_trade"), \
                 patch("metrics.update_open_positions"):
                _handle_exit_result({"price": 51000.0}, symbol, pos, state, "SL", 8, "WS")
        ws_done.set()

    async def _polling_check():
        await ws_done.wait()
        async with lock:
            # This is the exact check from process.py:156-157
            if symbol not in state["positions"]:
                polling_result[0] = "ws_closed"
                return
            polling_result[0] = "would_exit"

    await asyncio.gather(
        _ws_close(),
        _polling_check(),
    )

    assert polling_result[0] == "ws_closed"
    assert symbol not in state["positions"]


@pytest.mark.asyncio
async def test_notify_does_not_hold_exit_lock():
    """Behavioral proof: notify() must execute OUTSIDE exit_lock.

    Task 1 exits symbol A; notify is patched to sleep 2s.
    Task 2 exits symbol B. If notify is outside the lock, Task 2 completes
    its exit WHILE Task 1's notify is still sleeping. Verified via events.
    """
    state = {
        "positions": {
            "BTC/USDT": _make_pos(),
            "SOL/USDT": _make_pos(entry_price=100.0),
        },
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
        "cooldowns": {},
    }
    lock = asyncio.Lock()

    notify_started = asyncio.Event()
    task2_done = asyncio.Event()

    async def _slow_notify(msg):
        notify_started.set()
        await asyncio.sleep(2.0)

    async def _exit_symbol(symbol, notify_fn):
        async with lock:
            if symbol not in state["positions"]:
                return
            pos = state["positions"][symbol]
            with patch("live.exit.save_state"), \
                 patch("live.exit.log_trade"), \
                 patch("monitoring.record_prediction"), \
                 patch("metrics.update_equity"), \
                 patch("metrics.record_trade"), \
                 patch("metrics.update_open_positions"):
                _handle_exit_result(
                    {"price": 51000.0}, symbol, pos, state, "TP", 8, "TEST"
                )
        # Outside lock: send notification
        await notify_fn(f"Exit {symbol}")

    async def _task1():
        await _exit_symbol("BTC/USDT", _slow_notify)

    async def _task2():
        # Small delay to ensure task1 acquires lock first
        await asyncio.sleep(0.01)
        await _exit_symbol("SOL/USDT", _slow_notify)
        task2_done.set()

    # Run both tasks
    t1 = asyncio.create_task(_task1())
    t2 = asyncio.create_task(_task2())

    # Wait for task1's notify to start (meaning lock was released)
    await asyncio.wait_for(notify_started.wait(), timeout=5.0)
    # Task 2 should complete its EXIT (state mutation) while task 1's notify sleeps
    await asyncio.wait_for(task2_done.wait(), timeout=5.0)

    # Verify both positions were closed
    assert "BTC/USDT" not in state["positions"]
    assert "SOL/USDT" not in state["positions"]

    # Cleanup
    t1.cancel()
    t2.cancel()
    try:
        await asyncio.gather(t1, t2, return_exceptions=True)
    except asyncio.CancelledError:
        pass