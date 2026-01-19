"""Behavioral tests for _watch_one_symbol() WS exit path (live/bot.py).

These tests actually run the async function with mocked exchange calls and
verify bar_tracker updates, exit triggers, and error handling. Structural
invariants (timeout uses 'continue', ms→s seed conversion) are already
verified in test_invariants.py — these add behavioral verification.
"""
import asyncio
import pytest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import config


# ── Helpers ─────────────────────────────────────────────


def _make_pos(entry_price=100.0, direction=1, qty=1.0):
    return {
        "trade_id": "ws_test_1234",
        "entry_price": entry_price, "direction": direction,
        "qty": qty, "bet_amt": entry_price * qty,
        "entry_atr": 5.0,
        "sl_price": entry_price - 10.0 if direction == 1 else entry_price + 10.0,
        "tp_price": entry_price + 15.0 if direction == 1 else entry_price - 15.0,
        "entry_time": "2026-03-30T10:00:00+00:00",
        "entry_prob": 0.6,
        "entry_funding_rate": 0.0001,
        "funding_rates": [0.0001],
        "entry_vol_regime": 0.5,
        "current_vol_regime": 0.5,
        "bars_held": 4,
        "entry_fee": config.FEE_MAKER,
    }


def _make_state(symbol="BTC/USDT", pos=None):
    if pos is None:
        pos = _make_pos()
    return {
        "positions": {symbol: pos},
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
        "cooldowns": {},
    }


def _bar_start_for_ts(ts_seconds):
    """Compute bar_start bucketing matching bot.py:67."""
    return ts_seconds // (config.BAR_MINUTES * 60) * (config.BAR_MINUTES * 60)


def _make_frozen_datetime(epoch_seconds):
    """Create a mock datetime class whose .now() returns a fixed time."""
    frozen_dt = datetime.fromtimestamp(epoch_seconds, tz=timezone.utc)

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return frozen_dt

        @classmethod
        def fromisoformat(cls, s):
            return datetime.fromisoformat(s)

    return FrozenDatetime


# ── Tests ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_seeds_bar_tracker_from_ohlcv():
    """OHLCV seed → bar_tracker seeded with ms→s converted values, passed to check_exit."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    # OHLCV bar: timestamp=1711929600000 (ms), open=100, high=105, low=95, close=102, vol=500
    ohlcv_ts_ms = 1711929600000
    seed_bars = [[ohlcv_ts_ms, 100.0, 105.0, 95.0, 102.0, 500.0]]
    expected_bar_start = int(ohlcv_ts_ms / 1000) // (config.BAR_MINUTES * 60) * (config.BAR_MINUTES * 60)

    # Freeze time to same bar as the seed
    frozen_epoch = expected_bar_start + 60  # 60s into the bar
    FrozenDT = _make_frozen_datetime(frozen_epoch)

    pos = _make_pos()
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    check_exit_calls = []

    def _capture_check_exit(pos, current_high, current_low, current_close, bars_held,
                            current_open=None, vol_regime_pct=0.5):
        check_exit_calls.append({
            "high": current_high, "low": current_low,
            "open": current_open, "close": current_close,
        })
        # After capturing, remove position to stop the loop
        state["positions"].clear()
        return (False, 0.0, "")

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=seed_bars)
    mock_exec.exchange.watch_ticker = AsyncMock(return_value={"last": 103.0})

    with patch("live.bot.shutdown_event", asyncio.Event()), \
         patch("live.bot.check_exit", side_effect=_capture_check_exit), \
         patch("live.bot._compute_bars_held", return_value=4), \
         patch("live.bot.datetime", FrozenDT):
        await _watch_one_symbol(symbol, mock_exec, state, lock)

    assert len(check_exit_calls) == 1
    call = check_exit_calls[0]
    # First tick at 103 in same bar as seed → high = max(105, 103) = 105
    assert call["high"] == 105.0
    assert call["low"] == 95.0
    assert call["open"] == 100.0


@pytest.mark.asyncio
async def test_same_bar_updates_high_low():
    """Two ticks in same 15m bar → bar_tracker.high=max, .low=min."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    # Fix time to a specific bar
    bar_epoch = 1711929600  # arbitrary aligned epoch
    FrozenDT = _make_frozen_datetime(bar_epoch + 30)

    pos = _make_pos()
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    check_exit_calls = []
    tick_count = [0]

    def _capture_check_exit(pos, current_high, current_low, current_close, bars_held,
                            current_open=None, vol_regime_pct=0.5):
        check_exit_calls.append({"high": current_high, "low": current_low})
        tick_count[0] += 1
        if tick_count[0] >= 2:
            state["positions"].clear()
        return (False, 0.0, "")

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=[])
    # Two ticks: 100, then 110
    mock_exec.exchange.watch_ticker = AsyncMock(side_effect=[
        {"last": 100.0},
        {"last": 110.0},
        {"last": 0.0},  # won't reach — position cleared
    ])

    with patch("live.bot.shutdown_event", asyncio.Event()), \
         patch("live.bot.check_exit", side_effect=_capture_check_exit), \
         patch("live.bot._compute_bars_held", return_value=4), \
         patch("live.bot.datetime", FrozenDT):
        await _watch_one_symbol(symbol, mock_exec, state, lock)

    assert len(check_exit_calls) == 2
    # Second tick: high should be max(100, 110) = 110
    assert check_exit_calls[1]["high"] == 110.0
    assert check_exit_calls[1]["low"] == 100.0  # min(100, 110) = 100


@pytest.mark.asyncio
async def test_new_bar_resets_tracker():
    """Tick crosses 15m boundary → bar_tracker resets open/high/low."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    bar_epoch = 1711929600
    bar_seconds = config.BAR_MINUTES * 60  # 900

    check_exit_calls = []
    tick_count = [0]
    # Will advance time on second tick
    current_epoch = [bar_epoch + 30]

    class AdvancingDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(current_epoch[0], tz=timezone.utc)

        @classmethod
        def fromisoformat(cls, s):
            return datetime.fromisoformat(s)

    def _capture_check_exit(pos, current_high, current_low, current_close, bars_held,
                            current_open=None, vol_regime_pct=0.5):
        check_exit_calls.append({
            "high": current_high, "low": current_low, "open": current_open,
        })
        tick_count[0] += 1
        if tick_count[0] >= 2:
            state["positions"].clear()
        return (False, 0.0, "")

    pos = _make_pos()
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    async def _watch_ticker_side_effect(*a, **kw):
        tick_count_before = tick_count[0]
        if tick_count_before == 0:
            return {"last": 100.0}
        else:
            # Advance time to next bar for second tick
            current_epoch[0] = bar_epoch + bar_seconds + 30
            return {"last": 200.0}

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=[])
    mock_exec.exchange.watch_ticker = AsyncMock(side_effect=_watch_ticker_side_effect)

    with patch("live.bot.shutdown_event", asyncio.Event()), \
         patch("live.bot.check_exit", side_effect=_capture_check_exit), \
         patch("live.bot._compute_bars_held", return_value=4), \
         patch("live.bot.datetime", AdvancingDT):
        await _watch_one_symbol(symbol, mock_exec, state, lock)

    assert len(check_exit_calls) == 2
    # Second tick is in new bar → high/low/open should be 200 (reset)
    assert check_exit_calls[1]["open"] == 200.0
    assert check_exit_calls[1]["high"] == 200.0
    assert check_exit_calls[1]["low"] == 200.0


@pytest.mark.asyncio
async def test_sl_triggers_exit():
    """check_exit returns SL → execute_exit called with WS_SL reason."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    FrozenDT = _make_frozen_datetime(1711929630)

    pos = _make_pos()
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=[])
    mock_exec.exchange.watch_ticker = AsyncMock(return_value={"last": 85.0})

    handle_calls = []

    def _mock_handle(result, sym, pos, st, reason, bars_held, caller):
        handle_calls.append({"reason": reason, "caller": caller})
        del st["positions"][sym]  # simulate full close
        return "closed"

    with patch("live.bot.shutdown_event", asyncio.Event()), \
         patch("live.bot.check_exit", return_value=(True, 90.0, "SL")), \
         patch("live.bot.execute_exit", new_callable=AsyncMock,
               return_value={"price": 90.0, "filled": 1.0}) as mock_exit, \
         patch("live.bot._handle_exit_result", side_effect=_mock_handle), \
         patch("live.bot._compute_bars_held", return_value=4), \
         patch("live.bot.notify", new_callable=AsyncMock), \
         patch("live.bot.datetime", FrozenDT):
        await _watch_one_symbol(symbol, mock_exec, state, lock)

    mock_exit.assert_called_once()
    assert len(handle_calls) == 1
    assert handle_calls[0]["reason"] == "WS_SL"
    assert handle_calls[0]["caller"] == "WS"


@pytest.mark.asyncio
async def test_tp_triggers_exit():
    """check_exit returns TP → execute_exit called with WS_TP reason."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    FrozenDT = _make_frozen_datetime(1711929630)

    pos = _make_pos()
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=[])
    mock_exec.exchange.watch_ticker = AsyncMock(return_value={"last": 120.0})

    handle_calls = []

    def _mock_handle(result, sym, pos, st, reason, bars_held, caller):
        handle_calls.append({"reason": reason})
        del st["positions"][sym]
        return "closed"

    with patch("live.bot.shutdown_event", asyncio.Event()), \
         patch("live.bot.check_exit", return_value=(True, 115.0, "TP")), \
         patch("live.bot.execute_exit", new_callable=AsyncMock,
               return_value={"price": 115.0, "filled": 1.0}), \
         patch("live.bot._handle_exit_result", side_effect=_mock_handle), \
         patch("live.bot._compute_bars_held", return_value=4), \
         patch("live.bot.notify", new_callable=AsyncMock), \
         patch("live.bot.datetime", FrozenDT):
        await _watch_one_symbol(symbol, mock_exec, state, lock)

    assert handle_calls[0]["reason"] == "WS_TP"


@pytest.mark.asyncio
async def test_time_exit_uses_bar_open():
    """check_exit is called with current_open=bar_tracker['open'] (first tick price)."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    FrozenDT = _make_frozen_datetime(1711929630)

    pos = _make_pos()
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    check_exit_calls = []

    def _capture_check_exit(pos, current_high, current_low, current_close, bars_held,
                            current_open=None, vol_regime_pct=0.5):
        check_exit_calls.append({"current_open": current_open})
        state["positions"].clear()
        return (False, 0.0, "")

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=[])
    mock_exec.exchange.watch_ticker = AsyncMock(return_value={"last": 105.0})

    with patch("live.bot.shutdown_event", asyncio.Event()), \
         patch("live.bot.check_exit", side_effect=_capture_check_exit), \
         patch("live.bot._compute_bars_held", return_value=48), \
         patch("live.bot.datetime", FrozenDT):
        await _watch_one_symbol(symbol, mock_exec, state, lock)

    assert len(check_exit_calls) == 1
    # First tick = 105.0 → bar_tracker["open"] = 105.0 (new bar since no seed match)
    assert check_exit_calls[0]["current_open"] == 105.0


@pytest.mark.asyncio
async def test_exit_failure_increments_counter():
    """execute_exit returns None → pos['_exit_failures'] incremented by 1."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    FrozenDT = _make_frozen_datetime(1711929630)

    pos = _make_pos()
    pos["_exit_failures"] = 0
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    tick_count = [0]

    async def _watch_ticker_effect(*a, **kw):
        tick_count[0] += 1
        if tick_count[0] > 1:
            state["positions"].clear()
            return {"last": 100.0}
        return {"last": 85.0}

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=[])
    mock_exec.exchange.watch_ticker = AsyncMock(side_effect=_watch_ticker_effect)

    with patch("live.bot.shutdown_event", asyncio.Event()), \
         patch("live.bot.check_exit", side_effect=[
             (True, 90.0, "SL"),  # triggers exit
             (False, 0.0, ""),    # no exit on second tick
         ]), \
         patch("live.bot.execute_exit", new_callable=AsyncMock,
               return_value=None), \
         patch("live.bot._compute_bars_held", return_value=4), \
         patch("live.bot.notify", new_callable=AsyncMock), \
         patch("live.bot.datetime", FrozenDT), \
         patch("metrics.record_exit_failure", MagicMock()):
        await _watch_one_symbol(symbol, mock_exec, state, lock)

    assert pos["_exit_failures"] == 1


@pytest.mark.asyncio
async def test_three_failures_triggers_adl_check():
    """3 exit failures → _check_adl_ghost called."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    FrozenDT = _make_frozen_datetime(1711929630)

    pos = _make_pos()
    pos["_exit_failures"] = 2  # already 2, next failure = 3
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    shutdown = asyncio.Event()

    async def _ghost_side_effect(sym, pos, st, exec_, caller):
        # Ghost detected: remove position so loop exits
        del st["positions"][sym]
        return True, f"Ghost detected: {sym}"

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=[])
    mock_exec.exchange.watch_ticker = AsyncMock(return_value={"last": 85.0})

    with patch("live.bot.shutdown_event", shutdown), \
         patch("live.bot.check_exit", return_value=(True, 90.0, "SL")), \
         patch("live.bot.execute_exit", new_callable=AsyncMock,
               return_value=None), \
         patch("live.bot._check_adl_ghost", new_callable=AsyncMock,
               side_effect=_ghost_side_effect) as mock_ghost, \
         patch("live.bot._compute_bars_held", return_value=4), \
         patch("live.bot.notify", new_callable=AsyncMock), \
         patch("live.bot.datetime", FrozenDT), \
         patch("metrics.record_exit_failure", MagicMock()):
        await _watch_one_symbol(symbol, mock_exec, state, lock)

    mock_ghost.assert_called_once()
    assert pos["_exit_failures"] == 3


@pytest.mark.asyncio
async def test_timeout_preserves_bar_tracker():
    """TimeoutError → continues, bar_tracker intact on next tick."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    # Freeze time to a fixed bar
    bar_epoch = 1711929600
    FrozenDT = _make_frozen_datetime(bar_epoch + 30)

    # Seed OHLCV with known values
    seed_bars = [[bar_epoch * 1000, 100.0, 108.0, 92.0, 105.0, 500.0]]

    pos = _make_pos()
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    check_exit_calls = []

    def _capture_check_exit(pos, current_high, current_low, current_close, bars_held,
                            current_open=None, vol_regime_pct=0.5):
        check_exit_calls.append({"high": current_high, "low": current_low, "open": current_open})
        state["positions"].clear()
        return (False, 0.0, "")

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=seed_bars)
    # First call: timeout, second call: valid tick
    mock_exec.exchange.watch_ticker = AsyncMock(side_effect=[
        asyncio.TimeoutError(),
        {"last": 103.0},
    ])

    with patch("live.bot.shutdown_event", asyncio.Event()), \
         patch("live.bot.check_exit", side_effect=_capture_check_exit), \
         patch("live.bot._compute_bars_held", return_value=4), \
         patch("live.bot.datetime", FrozenDT):
        await _watch_one_symbol(symbol, mock_exec, state, lock)

    # bar_tracker should still have seed values merged with tick
    assert len(check_exit_calls) == 1
    # high = max(108, 103) = 108 (seed preserved across timeout)
    assert check_exit_calls[0]["high"] == 108.0
    assert check_exit_calls[0]["low"] == 92.0
    assert check_exit_calls[0]["open"] == 100.0


@pytest.mark.asyncio
async def test_cancelled_during_shutdown_returns():
    """shutdown_event set + CancelledError → returns without propagating."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    pos = _make_pos()
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    shutdown = asyncio.Event()
    shutdown.set()  # already shutting down

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=[])
    mock_exec.exchange.watch_ticker = AsyncMock(side_effect=asyncio.CancelledError())

    with patch("live.bot.shutdown_event", shutdown):
        # Should return cleanly, not raise
        await _watch_one_symbol(symbol, mock_exec, state, lock)


# ── Bug 5: Pre-entry wick clamp tests ──


@pytest.mark.asyncio
async def test_ws_seed_ignores_pre_entry_wick():
    """Bug 5: Position entered mid-bar should not use pre-entry OHLCV extremes."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    # Bar at 1711929600 (epoch seconds), entry in the same bar
    ohlcv_ts_ms = 1711929600000
    bar_start_s = int(ohlcv_ts_ms / 1000) // (config.BAR_MINUTES * 60) * (config.BAR_MINUTES * 60)

    # OHLCV bar with low=85 which is below SL=90 (from a pre-entry wick)
    seed_bars = [[ohlcv_ts_ms, 100.0, 110.0, 85.0, 102.0, 500.0]]

    # Position entered in the same bar (entry_time within the bar period)
    entry_epoch = bar_start_s + 120  # 2 min into the bar
    entry_time_str = datetime.fromtimestamp(entry_epoch, tz=timezone.utc).isoformat()

    pos = _make_pos(entry_price=100.0)
    pos["entry_time"] = entry_time_str
    pos["sl_price"] = 90.0  # SL at 90 — bar low 85 would trigger false SL
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    check_exit_calls = []

    def _capture_check_exit(pos, current_high, current_low, current_close, bars_held,
                            current_open=None, vol_regime_pct=0.5):
        check_exit_calls.append({
            "high": current_high, "low": current_low,
        })
        state["positions"].clear()
        return (False, 0.0, "")

    frozen_epoch = bar_start_s + 180  # 3 min into same bar
    FrozenDT = _make_frozen_datetime(frozen_epoch)

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=seed_bars)
    mock_exec.exchange.watch_ticker = AsyncMock(return_value={"last": 101.0})

    with patch("live.bot.shutdown_event", asyncio.Event()), \
         patch("live.bot.check_exit", side_effect=_capture_check_exit), \
         patch("live.bot._compute_bars_held", return_value=1), \
         patch("live.bot.datetime", FrozenDT):
        await _watch_one_symbol(symbol, mock_exec, state, lock)

    assert len(check_exit_calls) == 1
    call = check_exit_calls[0]
    # bar_tracker should have been clamped to entry_price (100),
    # not OHLCV extremes (high=110, low=85)
    # After WS tick at 101: high = max(100, 101) = 101, low = min(100, 101) = 100
    assert call["high"] == 101.0, f"Expected 101.0 (entry+tick), got {call['high']}"
    assert call["low"] == 100.0, f"Expected 100.0 (entry price), got {call['low']}"


@pytest.mark.asyncio
async def test_ws_seed_uses_ohlcv_for_old_positions():
    """Bug 5: Position entered in a previous bar should use full OHLCV extremes."""
    from live.bot import _watch_one_symbol

    symbol = "BTC/USDT"
    ohlcv_ts_ms = 1711929600000
    bar_start_s = int(ohlcv_ts_ms / 1000) // (config.BAR_MINUTES * 60) * (config.BAR_MINUTES * 60)

    # OHLCV bar with extreme low
    seed_bars = [[ohlcv_ts_ms, 100.0, 110.0, 85.0, 102.0, 500.0]]

    # Position entered in a PREVIOUS bar (well before current bar)
    old_entry_epoch = bar_start_s - 3600  # 1 hour before current bar
    entry_time_str = datetime.fromtimestamp(old_entry_epoch, tz=timezone.utc).isoformat()

    pos = _make_pos(entry_price=100.0)
    pos["entry_time"] = entry_time_str
    state = _make_state(symbol, pos)
    lock = asyncio.Lock()

    check_exit_calls = []

    def _capture_check_exit(pos, current_high, current_low, current_close, bars_held,
                            current_open=None, vol_regime_pct=0.5):
        check_exit_calls.append({
            "high": current_high, "low": current_low,
        })
        state["positions"].clear()
        return (False, 0.0, "")

    frozen_epoch = bar_start_s + 60
    FrozenDT = _make_frozen_datetime(frozen_epoch)

    mock_exec = MagicMock()
    mock_exec.exchange.fetch_ohlcv = AsyncMock(return_value=seed_bars)
    mock_exec.exchange.watch_ticker = AsyncMock(return_value={"last": 103.0})

    with patch("live.bot.shutdown_event", asyncio.Event()), \
         patch("live.bot.check_exit", side_effect=_capture_check_exit), \
         patch("live.bot._compute_bars_held", return_value=4), \
         patch("live.bot.datetime", FrozenDT):
        await _watch_one_symbol(symbol, mock_exec, state, lock)

    assert len(check_exit_calls) == 1
    call = check_exit_calls[0]
    # Old position: OHLCV extremes should be used (not clamped)
    # high = max(110, 103) = 110, low = min(85, 103) = 85
    assert call["high"] == 110.0, f"Expected 110.0 (OHLCV high), got {call['high']}"
    assert call["low"] == 85.0, f"Expected 85.0 (OHLCV low), got {call['low']}"