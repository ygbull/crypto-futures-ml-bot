"""Tests for exchange configuration and position reconciliation."""
import asyncio
import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import config
import live_bot
from live_bot import enforce_exchange_config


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


# ── C2: Startup Open Order Cleanup ──

@pytest.mark.asyncio
async def test_reconcile_cancels_orphaned_open_orders():
    """On startup, reconcile must cancel all open orders before checking positions."""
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

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert mock_exchange.cancel_order.call_count == 2
    mock_exchange.cancel_order.assert_any_call("order1", "BTC/USDT")
    mock_exchange.cancel_order.assert_any_call("order2", "SOL/USDT")


# ── Bug Audit 2026-03-26: Ghost Position P&L Recovery (CRITICAL) ──

@pytest.mark.asyncio
async def test_ghost_position_reconcile_updates_equity():
    """BUG-1 CRITICAL: Ghost position removal must compute P&L and update equity."""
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

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.exchange.log_trade") as mock_log, \
             patch("live.exchange.notify", new_callable=AsyncMock), \
             patch("live.exchange.save_state"):
            await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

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

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.exchange.log_trade"), \
             patch("live.exchange.notify", new_callable=AsyncMock), \
             patch("live.exchange.save_state"):
            await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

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


# ── Audit 2026-03-29: Fail-Closed Startup Reconciliation ──

@pytest.mark.asyncio
async def test_reconcile_aborts_on_fetch_positions_failure():
    """Reconciliation must abort startup when fetch_positions() fails."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[])
    mock_exchange.fetch_positions = AsyncMock(side_effect=Exception("API timeout"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.exchange.notify", new_callable=AsyncMock):
            with pytest.raises(RuntimeError, match="Position reconciliation failed"):
                await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        config.DRY_RUN = orig_dry


@pytest.mark.asyncio
async def test_reconcile_aborts_on_fetch_open_orders_failure():
    """Reconciliation must abort startup when fetch_open_orders() fails."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(side_effect=Exception("connection refused"))
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.exchange.notify", new_callable=AsyncMock):
            with pytest.raises(RuntimeError, match="Could not fetch open orders"):
                await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    # Must abort before ever reaching fetch_positions
    assert mock_exchange.fetch_positions.call_count == 0


@pytest.mark.asyncio
async def test_reconcile_succeeds_when_both_fetches_work():
    """Regression guard: reconciliation completes without error on happy path."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[])
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.exchange.notify", new_callable=AsyncMock), \
             patch("live.exchange.save_state"):
            await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    # No exception raised — success


@pytest.mark.asyncio
async def test_reconcile_skips_in_dry_run():
    """DRY_RUN mode must skip reconciliation entirely."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock()
    mock_exchange.fetch_positions = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    orig_dry = config.DRY_RUN
    config.DRY_RUN = True
    try:
        await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    mock_exchange.fetch_open_orders.assert_not_awaited()
    mock_exchange.fetch_positions.assert_not_awaited()


# ── Bug Fix: cancel_order failures must abort startup ──

@pytest.mark.asyncio
async def test_reconcile_aborts_when_cancel_order_fails_twice():
    """If cancel_order fails on both attempts, startup must abort with RuntimeError."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[
        {"id": "order1", "symbol": "BTC/USDT"},
        {"id": "order2", "symbol": "SOL/USDT"},
    ])
    mock_exchange.cancel_order = AsyncMock(side_effect=Exception("exchange error"))
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.exchange.notify", new_callable=AsyncMock), \
             patch("asyncio.sleep", new_callable=AsyncMock), \
             pytest.raises(RuntimeError, match="Could not cancel orphaned orders"):
            await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    # Both orders attempted twice (initial + retry)
    assert mock_exchange.cancel_order.call_count == 4


@pytest.mark.asyncio
async def test_reconcile_retries_failed_cancel_and_succeeds():
    """cancel_order fails first time but succeeds on retry — no abort."""
    call_count = {"n": 0}
    async def cancel_side_effect(oid, sym):
        call_count["n"] += 1
        if call_count["n"] <= 2:  # first 2 calls fail (initial attempts)
            raise Exception("transient error")

    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[
        {"id": "order1", "symbol": "BTC/USDT"},
        {"id": "order2", "symbol": "SOL/USDT"},
    ])
    mock_exchange.cancel_order = AsyncMock(side_effect=cancel_side_effect)
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.exchange.notify", new_callable=AsyncMock), \
             patch("live.exchange.save_state"), \
             patch("asyncio.sleep", new_callable=AsyncMock):
            await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert mock_exchange.cancel_order.call_count == 4


@pytest.mark.asyncio
async def test_reconcile_mixed_cancel_success_and_failure():
    """One order cancels OK, another fails both times — abort mentions only failed one."""
    async def cancel_side_effect(oid, sym):
        if oid == "order2":
            raise Exception("persistent error")

    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[
        {"id": "order1", "symbol": "BTC/USDT"},
        {"id": "order2", "symbol": "SOL/USDT"},
    ])
    mock_exchange.cancel_order = AsyncMock(side_effect=cancel_side_effect)
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    state = {"positions": {}, "equity": 10000.0}

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.exchange.notify", new_callable=AsyncMock), \
             patch("asyncio.sleep", new_callable=AsyncMock), \
             pytest.raises(RuntimeError, match="order2"):
            await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        config.DRY_RUN = orig_dry


# ── Bug Fix: ghost reconciliation uses per-position entry_fee ──

@pytest.mark.asyncio
async def test_ghost_reconcile_uses_position_entry_fee():
    """Ghost P&L must use position's entry_fee instead of config.FEE_ENTRY."""
    entry_price = 100.0
    exit_price = 105.0

    state = {
        "positions": {
            "BTC/USDT": {
                "entry_price": entry_price, "direction": 1,
                "qty": 0.1, "bet_amt": 1000.0,
                "entry_time": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
                "entry_funding_rate": 0.0001, "funding_rates": [0.0001],
                "sl_price": 95.0, "tp_price": 110.0, "entry_atr": 2.5,
                "entry_prob": 0.6, "entry_vol_regime": 0.5,
                "entry_fee": config.FEE_TAKER,
            }
        },
        "equity": 10000.0, "peak_equity": 10000.0,
        "recent_trade_returns": [],
    }

    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[])
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    mock_exchange.fetch_my_trades = AsyncMock(return_value=[
        {"price": exit_price, "amount": 0.1}
    ])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.exchange.log_trade"), \
             patch("live.exchange.notify", new_callable=AsyncMock), \
             patch("live.exchange.save_state"):
            await live_bot.reconcile_exchange_positions(state, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    gross_r = (exit_price / entry_price) - 1.0
    expected_net_r = gross_r - (config.FEE_TAKER + config.FEE_EXIT)
    # Also subtract funding cost (same as production code)
    from live.exchange import _compute_bars_held
    bars_held = _compute_bars_held(state["positions"].get("BTC/USDT", {"entry_time": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()}))
    if bars_held > 0:
        n_settlements = (bars_held * config.BAR_MINUTES) / 480.0
        expected_net_r -= n_settlements * 0.0001  # avg funding
    expected_pnl = 1000.0 * expected_net_r
    # Tight tolerance: difference between FEE_MAKER and FEE_TAKER on 1000 = 0.30
    assert abs(state["equity"] - (10000.0 + expected_pnl)) < 0.1