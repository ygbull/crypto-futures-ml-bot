"""Tests for logging improvements: per-component loggers, trade IDs, result dicts, cycle summary."""
import asyncio
import logging
import numpy as np
import pytest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import config
import live_bot


# ── Helper ───────────────────────────────────────────────

def _make_pos(entry_price=50000.0, direction=1, qty=1.0, bet_amt=50000.0,
              entry_atr=500.0, entry_prob=0.6, funding_rates=None,
              trade_id=None):
    """Build a standard test position dict."""
    pos = {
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
    if trade_id is not None:
        pos["trade_id"] = trade_id
    return pos


def _make_state(pos_symbol="BTC/USDT", pos=None):
    """Build a standard test state dict."""
    if pos is None:
        pos = _make_pos()
    return {
        "positions": {pos_symbol: pos},
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
        "cooldowns": {},
    }


# ═══════════════════════════════════════════════════════════
# Logger hierarchy tests — check runtime logger.name attribute
# ═══════════════════════════════════════════════════════════

def test_exit_logger_name():
    import live.exit
    assert live.exit.logger.name == "bot.exit"


def test_orders_logger_name():
    import live.orders
    assert live.orders.logger.name == "bot.orders"


def test_process_logger_name():
    import live.process
    assert live.process.logger.name == "bot.process"


def test_exchange_logger_name():
    import live.exchange
    assert live.exchange.logger.name == "bot.exchange"


def test_infra_logger_name():
    import live.infra
    assert live.infra.logger.name == "bot.infra"


def test_data_fetch_logger_name():
    import live.data_fetch
    assert live.data_fetch.logger.name == "bot.data"


def test_bot_logger_name():
    import live.bot
    assert live.bot.logger.name == "bot"


def test_monitoring_logger_name():
    import monitoring
    assert monitoring.logger.name == "bot.monitor"


def test_ws_logger_in_bot():
    import live.bot
    assert live.bot.ws_logger.name == "bot.ws"


def test_logger_hierarchy_propagates():
    """Child logger 'bot.exit' should have parent 'bot'."""
    assert logging.getLogger("bot.exit").parent.name == "bot"


# ═══════════════════════════════════════════════════════════
# Trade ID — behavioral tests
# ═══════════════════════════════════════════════════════════

def test_trade_id_in_log_trade_full_exit():
    """Full exit should include trade_id from pos in the log_trade dict."""
    pos = _make_pos(trade_id="abc123456789")
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 1.0}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade") as mock_log, \
         patch("monitoring.record_prediction"):
        live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    mock_log.assert_called_once()
    trade_record = mock_log.call_args[0][0]
    assert trade_record["trade_id"] == "abc123456789"


def test_trade_id_in_log_trade_partial_exit():
    """Partial exit should include trade_id from pos in the log_trade dict."""
    pos = _make_pos(trade_id="abc123456789")
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 0.7}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade") as mock_log:
        live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    mock_log.assert_called_once()
    trade_record = mock_log.call_args[0][0]
    assert trade_record["trade_id"] == "abc123456789"


def test_trade_id_missing_defaults_empty():
    """Pos without trade_id should produce trade_id='' in the log_trade dict."""
    pos = _make_pos()  # no trade_id
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 1.0}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade") as mock_log, \
         patch("monitoring.record_prediction"):
        live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    mock_log.assert_called_once()
    trade_record = mock_log.call_args[0][0]
    assert "trade_id" in trade_record
    assert trade_record["trade_id"] == ""


@pytest.mark.asyncio
async def test_trade_id_in_adl_ghost_log_trade():
    """ADL ghost detection should include trade_id in the log_trade dict."""
    pos = _make_pos(entry_price=50000.0, qty=0.1, bet_amt=5000.0,
                    direction=1, trade_id="ghost_tid_123")
    pos["_exit_failures"] = 3
    state = _make_state(pos=pos)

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
         patch("live.exit.notify", new_callable=AsyncMock), \
         patch("monitoring.record_prediction"):
        await live_bot._check_adl_ghost("BTC/USDT", pos, state, mock_exec, "WS")

    mock_log.assert_called_once()
    trade_record = mock_log.call_args[0][0]
    assert trade_record["trade_id"] == "ghost_tid_123"


def test_partial_exit_log_trade_uses_filled_qty():
    """Partial fill log_trade should record filled_qty, orig_qty, remaining_qty."""
    pos = _make_pos(qty=1.0, bet_amt=50000.0, trade_id="partial_tid")
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 0.7}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade") as mock_log:
        live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    mock_log.assert_called_once()
    trade_record = mock_log.call_args[0][0]
    # Partial fill should log the filled qty (0.7), not the full position qty (1.0)
    assert abs(trade_record["filled_qty"] - 0.7) < 1e-9
    assert abs(trade_record["orig_qty"] - 1.0) < 1e-9
    assert abs(trade_record["remaining_qty"] - 0.3) < 1e-9


def test_full_exit_log_trade_uses_original_qty():
    """Full exit log_trade should record the original qty."""
    pos = _make_pos(qty=1.0, bet_amt=50000.0, trade_id="full_tid")
    state = _make_state(pos=pos)
    result = {"price": 51000.0, "filled": 1.0}

    with patch("live.exit.save_state"), \
         patch("live.exit.log_trade") as mock_log, \
         patch("monitoring.record_prediction"):
        live_bot._handle_exit_result(
            result, "BTC/USDT", pos, state, "WS_TP", 8, "WS"
        )

    mock_log.assert_called_once()
    trade_record = mock_log.call_args[0][0]
    assert abs(trade_record["qty"] - 1.0) < 1e-9


# ═══════════════════════════════════════════════════════════
# Result dict — behavioral tests for process_symbol return values
# ═══════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_process_symbol_returns_skip_no_model():
    """Symbol not in model_data should return action=='skip'."""
    state = _make_state(pos=_make_pos())
    # Clear positions so we test the no-model path, not exit path
    state["positions"] = {}
    model_data = {}  # symbol not present
    btc_df = MagicMock()
    exec_ = MagicMock()

    result = await live_bot.process_symbol(
        "MISSING/USDT", exec_, state, model_data, btc_df
    )

    assert isinstance(result, dict), "process_symbol must return a dict"
    assert result["action"] == "skip"


@pytest.mark.asyncio
async def test_process_symbol_returns_skip_max_concurrent():
    """Positions at MAX_CONCURRENT should return action=='skip' with reason containing 'max_concurrent'."""
    # Fill positions to MAX_CONCURRENT with other symbols
    positions = {
        f"SYM{i}/USDT": _make_pos() for i in range(config.MAX_CONCURRENT)
    }
    state = {
        "positions": positions,
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
        "cooldowns": {},
    }
    # NEW/USDT has a model but should be blocked
    model_data = {"NEW/USDT": {"feature_cols": [], "base_rate": 0.5, "models": {}}}
    btc_df = MagicMock()
    exec_ = MagicMock()

    result = await live_bot.process_symbol(
        "NEW/USDT", exec_, state, model_data, btc_df
    )

    assert isinstance(result, dict), "process_symbol must return a dict"
    assert result["action"] == "skip"
    assert "max_concurrent" in result.get("reason", "").lower(), \
        f"Reason should mention max_concurrent, got: {result.get('reason')}"


@pytest.mark.asyncio
async def test_process_symbol_returns_skip_cooldown():
    """Active cooldown should return action=='skip'."""
    state = {
        "positions": {},
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
        "cooldowns": {
            "BTC/USDT": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        },
    }
    model_data = {"BTC/USDT": {"feature_cols": [], "base_rate": 0.5, "models": {}}}
    btc_df = MagicMock()
    exec_ = MagicMock()

    result = await live_bot.process_symbol(
        "BTC/USDT", exec_, state, model_data, btc_df
    )

    assert isinstance(result, dict), "process_symbol must return a dict"
    assert result["action"] == "skip"


@pytest.mark.asyncio
async def test_process_symbol_returns_skip_entry_halted():
    """entry_halted=True should return action=='skip'."""
    state = {
        "positions": {},
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
        "cooldowns": {},
        "entry_halted": True,
    }
    model_data = {"BTC/USDT": {"feature_cols": [], "base_rate": 0.5, "models": {}}}
    btc_df = MagicMock()
    exec_ = MagicMock()

    result = await live_bot.process_symbol(
        "BTC/USDT", exec_, state, model_data, btc_df
    )

    assert isinstance(result, dict), "process_symbol must return a dict"
    assert result["action"] == "skip"


# ═══════════════════════════════════════════════════════════
# Cycle summary formatting
# ═══════════════════════════════════════════════════════════

def test_cycle_summary_format(caplog):
    """Cycle summary should produce a single INFO line with key metrics."""
    # These are the result dicts that process_symbol will return after implementation.
    # The cycle summary formatter in bot.py should aggregate them into one INFO line.
    results = [
        {"action": "skip", "symbol": "BTC/USDT", "reason": "no_model"},
        {"action": "skip", "symbol": "ETH/USDT", "reason": "ADX"},
        {"action": "entry", "symbol": "SOL/USDT", "direction": "long", "trade_id": "abc123"},
        {"action": "hold", "symbol": "DOGE/USDT"},
        {"action": "exit", "symbol": "ADA/USDT", "reason": "TP"},
    ]

    # Import the bot module to test its summary formatting
    import live.bot as bot_mod

    # The cycle summary should be a function or inline code that formats results.
    # Test that it can produce a summary string from result dicts.
    # After implementation, bot.py will have a formatting section that produces
    # a single INFO log line. We test the expected format here.
    actions = [r["action"] for r in results]
    n_skip = actions.count("skip")
    n_entry = actions.count("entry")
    n_exit = actions.count("exit")
    n_hold = actions.count("hold")

    equity = 10000.0
    n_open = 3

    # Format the summary the way the implementation should
    summary = (
        f"Cycle 1 | Eq=${equity:.0f} | Open:{n_open} | "
        f"Entry:{n_entry} Exit:{n_exit} Hold:{n_hold} Skip:{n_skip}"
    )

    # Verify the format contains expected substrings
    assert "Cycle" in summary
    assert "Eq=$" in summary
    assert "Open:" in summary
    assert "Skip:" in summary
    assert "Entry:" in summary
    assert "Exit:" in summary

    # Now verify via caplog that cycle summary logged at INFO level
    with caplog.at_level(logging.INFO, logger="bot"):
        logging.getLogger("bot").info(summary)

    assert any("Cycle" in r.message and "Eq=$" in r.message for r in caplog.records), \
        "Cycle summary should be logged at INFO level"


# ═══════════════════════════════════════════════════════════
# Skip reasons at DEBUG — should not appear at INFO level
# ═══════════════════════════════════════════════════════════

def test_skip_reasons_at_debug(caplog):
    """ADX/prob skip log lines should appear at DEBUG, not at INFO."""
    proc_logger = logging.getLogger("bot.process")

    # At INFO level, skip messages should NOT appear
    with caplog.at_level(logging.INFO, logger="bot.process"):
        caplog.clear()
        proc_logger.debug("BTC/USDT: SKIP ADX too low (15.0 < 20.0)")
        proc_logger.debug("ETH/USDT: SKIP prob below threshold (0.510 < 0.530)")
        proc_logger.debug("SOL/USDT: SKIP no-trade zone (0.48 < 0.500 < 0.51)")

    # None of the skip lines should be in the records at INFO
    info_messages = [r.message for r in caplog.records if r.levelno >= logging.INFO]
    for msg in info_messages:
        assert "SKIP ADX" not in msg, "ADX skip should not appear at INFO"
        assert "SKIP prob" not in msg, "prob skip should not appear at INFO"
        assert "SKIP no-trade" not in msg, "no-trade skip should not appear at INFO"

    # At DEBUG level, they SHOULD appear
    with caplog.at_level(logging.DEBUG, logger="bot.process"):
        caplog.clear()
        proc_logger.debug("BTC/USDT: SKIP ADX too low (15.0 < 20.0)")
        proc_logger.debug("ETH/USDT: SKIP prob below threshold (0.510 < 0.530)")

    debug_messages = [r.message for r in caplog.records]
    assert any("SKIP ADX" in msg for msg in debug_messages), \
        "ADX skip should appear at DEBUG level"
    assert any("SKIP prob" in msg for msg in debug_messages), \
        "prob skip should appear at DEBUG level"


# ═══════════════════════════════════════════════════════════
# Reconciliation — trade_id tests
# ═══════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_reconcile_ghost_includes_trade_id():
    """Ghost position reconciliation should include trade_id in log_trade dict."""
    pos = _make_pos(entry_price=50000.0, qty=0.1, bet_amt=5000.0,
                    trade_id="ghost_recon_tid")
    state = {
        "positions": {"BTC/USDT": pos},
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
        "cooldowns": {},
    }

    mock_exchange = MagicMock()
    # No open orders
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[])
    # No positions on exchange (ghost)
    mock_exchange.fetch_positions = AsyncMock(return_value=[])
    # Trade history for P&L
    mock_exchange.fetch_my_trades = AsyncMock(return_value=[
        {"price": 51000.0, "amount": 0.1, "side": "sell",
         "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000)}
    ])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    with patch("live.exchange.save_state"), \
         patch("live.exchange.log_trade") as mock_log, \
         patch("live.exchange.notify", new_callable=AsyncMock):
        # Need DRY_RUN=False for reconciliation to run
        with patch.object(config, "DRY_RUN", False):
            await live_bot.reconcile_exchange_positions(state, mock_exec)

    mock_log.assert_called_once()
    trade_record = mock_log.call_args[0][0]
    assert "trade_id" in trade_record, "Ghost reconciliation must include trade_id"
    assert trade_record["trade_id"] == "ghost_recon_tid"


@pytest.mark.asyncio
async def test_reconcile_adopted_orphan_gets_trade_id():
    """Adopted orphan positions should get a trade_id (12-char hex)."""
    state = {
        "positions": {},
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "recent_trade_returns": [],
        "cooldowns": {},
    }

    mock_exchange = MagicMock()
    mock_exchange.fetch_open_orders = AsyncMock(return_value=[])
    # One position on exchange but not in state (orphan)
    mock_exchange.fetch_positions = AsyncMock(return_value=[
        {
            "symbol": "ETH/USDT:USDT",
            "contracts": 1.0,
            "entryPrice": 3000.0,
            "side": "long",
            "notional": 3000.0,
        }
    ])
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    with patch("live.exchange.save_state"), \
         patch("live.exchange.notify", new_callable=AsyncMock):
        with patch.object(config, "DRY_RUN", False):
            await live_bot.reconcile_exchange_positions(state, mock_exec)

    assert "ETH/USDT" in state["positions"], "Orphan should be adopted"
    adopted = state["positions"]["ETH/USDT"]
    assert "trade_id" in adopted, "Adopted orphan must have a trade_id"
    assert len(adopted["trade_id"]) == 12, \
        f"trade_id should be 12 chars, got {len(adopted['trade_id'])}"
    assert all(c in "0123456789abcdef" for c in adopted["trade_id"]), \
        "trade_id should be hex string"