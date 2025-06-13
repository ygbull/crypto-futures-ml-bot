"""Tests for save_state / load_state real filesystem I/O (live/infra.py)."""
import json
import os
import pytest
from datetime import datetime, timezone
from unittest.mock import patch

import config


# ── Helpers ─────────────────────────────────────────────


def _make_state(equity=10000.0):
    return {
        "equity": equity,
        "peak_equity": equity,
        "positions": {
            "BTC/USDT": {
                "entry_price": 50000.0, "direction": 1, "qty": 0.01,
                "sl_price": 48750.0, "tp_price": 51500.0,
                "entry_atr": 500.0, "bet_amt": 500.0,
                "trade_id": "abc123def456",
                "entry_time": "2026-03-30T10:00:00+00:00",
                "funding_rates": [0.0001, 0.0002],
            }
        },
        "cooldowns": {"ETH/USDT": "2026-03-30T12:00:00+00:00"},
        "recent_trade_returns": [0.01, -0.005, 0.02],
        "daily_returns": [0.003],
        "last_equity_date": "2026-03-30",
        "prev_day_equity": 9950.0,
    }


# ── Tests ───────────────────────────────────────────────


def test_roundtrip_save_load(tmp_path):
    """Save state → load → identical dict."""
    state_file = str(tmp_path / "bot_state.json")
    with patch("live.infra.STATE_FILE", state_file), \
         patch("live.infra.config.LOG_DIR", str(tmp_path)):
        from live.infra import save_state, load_state
        original = _make_state()
        save_state(original)
        loaded = load_state()

    assert loaded["equity"] == original["equity"]
    assert loaded["positions"]["BTC/USDT"]["entry_price"] == 50000.0
    assert loaded["positions"]["BTC/USDT"]["trade_id"] == "abc123def456"
    assert loaded["cooldowns"]["ETH/USDT"] == "2026-03-30T12:00:00+00:00"
    assert loaded["recent_trade_returns"] == [0.01, -0.005, 0.02]


def test_atomic_no_tmp_remains(tmp_path):
    """After save, no .tmp file should remain — os.replace removes it."""
    state_file = str(tmp_path / "bot_state.json")
    with patch("live.infra.STATE_FILE", state_file), \
         patch("live.infra.config.LOG_DIR", str(tmp_path)):
        from live.infra import save_state
        save_state(_make_state())

    assert os.path.isfile(state_file), "Final state file should exist"
    assert not os.path.isfile(state_file + ".tmp"), ".tmp file should not remain"


def test_load_nonexistent_returns_default(tmp_path):
    """Missing state file → returns default state with default equity."""
    state_file = str(tmp_path / "nonexistent.json")
    with patch("live.infra.STATE_FILE", state_file):
        from live.infra import load_state
        state = load_state()

    assert "equity" in state
    assert state["equity"] == config.TRADE_AMOUNT_USDT * 20
    assert state["positions"] == {}


def test_load_corrupt_json_returns_default(tmp_path):
    """Invalid JSON → returns default state, no crash."""
    state_file = str(tmp_path / "bot_state.json")
    with open(state_file, "w") as f:
        f.write("{invalid json content!!!")

    with patch("live.infra.STATE_FILE", state_file):
        from live.infra import load_state
        state = load_state()

    assert state["positions"] == {}
    assert state["equity"] == config.TRADE_AMOUNT_USDT * 20


def test_load_empty_file_returns_default(tmp_path):
    """Empty file → returns default state."""
    state_file = str(tmp_path / "bot_state.json")
    with open(state_file, "w") as f:
        f.write("")

    with patch("live.infra.STATE_FILE", state_file):
        from live.infra import load_state
        state = load_state()

    assert state["positions"] == {}
    assert state["equity"] == config.TRADE_AMOUNT_USDT * 20


def test_save_overwrites_existing(tmp_path):
    """Save A → save B → load returns B."""
    state_file = str(tmp_path / "bot_state.json")
    with patch("live.infra.STATE_FILE", state_file), \
         patch("live.infra.config.LOG_DIR", str(tmp_path)):
        from live.infra import save_state, load_state

        state_a = _make_state(equity=5000.0)
        save_state(state_a)

        state_b = _make_state(equity=15000.0)
        save_state(state_b)

        loaded = load_state()

    assert loaded["equity"] == 15000.0


def test_save_creates_directory(tmp_path):
    """LOG_DIR doesn't exist yet → save_state creates it and succeeds."""
    new_dir = str(tmp_path / "new_logs_dir")
    state_file = os.path.join(new_dir, "bot_state.json")

    assert not os.path.isdir(new_dir)

    with patch("live.infra.STATE_FILE", state_file), \
         patch("live.infra.config.LOG_DIR", new_dir):
        from live.infra import save_state
        save_state(_make_state())

    assert os.path.isdir(new_dir)
    assert os.path.isfile(state_file)


def test_datetime_serialization(tmp_path):
    """State containing datetime objects → serialized via default=str without crash."""
    state_file = str(tmp_path / "bot_state.json")
    with patch("live.infra.STATE_FILE", state_file), \
         patch("live.infra.config.LOG_DIR", str(tmp_path)):
        from live.infra import save_state, load_state

        state = _make_state()
        state["cooldowns"]["SOL/USDT"] = datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)
        save_state(state)

        loaded = load_state()

    # datetime serialized as string — should load back as string, not crash
    assert "2026-04-01" in loaded["cooldowns"]["SOL/USDT"]