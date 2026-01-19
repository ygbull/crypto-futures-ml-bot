"""Structural invariant tests using inspect.getsource to verify code patterns."""
import inspect
import pytest
from unittest.mock import MagicMock

import config
import live_bot


# ── FINDING-002: Monitoring AUC log uses config threshold ──


def test_monitoring_auc_log_uses_config_threshold():
    """Per-symbol AUC monitoring log must use config.AUC_HALT_THRESHOLD, not hardcoded 0.52."""
    src = inspect.getsource(live_bot.main)
    # Find the monitoring log loop (sym_aucs iteration with info["auc"])
    for line in src.split("\n"):
        if 'info["auc"]' in line and "<" in line and "info[" in line:
            assert "config.AUC_HALT_THRESHOLD" in line, (
                f"Monitoring AUC log uses hardcoded threshold instead of "
                f"config.AUC_HALT_THRESHOLD: {line.strip()}"
            )
            break


# ── FINDING-000: enforce_exchange_config ordering ──


def test_enforce_exchange_config_in_main_before_reconcile():
    """enforce_exchange_config must appear after exec_ creation and before reconcile."""
    src = inspect.getsource(live_bot.main)
    exec_pos = src.find("AsyncExecutor")
    enforce_pos = src.find("enforce_exchange_config")
    reconcile_pos = src.find("reconcile_exchange_positions")
    assert enforce_pos > exec_pos, "enforce_exchange_config must come after AsyncExecutor creation"
    assert enforce_pos < reconcile_pos, "enforce_exchange_config must come before reconcile_exchange_positions"


# ── Bug 2: WS Timeout `return` Resets Bar Tracker ──

@pytest.mark.asyncio
async def test_ws_timeout_preserves_bar_tracker():
    """WS timeout should continue the loop, not return (which kills bar_tracker)."""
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


# ── Crash recovery structural tests ──


def test_crash_recovery_uses_handle_exit_result():
    """Crash recovery must delegate to _handle_exit_result, not inline P&L logic."""
    source = inspect.getsource(live_bot.main)
    crash_section = source[source.index("Crash recovery"):]
    crash_section = crash_section[:crash_section.index("exit_lock = asyncio")]

    assert "_handle_exit_result" in crash_section, \
        "Crash recovery must call _handle_exit_result for partial/zero/full fill handling"
    # Inline position deletion must NOT appear — only _handle_exit_result deletes
    assert 'del positions[sym]' not in crash_section, \
        "Crash recovery must not inline `del positions[sym]`; deletion handled by _handle_exit_result"


def test_crash_recovery_batch_save_after_loop():
    """Crash recovery must have save_state(state) after the stale-symbols loop
    to persist zero_fill _exit_failures counters across restarts."""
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


# ── Bug Audit 2026-03-28: log_trade Failure (Bug 2) ──

def test_ws_exit_log_trade_wrapped_in_try_except():
    """Bug 2: log_trade must be in try/except (now in shared _handle_exit_result)."""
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


# ── Bug Audit 2026-03-28: bar_tracker Respawn (Bug 4) ──

def test_ws_watcher_seeds_bar_tracker_from_ohlcv():
    """Bug 4: _watch_one_symbol must seed bar_tracker from OHLCV on start."""
    src = inspect.getsource(live_bot._watch_one_symbol)
    assert "fetch_ohlcv" in src, (
        "_watch_one_symbol must fetch OHLCV to seed bar_tracker on respawn"
    )


def test_bar_tracker_seed_converts_ms_to_epoch_seconds():
    """Bug 4: Seeded bar_start must convert ms->s to match line 581 bucketing."""
    src = inspect.getsource(live_bot._watch_one_symbol)
    assert "/ 1000" in src or "// 1000" in src, (
        "bar_tracker seed must convert OHLCV ms timestamp to seconds"
    )


# ── FINDING-003: Ghost lock hold bounded by timeouts ──


def test_check_adl_ghost_api_calls_have_timeouts():
    """All exchange API calls in _check_adl_ghost must use asyncio.wait_for with timeout=5."""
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
    """Discord aiohttp session must have a bounded total timeout.
    Timeout matters for all notify() callers (bot.py, process.py), not just
    _check_adl_ghost which no longer calls notify directly."""
    src = inspect.getsource(live_bot._get_discord_session)
    assert "ClientTimeout" in src or "timeout" in src.lower(), (
        "_get_discord_session must configure ClientTimeout to bound notify hold time"
    )


# ── Bug Audit 2026-04-04: notify() must not be inside exit_lock ──


def test_no_notify_inside_exit_lock_ws():
    """No await notify() calls should appear inside async with _exit_lock: blocks
    in _watch_one_symbol. Notify must be sent after the lock is released."""
    source = inspect.getsource(live_bot._watch_one_symbol)
    lines = source.split("\n")
    inside_lock = False
    lock_indent = 0
    for line in lines:
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if "async with _exit_lock:" in line:
            inside_lock = True
            lock_indent = indent
            continue
        if inside_lock:
            # Exited the lock block when indent returns to lock level or less
            if stripped and indent <= lock_indent and not stripped.startswith("#"):
                inside_lock = False
            elif "await notify(" in line:
                pytest.fail(
                    f"Found 'await notify(' inside _exit_lock block in "
                    f"_watch_one_symbol: {stripped}"
                )


def test_no_notify_inside_exit_lock_process():
    """No await notify() calls should appear inside async with exit_lock: blocks
    in process_symbol. Notify must be sent after the lock is released."""
    source = inspect.getsource(live_bot.process_symbol)
    lines = source.split("\n")
    inside_lock = False
    lock_indent = 0
    for line in lines:
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if "async with exit_lock:" in line:
            inside_lock = True
            lock_indent = indent
            continue
        if inside_lock:
            if stripped and indent <= lock_indent and not stripped.startswith("#"):
                inside_lock = False
            elif "await notify(" in line:
                pytest.fail(
                    f"Found 'await notify(' inside exit_lock block in "
                    f"process_symbol: {stripped}"
                )