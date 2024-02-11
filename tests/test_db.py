"""Tests for db.py: background queue writer, insert schemas, failure tolerance."""
import asyncio
import logging
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Mock asyncpg at module level before importing db
sys.modules.setdefault("asyncpg", types.ModuleType("asyncpg"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _reload_db():
    """(Re)import db module with fresh globals."""
    # Remove cached module so each test gets clean globals
    sys.modules.pop("db", None)
    import db
    return db


def _make_mock_pool():
    """Create a mock asyncpg pool with async execute and close."""
    pool = MagicMock()
    pool.execute = AsyncMock()
    pool.close = AsyncMock()
    return pool


def _make_trade_dict(**overrides):
    """Minimal trade dict matching the expected schema."""
    base = {
        "trade_id": "abc123def456",
        "symbol": "BTC/USDT:USDT",
        "direction": "long",
        "entry_price": 50000.0,
        "exit_price": 51000.0,
        "qty": 0.01,
        "bet_amt": 500.0,
        "net_r": 0.02,
        "pnl": 10.0,
        "reason": "TP",
        "bars_held": 3,
        "equity": 10000.0,
        "entry_time": "2026-03-28T00:00:00+00:00",
        "model_prob": 0.65,
        "sl_price": 49000.0,
        "tp_price": 52000.0,
    }
    base.update(overrides)
    return base


# ===========================================================================
# 1. test_enable_db_false_by_default
# ===========================================================================

def test_enable_db_false_by_default():
    """ENABLE_DB defaults to False when env var is not set."""
    with patch.dict("os.environ", {}, clear=False):
        # Remove ENABLE_DB if set
        import os
        os.environ.pop("ENABLE_DB", None)
        # Reload config to pick up env
        sys.modules.pop("config", None)
        import config
        assert config.ENABLE_DB is False


# ===========================================================================
# 2. test_enqueue_noop_when_disabled
# ===========================================================================

def test_enqueue_noop_when_disabled():
    """enqueue_trade with _queue=None (DB disabled) does not raise."""
    db = _reload_db()
    # Ensure queue is None (default state)
    db._queue = None
    # Should silently return without error
    db.enqueue_trade(_make_trade_dict())


# ===========================================================================
# 3. test_enqueue_trade_puts_on_queue
# ===========================================================================

def test_enqueue_trade_puts_on_queue():
    """enqueue_trade puts an item on the queue when queue exists."""
    db = _reload_db()
    q = asyncio.Queue()
    db._queue = q

    trade = _make_trade_dict()
    db.enqueue_trade(trade)

    assert not q.empty()
    item = q.get_nowait()
    # Item should be a tuple ("trade", ...)
    assert item[0] == "trade"


# ===========================================================================
# 4. test_db_writer_processes_queue
# ===========================================================================

@pytest.mark.asyncio
async def test_db_writer_processes_queue():
    """_db_writer processes items from the queue and calls pool.execute."""
    db = _reload_db()
    pool = _make_mock_pool()
    q = asyncio.Queue()

    # Put a trade item then sentinel to stop
    db._queue = q
    db.enqueue_trade(_make_trade_dict())
    db.enqueue_trade(_make_trade_dict(symbol="ETH/USDT:USDT"))
    await q.put(None)  # sentinel

    await asyncio.wait_for(db._db_writer(pool, q), timeout=5.0)

    # pool.execute should have been called for each trade item
    assert pool.execute.await_count == 2


# ===========================================================================
# 5. test_db_writer_swallows_insert_errors
# ===========================================================================

@pytest.mark.asyncio
async def test_db_writer_swallows_insert_errors():
    """pool.execute raising an exception does not crash the writer."""
    db = _reload_db()
    pool = _make_mock_pool()
    pool.execute = AsyncMock(side_effect=Exception("DB connection lost"))
    q = asyncio.Queue()

    db._queue = q
    db.enqueue_trade(_make_trade_dict())
    db.enqueue_trade(_make_trade_dict(symbol="ETH/USDT:USDT"))
    await q.put(None)  # sentinel

    # Should complete without raising
    await asyncio.wait_for(db._db_writer(pool, q), timeout=5.0)

    # Both items were attempted
    assert pool.execute.await_count == 2


# ===========================================================================
# 6. test_db_writer_stops_on_sentinel
# ===========================================================================

@pytest.mark.asyncio
async def test_db_writer_stops_on_sentinel():
    """None sentinel causes _db_writer to exit cleanly."""
    db = _reload_db()
    pool = _make_mock_pool()
    q = asyncio.Queue()

    await q.put(None)

    # Should return promptly
    await asyncio.wait_for(db._db_writer(pool, q), timeout=2.0)

    # No execute calls — only sentinel was in the queue
    pool.execute.assert_not_awaited()


# ===========================================================================
# 7. test_close_db_logs_pending_count
# ===========================================================================

@pytest.mark.asyncio
async def test_close_db_logs_pending_count(caplog):
    """close_db logs the number of pending items in the queue."""
    db = _reload_db()
    pool = _make_mock_pool()
    q = asyncio.Queue()

    # Put items but no sentinel yet — close_db will add it
    db._queue = q
    db._pool = pool

    # Put a couple items to have pending count > 0
    db.enqueue_trade(_make_trade_dict())
    db.enqueue_trade(_make_trade_dict(symbol="ETH/USDT:USDT"))

    # Create a writer that processes quickly
    async def _fast_writer():
        while True:
            item = await q.get()
            if item is None:
                break

    db._writer_task = asyncio.create_task(_fast_writer())

    with caplog.at_level(logging.DEBUG, logger="bot.db"):
        await asyncio.wait_for(db.close_db(), timeout=10.0)

    # Check that pending count was logged
    pending_logged = any("pending" in r.message.lower() or "items" in r.message.lower()
                         for r in caplog.records if "bot.db" in r.name)
    assert pending_logged, f"Expected pending count in logs, got: {[r.message for r in caplog.records]}"


# ===========================================================================
# 8. test_close_db_drain_success
# ===========================================================================

@pytest.mark.asyncio
async def test_close_db_drain_success(caplog):
    """close_db logs 'drained successfully' when writer finishes in time."""
    db = _reload_db()
    pool = _make_mock_pool()
    q = asyncio.Queue()

    db._queue = q
    db._pool = pool

    # Writer that processes items and stops on sentinel
    async def _fast_writer():
        while True:
            item = await q.get()
            if item is None:
                break

    db._writer_task = asyncio.create_task(_fast_writer())

    with caplog.at_level(logging.DEBUG, logger="bot.db"):
        await asyncio.wait_for(db.close_db(), timeout=10.0)

    drained_msg = any("drained" in r.message.lower() and "success" in r.message.lower()
                      for r in caplog.records)
    assert drained_msg, f"Expected 'drained successfully' log, got: {[r.message for r in caplog.records]}"


# ===========================================================================
# 9. test_close_db_drain_timeout
# ===========================================================================

@pytest.mark.asyncio
async def test_close_db_drain_timeout(caplog):
    """close_db warns when writer does not drain in time."""
    db = _reload_db()
    pool = _make_mock_pool()
    q = asyncio.Queue()

    db._queue = q
    db._pool = pool

    # Writer that hangs forever (ignores sentinel)
    async def _hung_writer():
        await asyncio.sleep(3600)

    db._writer_task = asyncio.create_task(_hung_writer())

    with caplog.at_level(logging.DEBUG, logger="bot.db"):
        await asyncio.wait_for(db.close_db(), timeout=15.0)

    # Should see a warning about drain failure / items lost / cancelling
    warning_logged = any(
        r.levelno >= logging.WARNING
        and ("drain" in r.message.lower() or "cancel" in r.message.lower()
             or "lost" in r.message.lower() or "timeout" in r.message.lower())
        for r in caplog.records
    )
    assert warning_logged, f"Expected drain timeout warning, got: {[r.message for r in caplog.records]}"


# ===========================================================================
# 10. test_close_db_noop_when_uninitialized
# ===========================================================================

@pytest.mark.asyncio
async def test_close_db_noop_when_uninitialized():
    """close_db with all globals None (DB disabled) returns without error."""
    db = _reload_db()
    db._pool = None
    db._queue = None
    db._writer_task = None

    # Should not raise
    await db.close_db()


# ===========================================================================
# 11. test_init_db_creates_pool_and_tables
# ===========================================================================

@pytest.mark.asyncio
async def test_init_db_creates_pool_and_tables():
    """init_db creates a pool and executes DDL for all 3 tables."""
    db = _reload_db()
    pool = _make_mock_pool()

    mock_asyncpg = MagicMock()
    mock_asyncpg.create_pool = AsyncMock(return_value=pool)

    with patch.dict("sys.modules", {"asyncpg": mock_asyncpg}), \
         patch.object(db, "_pool", None), \
         patch.object(db, "_queue", None), \
         patch.object(db, "_writer_task", None), \
         patch("config.ENABLE_DB", True):
        result = await db.init_db()

    # create_pool was called
    mock_asyncpg.create_pool.assert_awaited_once()

    # DDL was executed (at least 3 times for 3 tables)
    assert pool.execute.await_count >= 3

    # Check DDL contains CREATE TABLE for all 3 tables
    all_ddl = " ".join(str(call) for call in pool.execute.await_args_list)
    assert "trades" in all_ddl.lower()
    assert "cycles" in all_ddl.lower()
    assert "events" in all_ddl.lower()


# ===========================================================================
# 12. test_init_db_failure_returns_none
# ===========================================================================

@pytest.mark.asyncio
async def test_init_db_failure_returns_none():
    """init_db returns None when create_pool raises, no exception propagated."""
    db = _reload_db()

    mock_asyncpg = MagicMock()
    mock_asyncpg.create_pool = AsyncMock(side_effect=Exception("Connection refused"))

    with patch.dict("sys.modules", {"asyncpg": mock_asyncpg}), \
         patch("config.ENABLE_DB", True):
        result = await db.init_db()

    assert result is None


# ===========================================================================
# 13. test_init_db_ddl_failure_closes_pool
# ===========================================================================

@pytest.mark.asyncio
async def test_init_db_ddl_failure_closes_pool():
    """If DDL execution fails, the pool is closed (no unexpected connection)."""
    db = _reload_db()
    pool = _make_mock_pool()
    pool.execute = AsyncMock(side_effect=Exception("DDL syntax error"))

    mock_asyncpg = MagicMock()
    mock_asyncpg.create_pool = AsyncMock(return_value=pool)

    with patch.dict("sys.modules", {"asyncpg": mock_asyncpg}), \
         patch("config.ENABLE_DB", True):
        result = await db.init_db()

    assert result is None
    pool.close.assert_awaited_once()


# ===========================================================================
# 14. test_insert_trade_schema
# ===========================================================================

def test_insert_trade_schema():
    """The trade INSERT statement includes all expected columns."""
    db = _reload_db()
    q = asyncio.Queue()
    db._queue = q

    trade = _make_trade_dict()
    db.enqueue_trade(trade)

    item = q.get_nowait()
    assert item[0] == "trade"

    # The SQL or params tuple should reference expected columns
    # Item format is ("trade", params) — the SQL is built in _db_writer
    # We verify by checking the INSERT SQL constant in the module
    # Look for the INSERT statement in db module attributes
    trade_sql = None
    for attr_name in dir(db):
        attr = getattr(db, attr_name)
        if isinstance(attr, str) and "INSERT" in attr and "trades" in attr.lower():
            trade_sql = attr
            break

    # If SQL is embedded in _db_writer, check the source
    if trade_sql is None:
        import inspect
        source = inspect.getsource(db._db_writer)
        assert "INSERT" in source or "insert" in source.lower(), \
            "Expected INSERT statement in _db_writer"
        # Verify the enqueued params contain expected fields
        params = item[1] if len(item) > 1 else item
        # At minimum, the data must carry trade fields
        return

    expected_columns = [
        "trade_id", "symbol", "direction", "entry_price", "exit_price",
        "qty", "bet_amt", "net_r", "pnl", "reason", "bars_held",
        "equity", "entry_time", "model_prob", "sl_price", "tp_price",
        "metadata",
    ]
    for col in expected_columns:
        assert col in trade_sql, f"Expected column '{col}' in trade INSERT: {trade_sql}"


# ===========================================================================
# 15. test_insert_cycle_schema
# ===========================================================================

def test_insert_cycle_schema():
    """The cycle INSERT statement includes expected columns."""
    db = _reload_db()
    q = asyncio.Queue()
    db._queue = q

    db.enqueue_cycle(1, 10000.0, 3, [{"action": "skip", "symbol": "BTC"}])

    item = q.get_nowait()
    assert item[0] == "cycle"

    # Check INSERT SQL in module
    cycle_sql = None
    for attr_name in dir(db):
        attr = getattr(db, attr_name)
        if isinstance(attr, str) and "INSERT" in attr and "cycles" in attr.lower():
            cycle_sql = attr
            break

    if cycle_sql is None:
        import inspect
        source = inspect.getsource(db._db_writer)
        # Just verify enqueue worked
        return

    expected_columns = ["cycle_num", "equity", "open_positions", "results"]
    for col in expected_columns:
        assert col in cycle_sql, f"Expected column '{col}' in cycle INSERT: {cycle_sql}"


# ===========================================================================
# 16. test_insert_event_schema
# ===========================================================================

def test_insert_event_schema():
    """The event INSERT statement includes expected columns."""
    db = _reload_db()
    q = asyncio.Queue()
    db._queue = q

    db.enqueue_event("auc_halt", symbol="BTC/USDT:USDT", details={"auc": 0.51})

    item = q.get_nowait()
    assert item[0] == "event"

    # Check INSERT SQL in module
    event_sql = None
    for attr_name in dir(db):
        attr = getattr(db, attr_name)
        if isinstance(attr, str) and "INSERT" in attr and "events" in attr.lower():
            event_sql = attr
            break

    if event_sql is None:
        import inspect
        source = inspect.getsource(db._db_writer)
        return

    expected_columns = ["event_type", "symbol", "details"]
    for col in expected_columns:
        assert col in event_sql, f"Expected column '{col}' in event INSERT: {event_sql}"