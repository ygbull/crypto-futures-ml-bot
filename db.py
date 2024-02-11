"""PostgreSQL integration: background queue writer for trade/cycle/event inserts."""
import asyncio
import json
import logging
from datetime import datetime, timezone

import config

logger = logging.getLogger("bot.db")

_pool = None
_queue: asyncio.Queue | None = None
_writer_task: asyncio.Task | None = None

# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------
_TRADES_DDL = """
CREATE TABLE IF NOT EXISTS trades (
    id SERIAL PRIMARY KEY,
    trade_id TEXT,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry_price DOUBLE PRECISION,
    exit_price DOUBLE PRECISION,
    qty DOUBLE PRECISION,
    bet_amt DOUBLE PRECISION,
    net_r DOUBLE PRECISION,
    pnl DOUBLE PRECISION,
    reason TEXT,
    bars_held INTEGER,
    equity DOUBLE PRECISION,
    entry_time TIMESTAMPTZ,
    exit_time TIMESTAMPTZ DEFAULT NOW(),
    model_prob DOUBLE PRECISION,
    sl_price DOUBLE PRECISION,
    tp_price DOUBLE PRECISION,
    metadata JSONB,
    ts TIMESTAMPTZ DEFAULT NOW()
);"""

_CYCLES_DDL = """
CREATE TABLE IF NOT EXISTS cycles (
    id SERIAL PRIMARY KEY,
    cycle_num INTEGER NOT NULL,
    equity DOUBLE PRECISION,
    open_positions INTEGER,
    results JSONB,
    ts TIMESTAMPTZ DEFAULT NOW()
);"""

_EVENTS_DDL = """
CREATE TABLE IF NOT EXISTS events (
    id SERIAL PRIMARY KEY,
    event_type TEXT NOT NULL,
    symbol TEXT,
    details JSONB,
    ts TIMESTAMPTZ DEFAULT NOW()
);"""

# Core fields extracted from trade dict into dedicated columns
_CORE_FIELDS = {
    "trade_id", "symbol", "direction", "entry_price", "exit_price",
    "qty", "bet_amt", "net_r", "pnl", "reason", "bars_held", "equity",
    "entry_time", "model_prob", "sl_price", "tp_price",
}

# ---------------------------------------------------------------------------
# SQL templates
# ---------------------------------------------------------------------------
_INSERT_TRADE = """
INSERT INTO trades (trade_id, symbol, direction, entry_price, exit_price,
    qty, bet_amt, net_r, pnl, reason, bars_held, equity, entry_time,
    model_prob, sl_price, tp_price, metadata)
VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17);"""

_INSERT_CYCLE = """
INSERT INTO cycles (cycle_num, equity, open_positions, results)
VALUES ($1, $2, $3, $4);"""

_INSERT_EVENT = """
INSERT INTO events (event_type, symbol, details)
VALUES ($1, $2, $3);"""


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

def _parse_ts(val):
    """Parse an ISO timestamp string to datetime, or return None."""
    if not val:
        return None
    try:
        return datetime.fromisoformat(val)
    except (ValueError, TypeError):
        return None


async def init_db():
    """Create connection pool, run DDL, and start background writer.

    Uses local variables; globals are assigned only after ALL steps succeed.
    On failure, closes the local pool if it was created. Returns pool or None.
    """
    global _pool, _queue, _writer_task

    if not config.ENABLE_DB:
        logger.info("DB disabled (ENABLE_DB=false)")
        return None

    import asyncpg

    pool = None
    try:
        pool = await asyncpg.create_pool(
            host=config.DB_HOST, port=config.DB_PORT,
            database=config.DB_NAME, user=config.DB_USER,
            password=config.DB_PASSWORD, min_size=1, max_size=3,
        )
        await pool.execute(_TRADES_DDL)
        await pool.execute(_CYCLES_DDL)
        await pool.execute(_EVENTS_DDL)

        queue = asyncio.Queue(maxsize=500)
        task = asyncio.create_task(_db_writer(pool, queue))

        # Assign globals only after full success
        _pool, _queue, _writer_task = pool, queue, task
        logger.info("DB initialised (host=%s, db=%s)", config.DB_HOST, config.DB_NAME)
        return pool
    except Exception as e:
        logger.error("DB init failed: %s (continuing without DB)", e)
        if pool is not None:
            await pool.close()
        return None


async def close_db():
    """Graceful shutdown: sentinel, drain, close pool."""
    global _pool, _queue, _writer_task

    if _queue is not None:
        logger.info("DB shutdown: %d items pending", _queue.qsize())
        try:
            await asyncio.wait_for(_queue.put(None), timeout=2)
        except (asyncio.TimeoutError, Exception):
            logger.warning("DB: sentinel timeout, cancelling writer")

    if _writer_task is not None and not _writer_task.done():
        try:
            await asyncio.wait_for(_writer_task, timeout=5)
            logger.info("DB writer drained successfully")
        except (asyncio.TimeoutError, Exception):
            logger.warning("DB writer did not drain, %d items lost", _queue.qsize() if _queue else 0)
            _writer_task.cancel()

    if _pool is not None:
        await _pool.close()

    _pool, _queue, _writer_task = None, None, None


# ---------------------------------------------------------------------------
# Background writer
# ---------------------------------------------------------------------------

async def _db_writer(pool, queue):
    """Drain queue and execute INSERTs. None sentinel = shutdown."""
    while True:
        item = await queue.get()
        if item is None:
            break
        kind, params = item
        try:
            if kind == "trade":
                await pool.execute(_INSERT_TRADE, *params)
            elif kind == "cycle":
                await pool.execute(_INSERT_CYCLE, *params)
            elif kind == "event":
                await pool.execute(_INSERT_EVENT, *params)
        except Exception as e:
            logger.warning("DB write failed (%s): %s", kind, e)


# ---------------------------------------------------------------------------
# Enqueue helpers (non-blocking, O(1))
# ---------------------------------------------------------------------------

def enqueue_trade(trade: dict):
    """Enqueue a trade INSERT. Non-blocking; drops on queue full."""
    if _queue is None:
        return
    entry_time = _parse_ts(trade.get("entry_time", ""))
    metadata = {k: v for k, v in trade.items() if k not in _CORE_FIELDS}
    params = (
        trade.get("trade_id", ""),
        trade.get("symbol", ""),
        trade.get("direction", ""),
        trade.get("entry_price"),
        trade.get("exit_price"),
        trade.get("qty"),
        trade.get("bet_amt"),
        trade.get("net_r"),
        trade.get("pnl"),
        trade.get("reason", ""),
        trade.get("bars_held"),
        trade.get("equity"),
        entry_time,
        trade.get("model_prob"),
        trade.get("sl_price"),
        trade.get("tp_price"),
        json.dumps(metadata, default=str),
    )
    try:
        _queue.put_nowait(("trade", params))
    except asyncio.QueueFull:
        logger.warning("DB queue full, dropping trade for %s", trade.get("symbol"))


def enqueue_cycle(cycle_num, equity, open_positions, results):
    """Enqueue a cycle summary INSERT. Non-blocking."""
    if _queue is None:
        return
    params = (cycle_num, equity, open_positions, json.dumps(results, default=str))
    try:
        _queue.put_nowait(("cycle", params))
    except asyncio.QueueFull:
        logger.warning("DB queue full, dropping cycle %d", cycle_num)


def enqueue_event(event_type, symbol=None, details=None):
    """Enqueue an event INSERT. Non-blocking."""
    if _queue is None:
        return
    params = (event_type, symbol, json.dumps(details or {}, default=str))
    try:
        _queue.put_nowait(("event", params))
    except asyncio.QueueFull:
        logger.warning("DB queue full, dropping event %s", event_type)