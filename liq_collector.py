"""
24/7 Binance liquidation stream collector.
Connects to wss://fstream.binance.com/ws/!forceOrder@arr, aggregates events
into 15-minute bars, and flushes to cache/{SYMBOL}_liq.csv.

Run standalone:  python liq_collector.py
"""
import asyncio
import json
import logging
import os
import signal
import time
from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd
import websockets

import config
from data import _cache_path, _load_cache, CACHE_DIR
from log_setup import setup_logging

logger = logging.getLogger("liq_collector")

WS_URL = "wss://fstream.binance.com/ws/!forceOrder@arr"
BAR_MS = 15 * 60 * 1000  # 15 minutes in milliseconds
FLUSH_INTERVAL = 60       # seconds between CSV flushes
LARGE_LIQ_THRESHOLD = 100_000  # $100K notional

# Map Binance raw symbols ("BTCUSDT") to config symbols ("BTC/USDT")
_SYMBOL_MAP = {}
for sym in config.SYMBOLS:
    raw = sym.replace("/", "").replace(":USDT", "")
    _SYMBOL_MAP[raw] = sym

CSV_COLUMNS = [
    "timestamp", "total_liq_volume", "long_liq_volume", "short_liq_volume",
    "liq_count", "large_liq_count", "max_single_liq",
]

shutdown_event = asyncio.Event()


def _handle_signal(sig, frame):
    shutdown_event.set()


def _floor_ts(ts_ms: int) -> int:
    """Floor timestamp to 15m boundary."""
    return (ts_ms // BAR_MS) * BAR_MS


def _empty_bar() -> dict:
    return {
        "total_liq_volume": 0.0,
        "long_liq_volume": 0.0,
        "short_liq_volume": 0.0,
        "liq_count": 0,
        "large_liq_count": 0,
        "max_single_liq": 0.0,
    }


class LiqCollector:
    def __init__(self):
        # buffers[symbol][bar_ts] = {aggregated fields}
        self.buffers: dict[str, dict[int, dict]] = defaultdict(lambda: defaultdict(_empty_bar))
        self._last_flush_ts: dict[str, int] = {}

    def _parse_event(self, msg: dict):
        """Parse a forceOrder event and buffer it."""
        o = msg.get("o", {})
        raw_sym = o.get("s", "")
        symbol = _SYMBOL_MAP.get(raw_sym)
        if symbol is None:
            return

        side = o.get("S", "")       # SELL = long liquidated, BUY = short liquidated
        qty = float(o.get("q", 0))
        price = float(o.get("p", 0))
        ts_ms = int(o.get("T", 0))
        notional = qty * price

        bar_ts = _floor_ts(ts_ms)
        bar = self.buffers[symbol][bar_ts]

        bar["total_liq_volume"] += notional
        if side == "SELL":
            bar["long_liq_volume"] += notional
        else:
            bar["short_liq_volume"] += notional
        bar["liq_count"] += 1
        if notional >= LARGE_LIQ_THRESHOLD:
            bar["large_liq_count"] += 1
        if notional > bar["max_single_liq"]:
            bar["max_single_liq"] = notional

    def _flush_completed_bars(self):
        """Write completed bars (not current bar) to CSV files."""
        now_ms = int(time.time() * 1000)
        current_bar = _floor_ts(now_ms)

        for symbol in list(self.buffers.keys()):
            bars = self.buffers[symbol]
            completed = {ts: b for ts, b in bars.items() if ts < current_bar}
            if not completed:
                continue

            # Zero-fill any gaps between last flush and earliest completed bar
            last_flush = self._last_flush_ts.get(symbol, 0)
            if last_flush > 0:
                ts = last_flush + BAR_MS
                while ts < min(completed.keys()):
                    completed[ts] = _empty_bar()
                    ts += BAR_MS

            # Build new rows
            rows = []
            for ts in sorted(completed.keys()):
                b = completed[ts]
                rows.append({
                    "timestamp": pd.Timestamp(ts, unit="ms", tz="UTC"),
                    "total_liq_volume": b["total_liq_volume"],
                    "long_liq_volume": b["long_liq_volume"],
                    "short_liq_volume": b["short_liq_volume"],
                    "liq_count": b["liq_count"],
                    "large_liq_count": b["large_liq_count"],
                    "max_single_liq": b["max_single_liq"],
                })

            new_df = pd.DataFrame(rows)

            # Merge with existing CSV
            cache_file = _cache_path(symbol, "liq")
            existing = _load_cache(cache_file)
            if not existing.empty:
                df = pd.concat([existing, new_df], ignore_index=True)
                df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            else:
                df = new_df

            # Atomic write: tmp then rename
            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp_path = cache_file + ".tmp"
            df.to_csv(tmp_path, index=False)
            os.rename(tmp_path, cache_file)

            # Update last flush and clean up completed bars
            self._last_flush_ts[symbol] = max(completed.keys())
            for ts in completed:
                del bars[ts]

            logger.debug("Flushed %d bars for %s", len(rows), symbol)

    def flush_all(self):
        """Flush including the current incomplete bar (for graceful shutdown)."""
        now_ms = int(time.time() * 1000)
        for symbol in list(self.buffers.keys()):
            bars = self.buffers[symbol]
            if not bars:
                continue

            rows = []
            for ts in sorted(bars.keys()):
                b = bars[ts]
                rows.append({
                    "timestamp": pd.Timestamp(ts, unit="ms", tz="UTC"),
                    "total_liq_volume": b["total_liq_volume"],
                    "long_liq_volume": b["long_liq_volume"],
                    "short_liq_volume": b["short_liq_volume"],
                    "liq_count": b["liq_count"],
                    "large_liq_count": b["large_liq_count"],
                    "max_single_liq": b["max_single_liq"],
                })

            new_df = pd.DataFrame(rows)
            cache_file = _cache_path(symbol, "liq")
            existing = _load_cache(cache_file)
            if not existing.empty:
                df = pd.concat([existing, new_df], ignore_index=True)
                df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            else:
                df = new_df

            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp_path = cache_file + ".tmp"
            df.to_csv(tmp_path, index=False)
            os.rename(tmp_path, cache_file)

        self.buffers.clear()


async def _stream_loop(collector: LiqCollector):
    """WebSocket consumer with reconnection and exponential backoff."""
    backoff = 5
    max_backoff = 60

    while not shutdown_event.is_set():
        try:
            logger.info("Connecting to %s", WS_URL)
            async with websockets.connect(WS_URL, ping_interval=20, ping_timeout=10) as ws:
                logger.info("Connected to liquidation stream")
                backoff = 5  # reset on successful connection

                while not shutdown_event.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=30)
                        msg = json.loads(raw)
                        if isinstance(msg, dict) and msg.get("e") == "forceOrder":
                            collector._parse_event(msg)
                    except asyncio.TimeoutError:
                        # No message in 30s — normal during quiet markets
                        continue

        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.warning("WebSocket disconnected: %s — reconnecting in %ds", e, backoff)
            # Zero-fill gap will be handled on next flush
            try:
                await asyncio.wait_for(shutdown_event.wait(), timeout=backoff)
                break  # shutdown requested during backoff
            except asyncio.TimeoutError:
                pass
            backoff = min(backoff * 2, max_backoff)


async def _flush_loop(collector: LiqCollector):
    """Periodic flush of completed bars to CSV."""
    while not shutdown_event.is_set():
        try:
            await asyncio.wait_for(shutdown_event.wait(), timeout=FLUSH_INTERVAL)
            break  # shutdown
        except asyncio.TimeoutError:
            pass
        try:
            collector._flush_completed_bars()
        except Exception as e:
            logger.error("Flush error: %s", e)


async def main():
    setup_logging(log_dir=config.LOG_DIR)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    logger.info("=" * 50)
    logger.info("Liquidation Collector starting")
    logger.info("Symbols: %s", ", ".join(config.SYMBOLS))
    logger.info("Flush interval: %ds", FLUSH_INTERVAL)
    logger.info("=" * 50)

    collector = LiqCollector()

    stream_task = asyncio.create_task(_stream_loop(collector))
    flush_task = asyncio.create_task(_flush_loop(collector))

    await shutdown_event.wait()
    logger.info("Shutdown signal received, flushing remaining bars...")

    stream_task.cancel()
    flush_task.cancel()

    try:
        await asyncio.gather(stream_task, flush_task, return_exceptions=True)
    except Exception:
        pass

    collector.flush_all()
    logger.info("Liquidation Collector stopped")


if __name__ == "__main__":
    asyncio.run(main())