"""Main loop: WS position watcher, polling cycle, startup sequence."""
import asyncio
import gc
import logging
import os
import signal
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone

import config
from data import AsyncExecutor
from risk import compute_mtm_equity
from live.infra import (
    shutdown_event, load_state, save_state, load_models,
    notify, close_discord_session, _compute_bars_held,
)
from live.exit import check_exit, _handle_exit_result, _check_adl_ghost
from live.orders import execute_exit
from live.exchange import enforce_exchange_config, reconcile_exchange_positions
from live.process import process_symbol
from log_setup import setup_logging

logger = logging.getLogger("bot")
ws_logger = logging.getLogger("bot.ws")

# Module-level correlation cache (NOT in state — state is JSON-serialized)
_corr_cache = {"matrix": None, "ts": 0.0}


def _record_daily_return(state, mtm_eq):
    """Record daily portfolio return using MTM equity at day boundary."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    last_date = state.get("last_equity_date")
    if last_date is not None and today != last_date:
        prev_eq = state.get("prev_day_equity", mtm_eq)
        if prev_eq > 0:
            day_ret = (mtm_eq - prev_eq) / prev_eq
            daily_rets = state.setdefault("daily_returns", [])
            daily_rets.append(day_ret)
            if len(daily_rets) > config.VOL_LOOKBACK_DAYS:
                state["daily_returns"] = daily_rets[-config.VOL_LOOKBACK_DAYS:]
        state["prev_day_equity"] = mtm_eq
    state["last_equity_date"] = today


async def _fetch_btc_safe(exec_, btc_df_prev, btc_limit, timeframe):
    """Fetch BTC OHLCV with fallback to previous cycle data.

    Returns processed DataFrame, previous cycle's data, or None (first cycle failure).
    """
    from live.data_fetch import _drop_incomplete_bar, _live_safe_fetch
    raw = await _live_safe_fetch(
        exec_.fetch_ohlcv_full("BTC/USDT", timeframe, limit=btc_limit),
        "BTC OHLCV",
    )
    # _live_safe_fetch returns empty DataFrame on failure (not None)
    if raw is not None and not raw.empty:
        return _drop_incomplete_bar(raw, timeframe)
    if btc_df_prev is not None:
        _last_ts = pd.Timestamp(btc_df_prev.iloc[-1]["timestamp"])
        _age_min = (datetime.now(timezone.utc) - _last_ts.to_pydatetime().replace(
            tzinfo=timezone.utc)).total_seconds() / 60
        if _age_min > 120:  # 2 hours
            logger.warning("BTC fallback data too stale (%.0f min), skipping cycle", _age_min)
            return None
        logger.warning("BTC OHLCV fetch failed, reusing previous cycle data")
        return btc_df_prev
    return None  # first cycle, no fallback available


async def _watch_one_symbol(symbol, exec_, state, _exit_lock):
    """Watch a single symbol's ticker for exit conditions (runs as independent task)."""
    from monitoring import record_prediction
    ws_errors = 0
    bar_tracker = {"high": 0.0, "low": float("inf"), "bar_start": 0, "open": 0.0}
    # Seed from latest OHLCV to recover intra-bar extremes lost on respawn
    try:
        seed_bars = await exec_.exchange.fetch_ohlcv(symbol, config.TIMEFRAME, limit=1)
        if seed_bars:
            last_bar = seed_bars[-1]
            # Convert OHLCV ms timestamp to seconds-bucketed bar_start
            # matching line 581: int(now.timestamp()) // (BAR_MINUTES * 60) * (BAR_MINUTES * 60)
            bar_start_s = int(last_bar[0] / 1000) // (config.BAR_MINUTES * 60) * (config.BAR_MINUTES * 60)
            bar_tracker = {
                "high": last_bar[2], "low": last_bar[3],
                "bar_start": bar_start_s, "open": last_bar[1],
            }
    except Exception:
        pass  # fall through with defaults; first WS tick will reset
    # Clamp bar_tracker to entry price if position entered during this bar,
    # avoiding false SL/TP triggers from pre-entry wicks in the OHLCV seed.
    # Tradeoff: hides legitimate post-entry-pre-restart moves until next WS tick.
    _pos = state.get("positions", {}).get(symbol)
    if _pos and bar_tracker["bar_start"] > 0:
        _entry_ts = _pos.get("entry_time")
        if _entry_ts:
            try:
                _edt = datetime.fromisoformat(_entry_ts)
                if _edt.tzinfo is None:
                    _edt = _edt.replace(tzinfo=timezone.utc)
                _entry_bar = int(_edt.timestamp()) // (config.BAR_MINUTES * 60) * (config.BAR_MINUTES * 60)
                if _entry_bar == bar_tracker["bar_start"]:
                    _ep = _pos["entry_price"]
                    bar_tracker["high"] = _ep
                    bar_tracker["low"] = _ep
            except (ValueError, TypeError):
                pass  # malformed entry_time — keep seeded values
    while not shutdown_event.is_set():
        positions = state.get("positions", {})
        if symbol not in positions:
            return  # position closed, task done

        try:
            ticker = await asyncio.wait_for(
                exec_.exchange.watch_ticker(symbol), timeout=30
            )
            ws_errors = 0  # reset backoff on success

            pos = positions.get(symbol)
            if pos is None:
                return

            current_price = float(ticker.get("last", 0))
            if current_price <= 0:
                continue

            # Track running bar high/low from WS ticks
            bar_start_epoch = int(datetime.now(timezone.utc).timestamp()) // (config.BAR_MINUTES * 60) * (config.BAR_MINUTES * 60)
            if bar_start_epoch != bar_tracker["bar_start"]:
                bar_tracker = {"high": current_price, "low": current_price, "bar_start": bar_start_epoch, "open": current_price}
            else:
                bar_tracker["high"] = max(bar_tracker["high"], current_price)
                bar_tracker["low"] = min(bar_tracker["low"], current_price)

            bars_held = _compute_bars_held(pos)

            should_exit, exit_price, reason = check_exit(
                pos, bar_tracker["high"], bar_tracker["low"], current_price, bars_held,
                current_open=bar_tracker["open"],
                vol_regime_pct=pos.get("current_vol_regime", pos.get("entry_vol_regime", 0.5)),
            )

            if should_exit:
                _pending_notify = None
                _ws_action = "continue"  # "continue" | "return"
                async with _exit_lock:
                    if symbol not in positions:
                        return
                    pos = positions[symbol]
                    trade_id = pos.get("trade_id", "")
                    ws_logger.info("[%s] WS EXIT TRIGGER %s (%s) @ %.2f", trade_id, symbol, reason, exit_price)
                    try:
                        result = await execute_exit(symbol, pos["direction"], pos["qty"], exec_)
                    except asyncio.CancelledError:
                        ws_logger.warning("[%s] CancelledError during WS exit for %s, will reconcile on restart", trade_id, symbol)
                        result = None
                    if result is None:
                        from metrics import record_exit_failure
                        record_exit_failure()
                        pos["_exit_failures"] = pos.get("_exit_failures", 0) + 1
                        if pos["_exit_failures"] >= 3:
                            _ghost, _gmsg = await _check_adl_ghost(symbol, pos, state, exec_, "WS")
                            if _ghost:
                                _pending_notify = _gmsg
                                _ws_action = "return"
                        if _ws_action != "return":
                            ws_logger.error("[%s] WS exit failed for %s, retaining position", trade_id, symbol)
                            _pending_notify = f"[{trade_id}] ERROR: WS exit failed for {symbol}, will retry"
                    else:
                        status = _handle_exit_result(result, symbol, pos, state, f"WS_{reason}", bars_held, "WS")

                        # Ghost detection for zero_fill (counter incremented inside helper)
                        if status == "zero_fill" and pos.get("_exit_failures", 0) >= 3:
                            _ghost, _gmsg = await _check_adl_ghost(symbol, pos, state, exec_, "WS")
                            if _ghost:
                                _pending_notify = _gmsg
                                _ws_action = "return"
                        if _ws_action != "return":
                            _pending_notify = f"[{trade_id}] WS EXIT {symbol} ({reason}) status={status}"
                            _ws_action = "return" if status == "closed" else "continue"

                # Outside lock: best-effort notification
                if _pending_notify:
                    try:
                        await notify(_pending_notify)
                    except asyncio.CancelledError:
                        pass  # state already saved
                if _ws_action == "return":
                    return
                continue

        except asyncio.TimeoutError:
            continue  # retry watch without killing task or resetting bar_tracker
        except asyncio.CancelledError:
            if shutdown_event.is_set():
                return
            raise  # propagate non-shutdown cancellations
        except Exception as e:
            if "closed" not in str(e).lower():
                ws_logger.debug("WS watcher %s: %s", symbol, e)
            ws_errors += 1
            backoff = min(60, 2 ** min(ws_errors, 6))
            await asyncio.sleep(backoff)


async def watch_positions(exec_, state, _exit_lock=None):
    """
    WebSocket-based position watcher: spawns one task per symbol for concurrent
    tick monitoring. Each task watches its symbol independently with its own backoff.
    """
    if _exit_lock is None:
        _exit_lock = asyncio.Lock()

    active_tasks: dict[str, asyncio.Task] = {}

    while not shutdown_event.is_set():
        positions = state.get("positions", {})
        current_symbols = set(positions.keys())

        # Cancel tasks for closed positions
        for sym in list(active_tasks):
            if sym not in current_symbols:
                active_tasks.pop(sym).cancel()

        # Spawn tasks for new positions or respawn completed ones
        for sym in current_symbols:
            if sym not in active_tasks or active_tasks[sym].done():
                active_tasks[sym] = asyncio.create_task(
                    _watch_one_symbol(sym, exec_, state, _exit_lock)
                )

        await asyncio.sleep(1)  # check for position changes

    # Cleanup on shutdown
    for task in active_tasks.values():
        task.cancel()
    if active_tasks:
        await asyncio.gather(*active_tasks.values(), return_exceptions=True)


async def main():
    setup_logging(log_dir=config.LOG_DIR, level=os.getenv("LOG_LEVEL", "INFO"))

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, shutdown_event.set)

    logger.info("=" * 50)
    logger.info("Live Bot (%s)", "DRY RUN" if config.DRY_RUN else "LIVE TRADING")
    logger.info("Timeframe: %s | Symbols: %d | SL/TP: %.1f/%.1f ATR",
                config.TIMEFRAME, len(config.SYMBOLS), config.SL_MULT, config.TP_MULT)
    logger.info("=" * 50)

    await notify(f"Bot started ({'DRY RUN' if config.DRY_RUN else 'LIVE'}) | "
                 f"{len(config.SYMBOLS)} symbols | {config.TIMEFRAME}")

    from db import init_db, close_db, enqueue_cycle, enqueue_event

    model_data = load_models()
    if not model_data:
        raise RuntimeError("No models found. Run train.py first.")

    state = load_state()
    from metrics import (init_metrics, start_metrics_server, update_equity,
                         update_open_positions, update_drawdown, record_exit_failure)
    init_metrics()  # register collectors before reconciliation/crash recovery
    await init_db()
    exec_ = AsyncExecutor(
        config.EXCHANGE_ID, config.API_KEY, config.API_SECRET,
        config.DEFAULT_MARKET_TYPE
    )

    # ── Enforce exchange configuration (before any trading) ──
    if not config.DRY_RUN:
        await enforce_exchange_config(exec_)

    # ── Exchange position reconciliation ──
    await reconcile_exchange_positions(state, exec_)

    # ── Crash recovery: close stale positions from prior run ──
    positions = state.get("positions", {})
    stale_symbols = []
    for sym, pos in list(positions.items()):
        bars_held = _compute_bars_held(pos)
        if bars_held >= config.STALE_POSITION_BARS:
            stale_symbols.append((sym, bars_held))

    if stale_symbols:
        logger.warning("Crash recovery: %d stale positions found", len(stale_symbols))
        for sym, bars in stale_symbols:
            pos = positions[sym]
            trade_id = pos.get("trade_id", "")
            logger.warning("[%s]   Closing stale %s (held %d bars, limit %d)",
                           trade_id, sym, bars, config.STALE_POSITION_BARS)
            if not config.DRY_RUN:
                try:
                    result = await execute_exit(sym, pos["direction"], pos["qty"], exec_)
                except asyncio.CancelledError:
                    logger.warning("  CancelledError closing %s, will retry on restart", sym)
                    record_exit_failure()
                    continue
                except Exception as e:
                    logger.error("  Failed to close %s: %s", sym, e)
                    record_exit_failure()
                    continue  # don't delete, retry next restart
                if result is None:
                    logger.error("  Exit returned None for %s, retaining position", sym)
                    record_exit_failure()
                    continue  # don't delete
            else:
                # DRY_RUN: synthetic result (no "filled" key -> treated as full fill)
                result = {"price": pos["entry_price"]}

            # NB: exit_lock does not exist yet (created after crash recovery).
            # Safe: no WS/polling tasks are running at startup.
            status = _handle_exit_result(
                result, sym, pos, state, "CRASH_RECOVERY", bars, "CRASH_RECOVERY"
            )

            if status == "zero_fill" and pos.get("_exit_failures", 0) >= 3:
                _ghost, _gmsg = await _check_adl_ghost(sym, pos, state, exec_, "CRASH_RECOVERY")
                if _ghost:
                    if _gmsg:
                        await notify(_gmsg)
                    continue

            await notify(
                f"[{trade_id}] CRASH RECOVERY: {'closed' if status == 'closed' else 'attempted'} "
                f"stale {sym} (held {bars} bars) status={status}"
            )
        save_state(state)

    # Seed gauges with post-reconciliation values before first Prometheus scrape
    mtm_eq = compute_mtm_equity(state)
    state["peak_equity"] = max(state.get("peak_equity", mtm_eq), mtm_eq)
    save_state(state)  # persist MTM peak immediately — bot may die before first cycle end
    update_equity(state["equity"])
    update_open_positions(len(state.get("positions", {})))
    _peak = state["peak_equity"]
    update_drawdown((1 - mtm_eq / _peak) * 100 if _peak > 0 else 0)
    start_metrics_server()

    # One-time migration: clear stale realized-only vol targeting state
    if not state.get("_vol_mtm_migrated"):
        state.pop("daily_returns", None)
        state["prev_day_equity"] = compute_mtm_equity(state)
        state.pop("last_equity_date", None)
        state["_vol_mtm_migrated"] = True
        save_state(state)
        logger.info("Migrated vol targeting state to MTM-based")

    # Shared lock to prevent WS and polling from exiting same position
    exit_lock = asyncio.Lock()

    # Start WebSocket position watcher (non-blocking, concurrent with polling)
    ws_task = asyncio.create_task(watch_positions(exec_, state, _exit_lock=exit_lock))
    logger.info("WebSocket position watcher started")

    try:
        cycle = 0
        btc_df = None
        while not shutdown_event.is_set():
            cycle += 1
            _t0 = time.monotonic()

            # Fetch BTC data (needed for altcoin features)
            # BTC needs extra bars for 30-day GK vol (VRP feature) — 30*24*M = 2880 + margin
            _btc_limit = max(config.LIVE_OHLCV_LIMIT, 30 * 24 * config.BAR_MULT + 200)
            btc_df = await _fetch_btc_safe(exec_, btc_df, _btc_limit, config.TIMEFRAME)
            if btc_df is None:
                logger.warning("BTC OHLCV unavailable, skipping cycle")
                await asyncio.sleep(config.POLL_SECONDS)
                continue
            from live.data_fetch import _live_safe_fetch
            macro_df = await exec_.fetch_macro_data(lookback_days=365)
            btc_dvol_df = await _live_safe_fetch(
                exec_.fetch_dvol(currency="BTC", limit=500), "BTC DVOL"
            )

            # Pre-compute BTC features once (avoid recomputing for each altcoin)
            btc_enriched = None
            if btc_df is not None and not btc_df.empty:
                from features import _safe_logret, M
                # Sort btc_df once — used for both existing features and new GK vol
                _btc_sorted = btc_df.sort_values("timestamp")
                _btc = _btc_sorted[["timestamp", "close", "volume"]].copy()
                _btc = _btc.rename(columns={"close": "btc_close", "volume": "btc_volume"})
                _btc["btc_r1"] = _safe_logret(_btc["btc_close"])
                _btc["btc_r12"] = np.log(_btc["btc_close"] / _btc["btc_close"].shift(12 * M))
                _btc["btc_vol_96"] = _btc["btc_r1"].rolling(96 * M).std(ddof=0)

                # BTC 30-day GK realized vol for VRP (precomputed once per cycle)
                _btc_log_hl = np.log(_btc_sorted["high"] / _btc_sorted["low"])
                _btc_log_co = np.log(_btc_sorted["close"] / _btc_sorted["open"])
                _btc_gk = 0.5 * _btc_log_hl**2 - (2.0 * np.log(2.0) - 1.0) * _btc_log_co**2
                _btc_gk_vol_30d = _btc_gk.rolling(30 * 24 * M).mean().clip(lower=0).pipe(np.sqrt)
                _btc["btc_rv_30d_annual"] = (_btc_gk_vol_30d * 100.0 * np.sqrt(365.25 * 24 * M)).values

                btc_enriched = _btc

            # Refresh correlation matrix periodically (~24 min)
            if cycle % 24 == 0 or _corr_cache["matrix"] is None:
                try:
                    from live.process import _compute_live_corr_matrix
                    _corr_cache["matrix"] = await _compute_live_corr_matrix(exec_, config.SYMBOLS)
                    _corr_cache["ts"] = time.monotonic()
                except Exception as e:
                    logger.debug("Correlation matrix computation failed: %s", e)

            cycle_results = []
            for symbol in config.SYMBOLS:
                if shutdown_event.is_set():
                    break
                try:
                    result = await process_symbol(symbol, exec_, state, model_data, btc_df, macro_df,
                                                  exit_lock=exit_lock, btc_enriched=btc_enriched,
                                                  corr_matrix=_corr_cache.get("matrix"),
                                                  btc_dvol_df=btc_dvol_df)
                    if result is None:
                        logger.warning("%s: process_symbol returned None (missing return dict)", symbol)
                        result = {"action": "bug_none_return", "reason": "missing_return", "symbol": symbol}
                    cycle_results.append(result)
                except Exception as e:
                    logger.error("%s: %s", symbol, e)
                    cycle_results.append({"action": "error", "reason": str(e)[:40], "symbol": symbol})

            # Single gc.collect after all symbols (deferred from per-symbol)
            gc.collect()

            # ── MTM peak update + persistence (order matters for crash recovery) ──
            mtm_eq = compute_mtm_equity(state)
            state["peak_equity"] = max(state.get("peak_equity", mtm_eq), mtm_eq)
            save_state(state)  # persists last_price updates + new peak

            # ── Cycle metrics ──
            from metrics import observe_cycle_duration, update_rolling_auc
            observe_cycle_duration(time.monotonic() - _t0)
            update_equity(state["equity"])
            update_open_positions(len(state["positions"]))
            _peak = state["peak_equity"]
            update_drawdown((1 - mtm_eq / _peak) * 100 if _peak > 0 else 0)

            # ── Cycle summary ──
            skipped    = [r for r in cycle_results if r["action"] == "skip"]
            entered    = [r for r in cycle_results if r["action"] == "entry"]
            exited     = [r for r in cycle_results if r["action"] == "exit"]
            partial    = [r for r in cycle_results if r["action"] == "partial"]
            retry_exit = [r for r in cycle_results if r["action"] == "retry_exit"]
            errors     = [r for r in cycle_results if r["action"] == "error"]

            parts = [f"Cycle {cycle}", f"Eq=${state['equity']:.0f} MTM=${mtm_eq:.0f}",
                     f"Open: {len(state['positions'])}/{config.MAX_CONCURRENT}"]
            if skipped:
                skip_strs = [f"{r.get('symbol','?').split('/')[0]}({r.get('reason','?')})" for r in skipped]
                parts.append(f"Skip: {' '.join(skip_strs)}")
            if entered:
                enter_strs = [f"{r['symbol'].split('/')[0]}({r.get('direction','')})" for r in entered]
                parts.append(f"Enter: {' '.join(enter_strs)}")
            if exited:
                exit_strs = [f"{r.get('symbol','?').split('/')[0]}({r.get('reason','?')})" for r in exited]
                parts.append(f"Exit: {' '.join(exit_strs)}")
            if partial:
                parts.append(f"Partial: {' '.join(r['symbol'].split('/')[0] for r in partial)}")
            if retry_exit:
                parts.append(f"RetryExit: {' '.join(r['symbol'].split('/')[0] for r in retry_exit)}")
            if errors:
                parts.append(f"Err: {' '.join(r['symbol'].split('/')[0] for r in errors)}")
            bugs = [r for r in cycle_results if r["action"] == "bug_none_return"]
            if bugs:
                parts.append(f"BUG: {' '.join(r['symbol'].split('/')[0] for r in bugs)}")
            logger.info(" | ".join(parts))

            # Fire-and-forget DB cycle insert
            enqueue_cycle(cycle, state["equity"], len(state["positions"]), cycle_results)

            # Periodic monitoring check (every ~24 cycles = ~24 minutes)
            if cycle % 24 == 0:
                from monitoring import check_auc_alert, check_symbol_auc
                auc_result = check_auc_alert(state)
                if auc_result["auc"] is not None:
                    logger.info("Monitoring: AUC=%.3f (%d preds)",
                                auc_result["auc"], auc_result["n_predictions"])
                    update_rolling_auc("global", "", auc_result["auc"])
                if auc_result.get("alert"):
                    await notify(f"Model degradation: AUC={auc_result['auc']:.3f}")
                from live.exit import _update_auc_halt
                halt_action = _update_auc_halt(state, auc_result)
                if halt_action == "halted":
                    logger.warning("ENTRY HALTED: AUC=%.3f < %.3f",
                                   auc_result["auc"], config.AUC_HALT_THRESHOLD)
                    await notify(f"ENTRY HALTED: AUC={auc_result['auc']:.3f}")
                    enqueue_event("auc_halt", details={"auc": auc_result["auc"]})
                elif halt_action == "resumed":
                    logger.info("ENTRY RESUMED: AUC=%.3f recovered", auc_result["auc"])
                    await notify(f"ENTRY RESUMED: AUC={auc_result['auc']:.3f} recovered")

                # Per-symbol AUC check
                sym_aucs = check_symbol_auc(state)
                for sym, info in sym_aucs.items():
                    if info["auc"] is not None:
                        update_rolling_auc("per_symbol", sym, info["auc"])
                    if info["auc"] is not None and info["auc"] < config.AUC_HALT_THRESHOLD:
                        logger.warning("Symbol %s AUC=%.3f (%d trades) - below threshold",
                                       sym, info["auc"], info["n"])
                        await notify(f"Symbol {sym} AUC={info['auc']:.3f} below threshold")

            # Track daily portfolio returns for vol targeting (using MTM equity)
            _record_daily_return(state, mtm_eq)

            save_state(state)

            # Wait for next cycle or shutdown signal
            try:
                await asyncio.wait_for(
                    shutdown_event.wait(), timeout=config.POLL_SECONDS
                )
            except asyncio.TimeoutError:
                pass  # Normal: no shutdown signal, continue

    finally:
        logger.info("Shutting down...")
        # Let WS tasks finish in-flight exits via shutdown_event (already set).
        # Wait up to 10s before force-cancelling.
        try:
            await asyncio.wait_for(ws_task, timeout=10)
        except asyncio.TimeoutError:
            logger.warning("WS task did not exit in 10s, force-cancelling")
            ws_task.cancel()
            try:
                await ws_task
            except asyncio.CancelledError:
                pass
        except asyncio.CancelledError:
            pass
        try:
            await asyncio.wait_for(notify("Bot shutting down"), timeout=3)
        except (asyncio.TimeoutError, Exception):
            pass
        save_state(state)
        await close_db()
        try:
            await asyncio.wait_for(exec_.close(), timeout=5)
        except (asyncio.TimeoutError, Exception):
            logger.error("Timeout closing exchange connection")
        await close_discord_session()