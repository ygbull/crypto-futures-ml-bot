"""Exchange operations: config enforcement, position reconciliation."""
import asyncio
import logging
import numpy as np
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import config
from live.infra import notify, save_state, log_trade, _compute_bars_held
from live.orders import execute_exit
from risk import compute_mtm_equity

logger = logging.getLogger("bot.exchange")


async def enforce_exchange_config(exec_):
    """Enforce ISOLATED margin + 1x leverage for all symbols at startup.

    set_margin_mode: 'already set' exceptions are swallowed. Unknown errors
    trigger a fetch_positions verification — abort if not confirmed ISOLATED.
    set_leverage: failures abort startup (refuse to trade without confirmed 1x).
    """
    for symbol in config.SYMBOLS:
        # --- Margin mode ---
        try:
            await exec_.exchange.set_margin_mode('isolated', symbol)
        except Exception as e:
            err_msg = str(e).lower()
            if "no need to change" in err_msg or "already" in err_msg:
                logger.debug("set_margin_mode('%s'): already isolated", symbol)
            else:
                # Verify current mode via fetch_positions (fail-closed)
                try:
                    positions = await exec_.exchange.fetch_positions([symbol])
                    modes = {
                        p.get("marginMode", "").lower()
                        for p in positions
                        if p.get("symbol", "").replace(":USDT", "") == symbol
                    }
                    if not modes or "isolated" not in modes:
                        raise RuntimeError(
                            f"Cannot confirm ISOLATED margin for {symbol} "
                            f"(got: {modes or 'no data'}): {e}. "
                            "Refusing to trade without confirmed ISOLATED margin."
                        )
                    logger.debug("set_margin_mode('%s') threw but verified isolated: %s",
                                 symbol, e)
                except RuntimeError:
                    raise
                except Exception as verify_err:
                    logger.error("Cannot verify margin mode for %s: %s (original: %s)",
                                 symbol, verify_err, e)
                    raise RuntimeError(
                        f"Cannot verify margin mode for {symbol}: {verify_err}"
                    ) from verify_err
        # --- Leverage ---
        try:
            await exec_.exchange.set_leverage(1, symbol)
        except Exception as e:
            logger.error("Failed to set leverage for %s: %s", symbol, e)
            raise RuntimeError(
                f"Cannot enforce 1x leverage for {symbol}: {e}"
            ) from e
    logger.info("Exchange config: ISOLATED margin, 1x leverage for all %d symbols",
                len(config.SYMBOLS))


async def reconcile_exchange_positions(state, exec_):
    """Reconcile state with actual exchange positions at startup."""
    if config.DRY_RUN:
        logger.info("Reconciliation skipped (DRY_RUN)")
        return

    # Cancel any orphaned open orders from prior crash
    _still_failed_cancels = []
    try:
        open_orders = await exec_.exchange.fetch_open_orders()
        failed_cancels = []
        for oo in open_orders:
            sym = oo.get("symbol", "")
            oid = oo.get("id", "")
            try:
                await exec_.exchange.cancel_order(oid, sym)
                logger.warning("RECONCILE: Cancelled orphaned order %s for %s", oid, sym)
                await notify(f"RECONCILE: Cancelled orphaned order {oid} for {sym}")
            except Exception as cancel_err:
                logger.error("RECONCILE: Failed to cancel order %s for %s: %s", oid, sym, cancel_err)
                failed_cancels.append((oid, sym))

        # Retry failed cancels once (transient network errors)
        if failed_cancels:
            await asyncio.sleep(1)
            for oid, sym in failed_cancels:
                try:
                    await exec_.exchange.cancel_order(oid, sym)
                    logger.warning("RECONCILE: Retry-cancelled order %s for %s", oid, sym)
                    await notify(f"RECONCILE: Retry-cancelled orphaned order {oid} for {sym}")
                except Exception as retry_err:
                    logger.error("RECONCILE: Retry cancel failed for %s/%s: %s", oid, sym, retry_err)
                    _still_failed_cancels.append((oid, sym))
    except Exception as e:
        logger.error("RECONCILE: Could not fetch open orders, aborting: %s", e)
        await notify(f"CRITICAL: Could not fetch open orders, aborting: {e}")
        raise RuntimeError(f"Could not fetch open orders: {e}") from e

    if _still_failed_cancels:
        ids = ", ".join(f"{oid}@{sym}" for oid, sym in _still_failed_cancels)
        await notify(f"CRITICAL: Could not cancel orphaned orders, aborting: {ids}")
        raise RuntimeError(f"Could not cancel orphaned orders: {ids}")

    positions = state.get("positions", {})
    try:
        exchange_positions = await exec_.exchange.fetch_positions()
    except Exception as e:
        logger.error("Position reconciliation failed, aborting: %s", e)
        await notify(f"CRITICAL: Position reconciliation failed, aborting: {e}")
        raise RuntimeError(f"Position reconciliation failed: {e}") from e

    # Build exchange position map
    exchange_map = {}
    for ep in exchange_positions:
        contracts = float(ep.get("contracts", 0) or 0)
        if contracts == 0:
            continue
        sym = ep.get("symbol", "")
        if ":" in sym:
            sym = sym.split(":")[0]
        exchange_map[sym] = ep

    # Ghost positions: in state but not on exchange -- compute P&L before removing
    for sym in list(positions.keys()):
        if sym not in exchange_map:
            pos = positions[sym]
            trade_id = pos.get("trade_id", "")
            logger.warning("[%s] RECONCILE: %s in state but not on exchange (ghost), computing P&L", trade_id, sym)

            # Try to find actual exit price from recent trade history
            actual_exit = None
            try:
                since = int((datetime.now(timezone.utc) - timedelta(hours=24)).timestamp() * 1000)
                trades = await exec_.exchange.fetch_my_trades(sym, since=since, limit=20)
                if trades:
                    last_trade = trades[-1]
                    trade_price = float(last_trade.get("price") or 0)
                    if trade_price > 0:
                        actual_exit = trade_price
            except Exception as e:
                logger.warning("RECONCILE: Could not fetch trades for %s: %s", sym, e)

            # Fallback: use current ticker price
            if actual_exit is None:
                try:
                    ticker = await exec_.exchange.fetch_ticker(sym)
                    actual_exit = float(ticker.get("last") or 0)
                except Exception as e:
                    logger.error("RECONCILE: Could not fetch ticker for %s: %s", sym, e)

            # Last resort: assume flat exit (only fees deducted)
            if not actual_exit or actual_exit <= 0:
                actual_exit = pos["entry_price"]

            # Compute P&L (same formula as crash recovery)
            d = pos["direction"]
            gross_r = (actual_exit / pos["entry_price"] - 1.0) if d == 1 else \
                      (pos["entry_price"] - actual_exit) / pos["entry_price"]
            entry_fee = pos.get("entry_fee", config.FEE_ENTRY)
            net_r = gross_r - (entry_fee + config.FEE_EXIT)

            # Funding costs (same as WS/polling/crash recovery)
            bars_held = _compute_bars_held(pos)
            if bars_held > 0:
                hold_minutes = bars_held * config.BAR_MINUTES
                n_settlements = hold_minutes / 480.0
                fr_list = pos.get("funding_rates", [pos.get("entry_funding_rate", 0.0)])
                avg_funding = float(np.nanmean(fr_list)) if fr_list else 0.0
                if np.isnan(avg_funding):
                    avg_funding = 0.0
                if d == 1:
                    net_r -= n_settlements * avg_funding
                else:
                    net_r += n_settlements * avg_funding

            pnl = pos.get("bet_amt", 0) * net_r

            state["equity"] += pnl
            # Peak update deferred to AFTER position deletion (avoid double-counting)
            from metrics import update_equity, record_trade, update_open_positions
            update_equity(state["equity"])
            recent_rets = state.setdefault("recent_trade_returns", [])
            recent_rets.append(net_r)

            log_trade({
                "trade_id": trade_id,
                "symbol": sym, "direction": "L" if d == 1 else "S",
                "entry_price": pos["entry_price"], "exit_price": actual_exit,
                "reason": "GHOST_RECONCILE", "bars_held": bars_held,
                "net_r": round(net_r, 6), "pnl": round(pnl, 2),
                "equity": round(state["equity"], 2),
                "qty": pos.get("qty"), "bet_amt": pos.get("bet_amt"),
                "entry_time": pos.get("entry_time"),
                "model_prob": pos.get("entry_prob"),
                "sl_price": pos.get("sl_price"), "tp_price": pos.get("tp_price"),
                "ts": datetime.now(timezone.utc).isoformat(),
            })

            try:
                from db import enqueue_event
                enqueue_event("ghost_reconcile", sym, {"pnl": round(pnl, 2), "trade_id": trade_id})
            except Exception:
                pass

            logger.warning("[%s] RECONCILE: Ghost %s pnl=$%+.2f eq=$%.2f (exit=%.2f)",
                            trade_id, sym, pnl, state["equity"], actual_exit)
            await notify(f"[{trade_id}] RECONCILE: Ghost {sym} pnl=${pnl:+.2f} eq=${state['equity']:.2f}")
            del positions[sym]
            # Peak update AFTER deletion — MTM reflects remaining positions only
            state["peak_equity"] = max(
                state.get("peak_equity", state["equity"]), compute_mtm_equity(state)
            )
            record_trade(sym, "L" if d == 1 else "S", "GHOST_RECONCILE")
            update_open_positions(len(positions))

    # Orphaned positions: on exchange but not in state
    for sym, ep in exchange_map.items():
        if sym not in positions:
            entry_price = float(ep.get("entryPrice", 0) or 0)
            contracts = float(ep.get("contracts", 0) or 0)
            side = ep.get("side", "long")
            direction = 1 if side == "long" else -1

            if entry_price <= 0:
                logger.warning("RECONCILE: %s orphaned with no entry price, closing", sym)
                try:
                    await execute_exit(sym, direction, contracts, exec_)
                    await notify(f"RECONCILE: Closed orphan {sym} (no entry price)")
                except Exception as ex:
                    logger.error("RECONCILE: Failed to close %s: %s", sym, ex)
                continue

            est_atr = entry_price * 0.02
            if direction == 1:
                sl = entry_price - est_atr * config.SL_MULT
                tp = entry_price + est_atr * config.TP_MULT
            else:
                sl = entry_price + est_atr * config.SL_MULT
                tp = entry_price - est_atr * config.TP_MULT

            orphan_trade_id = uuid4().hex[:12]
            positions[sym] = {
                "trade_id": orphan_trade_id,
                "entry_price": entry_price, "direction": direction,
                "sl_price": sl, "tp_price": tp, "entry_atr": est_atr,
                "bet_amt": float(ep.get("notional", 0) or 0) or entry_price * contracts,
                "qty": contracts, "bars_held": 0,
                "entry_time": datetime.now(timezone.utc).isoformat(),
                "entry_prob": 0.5, "entry_funding_rate": 0.0,
                "funding_rates": [], "entry_vol_regime": 0.5, "adopted": True,
            }
            logger.warning("RECONCILE: Adopted orphan %s (%s %.4f @ %.2f)",
                           sym, side, contracts, entry_price)
            await notify(f"RECONCILE: Adopted orphan {sym} ({side} {contracts:.4f} @ {entry_price:.2f})")

    save_state(state)