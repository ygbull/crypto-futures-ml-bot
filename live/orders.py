"""Order execution: entry and exit order placement."""
import asyncio
import logging

import config
from live.infra import notify

logger = logging.getLogger("bot.orders")

LIMIT_ORDER_WAIT_S = 10  # seconds to wait for limit fill before fallback
_ORDER_TERMINAL_STATUSES = {"closed", "expired", "canceled", "rejected"}


async def execute_entry(symbol: str, direction: int, amount_usdt: float,
                        exec_) -> dict | None:
    """Place entry order. Tries post-only limit first, falls back to market."""
    side = "buy" if direction == 1 else "sell"

    if config.DRY_RUN:
        ticker = await exec_.exchange.fetch_ticker(symbol)
        price = ticker["last"]
        qty = amount_usdt / price
        logger.info("[DRY] %s %.6f %s @ %.2f (limit)", side.upper(), qty, symbol, price)
        return {"price": price, "qty": qty, "entry_fee": config.FEE_MAKER}

    order_id = None
    already_filled = 0.0
    try:
        ticker = await exec_.exchange.fetch_ticker(symbol)
        # Place limit at bid (long) or ask (short) for maker fee
        limit_price = ticker["bid"] if direction == 1 else ticker["ask"]
        qty = amount_usdt / limit_price

        order = await exec_.exchange.create_order(
            symbol, "limit", side, qty, limit_price,
            params={"postOnly": True}
        )
        order_id = order["id"]
        logger.info("[LIVE] Limit %s %.6f %s @ %.2f (post-only)",
                    side.upper(), qty, symbol, limit_price)

        # Poll for fill (2s intervals instead of one long sleep)
        order_status = None
        for _ in range(LIMIT_ORDER_WAIT_S // 2):
            await asyncio.sleep(2)
            order_status = await exec_.exchange.fetch_order(order_id, symbol)
            if order_status["status"] in _ORDER_TERMINAL_STATUSES:
                break

        if order_status and order_status["status"] == "closed":
            fill_price = order_status.get("average") or limit_price
            _v = order_status.get("filled"); fill_qty = _v if _v is not None else qty
            logger.info("[LIVE] Limit filled %s @ %.2f (maker fee)", symbol, fill_price)
            return {"price": fill_price, "qty": fill_qty, "entry_fee": config.FEE_MAKER}

        # Terminal non-fill (expired/canceled/rejected) — skip cancel, go to market
        if order_status and order_status["status"] in ("expired", "canceled", "rejected"):
            logger.info("[LIVE] Limit %s for %s (status=%s), falling back to market",
                        order_status["status"], symbol, order_status["status"])
            already_filled = float(order_status.get("filled") or 0)
            already_avg = float(order_status.get("average") or limit_price)
            remaining_qty = qty - already_filled
        else:
            # Not filled and not terminal — cancel remainder and use market
            try:
                await exec_.exchange.cancel_order(order_id, symbol)
            except Exception as cancel_err:
                logger.warning("Cancel failed for %s order %s: %s", symbol, order_id, cancel_err)
                # Order may have filled during cancel attempt
                try:
                    recheck = await exec_.exchange.fetch_order(order_id, symbol)
                    if recheck["status"] == "closed":
                        _v = recheck.get("filled")
                        return {"price": float(recheck.get("average") or limit_price),
                                "qty": float(_v if _v is not None else qty),
                                "entry_fee": config.FEE_MAKER}
                    logger.error("Order %s stuck open for %s, aborting entry", order_id, symbol)
                    try:
                        await notify(f"CRITICAL: Stuck order {order_id} for {symbol} -- manual cancel needed")
                    except Exception:
                        pass
                    return None
                except Exception:
                    logger.error("Cannot verify order %s for %s, aborting entry", order_id, symbol)
                    try:
                        await notify(f"CRITICAL: Unverifiable order {order_id} for {symbol} -- check exchange")
                    except Exception:
                        pass
                    return None

            # Re-fetch to get actual filled amount (handles partial fills)
            cancelled = await exec_.exchange.fetch_order(order_id, symbol)

            # Order may have fully filled between last poll and cancel
            if cancelled["status"] == "closed":
                _v = cancelled.get("filled")
                return {"price": float(cancelled.get("average") or limit_price),
                        "qty": float(_v if _v is not None else qty),
                        "entry_fee": config.FEE_MAKER}

            already_filled = float(cancelled.get("filled") or 0)
            already_avg = float(cancelled.get("average") or limit_price)
            remaining_qty = qty - already_filled

        if already_filled > 0 and remaining_qty < qty * 0.01:
            logger.info("[LIVE] Partial fill %.6f %s, remainder trivial", already_filled, symbol)
            return {"price": already_avg, "qty": already_filled, "entry_fee": config.FEE_MAKER}

        # Market order for remainder (or full qty if nothing filled)
        market_qty = remaining_qty if already_filled > 0 else qty
        logger.info("[LIVE] Limit %s, falling back to market for %.6f %s",
                    "partial" if already_filled > 0 else "unfilled", market_qty, symbol)

        order = await exec_.exchange.create_order(symbol, "market", side, market_qty)
        mkt_price = float(order.get("average") or ticker["last"])
        _v = order.get("filled"); mkt_filled = float(_v if _v is not None else market_qty)

        if already_filled > 0:
            total_qty = already_filled + mkt_filled
            avg_price = (already_filled * already_avg + mkt_filled * mkt_price) / total_qty
            entry_fee = (already_filled * config.FEE_MAKER + mkt_filled * config.FEE_TAKER) / total_qty
        else:
            total_qty = mkt_filled
            avg_price = mkt_price
            entry_fee = config.FEE_TAKER

        logger.info("[LIVE] Market fill %s @ %.2f qty=%.6f (taker fee)", symbol, avg_price, total_qty)
        return {"price": avg_price, "qty": total_qty, "entry_fee": entry_fee}

    except Exception as e:
        logger.error("Entry failed for %s: %s", symbol, e)
        _cancel_failed = False
        if order_id:
            try:
                await exec_.exchange.cancel_order(order_id, symbol)
                logger.info("Cancelled orphaned order %s for %s", order_id, symbol)
            except Exception:
                _cancel_failed = True
            # Always verify fill state (regardless of cancel result)
            try:
                _final = await exec_.exchange.fetch_order(order_id, symbol)
                already_filled = max(already_filled, float(_final.get("filled") or 0))
            except Exception:
                if _cancel_failed:
                    logger.critical("ORPHANED ORDER %s for %s -- unverifiable state",
                                    order_id, symbol)
                    try:
                        await notify(
                            f"CRITICAL: Orphaned order {order_id} for {symbol} -- "
                            f"cancel failed, fill state unknown. Manual check required!")
                    except Exception:
                        pass
        # Close known partial fill
        if already_filled > 0:
            try:
                close_side = "sell" if side == "buy" else "buy"
                await exec_.exchange.create_order(
                    symbol, "market", close_side, already_filled,
                    params={"reduceOnly": True},
                )
                logger.warning("Closed orphaned partial fill: %s %.6f %s",
                               close_side, already_filled, symbol)
                await notify(
                    f"WARNING: Closed orphaned partial fill {symbol}: {already_filled}")
            except Exception as close_err:
                logger.critical(
                    "FAILED to close orphaned partial fill %s: %s", symbol, close_err)
                try:
                    await notify(
                        f"CRITICAL: Orphaned partial fill on {symbol}: "
                        f"{already_filled} qty. Manual intervention required!")
                except Exception:
                    pass
        elif _cancel_failed:
            logger.critical("ORPHANED ORDER %s for %s -- manual intervention needed",
                            order_id, symbol)
            try:
                await notify(f"CRITICAL: Orphaned order {order_id} for {symbol} -- check exchange")
            except Exception:
                pass
        try:
            await notify(f"ERROR: Entry failed for {symbol}: {e}")
        except Exception:
            pass
        return None


async def execute_exit(symbol: str, direction: int, qty: float,
                       exec_) -> dict | None:
    """Place exit order."""
    side = "sell" if direction == 1 else "buy"

    if config.DRY_RUN:
        ticker = await exec_.exchange.fetch_ticker(symbol)
        price = ticker["last"]
        logger.info("[DRY] Close %s %.6f %s @ %.2f", side.upper(), qty, symbol, price)
        return {"price": price}

    try:
        order = await exec_.exchange.create_order(
            symbol, "market", side, qty, params={"reduceOnly": True}
        )
        fill_price = order.get("average") or order.get("price") or 0
        if not fill_price or fill_price <= 0:
            logger.error("Exit fill price invalid (%s) for %s, treating as failed", fill_price, symbol)
            await notify(f"ERROR: Exit fill price invalid for {symbol}: {fill_price}")
            return None
        filled_qty = order.get("filled")
        if filled_qty is not None and filled_qty < qty * 0.99:
            logger.warning("Partial exit fill for %s: requested %.6f, filled %.6f", symbol, qty, filled_qty)
        logger.info("[LIVE] Close %s %.6f %s @ %.2f", side.upper(), qty, symbol, fill_price)
        return {"price": fill_price, "filled": filled_qty}
    except Exception as e:
        logger.error("Exit failed for %s: %s", symbol, e)
        await notify(f"ERROR: Exit failed for {symbol}: {e}")
        return None