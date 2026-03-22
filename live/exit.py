"""Exit logic: check_exit, exit result handling, ADL ghost detection."""
import asyncio
import logging
import numpy as np
from datetime import datetime, timedelta, timezone

import config
from live.infra import save_state, log_trade, notify, _compute_bars_held
from risk import compute_mtm_equity

logger = logging.getLogger("bot.exit")


# ── Position management ─────────────────────────────────
def compute_exit_slippage(pos, exit_price):
    """Exit slippage matching labels.py and backtest cost model."""
    entry_atr = pos.get("entry_atr", 0.0)
    if entry_atr <= 0 or exit_price <= 0:
        return 0.0
    return config.SLIPPAGE_ALPHA * (entry_atr / exit_price)


def _update_auc_halt(state, auc_result):
    """Update entry halt status based on AUC monitoring result."""
    if auc_result.get("alert"):
        if auc_result["auc"] < config.AUC_HALT_THRESHOLD:
            state["entry_halted"] = True
            return "halted"
    elif state.get("entry_halted") and auc_result["auc"] is not None:
        state["entry_halted"] = False
        return "resumed"
    return "unchanged"


def check_exit(pos: dict, current_high: float, current_low: float,
               current_close: float, bars_held: int,
               current_open: float = None,
               vol_regime_pct: float = 0.5) -> tuple:
    """
    Check if position should be exited. Returns (should_exit, exit_price, reason).
    Mirrors backtest.py lines 142-175 exactly.
    """
    direction = pos["direction"]
    entry_price = pos["entry_price"]
    sl_price = pos["sl_price"]
    tp_price = pos["tp_price"]

    # SL check
    if direction == 1 and current_low <= sl_price:
        exit_price = (sl_price + current_low) * 0.5
        return True, exit_price, "SL"
    if direction == -1 and current_high >= sl_price:
        exit_price = (sl_price + current_high) * 0.5
        return True, exit_price, "SL"

    # TP check
    if direction == 1 and current_high >= tp_price:
        return True, tp_price, "TP"
    if direction == -1 and current_low <= tp_price:
        return True, tp_price, "TP"

    # STALE check (vol-scaled: tighter in high-vol, looser in low-vol)
    if np.isnan(vol_regime_pct):
        vol_regime_pct = 0.5
    if config.TIME_LIMIT_EARLY > 0 and bars_held >= config.TIME_LIMIT_EARLY:
        if direction == 1:
            float_r = (current_close / entry_price) - 1.0
        else:
            float_r = (entry_price - current_close) / entry_price
        adj_stale = config.STALE_THRESHOLD * (1.0 + config.STALE_VOL_SENSITIVITY * (vol_regime_pct - 0.5))
        if float_r < adj_stale:
            return True, current_close, "STALE"

    # TIME check — use bar open to match labels/backtest (exit at next bar's open)
    if bars_held >= config.H:
        time_price = current_open if current_open is not None else current_close
        return True, time_price, "TIME"

    return False, 0.0, ""


# ── Shared exit result helpers ────────────────────────────

def _is_partial_fill(result: dict, original_qty: float, entry_price: float) -> bool:
    """Check if an exit result is a partial fill (non-dust remainder)."""
    filled = result.get("filled")
    if filled is None:
        return False
    if filled >= original_qty:
        return False
    remainder = original_qty - filled
    # Dust check: if remaining notional < $10 (matches entry min), treat as full fill
    if remainder * entry_price < 10.0:
        return False
    return True


def _handle_exit_result(result, symbol, pos, state, reason, bars_held, caller) -> str:
    """Shared exit state-mutation handler. MUST be sync (no await).

    Returns "closed", "partial", or "zero_fill".
    Called inside exit_lock at each exit site.
    """
    from monitoring import record_prediction

    actual_exit = result["price"]
    filled_qty = result.get("filled")
    original_qty = pos["qty"]
    trade_id = pos.get("trade_id", "")

    # Check for zero fill first
    if filled_qty is not None and filled_qty == 0:
        logger.warning("[%s] Zero-fill exit for %s, retaining position", trade_id, symbol)
        pos["_exit_failures"] = pos.get("_exit_failures", 0) + 1
        from metrics import record_exit_failure
        record_exit_failure()
        return "zero_fill"

    # Compute P&L (same formula used by all 3 exit callers)
    d = pos["direction"]
    gross_r = (actual_exit / pos["entry_price"] - 1.0) if d == 1 else \
              (pos["entry_price"] - actual_exit) / pos["entry_price"]
    s_model = compute_exit_slippage(pos, actual_exit)  # tracked for monitoring only
    entry_fee = pos.get("entry_fee", config.FEE_ENTRY)
    net_r = gross_r - (entry_fee + config.FEE_EXIT)  # no model slippage on real fills

    # Funding costs (identical across all callers)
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

    is_partial = _is_partial_fill(result, original_qty, pos["entry_price"])

    if is_partial:
        # Partial fill: book proportional P&L, retain position with reduced qty/bet_amt
        filled_frac = filled_qty / original_qty
        pnl = pos["bet_amt"] * filled_frac * net_r

        state["equity"] += pnl
        # Peak update deferred to AFTER position resize (avoid double-counting)
        from metrics import update_equity
        update_equity(state["equity"])

        # Do NOT append to recent_trade_returns — partial fills are not completed trades
        # Appending would double-count the same trade in Kelly sizing

        try:
            log_trade({
                "trade_id": trade_id,
                "symbol": symbol, "direction": "L" if d == 1 else "S",
                "entry_price": pos["entry_price"], "exit_price": actual_exit,
                "reason": f"{reason}_PARTIAL", "bars_held": bars_held,
                "net_r": round(net_r, 6), "pnl": round(pnl, 2),
                "equity": round(state["equity"], 2),
                "filled_qty": filled_qty, "orig_qty": original_qty,
                "remaining_qty": original_qty - filled_qty,
                "realized_notional": round(pos["bet_amt"] * filled_frac, 2),
                "entry_time": pos.get("entry_time"),
                "model_prob": pos.get("entry_prob"),
                "sl_price": pos.get("sl_price"), "tp_price": pos.get("tp_price"),
                "ts": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as e:
            logger.error("Trade logging failed for %s: %s (state will still be saved)", symbol, e)

        # Do NOT call record_prediction — trade is not complete for monitoring purposes

        # Update position for remaining qty
        pos["last_price"] = actual_exit  # use actual fill price for MTM accuracy
        pos["qty"] = original_qty - filled_qty
        pos["bet_amt"] *= (1 - filled_frac)
        pos.pop("_exit_failures", None)
        # Peak update AFTER resize — MTM now reflects reduced position
        state["peak_equity"] = max(
            state.get("peak_equity", state["equity"]), compute_mtm_equity(state)
        )
        save_state(state)

        dir_str = "L" if d == 1 else "S"
        logger.info("[%s] %s PARTIAL_EXIT (%s) %s filled=%.6f/%.6f pnl=$%+.2f eq=$%.2f",
                    trade_id, symbol, reason, dir_str, filled_qty, original_qty, pnl, state["equity"])
        return "partial"

    # Full fill (or filled is None / dust remainder)
    pnl = pos["bet_amt"] * net_r

    state["equity"] += pnl
    # Peak update deferred to AFTER position deletion (avoid double-counting)
    from metrics import update_equity, record_trade, update_open_positions
    update_equity(state["equity"])

    # Track trade return for Kelly sizing (only on full close)
    recent_rets = state.setdefault("recent_trade_returns", [])
    recent_rets.append(net_r)
    if len(recent_rets) > config.KELLY_LOOKBACK:
        state["recent_trade_returns"] = recent_rets[-config.KELLY_LOOKBACK:]

    try:
        record_prediction(state, pos.get("entry_prob", 0.5), 1 if net_r > 0 else 0, symbol=symbol)
        log_trade({
            "trade_id": trade_id,
            "symbol": symbol, "direction": "L" if d == 1 else "S",
            "entry_price": pos["entry_price"], "exit_price": actual_exit,
            "reason": reason, "bars_held": bars_held,
            "net_r": round(net_r, 6), "pnl": round(pnl, 2),
            "equity": round(state["equity"], 2),
            "qty": original_qty, "bet_amt": pos["bet_amt"],
            "entry_time": pos.get("entry_time"),
            "model_prob": pos.get("entry_prob"),
            "sl_price": pos.get("sl_price"), "tp_price": pos.get("tp_price"),
            "ts": datetime.now(timezone.utc).isoformat(),
        })
    except Exception as e:
        logger.error("Trade logging failed for %s: %s (state will still be saved)", symbol, e)

    dir_str = "L" if d == 1 else "S"
    logger.info("[%s] %s EXIT (%s) %s pnl=$%+.2f net_r=%+.4f eq=$%.2f",
                trade_id, symbol, reason, dir_str, pnl, net_r, state["equity"])

    record_trade(symbol, "L" if d == 1 else "S", reason)

    # Critical state mutations
    pos.pop("_exit_failures", None)
    del state["positions"][symbol]
    # Peak update AFTER deletion — MTM now reflects remaining positions only
    state["peak_equity"] = max(
        state.get("peak_equity", state["equity"]), compute_mtm_equity(state)
    )
    update_open_positions(len(state["positions"]))
    state.setdefault("cooldowns", {})[symbol] = (
        datetime.now(timezone.utc)
        + timedelta(minutes=config.COOLDOWN_BARS * config.BAR_MINUTES)
    ).isoformat()
    save_state(state)
    return "closed"


async def _check_adl_ghost(symbol, pos, state, exec_, caller) -> tuple[bool, str | None]:
    """Check if position was ADL'd/liquidated (ghost on exchange).

    Called after 3 consecutive exit failures. Returns (True, notify_msg) if
    ghost detected and position removed, (False, None) if position still
    exists or check failed. Caller sends notification after releasing exit_lock.

    LOCK NOTE: This function is called inside the shared exit_lock. It holds
    the lock for up to 15s worst-case (3x5s API calls). This is an accepted
    design tradeoff because: (1) trigger requires ADL + 3 consecutive failures
    (extremely rare), (2) all timeouts are bounded via asyncio.wait_for,
    (3) on 15m bars a 15s delay is ~1.7% of one bar.
    """
    from monitoring import record_prediction

    try:
        # Fetch exchange positions with timeout
        exchange_positions = await asyncio.wait_for(
            exec_.exchange.fetch_positions([symbol]), timeout=5
        )

        # Check if position still exists on exchange
        # Normalize symbol (strip :USDT suffix, same as reconcile_exchange_positions)
        for ep in exchange_positions:
            contracts = float(ep.get("contracts", 0) or 0)
            sym = ep.get("symbol", "")
            if ":" in sym:
                sym = sym.split(":")[0]
            if sym == symbol and contracts >= pos["qty"] * 0.01:
                # Position still exists — not a ghost
                logger.info("ADL check: %s still on exchange (%.6f contracts), resetting counter",
                            symbol, contracts)
                pos["_exit_failures"] = 0
                return False, None

        # Ghost detected — position is not on exchange
        logger.warning("ADL/GHOST detected for %s: not on exchange after %d exit failures",
                       symbol, pos.get("_exit_failures", 0))

        # Find exit price (same pattern as reconcile_exchange_positions)
        actual_exit = None
        try:
            since = int((datetime.now(timezone.utc) - timedelta(hours=24)).timestamp() * 1000)
            trades = await asyncio.wait_for(
                exec_.exchange.fetch_my_trades(symbol, since=since, limit=20), timeout=5
            )
            if trades:
                last_trade = trades[-1]
                trade_price = float(last_trade.get("price") or 0)
                if trade_price > 0:
                    actual_exit = trade_price
        except Exception as e:
            logger.warning("ADL ghost: Could not fetch trades for %s: %s", symbol, e)

        # Fallback: use current ticker price
        if actual_exit is None:
            try:
                ticker = await asyncio.wait_for(
                    exec_.exchange.fetch_ticker(symbol), timeout=5
                )
                actual_exit = float(ticker.get("last") or 0)
            except Exception as e:
                logger.error("ADL ghost: Could not fetch ticker for %s: %s", symbol, e)

        # Last resort: assume flat exit
        if not actual_exit or actual_exit <= 0:
            actual_exit = pos["entry_price"]

        # Compute P&L (same formula as all exit paths and startup ghost reconciliation)
        d = pos["direction"]
        trade_id = pos.get("trade_id", "")
        gross_r = (actual_exit / pos["entry_price"] - 1.0) if d == 1 else \
                  (pos["entry_price"] - actual_exit) / pos["entry_price"]
        entry_fee = pos.get("entry_fee", config.FEE_ENTRY)
        net_r = gross_r - (entry_fee + config.FEE_EXIT)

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

        # Synchronous state mutations (all before any await)
        state["equity"] += pnl
        # Peak update deferred to AFTER position deletion (avoid double-counting)
        from metrics import update_equity as _ue, record_trade as _rt, update_open_positions as _uop
        _ue(state["equity"])
        # ADL ghost IS a completed trade for Kelly sizing
        recent_rets = state.setdefault("recent_trade_returns", [])
        recent_rets.append(net_r)
        if len(recent_rets) > config.KELLY_LOOKBACK:
            state["recent_trade_returns"] = recent_rets[-config.KELLY_LOOKBACK:]

        ghost_reason = f"ADL_GHOST_{caller}"
        try:
            record_prediction(state, pos.get("entry_prob", 0.5), 1 if net_r > 0 else 0, symbol=symbol)
            log_trade({
                "trade_id": trade_id,
                "symbol": symbol, "direction": "L" if d == 1 else "S",
                "entry_price": pos["entry_price"], "exit_price": actual_exit,
                "reason": ghost_reason, "bars_held": bars_held,
                "net_r": round(net_r, 6), "pnl": round(pnl, 2),
                "equity": round(state["equity"], 2),
                "qty": pos.get("qty"), "bet_amt": pos.get("bet_amt"),
                "entry_time": pos.get("entry_time"),
                "model_prob": pos.get("entry_prob"),
                "sl_price": pos.get("sl_price"), "tp_price": pos.get("tp_price"),
                "ts": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as e:
            logger.error("Trade logging failed for ghost %s: %s", symbol, e)

        logger.warning("[%s] ADL_GHOST %s pnl=$%+.2f eq=$%.2f (exit=%.2f)",
                        trade_id, symbol, pnl, state["equity"], actual_exit)

        del state["positions"][symbol]
        # Peak update AFTER deletion — MTM reflects remaining positions only
        state["peak_equity"] = max(
            state.get("peak_equity", state["equity"]), compute_mtm_equity(state)
        )
        _rt(symbol, "L" if d == 1 else "S", ghost_reason)
        _uop(len(state["positions"]))
        state.setdefault("cooldowns", {})[symbol] = (
            datetime.now(timezone.utc)
            + timedelta(minutes=config.COOLDOWN_BARS * config.BAR_MINUTES)
        ).isoformat()
        save_state(state)

        # Best-effort DB event + notification
        try:
            from db import enqueue_event
            enqueue_event("adl_ghost", symbol, {"pnl": round(pnl, 2), "trade_id": trade_id})
        except Exception:
            pass
        ghost_msg = f"[{trade_id}] ADL_GHOST: {symbol} removed, pnl=${pnl:+.2f} eq=${state['equity']:.2f}"
        return True, ghost_msg

    except Exception as e:
        logger.warning("ADL ghost check failed for %s: %s (retaining position)", symbol, e)
        return False, None