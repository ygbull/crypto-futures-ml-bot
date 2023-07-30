"""
Live trading bot for Binance USDT-margined futures.
Mirrors the backtest logic exactly: SL/TP/STALE/TIME exits, EMA200 direction,
edge-scaled position sizing, ADX filter, funding-aware.

Supports DRY_RUN mode (paper trading with logging, no real orders).
State is persisted to disk so the bot survives restarts.
"""
import asyncio
import json
import logging
import os
import signal
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from joblib import load

import aiohttp
import config
from data import AsyncExecutor
from features import add_features
from log_setup import setup_logging
from utils import ensure_dir, symbol_to_filename

logger = logging.getLogger("bot")

# ── Config ──────────────────────────────────────────────
DRY_RUN = config.DRY_RUN
STATE_FILE = os.path.join(config.LOG_DIR, "bot_state.json")
TRADE_LOG = os.path.join(config.LOG_DIR, "trades.json")
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")

BAR_MINUTES = {"15m": 15, "5m": 5, "1h": 60, "30m": 30}[config.TIMEFRAME]

# ── Graceful shutdown ──────────────────────────────────
shutdown_event = asyncio.Event()


def _handle_signal(sig, frame):
    shutdown_event.set()


# ── Discord notifications ──────────────────────────────
async def notify(message: str):
    """Send a notification to Discord. Never crashes the bot."""
    if not DISCORD_WEBHOOK_URL:
        return
    try:
        async with aiohttp.ClientSession() as session:
            await session.post(
                DISCORD_WEBHOOK_URL,
                json={"content": message},
                timeout=aiohttp.ClientTimeout(total=5),
            )
    except Exception:
        pass


# ── State persistence ───────────────────────────────────
def save_state(state: dict):
    ensure_dir(config.LOG_DIR)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def load_state() -> dict:
    if os.path.isfile(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"equity": config.TRADE_AMOUNT_USDT * 20, "positions": {}, "cooldowns": {}}


def log_trade(trade: dict):
    ensure_dir(config.LOG_DIR)
    trades = []
    if os.path.isfile(TRADE_LOG):
        with open(TRADE_LOG) as f:
            trades = json.load(f)
    trades.append(trade)
    with open(TRADE_LOG, "w") as f:
        json.dump(trades, f, indent=2, default=str)


# ── Model loading ───────────────────────────────────────
def load_models() -> dict:
    """Load the latest rolling model + feature cols + base rate for each symbol."""
    model_data = {}
    for symbol in config.SYMBOLS:
        path = os.path.join(config.MODEL_DIR, f"{symbol_to_filename(symbol)}.joblib")
        if not os.path.isfile(path):
            logger.warning("No model for %s", symbol)
            continue

        saved = load(path)
        if not isinstance(saved, dict):
            logger.warning("%s: old model format, skipping", symbol)
            continue

        if "models_list" in saved:
            # Rolling models — use the latest one
            latest = max(saved["models_list"], key=lambda m: m["cutoff_idx"])
            model_data[symbol] = {
                "model": latest["model"],
                "base_rate": latest["base_rate"],
                "feature_cols": saved.get("feature_cols", []),
            }
        elif "model" in saved:
            model_data[symbol] = {
                "model": saved["model"],
                "base_rate": saved.get("base_rate", 0.40),
                "feature_cols": saved.get("feature_cols", []),
            }
        else:
            logger.warning("%s: unknown model format", symbol)
            continue

        logger.info("Loaded %s model (base_rate=%.3f)",
                     symbol, model_data[symbol]["base_rate"])
    return model_data


# ── Data fetching ───────────────────────────────────────
async def fetch_symbol_data(symbol: str, exec_: AsyncExecutor, btc_df: pd.DataFrame, macro_df: pd.DataFrame = None):
    """Fetch all data needed for feature computation (same as training)."""
    df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=1200)
    if df.empty or len(df) < 600:
        return None

    funding = await exec_.fetch_funding_rates(symbol, limit=200)
    oi = await exec_.fetch_open_interest(symbol, timeframe="1h", limit=200)

    try:
        cross = await exec_.fetch_cross_exchange_ohlcv(
            symbol, config.TIMEFRAME, limit=1200,
            exchanges=config.CROSS_EXCHANGES
        )
    except Exception:
        cross = {}

    taker_vol = await exec_.fetch_taker_volume(symbol, config.TIMEFRAME, limit=1200)
    ls_ratio = await exec_.fetch_long_short_ratio(symbol, limit=200)
    dvol = await exec_.fetch_dvol(currency=symbol.split("/")[0], limit=500)
    liq = await exec_.fetch_liquidation_bars(symbol)

    htf_dfs = {}
    for tf in config.HTF_TIMEFRAMES:
        htf_dfs[tf] = await exec_.fetch_ohlcv_full(symbol, tf, limit=1200)

    btc_input = btc_df if symbol != "BTC/USDT" else None
    df_feat, feature_cols = add_features(
        df, btc_df=btc_input,
        funding_df=funding, oi_df=oi, cross_dfs=cross,
        taker_vol_df=taker_vol, ls_ratio_df=ls_ratio, htf_dfs=htf_dfs,
        dvol_df=dvol, macro_df=macro_df, liq_df=liq,
    )
    if df_feat.empty:
        return None

    return df_feat, feature_cols


# ── Position management ─────────────────────────────────
def check_exit(pos: dict, current_high: float, current_low: float,
               current_close: float, bars_held: int) -> tuple:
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

    # STALE check
    if bars_held >= config.TIME_LIMIT_EARLY:
        if direction == 1:
            float_r = (current_close / entry_price) - 1.0
        else:
            float_r = (entry_price - current_close) / entry_price
        if float_r < config.STALE_THRESHOLD:
            return True, current_close, "STALE"

    # TIME check
    if bars_held >= config.H:
        return True, current_close, "TIME"

    return False, 0.0, ""


LIMIT_ORDER_WAIT_S = 30  # seconds to wait for limit fill before fallback


async def execute_entry(symbol: str, direction: int, amount_usdt: float,
                        exec_: AsyncExecutor) -> dict | None:
    """Place entry order. Tries post-only limit first, falls back to market."""
    side = "buy" if direction == 1 else "sell"

    if DRY_RUN:
        ticker = await exec_.exchange.fetch_ticker(symbol)
        price = ticker["last"]
        qty = amount_usdt / price
        logger.info("[DRY] %s %.6f %s @ %.2f (limit)", side.upper(), qty, symbol, price)
        return {"price": price, "qty": qty}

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

        # Wait for fill
        await asyncio.sleep(LIMIT_ORDER_WAIT_S)
        order_status = await exec_.exchange.fetch_order(order_id, symbol)

        if order_status["status"] == "closed":
            fill_price = order_status.get("average", limit_price)
            fill_qty = order_status.get("filled", qty)
            logger.info("[LIVE] Limit filled %s @ %.2f (maker fee)", symbol, fill_price)
            return {"price": fill_price, "qty": fill_qty}

        # Not filled — cancel and use market
        await exec_.exchange.cancel_order(order_id, symbol)
        logger.info("[LIVE] Limit not filled, falling back to market for %s", symbol)

        order = await exec_.exchange.create_order(
            symbol, "market", side, qty
        )
        fill_price = order.get("average", ticker["last"])
        fill_qty = order.get("filled", qty)
        logger.info("[LIVE] Market fill %s @ %.2f (taker fee)", symbol, fill_price)
        return {"price": fill_price, "qty": fill_qty}

    except Exception as e:
        logger.error("Entry failed for %s: %s", symbol, e)
        await notify(f"ERROR: Entry failed for {symbol}: {e}")
        return None


async def execute_exit(symbol: str, direction: int, qty: float,
                       exec_: AsyncExecutor) -> dict | None:
    """Place exit order."""
    side = "sell" if direction == 1 else "buy"

    if DRY_RUN:
        ticker = await exec_.exchange.fetch_ticker(symbol)
        price = ticker["last"]
        logger.info("[DRY] Close %s %.6f %s @ %.2f", side.upper(), qty, symbol, price)
        return {"price": price}

    try:
        order = await exec_.exchange.create_order(
            symbol, "market", side, qty, params={"reduceOnly": True}
        )
        fill_price = order.get("average", order.get("price", 0))
        logger.info("[LIVE] Close %s %.6f %s @ %.2f", side.upper(), qty, symbol, fill_price)
        return {"price": fill_price}
    except Exception as e:
        logger.error("Exit failed for %s: %s", symbol, e)
        await notify(f"ERROR: Exit failed for {symbol}: {e}")
        return None


# ── Main loop ───────────────────────────────────────────
async def main():
    setup_logging(log_dir=config.LOG_DIR)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    logger.info("=" * 50)
    logger.info("Live Bot (%s)", "DRY RUN" if DRY_RUN else "LIVE TRADING")
    logger.info("Timeframe: %s | Symbols: %d | SL/TP: %.1f/%.1f ATR",
                config.TIMEFRAME, len(config.SYMBOLS), config.SL_MULT, config.TP_MULT)
    logger.info("=" * 50)

    await notify(f"Bot started ({'DRY RUN' if DRY_RUN else 'LIVE'}) | "
                 f"{len(config.SYMBOLS)} symbols | {config.TIMEFRAME}")

    model_data = load_models()
    if not model_data:
        raise RuntimeError("No models found. Run train.py first.")

    state = load_state()
    exec_ = AsyncExecutor(
        config.EXCHANGE_ID, config.API_KEY, config.API_SECRET,
        config.DEFAULT_MARKET_TYPE
    )

    try:
        cycle = 0
        while not shutdown_event.is_set():
            cycle += 1
            logger.info("Cycle %d | Equity: $%.2f | Open: %d",
                        cycle, state["equity"], len(state["positions"]))

            # Fetch BTC data (needed for altcoin features)
            btc_df = await exec_.fetch_ohlcv_full(
                "BTC/USDT", config.TIMEFRAME, limit=1200
            )
            macro_df = await exec_.fetch_macro_data(lookback_days=365)

            for symbol in config.SYMBOLS:
                if shutdown_event.is_set():
                    break
                try:
                    await process_symbol(symbol, exec_, state, model_data, btc_df, macro_df)
                except Exception as e:
                    logger.error("%s: %s", symbol, e)
                await asyncio.sleep(0.3)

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
        await notify("Bot shutting down")
        save_state(state)
        await exec_.close()


async def process_symbol(symbol: str, exec_: AsyncExecutor, state: dict,
                         model_data: dict, btc_df: pd.DataFrame, macro_df: pd.DataFrame = None):
    """Process one symbol: check exits, then check for new entry."""
    md = model_data.get(symbol)
    if md is None:
        return

    positions = state["positions"]
    cooldowns = state.setdefault("cooldowns", {})

    # ── Check existing position for exit ──
    if symbol in positions:
        pos = positions[symbol]

        # Fetch latest candle for high/low/close
        df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=5)
        if df.empty:
            return

        latest = df.iloc[-1]
        bars_held = pos["bars_held"] + 1
        pos["bars_held"] = bars_held

        should_exit, exit_price, reason = check_exit(
            pos,
            current_high=float(latest["high"]),
            current_low=float(latest["low"]),
            current_close=float(latest["close"]),
            bars_held=bars_held,
        )

        if should_exit:
            result = await execute_exit(symbol, pos["direction"], pos["qty"], exec_)
            if result:
                actual_exit = result["price"]
            else:
                actual_exit = exit_price

            d = pos["direction"]
            gross_r = (actual_exit / pos["entry_price"] - 1.0) if d == 1 else \
                      (pos["entry_price"] - actual_exit) / pos["entry_price"]
            fee_exit = config.FEE_MAKER if reason == "TP" else config.FEE_EXIT
            net_r = gross_r - (config.FEE_ENTRY + fee_exit)
            pnl = pos["bet_amt"] * net_r

            state["equity"] += pnl

            trade_record = {
                "symbol": symbol,
                "direction": "L" if d == 1 else "S",
                "entry_price": pos["entry_price"],
                "exit_price": actual_exit,
                "reason": reason,
                "bars_held": bars_held,
                "net_r": round(net_r, 6),
                "pnl": round(pnl, 2),
                "equity": round(state["equity"], 2),
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            log_trade(trade_record)

            dir_str = "L" if d == 1 else "S"
            logger.info("%s EXIT (%s) %s pnl=$%+.2f net_r=%+.4f eq=$%.2f",
                        symbol, reason, dir_str, pnl, net_r, state["equity"])
            await notify(f"EXIT {symbol} ({reason}) {dir_str} "
                         f"pnl=${pnl:+.2f} eq=${state['equity']:.2f}")

            del positions[symbol]
            cooldowns[symbol] = config.COOLDOWN_BARS
            return

        return  # position still open, skip entry check

    # ── Cooldown check ──
    cd = cooldowns.get(symbol, 0)
    if cd > 0:
        cooldowns[symbol] = cd - 1
        return

    # ── Fetch full data for signal generation ──
    data = await fetch_symbol_data(symbol, exec_, btc_df, macro_df)
    if data is None:
        return
    df_feat, all_feature_cols = data

    # Use saved feature cols from training
    feature_cols = md["feature_cols"] if md["feature_cols"] else all_feature_cols
    last = df_feat.iloc[-1]

    # Ensure all required features exist
    missing = [c for c in feature_cols if c not in df_feat.columns]
    if missing:
        logger.warning("%s: %d missing features, skipping", symbol, len(missing))
        return

    X_last = df_feat.iloc[[-1]][feature_cols].astype(float)

    model = md["model"]
    base_rate = md["base_rate"]
    p = float(model.predict_proba(X_last)[0][1])

    # ── Signal filters (same as backtest) ──
    tau_in = base_rate + config.TAU_EDGE
    no_trade_lo = base_rate - 0.02
    no_trade_hi = base_rate + 0.01

    if no_trade_lo < p < no_trade_hi:
        return
    adx_val = last.get("adx14")
    if adx_val is None or np.isnan(float(adx_val)) or float(adx_val) < config.MIN_ADX:
        return
    if p < tau_in:
        return

    # ── Direction (EMA200 filter) ──
    curr_close = float(last["close"])
    ema_val = last.get("ema200")
    curr_ema = float(ema_val) if ema_val is not None else np.nan
    direction = 1
    if config.ENABLE_SHORTS and config.USE_EMA_FILTER:
        if not np.isnan(curr_ema) and curr_close < curr_ema:
            direction = -1

    # ── Position sizing (edge-scaled) ──
    edge = (p - base_rate) / (1.0 - base_rate)
    scale = max(0.1, min(edge * config.POSITION_SIZE_SCALE, config.MAX_POSITION_SCALE))
    bet_amt = min(config.TRADE_AMOUNT_USDT * scale, state["equity"] * 0.25)

    if bet_amt < 10.0:
        return

    # ── Entry ──
    entry_atr = float(last["atr14"])
    result = await execute_entry(symbol, direction, bet_amt, exec_)
    if result is None:
        return

    entry_price = result["price"]
    qty = result["qty"]

    # SL/TP levels (same as backtest)
    if direction == 1:
        sl_price = entry_price - (entry_atr * config.SL_MULT)
        tp_price = entry_price + (entry_atr * config.TP_MULT)
    else:
        sl_price = entry_price + (entry_atr * config.SL_MULT)
        tp_price = entry_price - (entry_atr * config.TP_MULT)

    positions[symbol] = {
        "entry_price": entry_price,
        "direction": direction,
        "sl_price": sl_price,
        "tp_price": tp_price,
        "entry_atr": entry_atr,
        "bet_amt": bet_amt,
        "qty": qty,
        "bars_held": 0,
        "entry_time": datetime.now(timezone.utc).isoformat(),
    }

    dir_str = "LONG" if direction == 1 else "SHORT"
    logger.info("%s ENTRY %s @ %.2f SL=%.2f TP=%.2f p=%.3f edge=%.3f amt=$%.0f",
                symbol, dir_str, entry_price, sl_price, tp_price, p, edge, bet_amt)
    await notify(f"ENTRY {dir_str} {symbol} @ {entry_price:.2f} "
                 f"SL={sl_price:.2f} TP={tp_price:.2f} amt=${bet_amt:.0f}")


if __name__ == "__main__":
    asyncio.run(main())