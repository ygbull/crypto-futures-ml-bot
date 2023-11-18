"""
Live trading bot for Binance USDT-margined futures.
Mirrors the backtest logic exactly: SL/TP/STALE/TIME exits, EMA200 direction,
edge-scaled position sizing, ADX filter, funding-aware.

Supports DRY_RUN mode (paper trading with logging, no real orders).
State is persisted to disk so the bot survives restarts.
"""
import asyncio
import gc
import json
import logging
import os
import signal
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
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

BAR_MINUTES = config.BAR_MINUTES


def _compute_bars_held(pos: dict) -> int:
    """Compute bars_held from wall-clock time relative to entry_time."""
    entry_time_str = pos.get("entry_time")
    if entry_time_str:
        entry_dt = datetime.fromisoformat(entry_time_str)
        if entry_dt.tzinfo is None:
            entry_dt = entry_dt.replace(tzinfo=timezone.utc)
        elapsed_s = (datetime.now(timezone.utc) - entry_dt).total_seconds()
        return max(0, int(elapsed_s / (BAR_MINUTES * 60)))
    return pos.get("bars_held", 0)


# ── Risk management (mirrors backtest_portfolio.py) ───
def compute_kelly_fraction(recent_returns):
    """Half-Kelly sizing from rolling trade outcomes."""
    if len(recent_returns) < config.KELLY_LOOKBACK:
        return 0.02  # cold start: flat 2% until enough history

    wins = [r for r in recent_returns if r > 0]
    losses = [r for r in recent_returns if r <= 0]

    if not wins or not losses:
        return config.KELLY_MIN_FRAC

    p = len(wins) / len(recent_returns)
    avg_win = sum(wins) / len(wins)
    avg_loss = abs(sum(losses) / len(losses))

    if avg_loss == 0:
        return config.KELLY_MIN_FRAC

    b = avg_win / avg_loss
    kelly_f = (p * b - (1.0 - p)) / b
    half_kelly = kelly_f / 2.0

    return max(config.KELLY_MIN_FRAC, min(half_kelly, config.KELLY_MAX_FRAC))


def compute_vol_scale(daily_returns):
    """Scale factor to target constant annualized volatility."""
    if len(daily_returns) < 10:
        return 1.0

    rets = np.array(daily_returns[-config.VOL_LOOKBACK_DAYS:])
    realized_vol = float(np.std(rets, ddof=1) * np.sqrt(252))

    if realized_vol <= 0 or np.isnan(realized_vol):
        return 1.0

    scale = config.TARGET_VOL / realized_vol
    return max(config.VOL_SCALE_MIN, min(scale, config.VOL_SCALE_MAX))


def compute_dd_scale(equity, peak_equity):
    """Gradual drawdown scaling. Returns multiplier [0.0, 1.0]."""
    if peak_equity <= 0:
        return 1.0

    dd = (equity - peak_equity) / peak_equity

    if dd >= 0:
        return 1.0
    elif dd > config.DD_REDUCE_START:
        return 1.0
    elif dd > config.DD_REDUCE_FULL:
        span = config.DD_REDUCE_FULL - config.DD_REDUCE_START
        frac = (dd - config.DD_REDUCE_START) / span
        return 1.0 - 0.75 * frac
    elif dd > config.DD_HALT:
        span = config.DD_HALT - config.DD_REDUCE_FULL
        frac = (dd - config.DD_REDUCE_FULL) / span
        return 0.25 * (1.0 - frac)
    else:
        return 0.0


# ── Graceful shutdown ──────────────────────────────────
shutdown_event = asyncio.Event()


# _handle_signal removed — signals registered via loop.add_signal_handler in main()
def _handle_signal(sig, frame):
    shutdown_event.set()


# ── Discord notifications ──────────────────────────────
_discord_session: aiohttp.ClientSession | None = None


async def _get_discord_session() -> aiohttp.ClientSession:
    global _discord_session
    if _discord_session is None or _discord_session.closed:
        _discord_session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=5)
        )
    return _discord_session


async def notify(message: str):
    """Send a notification to Discord. Never crashes the bot."""
    if not DISCORD_WEBHOOK_URL:
        return
    try:
        session = await _get_discord_session()
        await session.post(DISCORD_WEBHOOK_URL, json={"content": message})
    except Exception:
        pass


async def close_discord_session():
    global _discord_session
    if _discord_session and not _discord_session.closed:
        await _discord_session.close()
        _discord_session = None


# ── State persistence ───────────────────────────────────
def save_state(state: dict):
    """Atomic write: write to .tmp then rename (POSIX-atomic)."""
    ensure_dir(config.LOG_DIR)
    tmp_file = STATE_FILE + ".tmp"
    with open(tmp_file, "w") as f:
        json.dump(state, f, indent=2, default=str)
    os.replace(tmp_file, STATE_FILE)


def _default_state() -> dict:
    return {
        "equity": config.TRADE_AMOUNT_USDT * 20,
        "peak_equity": config.TRADE_AMOUNT_USDT * 20,
        "positions": {},
        "cooldowns": {},
        "recent_trade_returns": [],   # for Kelly sizing
        "daily_returns": [],          # for vol targeting
        "last_equity_date": None,
        "prev_day_equity": config.TRADE_AMOUNT_USDT * 20,
    }


def load_state() -> dict:
    if os.path.isfile(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, ValueError) as e:
            logger.error("Corrupt state file, starting fresh: %s", e)
    return _default_state()


def log_trade(trade: dict):
    """Append-only JSONL — one JSON object per line, no full-file rewrite."""
    ensure_dir(config.LOG_DIR)
    with open(TRADE_LOG, "a") as f:
        f.write(json.dumps(trade, default=str) + "\n")


# ── Model loading ───────────────────────────────────────
def load_models() -> dict:
    """Load the latest rolling ensemble model + calibrator + feature cols for each symbol."""
    from ensemble import apply_calibrator, predict_ensemble_single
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
            latest = max(saved["models_list"], key=lambda m: m["cutoff_idx"])

            # Ensemble models (new format)
            if "models" in latest and isinstance(latest["models"], dict):
                # Filter by PREDICT_MODELS config (e.g., ["lgbm"] on dual-core)
                models_dict = {k: v for k, v in latest["models"].items()
                               if k in config.PREDICT_MODELS and v is not None}

                # Use subset-specific calibrator if running fewer models than trained
                calibrator = latest.get("calibrator")
                all_types = set(latest["models"].keys())
                active_types = set(models_dict.keys())
                if active_types != all_types:
                    subset_cals = latest.get("subset_calibrators", {})
                    if len(active_types) == 1:
                        single_type = next(iter(active_types))
                        if single_type in subset_cals:
                            calibrator = subset_cals[single_type]
                            logger.info("%s: using %s-specific calibrator", symbol, single_type)
                        else:
                            calibrator = None
                            logger.warning("%s: no subset calibrator for %s, using uncalibrated", symbol, single_type)
                    else:
                        calibrator = None
                        logger.warning("%s: no calibrator for subset %s, using uncalibrated", symbol, active_types)

                model_data[symbol] = {
                    "models": models_dict,
                    "model": latest.get("model"),  # backward compat
                    "calibrator": calibrator,
                    "val_cdfs": latest.get("val_cdfs"),
                    "base_rate": latest["base_rate"],
                    "feature_cols": saved.get("feature_cols", []),
                }
            else:
                # Old single-model format
                model_data[symbol] = {
                    "models": {"xgb": latest["model"]} if latest.get("model") else {},
                    "model": latest.get("model"),
                    "calibrator": latest.get("calibrator"),
                    "base_rate": latest["base_rate"],
                    "feature_cols": saved.get("feature_cols", []),
                }
        elif "model" in saved:
            model_data[symbol] = {
                "models": {"xgb": saved["model"]},
                "model": saved["model"],
                "calibrator": saved.get("calibrator"),
                "base_rate": saved.get("base_rate", 0.40),
                "feature_cols": saved.get("feature_cols", []),
            }
        else:
            logger.warning("%s: unknown model format", symbol)
            continue

        # Validate model-feature consistency
        feature_cols = model_data[symbol].get("feature_cols", [])
        models_dict = model_data[symbol].get("models", {})
        bad_models = []
        for mtype, model in models_dict.items():
            if hasattr(model, "n_features_in_"):
                expected = model.n_features_in_
                if expected > 0 and len(feature_cols) != expected:
                    logger.error("%s/%s: feature mismatch (%d cols vs model expects %d)",
                                 symbol, mtype, len(feature_cols), expected)
                    bad_models.append(mtype)
        for mtype in bad_models:
            del models_dict[mtype]

        if not models_dict and model_data[symbol].get("model") is None:
            logger.error("%s: all models failed validation, skipping", symbol)
            del model_data[symbol]
            continue

        n_models = len(models_dict)
        logger.info("Loaded %s: %d model types, base_rate=%.3f, calibrated=%s",
                     symbol, n_models, model_data[symbol]["base_rate"],
                     model_data[symbol].get("calibrator") is not None)
    return model_data


# ── Data fetching ───────────────────────────────────────
async def _live_safe_fetch(coro, label, fallback=None, timeout=30):
    """Fetch with timeout and fallback. Matches prepare.py:_safe_fetch pattern."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except (asyncio.TimeoutError, Exception) as e:
        logger.warning("%s: %s, using fallback", label, e)
        return fallback if fallback is not None else pd.DataFrame()


async def fetch_symbol_data(symbol: str, exec_: AsyncExecutor, btc_df: pd.DataFrame, macro_df: pd.DataFrame = None, btc_enriched: pd.DataFrame = None):
    """Fetch all data needed for feature computation (same as training)."""
    df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.LIVE_OHLCV_LIMIT)
    if df.empty or len(df) < config.LIVE_OHLCV_LIMIT // 2:
        return None

    # Data freshness circuit breaker
    last_ts = pd.Timestamp(df.iloc[-1]["timestamp"])
    staleness_s = (datetime.now(timezone.utc) - last_ts.to_pydatetime().replace(tzinfo=timezone.utc)).total_seconds()
    if staleness_s > BAR_MINUTES * 60 * 3:
        logger.warning("%s: OHLCV data is %.0f min stale, skipping", symbol, staleness_s / 60)
        return None

    # Concurrent data fetches with per-fetch timeout/fallback
    funding, oi, cross, taker_vol, ls_ratio, dvol, liq = await asyncio.gather(
        _live_safe_fetch(exec_.fetch_funding_rates(symbol, limit=200), f"{symbol} funding"),
        _live_safe_fetch(exec_.fetch_open_interest(symbol, timeframe="1h", limit=200), f"{symbol} OI"),
        _live_safe_fetch(exec_.fetch_cross_exchange_ohlcv(
            symbol, config.TIMEFRAME, limit=config.LIVE_OHLCV_LIMIT,
            exchanges=config.CROSS_EXCHANGES
        ), f"{symbol} cross", fallback={}),
        _live_safe_fetch(exec_.fetch_taker_volume(
            symbol, config.TIMEFRAME, limit=config.LIVE_OHLCV_LIMIT
        ), f"{symbol} taker_vol"),
        _live_safe_fetch(exec_.fetch_long_short_ratio(symbol, limit=200), f"{symbol} ls_ratio"),
        _live_safe_fetch(exec_.fetch_dvol(currency=symbol.split("/")[0], limit=500), f"{symbol} dvol"),
        _live_safe_fetch(exec_.fetch_liquidation_bars(symbol), f"{symbol} liq"),
    )

    htf_results = await asyncio.gather(*[
        _live_safe_fetch(
            exec_.fetch_ohlcv_full(symbol, tf, limit=config.LIVE_OHLCV_LIMIT),
            f"{symbol} HTF {tf}"
        )
        for tf in config.HTF_TIMEFRAMES
    ])
    # Filter out empty HTF results so features.py takes the else branch for missing TFs
    htf_dfs = {tf: df_htf for tf, df_htf in zip(config.HTF_TIMEFRAMES, htf_results)
               if df_htf is not None and not df_htf.empty}

    btc_input = btc_df if symbol != "BTC/USDT" else None
    btc_enr_input = btc_enriched if symbol != "BTC/USDT" else None
    df_feat, feature_cols = add_features(
        df, btc_df=btc_input, btc_enriched=btc_enr_input,
        funding_df=funding, oi_df=oi, cross_dfs=cross,
        taker_vol_df=taker_vol, ls_ratio_df=ls_ratio, htf_dfs=htf_dfs,
        dvol_df=dvol, macro_df=macro_df, liq_df=liq,
    )
    if df_feat.empty:
        return None

    return df_feat, feature_cols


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
    if bars_held >= config.TIME_LIMIT_EARLY:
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


LIMIT_ORDER_WAIT_S = 10  # seconds to wait for limit fill before fallback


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

        # Poll for fill (2s intervals instead of one long sleep)
        order_status = None
        for _ in range(LIMIT_ORDER_WAIT_S // 2):
            await asyncio.sleep(2)
            order_status = await exec_.exchange.fetch_order(order_id, symbol)
            if order_status["status"] == "closed":
                break

        if order_status and order_status["status"] == "closed":
            fill_price = order_status.get("average") or limit_price
            _v = order_status.get("filled"); fill_qty = _v if _v is not None else qty
            logger.info("[LIVE] Limit filled %s @ %.2f (maker fee)", symbol, fill_price)
            return {"price": fill_price, "qty": fill_qty}

        # Not filled (or partially filled) — cancel remainder and use market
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
                            "qty": float(_v if _v is not None else qty)}
                logger.error("Order %s stuck open for %s, aborting entry", order_id, symbol)
                return None
            except Exception:
                logger.error("Cannot verify order %s for %s, aborting entry", order_id, symbol)
                return None

        # Re-fetch to get actual filled amount (handles partial fills)
        cancelled = await exec_.exchange.fetch_order(order_id, symbol)

        # Order may have fully filled between last poll and cancel
        if cancelled["status"] == "closed":
            _v = cancelled.get("filled")
            return {"price": float(cancelled.get("average") or limit_price),
                    "qty": float(_v if _v is not None else qty)}

        already_filled = float(cancelled.get("filled") or 0)
        already_avg = float(cancelled.get("average") or limit_price)
        remaining_qty = qty - already_filled

        if already_filled > 0 and remaining_qty < qty * 0.01:
            logger.info("[LIVE] Partial fill %.6f %s, remainder trivial", already_filled, symbol)
            return {"price": already_avg, "qty": already_filled}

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
        else:
            total_qty = mkt_filled
            avg_price = mkt_price

        logger.info("[LIVE] Market fill %s @ %.2f qty=%.6f (taker fee)", symbol, avg_price, total_qty)
        return {"price": avg_price, "qty": total_qty}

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
        fill_price = order.get("average") or order.get("price") or 0
        if not fill_price or fill_price <= 0:
            logger.error("Exit fill price invalid (%s) for %s, treating as failed", fill_price, symbol)
            await notify(f"ERROR: Exit fill price invalid for {symbol}: {fill_price}")
            return None
        logger.info("[LIVE] Close %s %.6f %s @ %.2f", side.upper(), qty, symbol, fill_price)
        return {"price": fill_price}
    except Exception as e:
        logger.error("Exit failed for %s: %s", symbol, e)
        await notify(f"ERROR: Exit failed for {symbol}: {e}")
        return None


# ── Main loop ───────────────────────────────────────────
async def _watch_one_symbol(symbol, exec_, state, _exit_lock):
    """Watch a single symbol's ticker for exit conditions (runs as independent task)."""
    from monitoring import record_prediction
    ws_errors = 0
    bar_tracker = {"high": 0.0, "low": float("inf"), "bar_start": 0, "open": 0.0}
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
            bar_start_epoch = int(datetime.now(timezone.utc).timestamp()) // (BAR_MINUTES * 60) * (BAR_MINUTES * 60)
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
                async with _exit_lock:
                    if symbol not in positions:
                        return
                    pos = positions[symbol]
                    logger.info("WS EXIT TRIGGER %s (%s) @ %.2f", symbol, reason, exit_price)
                    result = await execute_exit(symbol, pos["direction"], pos["qty"], exec_)
                    if result is None:
                        logger.error("WS exit failed for %s, retaining position", symbol)
                        await notify(f"ERROR: WS exit failed for {symbol}, will retry")
                        continue
                    actual_exit = result["price"]

                    d = pos["direction"]
                    gross_r = (actual_exit / pos["entry_price"] - 1.0) if d == 1 else \
                              (pos["entry_price"] - actual_exit) / pos["entry_price"]
                    s_model = compute_exit_slippage(pos, actual_exit)  # tracked for monitoring only
                    net_r = gross_r - (config.FEE_ENTRY + config.FEE_EXIT)  # no model slippage on real fills

                    bars_held_actual = bars_held
                    if bars_held_actual > 0:
                        hold_minutes = bars_held_actual * BAR_MINUTES
                        n_settlements = hold_minutes / 480.0
                        fr_list = pos.get("funding_rates", [pos.get("entry_funding_rate", 0.0)])
                        avg_funding = float(np.nanmean(fr_list)) if fr_list else 0.0
                        if np.isnan(avg_funding):
                            avg_funding = 0.0
                        if pos["direction"] == 1:
                            net_r -= n_settlements * avg_funding
                        else:
                            net_r += n_settlements * avg_funding

                    pnl = pos["bet_amt"] * net_r

                    state["equity"] += pnl
                    state["peak_equity"] = max(
                        state.get("peak_equity", state["equity"]), state["equity"]
                    )
                    recent_rets = state.setdefault("recent_trade_returns", [])
                    recent_rets.append(net_r)
                    if len(recent_rets) > config.KELLY_LOOKBACK:
                        state["recent_trade_returns"] = recent_rets[-config.KELLY_LOOKBACK:]

                    record_prediction(state, pos.get("entry_prob", 0.5), 1 if net_r > 0 else 0, symbol=symbol)

                    log_trade({
                        "symbol": symbol, "direction": "L" if d == 1 else "S",
                        "entry_price": pos["entry_price"], "exit_price": actual_exit,
                        "reason": f"WS_{reason}", "bars_held": bars_held,
                        "net_r": round(net_r, 6), "pnl": round(pnl, 2),
                        "equity": round(state["equity"], 2),
                        "ts": datetime.now(timezone.utc).isoformat(),
                    })

                    logger.info("%s WS_EXIT (%s) pnl=$%+.2f eq=$%.2f",
                                symbol, reason, pnl, state["equity"])

                    # Critical state mutations — complete before any await
                    del positions[symbol]
                    state.setdefault("cooldowns", {})[symbol] = (
                        datetime.now(timezone.utc)
                        + timedelta(minutes=config.COOLDOWN_BARS * BAR_MINUTES)
                    ).isoformat()
                    save_state(state)

                    # Notification is best-effort — safe to fail/cancel
                    try:
                        await notify(f"WS EXIT {symbol} ({reason}) pnl=${pnl:+.2f}")
                    except asyncio.CancelledError:
                        pass  # state already saved
                    return  # position closed, task done

        except asyncio.TimeoutError:
            continue  # retry watch without killing task or resetting bar_tracker
        except asyncio.CancelledError:
            if shutdown_event.is_set():
                return
            raise  # propagate non-shutdown cancellations
        except Exception as e:
            if "closed" not in str(e).lower():
                logger.debug("WS watcher %s: %s", symbol, e)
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


async def reconcile_exchange_positions(state, exec_):
    """Reconcile state with actual exchange positions at startup."""
    if DRY_RUN:
        logger.info("Reconciliation skipped (DRY_RUN)")
        return

    # Cancel any orphaned open orders from prior crash
    try:
        open_orders = await exec_.exchange.fetch_open_orders()
        for oo in open_orders:
            sym = oo.get("symbol", "")
            oid = oo.get("id", "")
            try:
                await exec_.exchange.cancel_order(oid, sym)
                logger.warning("RECONCILE: Cancelled orphaned order %s for %s", oid, sym)
                await notify(f"RECONCILE: Cancelled orphaned order {oid} for {sym}")
            except Exception as cancel_err:
                logger.error("RECONCILE: Failed to cancel order %s for %s: %s", oid, sym, cancel_err)
    except Exception as e:
        logger.warning("RECONCILE: Could not fetch open orders: %s", e)

    positions = state.get("positions", {})
    try:
        exchange_positions = await exec_.exchange.fetch_positions()
    except Exception as e:
        logger.error("Position reconciliation failed: %s", e)
        await notify(f"WARNING: Position reconciliation failed: {e}")
        return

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
            logger.warning("RECONCILE: %s in state but not on exchange (ghost), computing P&L", sym)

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
            net_r = gross_r - (config.FEE_ENTRY + config.FEE_EXIT)

            # Funding costs (same as WS/polling/crash recovery)
            bars_held = _compute_bars_held(pos)
            if bars_held > 0:
                hold_minutes = bars_held * BAR_MINUTES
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
            state["peak_equity"] = max(
                state.get("peak_equity", state["equity"]), state["equity"]
            )
            recent_rets = state.setdefault("recent_trade_returns", [])
            recent_rets.append(net_r)

            log_trade({
                "symbol": sym, "direction": "L" if d == 1 else "S",
                "entry_price": pos["entry_price"], "exit_price": actual_exit,
                "reason": "GHOST_RECONCILE", "bars_held": bars_held,
                "net_r": round(net_r, 6), "pnl": round(pnl, 2),
                "equity": round(state["equity"], 2),
                "ts": datetime.now(timezone.utc).isoformat(),
            })

            logger.warning("RECONCILE: Ghost %s pnl=$%+.2f eq=$%.2f (exit=%.2f)",
                            sym, pnl, state["equity"], actual_exit)
            await notify(f"RECONCILE: Ghost {sym} pnl=${pnl:+.2f} eq=${state['equity']:.2f}")
            del positions[sym]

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

            positions[sym] = {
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


async def main():
    setup_logging(log_dir=config.LOG_DIR)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, shutdown_event.set)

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
            logger.warning("  Closing stale %s (held %d bars, limit %d)",
                           sym, bars, config.STALE_POSITION_BARS)
            if not DRY_RUN:
                try:
                    result = await execute_exit(sym, pos["direction"], pos["qty"], exec_)
                except Exception as e:
                    logger.error("  Failed to close %s: %s", sym, e)
                    continue  # don't delete, retry next restart
                if result is None:
                    logger.error("  Exit returned None for %s, retaining position", sym)
                    continue  # don't delete

                # Compute P&L from actual fill
                actual_exit = result["price"]
                d = pos["direction"]
                gross_r = (actual_exit / pos["entry_price"] - 1.0) if d == 1 else \
                          (pos["entry_price"] - actual_exit) / pos["entry_price"]
                s_model = compute_exit_slippage(pos, actual_exit)  # tracked for monitoring only
                net_r = gross_r - (config.FEE_ENTRY + config.FEE_EXIT)  # no model slippage on real fills

                # Funding costs (same as WS/polling exit paths)
                if bars > 0:
                    hold_minutes = bars * BAR_MINUTES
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
                state["peak_equity"] = max(
                    state.get("peak_equity", state["equity"]), state["equity"]
                )
                recent_rets = state.setdefault("recent_trade_returns", [])
                recent_rets.append(net_r)

                log_trade({
                    "symbol": sym, "direction": "L" if d == 1 else "S",
                    "entry_price": pos["entry_price"], "exit_price": actual_exit,
                    "reason": "CRASH_RECOVERY", "bars_held": bars,
                    "net_r": round(net_r, 6), "pnl": round(pnl, 2),
                    "equity": round(state["equity"], 2),
                    "ts": datetime.now(timezone.utc).isoformat(),
                })
                logger.info("  Closed stale %s pnl=$%+.2f eq=$%.2f", sym, pnl, state["equity"])
                del positions[sym]
            else:
                # DRY_RUN: simulate PnL using entry price (conservative: assume flat exit)
                net_r = -(config.FEE_ENTRY + config.FEE_EXIT)
                pnl = pos.get("bet_amt", 0) * net_r
                state["equity"] += pnl
                state["peak_equity"] = max(
                    state.get("peak_equity", state["equity"]), state["equity"]
                )
                recent_rets = state.setdefault("recent_trade_returns", [])
                recent_rets.append(net_r)
                logger.info("  [DRY] Closed stale %s pnl=$%+.2f eq=$%.2f", sym, pnl, state["equity"])
                del positions[sym]
            await notify(f"CRASH RECOVERY: closed stale {sym} (held {bars} bars)")
        save_state(state)

    # Shared lock to prevent WS and polling from exiting same position
    exit_lock = asyncio.Lock()

    # Start WebSocket position watcher (non-blocking, concurrent with polling)
    ws_task = asyncio.create_task(watch_positions(exec_, state, _exit_lock=exit_lock))
    logger.info("WebSocket position watcher started")

    try:
        cycle = 0
        while not shutdown_event.is_set():
            cycle += 1
            logger.info("Cycle %d | Equity: $%.2f | Open: %d",
                        cycle, state["equity"], len(state["positions"]))

            # Fetch BTC data (needed for altcoin features)
            btc_df = await exec_.fetch_ohlcv_full(
                "BTC/USDT", config.TIMEFRAME, limit=config.LIVE_OHLCV_LIMIT
            )
            macro_df = await exec_.fetch_macro_data(lookback_days=365)

            # Pre-compute BTC features once (avoid recomputing for each altcoin)
            btc_enriched = None
            if btc_df is not None and not btc_df.empty:
                from features import _safe_logret, M
                _btc = btc_df[["timestamp", "close", "volume"]].copy().sort_values("timestamp")
                _btc = _btc.rename(columns={"close": "btc_close", "volume": "btc_volume"})
                _btc["btc_r1"] = _safe_logret(_btc["btc_close"])
                _btc["btc_r12"] = np.log(_btc["btc_close"] / _btc["btc_close"].shift(12 * M))
                _btc["btc_vol_96"] = _btc["btc_r1"].rolling(96 * M).std(ddof=0)
                btc_enriched = _btc

            for symbol in config.SYMBOLS:
                if shutdown_event.is_set():
                    break
                try:
                    await process_symbol(symbol, exec_, state, model_data, btc_df, macro_df,
                                        exit_lock=exit_lock, btc_enriched=btc_enriched)
                except Exception as e:
                    logger.error("%s: %s", symbol, e)

            # Single gc.collect after all symbols (deferred from per-symbol)
            gc.collect()

            # Periodic monitoring check (every ~24 cycles = ~24 minutes)
            if cycle % 24 == 0:
                from monitoring import check_auc_alert, check_symbol_auc
                auc_result = check_auc_alert(state)
                if auc_result["auc"] is not None:
                    logger.info("Monitoring: AUC=%.3f (%d preds)",
                                auc_result["auc"], auc_result["n_predictions"])
                if auc_result.get("alert"):
                    await notify(f"Model degradation: AUC={auc_result['auc']:.3f}")
                halt_action = _update_auc_halt(state, auc_result)
                if halt_action == "halted":
                    logger.warning("ENTRY HALTED: AUC=%.3f < %.3f",
                                   auc_result["auc"], config.AUC_HALT_THRESHOLD)
                    await notify(f"ENTRY HALTED: AUC={auc_result['auc']:.3f}")
                elif halt_action == "resumed":
                    logger.info("ENTRY RESUMED: AUC=%.3f recovered", auc_result["auc"])
                    await notify(f"ENTRY RESUMED: AUC={auc_result['auc']:.3f} recovered")

                # Per-symbol AUC check
                sym_aucs = check_symbol_auc(state)
                for sym, info in sym_aucs.items():
                    if info["auc"] is not None and info["auc"] < 0.52:
                        logger.warning("Symbol %s AUC=%.3f (%d trades) - below threshold",
                                       sym, info["auc"], info["n"])
                        await notify(f"Symbol {sym} AUC={info['auc']:.3f} below threshold")

            # Track daily portfolio returns for vol targeting
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            last_date = state.get("last_equity_date")
            if last_date is not None and today != last_date:
                prev_eq = state.get("prev_day_equity", state["equity"])
                if prev_eq > 0:
                    day_ret = (state["equity"] - prev_eq) / prev_eq
                    daily_rets = state.setdefault("daily_returns", [])
                    daily_rets.append(day_ret)
                    if len(daily_rets) > config.VOL_LOOKBACK_DAYS:
                        state["daily_returns"] = daily_rets[-config.VOL_LOOKBACK_DAYS:]
                state["prev_day_equity"] = state["equity"]
            state["last_equity_date"] = today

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
        try:
            await asyncio.wait_for(exec_.close(), timeout=5)
        except (asyncio.TimeoutError, Exception):
            logger.error("Timeout closing exchange connection")
        await close_discord_session()


async def process_symbol(symbol: str, exec_: AsyncExecutor, state: dict,
                         model_data: dict, btc_df: pd.DataFrame, macro_df: pd.DataFrame = None,
                         exit_lock: asyncio.Lock = None, btc_enriched: pd.DataFrame = None):
    """Process one symbol: check exits, then check for new entry."""
    md = model_data.get(symbol)
    if md is None:
        return

    positions = state["positions"]
    cooldowns = state.setdefault("cooldowns", {})

    # ── Check existing position for exit ──
    if symbol in positions:
        pos = positions[symbol]

        # Fetch enough bars for vol regime computation (matches features.py formula)
        vol_regime_limit = 288 * config.BAR_MULT + 5  # ~1157 bars for 15m
        df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=vol_regime_limit)
        if df.empty:
            return

        # Re-check position after await (WS may have closed it)
        if symbol not in positions:
            return

        latest = df.iloc[-1]
        bars_held = _compute_bars_held(pos)
        pos["bars_held"] = bars_held

        # Track funding rate over hold period (matches backtest averaging)
        fr_val = latest.get("funding_rate") if "funding_rate" in df.columns else None
        if fr_val is not None and not np.isnan(float(fr_val)):
            fr_list = pos.setdefault("funding_rates", [])
            fr_list.append(float(fr_val))
            if len(fr_list) > 2 * config.H:
                pos["funding_rates"] = fr_list[-config.H:]

        # Compute current vol_regime_pct from OHLCV (matches features.py exactly)
        # features.py: r1_vol_96 = log_return.rolling(96 * M).std(ddof=0)
        # features.py: vol_regime_pct = rolling_pct_rank(r1_vol_96, 192 * M)
        M = config.BAR_MULT
        vol_window = 96 * M   # 384 bars for 15m
        rank_window = 192 * M  # 768 bars for 15m
        if len(df) >= vol_window + rank_window:
            log_r = np.log(df["close"] / df["close"].shift(1))
            vol_series = log_r.rolling(vol_window).std(ddof=0)
            current_val = vol_series.iloc[-1]
            if current_val == current_val:  # not NaN
                window_vals = vol_series.iloc[-rank_window:].dropna().values
                if len(window_vals) > 0:
                    vol_pct = float(np.sum(window_vals <= current_val) / len(window_vals))
                else:
                    vol_pct = pos.get("entry_vol_regime", 0.5)
            else:
                vol_pct = pos.get("entry_vol_regime", 0.5)
        else:
            vol_pct = pos.get("entry_vol_regime", 0.5)
        if np.isnan(vol_pct):
            vol_pct = 0.5
        pos["current_vol_regime"] = vol_pct

        should_exit, exit_price, reason = check_exit(
            pos,
            current_high=float(latest["high"]),
            current_low=float(latest["low"]),
            current_close=float(latest["close"]),
            bars_held=bars_held,
            current_open=float(latest["open"]),
            vol_regime_pct=vol_pct,
        )

        if should_exit:
            async with exit_lock:
                # Re-check under lock — WS may have exited between check and lock
                if symbol not in positions:
                    return
                pos = positions[symbol]  # re-read under lock

                result = await execute_exit(symbol, pos["direction"], pos["qty"], exec_)
                if result is None:
                    logger.error("Exit failed for %s, retaining position", symbol)
                    await notify(f"ERROR: Exit failed for {symbol}, will retry")
                    return

                actual_exit = result["price"]

                d = pos["direction"]
                gross_r = (actual_exit / pos["entry_price"] - 1.0) if d == 1 else \
                          (pos["entry_price"] - actual_exit) / pos["entry_price"]
                s_model = compute_exit_slippage(pos, actual_exit)  # tracked for monitoring only
                net_r = gross_r - (config.FEE_ENTRY + config.FEE_EXIT)  # no model slippage on real fills

                # Funding costs (averaged over hold period, matches backtest)
                if bars_held > 0:
                    hold_minutes = bars_held * BAR_MINUTES
                    n_settlements = hold_minutes / 480.0
                    fr_list = pos.get("funding_rates", [pos.get("entry_funding_rate", 0.0)])
                    avg_funding = float(np.nanmean(fr_list)) if fr_list else 0.0
                    if np.isnan(avg_funding):
                        avg_funding = 0.0
                    if pos["direction"] == 1:
                        net_r -= n_settlements * avg_funding
                    else:
                        net_r += n_settlements * avg_funding

                pnl = pos["bet_amt"] * net_r

                state["equity"] += pnl
                state["peak_equity"] = max(
                    state.get("peak_equity", state["equity"]), state["equity"]
                )

                # Track trade return for Kelly sizing (strictly causal)
                recent_rets = state.setdefault("recent_trade_returns", [])
                recent_rets.append(net_r)
                if len(recent_rets) > config.KELLY_LOOKBACK:
                    state["recent_trade_returns"] = recent_rets[-config.KELLY_LOOKBACK:]

                # Record prediction for monitoring (prob stored at entry)
                from monitoring import record_prediction
                entry_prob = pos.get("entry_prob", 0.5)
                outcome = 1 if net_r > 0 else 0
                record_prediction(state, entry_prob, outcome, symbol=symbol)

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

                # Critical state mutations — complete before any await
                del positions[symbol]
                cooldowns[symbol] = (
                    datetime.now(timezone.utc)
                    + timedelta(minutes=config.COOLDOWN_BARS * BAR_MINUTES)
                ).isoformat()
                save_state(state)

                # Notification is best-effort — safe to fail/cancel
                try:
                    await notify(f"EXIT {symbol} ({reason}) {dir_str} "
                                 f"pnl=${pnl:+.2f} eq=${state['equity']:.2f}")
                except asyncio.CancelledError:
                    pass  # state already saved
            return

        return  # position still open, skip entry check

    # ── Auto-halt check (AUC degradation) ──
    if state.get("entry_halted"):
        return

    # ── Portfolio constraints (same as backtest_portfolio.py) ──
    if len(positions) >= config.MAX_CONCURRENT:
        return
    bucket = config.get_bucket(symbol)
    bucket_count = sum(1 for s in positions if config.get_bucket(s) == bucket)
    if bucket_count >= config.MAX_PER_BUCKET:
        return

    # ── Cooldown check (time-based, matches bar-based cooldown in backtest) ──
    cd_expiry = cooldowns.get(symbol)
    if cd_expiry:
        if not isinstance(cd_expiry, str):
            # Legacy int cooldown from old state — convert to expired
            del cooldowns[symbol]
        elif datetime.now(timezone.utc) < datetime.fromisoformat(cd_expiry):
            return
        else:
            del cooldowns[symbol]

    # ── Per-symbol AUC auto-disable ──
    from monitoring import check_symbol_auc
    sym_aucs = check_symbol_auc(state, min_samples=50)
    sym_auc_info = sym_aucs.get(symbol)
    if sym_auc_info and sym_auc_info.get("auc") is not None and sym_auc_info["auc"] < 0.51:
        logger.info("%s: AUC=%.3f < 0.51 over %d trades, skipping entry",
                    symbol, sym_auc_info["auc"], sym_auc_info["n"])
        return

    # ── Model staleness guard ──
    from monitoring import check_model_staleness
    meta_path = os.path.join(config.MODEL_DIR, f"{symbol_to_filename(symbol)}.meta.json")
    if os.path.isfile(meta_path):
        is_stale, age_days = check_model_staleness(meta_path, max_age_days=30)
        if is_stale:
            logger.warning("%s: model is %d days old -- consider retraining", symbol, age_days)

    # ── Fetch full data for signal generation ──
    data = await fetch_symbol_data(symbol, exec_, btc_df, macro_df, btc_enriched=btc_enriched)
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
        del df_feat
        return

    X_last = df_feat.iloc[[-1]][feature_cols].astype(float)
    # Free large DataFrame — only last row and X_last needed from here
    del df_feat

    # Feature drift check
    from monitoring import check_feature_drift
    drift_alerts = check_feature_drift(X_last, feature_cols)
    if drift_alerts:
        logger.warning("%s: feature drift detected: %s", symbol, ", ".join(drift_alerts[:5]))
        if any("NaN" in a or "MISSING" in a for a in drift_alerts):
            return  # skip trade on bad data

    base_rate = md["base_rate"]
    models_dict = md.get("models", {})
    if models_dict:
        from ensemble import predict_ensemble_single, apply_calibrator
        val_cdfs = md.get("val_cdfs")
        p = predict_ensemble_single(models_dict, X_last, val_cdfs=val_cdfs)
        calibrator = md.get("calibrator")
        if calibrator is not None and config.CALIBRATE_PROBS:
            p = float(apply_calibrator(calibrator, np.array([p]))[0])
    elif md.get("model") is not None:
        p = float(md["model"].predict_proba(X_last)[0][1])
    else:
        return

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

    # ── Equity & drawdown check ──
    if state["equity"] <= 0:
        logger.error("Equity depleted ($%.2f), no new trades", state["equity"])
        return

    peak_eq = state.get("peak_equity", state["equity"])
    dd_scale = compute_dd_scale(state["equity"], peak_eq)
    if dd_scale <= 0:
        logger.info("%s: trading halted (DD scale = 0)", symbol)
        return

    # ── Position sizing ──
    edge = (p - base_rate) / (1.0 - base_rate)

    sizing_mode = config.LIVE_SIZING_MODE
    if sizing_mode == "kelly":
        recent_rets = state.get("recent_trade_returns", [])
        kelly_frac = compute_kelly_fraction(recent_rets)
        bet_amt = state["equity"] * kelly_frac
    elif sizing_mode == "fractional":
        bet_amt = state["equity"] * config.FRAC_PER_TRADE
    else:  # "fixed"
        scale = max(0.1, min(edge * config.POSITION_SIZE_SCALE,
                             config.MAX_POSITION_SCALE))
        bet_amt = min(config.BASE_BET * scale, state["equity"])

    # Apply vol targeting and DD scaling
    vol_scale = compute_vol_scale(state.get("daily_returns", []))
    bet_amt *= vol_scale * dd_scale

    # Confidence-weighted sizing (live only — not in backtest)
    if config.LIVE_CONFIDENCE_SIZING:
        confidence_scale = min(edge / 0.15, 1.5)
        bet_amt *= max(0.5, confidence_scale)

    if bet_amt < 10.0:
        return

    # ── Entry ──
    entry_atr = float(last["atr14"])
    if np.isnan(entry_atr) or entry_atr <= 0:
        logger.warning("%s: invalid ATR (%.4f), skipping entry", symbol, entry_atr)
        return
    ticker_price = float(last["close"])  # reference price before order
    result = await execute_entry(symbol, direction, bet_amt, exec_)
    if result is None:
        return

    entry_price = result["price"]
    qty = result["qty"]

    # Slippage tracking
    expected_slip = config.SLIPPAGE_ALPHA * (entry_atr / entry_price)
    actual_slip = abs(entry_price - ticker_price) / ticker_price
    slip_log = state.setdefault("slippage_log", [])
    slip_log.append({"symbol": symbol, "expected": expected_slip,
                     "actual": actual_slip,
                     "ts": datetime.now(timezone.utc).isoformat()})
    if len(slip_log) > 500:
        state["slippage_log"] = slip_log[-200:]

    # SL/TP levels (same as backtest)
    if direction == 1:
        sl_price = entry_price - (entry_atr * config.SL_MULT)
        tp_price = entry_price + (entry_atr * config.TP_MULT)
    else:
        sl_price = entry_price + (entry_atr * config.SL_MULT)
        tp_price = entry_price - (entry_atr * config.TP_MULT)

    # Store funding rate at entry for PnL calculation (same as backtest)
    funding_val = last.get("funding_rate")
    entry_funding = float(funding_val) if funding_val is not None and not np.isnan(float(funding_val)) else 0.0

    actual_notional = qty * entry_price

    # Re-check MAX_CONCURRENT after await points (check-then-act guard)
    if len(positions) >= config.MAX_CONCURRENT:
        logger.warning("%s: MAX_CONCURRENT reached after entry, closing", symbol)
        rollback_result = await execute_exit(symbol, direction, qty, exec_)
        if rollback_result is not None:
            return  # successfully rolled back, no position to track
        logger.error("%s: rollback exit failed, adding to state for WS monitoring", symbol)
        # Fall through to add position to state so it gets monitored and exited

    positions[symbol] = {
        "entry_price": entry_price,
        "direction": direction,
        "sl_price": sl_price,
        "tp_price": tp_price,
        "entry_atr": entry_atr,
        "bet_amt": actual_notional,
        "qty": qty,
        "bars_held": 0,
        "entry_time": datetime.now(timezone.utc).isoformat(),
        "entry_prob": p,  # stored for monitoring
        "entry_funding_rate": entry_funding,  # backward compat
        "funding_rates": [entry_funding],  # track over hold period (matches backtest avg)
        "entry_vol_regime": float(last.get("vol_regime_pct", 0.5)) if "vol_regime_pct" in last.index else 0.5,
    }

    save_state(state)  # Persist immediately — survive crash between entry and next cycle

    dir_str = "LONG" if direction == 1 else "SHORT"
    logger.info("%s ENTRY %s @ %.2f SL=%.2f TP=%.2f p=%.3f edge=%.3f amt=$%.0f",
                symbol, dir_str, entry_price, sl_price, tp_price, p, edge, bet_amt)
    await notify(f"ENTRY {dir_str} {symbol} @ {entry_price:.2f} "
                 f"SL={sl_price:.2f} TP={tp_price:.2f} amt=${bet_amt:.0f}")


if __name__ == "__main__":
    asyncio.run(main())