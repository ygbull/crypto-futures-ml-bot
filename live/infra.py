"""Infrastructure: state persistence, notifications, model loading, signals."""
import asyncio
import json
import logging
import os
import numpy as np
from datetime import datetime, timezone
from joblib import load

import aiohttp
import config
from utils import ensure_dir, symbol_to_filename

logger = logging.getLogger("bot.infra")

# ── Config ──────────────────────────────────────────────
STATE_FILE = os.path.join(config.LOG_DIR, "bot_state.json")
TRADE_LOG = os.path.join(config.LOG_DIR, "trades.json")
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")


def _compute_bars_held(pos: dict) -> int:
    """Compute bars_held from wall-clock time relative to entry_time."""
    entry_time_str = pos.get("entry_time")
    if entry_time_str:
        entry_dt = datetime.fromisoformat(entry_time_str)
        if entry_dt.tzinfo is None:
            entry_dt = entry_dt.replace(tzinfo=timezone.utc)
        elapsed_s = (datetime.now(timezone.utc) - entry_dt).total_seconds()
        return max(0, int(elapsed_s / (config.BAR_MINUTES * 60)))
    return pos.get("bars_held", 0)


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
    """Append-only JSONL + non-blocking DB enqueue."""
    ensure_dir(config.LOG_DIR)
    with open(TRADE_LOG, "a") as f:
        f.write(json.dumps(trade, default=str) + "\n")
    # Non-blocking DB enqueue (fire-and-forget)
    try:
        from db import enqueue_trade
        enqueue_trade(trade)
    except Exception:
        pass


# ── Model loading ───────────────────────────────────────
def _select_calibrator(latest_window: dict, active_model_types: set):
    """Select the appropriate calibrator for the active model subset.

    Must be called AFTER feature-based model pruning to ensure the calibrator
    matches the final active model set.
    """
    all_types = set(latest_window.get("models", {}).keys())
    calibrator = latest_window.get("calibrator")

    if active_model_types == all_types:
        return calibrator  # full ensemble, use full calibrator

    subset_cals = latest_window.get("subset_calibrators", {})
    if len(active_model_types) == 1:
        single_type = next(iter(active_model_types))
        if single_type in subset_cals:
            logger.info("Using %s-specific calibrator (post-validation)", single_type)
            return subset_cals[single_type]
        else:
            logger.warning("No subset calibrator for %s, using uncalibrated (post-validation)", single_type)
            return None
    else:
        logger.warning("No calibrator for subset %s, using uncalibrated (post-validation)", active_model_types)
        return None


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
            _is_rolling_ensemble = False
            if "models" in latest and isinstance(latest["models"], dict):
                _is_rolling_ensemble = True
                # Filter by PREDICT_MODELS config (e.g., ["lgbm"] on dual-core)
                models_dict = {k: v for k, v in latest["models"].items()
                               if k in config.PREDICT_MODELS and v is not None}

                # Placeholder calibrator — will be re-selected after feature pruning
                calibrator = latest.get("calibrator")

                model_data[symbol] = {
                    "models": models_dict,
                    "model": latest.get("model"),  # backward compat
                    "calibrator": calibrator,
                    "val_cdfs": latest.get("val_cdfs"),
                    "base_rate": latest["base_rate"],
                    "feature_cols": saved.get("feature_cols", []),
                }
            else:
                # Old single-model format (no _is_rolling_ensemble)
                model_data[symbol] = {
                    "models": {"xgb": latest["model"]} if latest.get("model") else {},
                    "model": latest.get("model"),
                    "calibrator": latest.get("calibrator"),
                    "base_rate": latest["base_rate"],
                    "feature_cols": saved.get("feature_cols", []),
                }
        elif "model" in saved:
            _is_rolling_ensemble = False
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

        # Re-select calibrator AFTER feature pruning (only for rolling ensemble)
        if _is_rolling_ensemble and models_dict:
            model_data[symbol]["calibrator"] = _select_calibrator(
                latest, set(models_dict.keys())
            )

        if not models_dict and model_data[symbol].get("model") is None:
            logger.error("%s: all models failed validation, skipping", symbol)
            del model_data[symbol]
            continue

        n_models = len(models_dict)
        logger.info("Loaded %s: %d model types, base_rate=%.3f, calibrated=%s",
                     symbol, n_models, model_data[symbol]["base_rate"],
                     model_data[symbol].get("calibrator") is not None)
    return model_data