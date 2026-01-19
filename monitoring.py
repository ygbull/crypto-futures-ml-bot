"""
Model monitoring: rolling AUC, feature drift, stale model detection.
Used by live_bot.py to detect degradation and trigger alerts.
"""
import json
import logging
import os
from datetime import datetime, timezone
import numpy as np

import config

logger = logging.getLogger("bot.monitor")

RETRAIN_FLAG = os.path.join(config.LOG_DIR, "RETRAIN_NEEDED")


def compute_rolling_auc(predictions, min_samples=None):
    """
    Compute AUC from list of (predicted_prob, actual_outcome) tuples.
    Returns AUC or None if insufficient data.
    """
    if min_samples is None:
        min_samples = config.AUC_MIN_SAMPLES_GLOBAL
    if len(predictions) < min_samples:
        return None

    from sklearn.metrics import roc_auc_score
    probs = np.array([p[0] for p in predictions])
    outcomes = np.array([p[1] for p in predictions])

    # Need both classes present
    if len(set(outcomes)) < 2:
        return None

    try:
        return float(roc_auc_score(outcomes, probs))
    except ValueError:
        return None


def check_model_staleness(meta_path, max_age_days=30):
    """Check if model is older than max_age_days. Returns (is_stale, age_days)."""
    try:
        with open(meta_path) as f:
            meta = json.load(f)
        trained_at = meta.get("trained_at")
        if trained_at is None:
            return True, -1
        trained_dt = datetime.fromisoformat(trained_at)
        age = (datetime.now(timezone.utc) - trained_dt).days
        return age > max_age_days, age
    except (FileNotFoundError, json.JSONDecodeError, ValueError):
        return True, -1


def check_auc_alert(state, auc_threshold=0.52, retrain_threshold=0.53,
                    retrain_min_trades=100):
    """
    Check if rolling AUC is below alert threshold.
    Returns dict with alert info.
    """
    preds = state.get("monitoring", {}).get("predictions", [])
    auc = compute_rolling_auc(preds)

    result = {"auc": auc, "n_predictions": len(preds), "alert": False, "retrain": False}

    if auc is not None:
        if auc < auc_threshold:
            result["alert"] = True
            logger.warning("Rolling AUC %.3f below threshold %.3f", auc, auc_threshold)

        if auc < retrain_threshold and len(preds) >= retrain_min_trades:
            result["retrain"] = True
            # Write retrain flag file
            try:
                with open(RETRAIN_FLAG, "w") as f:
                    f.write(f"AUC={auc:.3f} at {datetime.now(timezone.utc).isoformat()}\n")
                logger.warning("RETRAIN_NEEDED flag written (AUC=%.3f)", auc)
            except OSError:
                pass

    return result


def record_prediction(state, prob, outcome, symbol=None):
    """Record a prediction outcome for monitoring. Call after trade exits."""
    monitoring = state.setdefault("monitoring", {})
    preds = monitoring.setdefault("predictions", [])
    preds.append([float(prob), int(outcome)])

    # Keep last AUC_BUFFER_GLOBAL predictions
    if len(preds) > config.AUC_BUFFER_GLOBAL:
        monitoring["predictions"] = preds[-config.AUC_BUFFER_GLOBAL:]

    # Per-symbol tracking
    if symbol:
        key = f"predictions_{symbol.replace('/', '_')}"
        sym_preds = monitoring.setdefault(key, [])
        sym_preds.append([float(prob), int(outcome)])
        if len(sym_preds) > config.AUC_BUFFER_SYMBOL:
            monitoring[key] = sym_preds[-config.AUC_BUFFER_SYMBOL:]


def check_symbol_auc(state, min_samples=None):
    """Return per-symbol AUC breakdown. Used for auto-disable decisions."""
    if min_samples is None:
        min_samples = config.AUC_MIN_SAMPLES_SYMBOL
    monitoring = state.get("monitoring", {})
    results = {}
    for key, preds in monitoring.items():
        if not key.startswith("predictions_") or key == "predictions":
            continue
        symbol = key.replace("predictions_", "").replace("_", "/")
        auc = compute_rolling_auc(preds, min_samples=min_samples)
        results[symbol] = {"auc": auc, "n": len(preds)}
    return results


def check_feature_drift(X_last, feature_cols):
    """Check for NaN/Inf/suspicious values in a single prediction row.
    Returns list of alert strings. Empty list = all clear."""
    alerts = []
    for col in feature_cols:
        if col not in X_last.columns:
            alerts.append(f"{col}=MISSING")
            continue
        val = float(X_last[col].iloc[0])
        if np.isnan(val):
            alerts.append(f"{col}=NaN")
        elif np.isinf(val):
            alerts.append(f"{col}=Inf")
    return alerts