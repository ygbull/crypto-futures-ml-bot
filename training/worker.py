"""Entry point and worker functions for training pipeline."""

import gc
import json
import os
from datetime import datetime, timezone
import pandas as pd
from joblib import dump
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import config
from ensemble import get_available_model_types
from utils import ensure_dir, symbol_to_filename, save_json

from training.core import (
    purge_and_embargo,
    select_features,
    train_single_model,
    train_symbol_rolling,
    _training_config_hash,
    _check_incremental_compat,
)

PREPARED_DIR = config.PREPARED_DIR


def train_symbol_static(symbol, ds, feature_cols):
    """Single static train/val/test split (fallback)."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    print(f"\n=== Static training {symbol} ===")

    X = ds[feature_cols].astype(float)
    y = ds["y"].astype(int)
    n = len(ds)

    base_rate = float(y.mean())
    train_end = int(n * config.TRAIN_FRAC)
    val_end = train_end + int(n * config.VAL_FRAC)

    idx_train_p = purge_and_embargo(np.arange(train_end), val_start=train_end, H=config.H)

    X_train, y_train = X.iloc[idx_train_p], y.iloc[idx_train_p]
    X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]

    model, best_iter = train_single_model(X_train, y_train, X_val, y_val)

    from sklearn.metrics import roc_auc_score
    p_val = model.predict_proba(X_val)[:, 1]
    try:
        auc = float(roc_auc_score(y_val, p_val))
    except ValueError:
        auc = 0.5

    print(f"  Trees: {best_iter} | Val AUC: {auc:.3f} | Base rate: {base_rate:.2%}")

    return {
        "model": model,
        "base_rate": base_rate,
        "calibrator": None,
        "feature_cols": feature_cols,
    }


def load_and_train(symbol, n_workers=1, incremental=False, max_windows=None):
    """Load prepared data and train. Runs in subprocess -- reads from disk, no pickle overhead."""
    fname = symbol_to_filename(symbol)
    parquet_path = f"{PREPARED_DIR}/{fname}.parquet"
    meta_path = f"{PREPARED_DIR}/{fname}_meta.json"

    ds = pd.read_parquet(parquet_path)
    with open(meta_path) as f:
        meta = json.load(f)
    feature_cols = meta["feature_cols"]

    # Feature selection
    X_all = ds[feature_cols].astype(float)
    y_all = ds["y"].astype(int)
    feature_cols = select_features(X_all, y_all, feature_cols)

    # Strip alt-data features that cause train/serve skew (not available at inference)
    ALT_DATA_FEATURES = {"fear_greed", "fear_greed_z", "fear_greed_change",
                         "defi_tvl_change_7d", "defi_tvl_z",
                         "hash_rate_roc_30d", "n_unique_addresses_roc_30d"}
    feature_cols = [c for c in feature_cols if c not in ALT_DATA_FEATURES]

    # --- Incremental: load existing model and check compatibility ---
    existing_models_list = None
    if incremental:
        model_path = f"{config.MODEL_DIR}/{symbol_to_filename(symbol)}.joblib"
        existing_models_list = _check_incremental_compat(
            model_path, feature_cols, _training_config_hash()
        )

    if config.ROLLING_RETRAIN:
        result = train_symbol_rolling(symbol, ds, feature_cols, n_workers=n_workers,
                                      existing_models_list=existing_models_list)
    else:
        result = train_symbol_static(symbol, ds, feature_cols)

    if result is None:
        return None

    # Save
    ensure_dir(config.MODEL_DIR)
    dump(result, f"{config.MODEL_DIR}/{fname}.joblib")

    train_meta = {
        "symbol": symbol,
        "rolling": config.ROLLING_RETRAIN,
        "base_rate": result.get("base_rate", 0.40),
        "feature_cols": feature_cols,
        "trained_at": result.get("trained_at", datetime.now(timezone.utc).isoformat()),
    }
    if config.ROLLING_RETRAIN and "models_list" in result:
        train_meta["n_models"] = len(result["models_list"])
        train_meta["auc_range"] = [
            min(m["auc_val"] for m in result["models_list"]),
            max(m["auc_val"] for m in result["models_list"]),
        ]
    save_json(f"{config.MODEL_DIR}/{fname}.meta.json", train_meta)

    # Prune old windows if max_windows specified (for deployment, not backtest)
    if incremental and max_windows and "models_list" in result:
        if len(result["models_list"]) > max_windows:
            result["models_list"] = result["models_list"][-max_windows:]
            dump(result, f"{config.MODEL_DIR}/{fname}.joblib")
            print(f"  Pruned to last {max_windows} windows")

    print(f"  ✅ Saved: {config.MODEL_DIR}/{fname}.joblib")
    return train_meta


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--incremental", action="store_true",
                        help="Only train new windows, reuse existing models")
    parser.add_argument("--max-windows", type=int, default=None,
                        help="Keep only the last N windows (for EC2 deployment)")
    args = parser.parse_args()

    ensure_dir(config.MODEL_DIR)

    # Find prepared symbols
    symbols = []
    for s in config.SYMBOLS:
        fname = symbol_to_filename(s)
        if os.path.exists(f"{PREPARED_DIR}/{fname}.parquet"):
            symbols.append(s)
        else:
            print(f"  ⚠️ {s}: no prepared data, run prepare.py first")

    if not symbols:
        print("❌ No prepared data found. Run: python prepare.py")
        return

    _nthread = config.XGB_PARAMS.get("nthread", 2)
    n_workers = max(1, min(len(symbols), (mp.cpu_count() or 2) // max(2, _nthread)))
    mode = "incremental" if args.incremental else "full"
    print(f"{'=' * 60}")
    print(f"TRAINING ({n_workers} worker{'s' if n_workers > 1 else ''}, "
          f"{'rolling' if config.ROLLING_RETRAIN else 'static'}, "
          f"nthread={_nthread}, mode={mode})")
    print(f"{'=' * 60}")

    if n_workers == 1:
        for s in symbols:
            try:
                load_and_train(s, n_workers=1, incremental=args.incremental,
                              max_windows=args.max_windows)
            except Exception as e:
                print(f"❌ {s} failed: {e}")
            gc.collect()
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {s: pool.submit(load_and_train, s, n_workers,
                                      args.incremental, args.max_windows) for s in symbols}
            for s, future in futures.items():
                try:
                    future.result()
                except Exception as e:
                    print(f"❌ {s} failed: {e}")

    print("\n✅ All training complete.")