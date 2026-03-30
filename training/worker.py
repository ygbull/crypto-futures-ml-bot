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
    _try_load_incremental,
    _run_feature_selection,
    remap_incremental_windows,
    IncrementalIncompatibleError,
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

    train_end = int(n * config.TRAIN_FRAC)
    base_rate = float(y.iloc[:train_end].mean())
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


def load_and_train(symbol, n_workers=1, incremental=False, max_windows=None,
                   incremental_strict=False):
    """Load prepared data and train. Runs in subprocess -- reads from disk, no pickle overhead."""
    fname = symbol_to_filename(symbol)
    parquet_path = f"{PREPARED_DIR}/{fname}.parquet"
    meta_path = f"{PREPARED_DIR}/{fname}_meta.json"

    ds = pd.read_parquet(parquet_path)
    prepared_start_ts = str(ds["timestamp"].iloc[0])
    with open(meta_path) as f:
        meta = json.load(f)
    raw_feature_cols = meta["feature_cols"]

    # --- Key: try incremental BEFORE feature selection ---
    existing_models_list = None
    saved_trained_at = None
    if incremental:
        model_path = f"{config.MODEL_DIR}/{fname}.joblib"
        saved_feature_cols, existing_models_list, reason, saved_trained_at = _try_load_incremental(
            model_path, raw_feature_cols, _training_config_hash(),
            current_prepared_start_ts=prepared_start_ts,
        )
        if existing_models_list is not None:
            feature_cols = saved_feature_cols
            print(f"  Incremental: reusing {len(feature_cols)} saved features, "
                  f"{len(existing_models_list)} existing windows")
            # Remap cutoff_ts -> cutoff_idx for shifted data
            existing_models_list, n_dropped = remap_incremental_windows(
                existing_models_list, ds
            )
            if n_dropped:
                print(f"  Incremental: dropped {n_dropped} unremappable windows")
            if not existing_models_list:
                reason = "all windows stale after timestamp remap"
                print(f"  Incremental: {reason}")
                if incremental_strict:
                    raise IncrementalIncompatibleError(symbol, reason)
                existing_models_list = None  # fall through to full retrain
                feature_cols = _run_feature_selection(ds, raw_feature_cols)
        else:
            print(f"  Incremental: {reason}")
            if incremental_strict:
                raise IncrementalIncompatibleError(symbol, reason)
            feature_cols = _run_feature_selection(ds, raw_feature_cols)
    else:
        feature_cols = _run_feature_selection(ds, raw_feature_cols)

    if config.ROLLING_RETRAIN:
        result = train_symbol_rolling(symbol, ds, feature_cols, n_workers=n_workers,
                                      existing_models_list=existing_models_list,
                                      existing_trained_at=saved_trained_at if existing_models_list else None)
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
        "prepared_start_ts": prepared_start_ts,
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
            # Re-save metadata to match pruned model count
            train_meta["n_models"] = len(result["models_list"])
            train_meta["auc_range"] = [
                min(m["auc_val"] for m in result["models_list"]),
                max(m["auc_val"] for m in result["models_list"]),
            ]
            save_json(f"{config.MODEL_DIR}/{fname}.meta.json", train_meta)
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
    parser.add_argument("--strict", action="store_true",
                        help="Return nonzero exit code on any per-symbol failure")
    parser.add_argument("--incremental-strict", action="store_true",
                        help="Fail instead of falling back to full retrain on incompatibility")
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
        return 1

    _nthread = config.XGB_PARAMS.get("nthread", 2)
    n_workers = max(1, min(len(symbols), (mp.cpu_count() or 2) // max(2, _nthread)))
    mode = "incremental" if args.incremental else "full"
    print(f"{'=' * 60}")
    print(f"TRAINING ({n_workers} worker{'s' if n_workers > 1 else ''}, "
          f"{'rolling' if config.ROLLING_RETRAIN else 'static'}, "
          f"nthread={_nthread}, mode={mode})")
    print(f"{'=' * 60}")

    succeeded, failed, incompatible = [], [], []

    if n_workers == 1:
        for s in symbols:
            try:
                result = load_and_train(s, n_workers=1, incremental=args.incremental,
                                        max_windows=args.max_windows,
                                        incremental_strict=args.incremental_strict)
                if result is None:
                    failed.append(s)
                    print(f"  ❌ {s}: training produced no models")
                else:
                    succeeded.append(s)
            except IncrementalIncompatibleError as e:
                incompatible.append(s)
                print(f"  ⚠️ {s}: {e}")
            except Exception as e:
                failed.append(s)
                print(f"  ❌ {s} failed: {e}")
            gc.collect()
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {s: pool.submit(load_and_train, s, n_workers,
                                      args.incremental, args.max_windows,
                                      args.incremental_strict) for s in symbols}
            for s, future in futures.items():
                try:
                    result = future.result()
                    if result is None:
                        failed.append(s)
                        print(f"  ❌ {s}: training produced no models")
                    else:
                        succeeded.append(s)
                except IncrementalIncompatibleError as e:
                    incompatible.append(s)
                    print(f"  ⚠️ {s}: {e}")
                except Exception as e:
                    failed.append(s)
                    print(f"  ❌ {s} failed: {e}")

    print(f"\nTraining complete: {len(succeeded)} ok, {len(failed)} failed, "
          f"{len(incompatible)} incompatible")
    if failed:
        print(f"  Failed: {failed}")
    if incompatible:
        print(f"  Incompatible: {incompatible}")

    if incompatible:
        return 3
    if failed and not succeeded:
        return 1
    if failed and succeeded:
        return 2 if args.strict else 0
    return 0