"""Phase 3: Load prepared data → Feature selection → Train ensemble models."""

import gc
import hashlib
import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from joblib import dump, load
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import config
from ensemble import (
    get_available_model_types, train_single_model as ensemble_train,
    predict_ensemble, fit_calibrator, rank_average_cdf,
)
from utils import ensure_dir, symbol_to_filename, save_json

PREPARED_DIR = config.PREPARED_DIR


def purge_and_embargo(train_idx: np.ndarray, val_start: int, H: int):
    purge_cut = max(0, val_start - H - 1)  # H+1 for TIME exit's +1 bar
    return train_idx[train_idx < purge_cut]


def train_single_model(X_train, y_train, X_val, y_val):
    """Train one XGBoost model with early stopping (backward compat)."""
    return ensemble_train("xgb", X_train, y_train, X_val, y_val)


def _training_config_hash():
    """Hash of training-relevant config. Change → incremental falls back to full retrain.
    Excludes nthread/n_jobs/thread_count (parallelism doesn't affect model output)."""
    cfg = {
        "xgb": {k: v for k, v in config.XGB_PARAMS.items() if k != "nthread"},
        "lgbm": {k: v for k, v in config.LGBM_PARAMS.items() if k != "n_jobs"},
        "cat": {k: v for k, v in config.CATBOOST_PARAMS.items() if k != "thread_count"},
        "retrain_period": config.RETRAIN_PERIOD,
        "min_train_bars": config.MIN_TRAIN_BARS,
        "val_bars": config.VAL_BARS,
        "H": config.H,
        "calibrate": config.CALIBRATE_PROBS,
        "early_stopping": config.EARLY_STOPPING_ROUNDS,
        "ensemble_types": config.ENSEMBLE_TYPES,
    }
    return hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def _check_incremental_compat(model_path, current_feature_cols, current_config_hash):
    """
    Check saved model compatibility for incremental training.
    Returns existing_models_list if compatible, None otherwise.
    """
    if not os.path.isfile(model_path):
        print(f"  Incremental: no existing model, full train")
        return None
    try:
        saved = load(model_path)
    except Exception:
        print(f"  Incremental: failed to load existing model, full train")
        return None
    if saved.get("feature_cols", []) != current_feature_cols:
        print(f"  Incremental: feature_cols changed, full retrain required")
        return None
    if saved.get("config_hash", "") != current_config_hash:
        print(f"  Incremental: training config changed, full retrain required")
        return None
    if "models_list" not in saved:
        print(f"  Incremental: no models_list in saved model, full train")
        return None
    print(f"  Incremental: loaded {len(saved['models_list'])} existing windows")
    return saved["models_list"]


def train_symbol_rolling(symbol, ds, feature_cols, n_workers=1,
                         existing_models_list=None):
    """
    Rolling (expanding window) retraining with ensemble models.
    Each window trains XGBoost + LightGBM + CatBoost, combines via rank averaging.
    Includes isotonic calibration on the later portion of the validation set.
    """
    print(f"\n=== Rolling ensemble training {symbol} ===")

    model_types = get_available_model_types()
    print(f"  Model types: {model_types}")

    X = ds[feature_cols].astype(float)
    y = ds["y"].astype(int)
    n = len(ds)
    X_np = X.values  # already float from line above
    y_np = y.values

    base_rate = float(y.mean())
    print(f"  Rows: {n}, base rate: {base_rate:.2%}")

    min_train = config.MIN_TRAIN_BARS
    val_bars = config.VAL_BARS
    retrain_period = config.RETRAIN_PERIOD

    retrain_points = list(range(min_train + val_bars, n - config.H, retrain_period))
    if not retrain_points:
        retrain_points = [min(min_train + val_bars, n - config.H)]

    print(f"  Retrain windows: {len(retrain_points)}")

    # --- Incremental mode: reuse existing windows ---
    if existing_models_list:
        existing_cutoffs = {m["cutoff_idx"] for m in existing_models_list}
        new_points = [c for c in retrain_points if c not in existing_cutoffs]
        if not new_points:
            print(f"  Incremental: all {len(retrain_points)} windows exist, nothing to train")
            # Return existing result with updated metadata
            return {
                "models_list": existing_models_list,
                "feature_cols": feature_cols,
                "config_hash": _training_config_hash(),
                "base_rate": base_rate,
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "model_types": model_types,
            }
        print(f"  Incremental: {len(existing_cutoffs)} existing + "
              f"{len(new_points)} new windows (of {len(retrain_points)} total)")
        # Carry forward existing windows, only loop over new ones
        models_list = list(existing_models_list)
        retrain_points = new_points
    else:
        models_list = []

    idx_all = np.arange(n)

    for cutoff in retrain_points:
        val_start = cutoff - val_bars
        train_end = val_start

        idx_train = idx_all[:train_end]
        idx_train_p = purge_and_embargo(idx_train, val_start=train_end, H=config.H)

        if len(idx_train_p) < 1000:
            continue

        X_train, y_train_arr = X_np[idx_train_p], y_np[idx_train_p]

        # Split validation: 60% for early stopping, 40% for calibration
        val_split = val_start + int(val_bars * 0.6)
        X_val_es = X_np[val_start:val_split]
        y_val_es = y_np[val_start:val_split]
        X_val_cal = X_np[val_split:cutoff]
        y_val_cal = y_np[val_split:cutoff]

        # Train each model type
        models_dict = {}
        best_iters = {}
        if n_workers == 1 and len(model_types) > 1:
            # Parallel model training: lower per-model threads to avoid oversubscription
            from concurrent.futures import ThreadPoolExecutor
            _par_nthread = max(1, (os.cpu_count() or 2) // len(model_types))
            _orig_xgb_nthread = config.XGB_PARAMS.get("nthread", 2)
            _orig_lgbm_njobs = config.LGBM_PARAMS.get("n_jobs", 2)
            _orig_cat_threads = config.CATBOOST_PARAMS.get("thread_count", 2)
            config.XGB_PARAMS["nthread"] = _par_nthread
            config.LGBM_PARAMS["n_jobs"] = _par_nthread
            config.CATBOOST_PARAMS["thread_count"] = _par_nthread
            try:
                with ThreadPoolExecutor(max_workers=len(model_types)) as pool:
                    futures = {mt: pool.submit(ensemble_train, mt, X_train, y_train_arr, X_val_es, y_val_es)
                               for mt in model_types}
                    for mt, fut in futures.items():
                        try:
                            model, best_iter = fut.result()
                            if model is not None:
                                models_dict[mt] = model
                                best_iters[mt] = best_iter
                        except Exception as e:
                            print(f"    {mt} failed for window {cutoff}: {e}")
            finally:
                config.XGB_PARAMS["nthread"] = _orig_xgb_nthread
                config.LGBM_PARAMS["n_jobs"] = _orig_lgbm_njobs
                config.CATBOOST_PARAMS["thread_count"] = _orig_cat_threads
        else:
            for mtype in model_types:
                try:
                    model, best_iter = ensemble_train(
                        mtype, X_train, y_train_arr, X_val_es, y_val_es
                    )
                    if model is not None:
                        models_dict[mtype] = model
                        best_iters[mtype] = best_iter
                except Exception as e:
                    print(f"    {mtype} failed for window {cutoff}: {e}")

        if not models_dict:
            print(f"    ⚠️ All model types failed for window {cutoff}")
            continue

        window_base_rate = float(y_np[:max(1, val_start)].mean())

        # Compute ensemble AUC on early-stopping val set only (not calibration holdout)
        X_val_full = X_np[val_start:val_split]
        y_val_full = y_np[val_start:val_split]

        # Cache per-model probs to avoid redundant predict_proba calls
        val_cdfs = {}
        model_val_probs = {}
        for mtype, model in models_dict.items():
            try:
                probs = model.predict_proba(X_val_full)[:, 1]
                val_cdfs[mtype] = np.sort(probs)
                model_val_probs[mtype] = probs
            except Exception:
                pass

        # AUC from cached probs via rank_average_cdf (no re-prediction)
        if model_val_probs:
            ensemble_probs_val = rank_average_cdf(
                list(model_val_probs.values()), val_cdfs, list(model_val_probs.keys())
            )
        else:
            ensemble_probs_val = predict_ensemble(models_dict, X_val_full, val_cdfs=val_cdfs)
        try:
            auc = float(roc_auc_score(y_val_full, ensemble_probs_val))
        except ValueError:
            auc = 0.5

        # Calibration with cached probs
        calibrator = None
        subset_calibrators = {}
        if config.CALIBRATE_PROBS and len(X_val_cal) >= 20:
            # Cache calibration-set probs (avoid re-prediction)
            model_cal_probs = {}
            for mtype, model in models_dict.items():
                try:
                    model_cal_probs[mtype] = model.predict_proba(X_val_cal)[:, 1]
                except Exception:
                    pass

            # Full-ensemble calibrator from cached probs
            if model_cal_probs:
                cal_probs = rank_average_cdf(
                    list(model_cal_probs.values()), val_cdfs, list(model_cal_probs.keys())
                )
            else:
                cal_probs = predict_ensemble(models_dict, X_val_cal, val_cdfs=val_cdfs)
            calibrator = fit_calibrator(cal_probs, y_val_cal)

            # Per-subset calibrators reuse cached cal probs (no re-prediction)
            for mtype in models_dict:
                if mtype not in model_cal_probs or mtype not in val_cdfs:
                    continue
                subset_cdfs = {mtype: val_cdfs[mtype]}
                sub_probs = rank_average_cdf(
                    [model_cal_probs[mtype]], subset_cdfs, [mtype]
                )
                sub_cal = fit_calibrator(sub_probs, y_val_cal)
                if sub_cal is not None:
                    subset_calibrators[mtype] = sub_cal

        models_list.append({
            "cutoff_idx": cutoff,
            "models": models_dict,        # {"xgb": model, "lgbm": model, ...}
            "model": models_dict.get("xgb"),  # backward compat
            "calibrator": calibrator,
            "subset_calibrators": subset_calibrators,
            "val_cdfs": val_cdfs,           # for live single-row rank prediction
            "base_rate": window_base_rate,
            "best_iters": best_iters,
            "auc_val": auc,
            "train_size": len(X_train),
        })

    if not models_list:
        print(f"  ⚠️ No models produced for {symbol}")
        return None

    aucs = [m["auc_val"] for m in models_list]
    n_types = len(model_types)
    print(f"  Windows: {len(models_list)} | {n_types} model types | "
          f"AUC range: [{min(aucs):.3f}, {max(aucs):.3f}]")

    return {
        "models_list": models_list,
        "feature_cols": feature_cols,
        "config_hash": _training_config_hash(),
        "base_rate": base_rate,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_types": model_types,
    }


def train_symbol_static(symbol, ds, feature_cols):
    """Single static train/val/test split (fallback)."""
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


def select_features(X, y, feature_cols):
    """
    Select features using correlation pruning + importance.
    ONLY uses data before the first rolling test point to avoid timing bias.
    """
    first_test = config.MIN_TRAIN_BARS + config.VAL_BARS
    safe_end = first_test - config.H - 1  # H+1 for TIME exit's +1 bar
    sel_train_end = int(safe_end * 0.7)
    sel_val_start = min(sel_train_end + config.H + 1, safe_end)  # purge gap (H+1 for TIME exit)
    sel_val_end = safe_end

    X_sel = X.iloc[:safe_end]
    y_sel = y.iloc[:safe_end]

    # 1. Correlation pruning on pre-test data only
    # KEEP pd.corr() for the matrix -- np.corrcoef differs when ANY column has NaN
    corr = X_sel[feature_cols].corr().abs()
    corr_values = corr.values
    variances = X_sel[feature_cols].var().values  # precompute once
    upper_i, upper_j = np.where(np.triu(corr_values, k=1) > 0.90)
    drop_cols = set()
    for i, j in zip(upper_i, upper_j):
        drop_cols.add(feature_cols[j] if variances[i] >= variances[j] else feature_cols[i])

    pruned = [c for c in feature_cols if c not in drop_cols]

    # 2. Quick importance model on pre-test data only
    quick_model = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        subsample=0.5, colsample_bytree=0.5, min_child_weight=50,
        objective="binary:logistic", eval_metric="logloss",
        tree_method="hist", random_state=42, early_stopping_rounds=20,
    )
    quick_model.fit(
        X_sel[pruned].iloc[:sel_train_end], y_sel.iloc[:sel_train_end],
        eval_set=[(X_sel[pruned].iloc[sel_val_start:sel_val_end], y_sel.iloc[sel_val_start:sel_val_end])],
        verbose=False,
    )

    importances = quick_model.feature_importances_
    threshold = np.percentile(importances[importances > 0], 25) if (importances > 0).sum() > 0 else 0
    selected = [c for c, imp in zip(pruned, importances) if imp > threshold]

    if len(selected) < 10:
        selected = pruned  # fallback

    # Enforce hard cap on feature count
    if len(selected) > config.MAX_FEATURES_PER_MODEL:
        imp_sorted = sorted(zip(pruned, importances), key=lambda x: x[1], reverse=True)
        selected = [c for c, _ in imp_sorted[:config.MAX_FEATURES_PER_MODEL]]

    print(f"  Feature selection: {len(feature_cols)} → {len(pruned)} (corr prune) → {len(selected)} (importance, max {config.MAX_FEATURES_PER_MODEL}) [using pre-test data only]")
    return selected


def load_and_train(symbol, n_workers=1, incremental=False, max_windows=None):
    """Load prepared data and train. Runs in subprocess — reads from disk, no pickle overhead."""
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


if __name__ == "__main__":
    main()