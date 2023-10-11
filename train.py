"""Phase 3: Load prepared data → Feature selection → Train ensemble models."""

import gc
import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from joblib import dump
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import config
from ensemble import (
    get_available_model_types, train_single_model as ensemble_train,
    predict_ensemble, fit_calibrator,
)
from utils import ensure_dir, symbol_to_filename, save_json

PREPARED_DIR = config.PREPARED_DIR


def purge_and_embargo(train_idx: np.ndarray, val_start: int, H: int):
    purge_cut = max(0, val_start - H)
    return train_idx[train_idx < purge_cut]


def train_single_model(X_train, y_train, X_val, y_val):
    """Train one XGBoost model with early stopping (backward compat)."""
    return ensemble_train("xgb", X_train, y_train, X_val, y_val)


def train_symbol_rolling(symbol, ds, feature_cols):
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

    base_rate = float(y.mean())
    print(f"  Rows: {n}, base rate: {base_rate:.2%}")

    models_list = []

    min_train = config.MIN_TRAIN_BARS
    val_bars = config.VAL_BARS
    retrain_period = config.RETRAIN_PERIOD

    retrain_points = list(range(min_train + val_bars, n - config.H, retrain_period))
    if not retrain_points:
        retrain_points = [min(min_train + val_bars, n - config.H)]

    print(f"  Retrain windows: {len(retrain_points)}")

    for cutoff in retrain_points:
        val_start = cutoff - val_bars
        train_end = val_start

        idx_all = np.arange(n)
        idx_train = idx_all[:train_end]
        idx_train_p = purge_and_embargo(idx_train, val_start=train_end, H=config.H)

        if len(idx_train_p) < 1000:
            continue

        X_train, y_train_arr = X.iloc[idx_train_p], y.iloc[idx_train_p]

        # Split validation: 60% for early stopping, 40% for calibration
        val_split = val_start + int(val_bars * 0.6)
        X_val_es = X.iloc[val_start:val_split]
        y_val_es = y.iloc[val_start:val_split]
        X_val_cal = X.iloc[val_split:cutoff]
        y_val_cal = y.iloc[val_split:cutoff]

        # Train each model type
        models_dict = {}
        best_iters = {}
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

        window_base_rate = float(y.iloc[:max(1, val_start)].mean())

        # Compute ensemble AUC on early-stopping val set only (not calibration holdout)
        X_val_full = X.iloc[val_start:val_split]
        y_val_full = y.iloc[val_start:val_split]

        # Store per-model validation CDFs for CDF-based rank averaging
        val_cdfs = {}
        for mtype, model in models_dict.items():
            try:
                mtype_probs = model.predict_proba(X_val_full.values)[:, 1]
                val_cdfs[mtype] = np.sort(mtype_probs)
            except Exception:
                pass

        ensemble_probs_val = predict_ensemble(models_dict, X_val_full, val_cdfs=val_cdfs)
        try:
            auc = float(roc_auc_score(y_val_full, ensemble_probs_val))
        except ValueError:
            auc = 0.5

        # Fit calibrator on calibration portion only (Train/live parity)
        # Uses CDF-ranked predictions matching backtest and live inference
        calibrator = None
        subset_calibrators = {}
        if config.CALIBRATE_PROBS and len(X_val_cal) >= 20:
            cal_probs = predict_ensemble(models_dict, X_val_cal, val_cdfs=val_cdfs)
            calibrator = fit_calibrator(cal_probs, y_val_cal.values)

            # Fit per-subset calibrators for PREDICT_MODELS deployments
            for mtype in models_dict:
                subset = {mtype: models_dict[mtype]}
                subset_cdfs = {mtype: val_cdfs[mtype]} if mtype in val_cdfs else {}
                sub_probs = predict_ensemble(subset, X_val_cal, val_cdfs=subset_cdfs)
                sub_cal = fit_calibrator(sub_probs, y_val_cal.values)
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
    safe_end = first_test - config.H
    sel_train_end = int(safe_end * 0.7)
    sel_val_start = min(sel_train_end + config.H, safe_end)  # purge gap
    sel_val_end = safe_end

    X_sel = X.iloc[:safe_end]
    y_sel = y.iloc[:safe_end]

    # 1. Correlation pruning on pre-test data only
    corr = X_sel[feature_cols].corr().abs()
    drop_cols = set()
    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            if corr.iloc[i, j] > 0.90:
                var_i = X_sel[feature_cols[i]].var()
                var_j = X_sel[feature_cols[j]].var()
                drop_cols.add(feature_cols[j] if var_i >= var_j else feature_cols[i])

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


def load_and_train(symbol):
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

    if config.ROLLING_RETRAIN:
        result = train_symbol_rolling(symbol, ds, feature_cols)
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

    print(f"  ✅ Saved: {config.MODEL_DIR}/{fname}.joblib")
    return train_meta


def main():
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
    print(f"{'=' * 60}")
    print(f"TRAINING ({n_workers} worker{'s' if n_workers > 1 else ''}, "
          f"{'rolling' if config.ROLLING_RETRAIN else 'static'}, nthread={_nthread})")
    print(f"{'=' * 60}")

    if n_workers == 1:
        # Sequential mode: avoids fork overhead and memory doubling on low-core machines
        for s in symbols:
            try:
                load_and_train(s)
            except Exception as e:
                print(f"❌ {s} failed: {e}")
            gc.collect()
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {s: pool.submit(load_and_train, s) for s in symbols}
            for s, future in futures.items():
                try:
                    future.result()
                except Exception as e:
                    print(f"❌ {s} failed: {e}")

    print("\n✅ All training complete.")


if __name__ == "__main__":
    main()