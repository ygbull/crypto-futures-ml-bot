"""Core training logic: feature selection, rolling ensemble training."""

import gc
import hashlib
import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from joblib import dump, load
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


class IncrementalIncompatibleError(Exception):
    """Raised when --incremental-strict is set but model is incompatible."""
    def __init__(self, symbol: str, reason: str):
        self.symbol = symbol
        self.reason = reason
        super().__init__(f"{symbol}: incremental incompatible — {reason}")


def purge_and_embargo(train_idx: np.ndarray, val_start: int, H: int):
    purge_cut = max(0, val_start - H - 1)  # H+1 for TIME exit's +1 bar
    return train_idx[train_idx < purge_cut]


def train_single_model(X_train, y_train, X_val, y_val):
    """Train one XGBoost model with early stopping (backward compat)."""
    return ensemble_train("xgb", X_train, y_train, X_val, y_val)


def _training_config_hash():
    """Hash of training-relevant config. Change -> incremental falls back to full retrain.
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
        "max_features_per_model": config.MAX_FEATURES_PER_MODEL,
        "training_start_date": config.TRAINING_START_DATE,
        # Label-defining parameters (change invalidates all existing windows)
        "sl_mult": config.SL_MULT,
        "tp_mult": config.TP_MULT,
        "stale_threshold": config.STALE_THRESHOLD,
        "stale_vol_sensitivity": config.STALE_VOL_SENSITIVITY,
        "time_limit_early": config.TIME_LIMIT_EARLY,
        "enable_shorts": config.ENABLE_SHORTS,
        "use_ema_filter": config.USE_EMA_FILTER,
        "fee_entry": config.FEE_ENTRY,
        "fee_exit": config.FEE_EXIT,
        "slippage_alpha": config.SLIPPAGE_ALPHA,
    }
    if config.MAX_TRAIN_BARS is not None:
        cfg["max_train_bars"] = config.MAX_TRAIN_BARS
    return hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def _try_load_incremental(model_path, available_cols, current_config_hash,
                          current_prepared_start_ts=None):
    """
    Try to load saved model for incremental training.
    Returns (saved_feature_cols, models_list, None, trained_at) on success,
            (None, None, reason, None) on failure.
    """
    if not os.path.isfile(model_path):
        return None, None, "no existing model", None
    try:
        saved = load(model_path)
    except Exception:
        return None, None, "failed to load model", None
    saved_cols = saved.get("feature_cols", [])
    if not saved_cols:
        return None, None, "no feature_cols in saved model", None
    available_set = set(available_cols)
    missing = [c for c in saved_cols if c not in available_set]
    if missing:
        return None, None, f"saved feature columns missing from data: {missing}", None
    if saved.get("config_hash", "") != current_config_hash:
        return None, None, "config hash changed", None
    if current_prepared_start_ts is not None:
        saved_start_ts = saved.get("prepared_start_ts")
        if saved_start_ts is not None:
            saved_ts = pd.Timestamp(saved_start_ts)
            current_ts = pd.Timestamp(current_prepared_start_ts)
            if saved_ts.tzinfo is None:
                saved_ts = saved_ts.tz_localize("UTC")
            if current_ts.tzinfo is None:
                current_ts = current_ts.tz_localize("UTC")
            if saved_ts != current_ts:
                return None, None, f"prepared_start_ts changed: {saved_ts} -> {current_ts}", None
    if "models_list" not in saved:
        return None, None, "no models_list in saved model", None
    return saved_cols, saved["models_list"], None, saved.get("trained_at")


def remap_incremental_windows(existing_models_list, ds):
    """Remap cutoff_ts -> cutoff_idx for shifted data. Drops unremappable windows.
    Returns (remapped_list, n_dropped). remapped_list may be empty if all stale."""
    ts_col = ds["timestamp"].values
    remapped = False
    valid = []
    n_dropped = 0
    for m in existing_models_list:
        if "cutoff_ts" not in m:
            valid.append(m)  # legacy window without timestamp, keep as-is
            continue
        old_ts = np.datetime64(pd.Timestamp(m["cutoff_ts"]))
        new_idx = int(np.searchsorted(ts_col, old_ts))
        if new_idx < len(ts_col) and ts_col[new_idx] == old_ts:
            if new_idx != m["cutoff_idx"]:
                remapped = True
            mc = dict(m)  # shallow copy to protect original (matches backtest.py:25)
            mc["cutoff_idx"] = new_idx
            valid.append(mc)
        else:
            n_dropped += 1
            print(f"  Warning: cutoff_ts {m['cutoff_ts']} not found, dropping window")
    if remapped:
        print(f"  Incremental: remapped cutoff indices from timestamps")
    return valid, n_dropped


def _check_incremental_compat(model_path, current_feature_cols, current_config_hash,
                               current_prepared_start_ts=None):
    """Backward-compatible wrapper. Prefer _try_load_incremental()."""
    _, models_list, reason, _ = _try_load_incremental(
        model_path, current_feature_cols, current_config_hash,
        current_prepared_start_ts=current_prepared_start_ts)
    if reason:
        print(f"  Incremental: {reason}, full train")
    else:
        print(f"  Incremental: loaded {len(models_list)} existing windows")
    return models_list


PROTECTED_FEATURES = {"trade_dir"}


def select_features(X, y, feature_cols):
    """
    Select features using correlation pruning + multi-model importance.
    ONLY uses data before the first rolling test point to avoid timing bias.
    """
    first_test = config.MIN_TRAIN_BARS + config.VAL_BARS
    safe_end = first_test - config.H - 1  # H+1 for TIME exit's +1 bar
    sel_train_end = int(safe_end * 0.7)
    sel_val_start = min(sel_train_end + config.H + 1, safe_end)  # purge gap (H+1 for TIME exit)
    sel_val_end = min(safe_end, config.MIN_TRAIN_BARS - config.H - 1)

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

    pruned = [c for c in feature_cols if c not in drop_cols or c in PROTECTED_FEATURES]

    # 2. Quick importance models for all available model types
    model_types = get_available_model_types()
    all_importances = {}

    for mtype in model_types:
        try:
            model, _ = ensemble_train(
                mtype,
                X_sel[pruned].iloc[:sel_train_end],
                y_sel.iloc[:sel_train_end],
                X_sel[pruned].iloc[sel_val_start:sel_val_end],
                y_sel.iloc[sel_val_start:sel_val_end],
            )
            if model is not None and hasattr(model, 'feature_importances_'):
                all_importances[mtype] = model.feature_importances_
        except Exception:
            pass

    if not all_importances:
        print(f"  Feature selection: all quick models failed, using pruned set ({len(pruned)} features)")
        return pruned[:config.MAX_FEATURES_PER_MODEL]

    # Aggregate: average rank across model types
    n_feat = len(pruned)
    rank_sum = np.zeros(n_feat)
    for imp in all_importances.values():
        rank_sum += np.argsort(np.argsort(imp)) + 1
    avg_rank = rank_sum / len(all_importances)

    threshold = np.percentile(avg_rank[avg_rank > 0], 25) if (avg_rank > 0).sum() > 0 else 0
    selected = [c for c, r in zip(pruned, avg_rank) if r > threshold]
    # Ensure protected features survive (preserve pruned order)
    for pf in pruned:
        if pf in PROTECTED_FEATURES and pf not in selected:
            selected.append(pf)

    if len(selected) < 10:
        selected = pruned

    if len(selected) > config.MAX_FEATURES_PER_MODEL:
        rank_sorted = sorted(zip(pruned, avg_rank), key=lambda x: x[1], reverse=True)
        selected = [c for c, _ in rank_sorted[:config.MAX_FEATURES_PER_MODEL]]
        # Always keep protected features (append preserves order stability)
        for pf in pruned:
            if pf in PROTECTED_FEATURES and pf not in selected:
                selected.append(pf)

    print(f"  Feature selection: {len(feature_cols)} -> {len(pruned)} (corr prune) -> "
          f"{len(selected)} (multi-model importance from {list(all_importances.keys())}, "
          f"max {config.MAX_FEATURES_PER_MODEL}) [using pre-test data only]")
    return selected


ALT_DATA_FEATURES = frozenset({
    "fear_greed", "fear_greed_z", "fear_greed_change",
    "defi_tvl_change_7d", "defi_tvl_z",
    "hash_rate_roc_30d", "n_unique_addresses_roc_30d",
})


def _run_feature_selection(ds, raw_feature_cols):
    """Run feature selection + strip alt-data features not available at inference."""
    # Exclude alt-data features BEFORE selection to prevent rank perturbation
    # from constant-zero columns affecting correlation pruning and importance ranking.
    clean_cols = [c for c in raw_feature_cols if c not in ALT_DATA_FEATURES]
    X_all = ds[clean_cols].astype(float)
    y_all = ds["y"].astype(int)
    selected = select_features(X_all, y_all, clean_cols)
    return [c for c in selected if c not in ALT_DATA_FEATURES]  # safety net


def _safe_fit_calibrator(probs, y_true):
    """fit_calibrator with NaN filtering. Compute mask FIRST, apply to both arrays."""
    nan_mask = np.isnan(probs)
    if nan_mask.any():
        probs_clean = probs[~nan_mask]
        y_clean = y_true[~nan_mask]
        return fit_calibrator(probs_clean, y_clean) if len(probs_clean) >= 20 else None
    return fit_calibrator(probs, y_true)


def train_symbol_rolling(symbol, ds, feature_cols, n_workers=1,
                         existing_models_list=None, existing_trained_at=None):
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
    ts_values = ds["timestamp"].values  # for cutoff_ts storage

    min_train = config.MIN_TRAIN_BARS
    base_rate = float(y.iloc[:min_train].mean())
    print(f"  Rows: {n}, base rate: {base_rate:.2%}")
    val_bars = config.VAL_BARS
    retrain_period = config.RETRAIN_PERIOD

    retrain_points = list(range(min_train + val_bars, n - config.H, retrain_period))
    if not retrain_points:
        retrain_points = [min(min_train + val_bars, n - config.H)]

    print(f"  Retrain windows: {len(retrain_points)}")

    # --- Incremental mode: reuse existing windows ---
    if existing_models_list:
        existing_cutoffs = {m["cutoff_idx"] for m in existing_models_list}
        max_existing = max(existing_cutoffs)
        # Only train windows AFTER the last existing cutoff (not pruned old ones)
        new_points = [c for c in retrain_points if c > max_existing]
        if not new_points:
            print(f"  Incremental: all {len(retrain_points)} windows exist, nothing to train")
            # Return existing result — preserve original trained_at (no false freshness)
            return {
                "models_list": existing_models_list,
                "feature_cols": feature_cols,
                "config_hash": _training_config_hash(),
                "base_rate": base_rate,
                "trained_at": existing_trained_at or datetime.now(timezone.utc).isoformat(),
                "model_types": model_types,
                "prepared_start_ts": str(ds["timestamp"].iloc[0]),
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

        if config.MAX_TRAIN_BARS is not None:
            window_start = max(0, train_end - config.MAX_TRAIN_BARS)
        else:
            window_start = 0
        idx_train = idx_all[window_start:train_end]
        idx_train_p = purge_and_embargo(idx_train, val_start=train_end, H=config.H)

        if len(idx_train_p) < 1000:
            continue

        X_train = pd.DataFrame(X_np[idx_train_p], columns=feature_cols)
        y_train_arr = y_np[idx_train_p]

        # Split validation: 60% for early stopping, 40% for calibration
        val_split = val_start + int(val_bars * 0.6)
        X_val_es = pd.DataFrame(X_np[val_start:val_split], columns=feature_cols)
        y_val_es = y_np[val_start:val_split]
        X_val_cal = pd.DataFrame(X_np[val_split:cutoff], columns=feature_cols)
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
        X_val_full = X_val_es  # same slice, already a DataFrame with feature names
        y_val_full = y_np[val_start:val_split]

        # Cache per-model probs to avoid redundant predict_proba calls
        val_cdfs = {}
        model_val_probs = {}
        for mtype, model in models_dict.items():
            try:
                probs = model.predict_proba(X_val_full)[:, 1]
                clean = probs[~np.isnan(probs)]
                if len(clean) > 0:
                    val_cdfs[mtype] = np.sort(clean)
                    model_val_probs[mtype] = probs
                # else: skip — no CDF means raw-probs fallback in rank_average_cdf
            except Exception:
                pass

        # AUC from cached probs via rank_average_cdf (no re-prediction)
        if model_val_probs:
            ensemble_probs_val = rank_average_cdf(
                list(model_val_probs.values()), val_cdfs, list(model_val_probs.keys())
            )
        else:
            ensemble_probs_val = predict_ensemble(models_dict, X_val_full, val_cdfs=val_cdfs)
        # Filter NaN before AUC (rank_average_cdf can emit per-element NaN after F6 fix)
        _auc_mask = ~np.isnan(ensemble_probs_val)
        try:
            auc = float(roc_auc_score(y_val_full[_auc_mask], ensemble_probs_val[_auc_mask])) \
                if _auc_mask.sum() >= 20 else 0.5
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
            calibrator = _safe_fit_calibrator(cal_probs, y_val_cal)

            # Per-subset calibrators reuse cached cal probs (no re-prediction)
            for mtype in models_dict:
                if mtype not in model_cal_probs or mtype not in val_cdfs:
                    continue
                subset_cdfs = {mtype: val_cdfs[mtype]}
                sub_probs = rank_average_cdf(
                    [model_cal_probs[mtype]], subset_cdfs, [mtype]
                )
                sub_cal = _safe_fit_calibrator(sub_probs, y_val_cal)
                if sub_cal is not None:
                    subset_calibrators[mtype] = sub_cal

        models_list.append({
            "cutoff_idx": cutoff,
            "cutoff_ts": str(ts_values[cutoff]),  # timestamp anchor for incremental safety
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
        "prepared_start_ts": str(ds["timestamp"].iloc[0]),
    }