"""
Ensemble model training and prediction.
Supports XGBoost, LightGBM, CatBoost with rank-averaging combination.
Includes isotonic calibration (Phase 2).
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier

import config

# Lazy imports — only load if needed (avoids crash if not installed)
_lgbm = None
_catboost = None


def _get_lgbm():
    global _lgbm
    if _lgbm is None:
        try:
            import lightgbm
            _lgbm = lightgbm
        except ImportError:
            _lgbm = False
    return _lgbm if _lgbm is not False else None


def _get_catboost():
    global _catboost
    if _catboost is None:
        try:
            import catboost
            _catboost = catboost
        except ImportError:
            _catboost = False
    return _catboost if _catboost is not False else None


def get_available_model_types():
    """Return list of model types that can actually be trained (libs installed)."""
    types = ["xgb"]
    if _get_lgbm() is not None:
        types.append("lgbm")
    if _get_catboost() is not None:
        types.append("catboost")
    # Respect config
    return [t for t in types if t in config.ENSEMBLE_TYPES]


def train_single_model(model_type, X_train, y_train, X_val, y_val):
    """
    Train one model of the specified type with early stopping.
    Returns (model, best_iteration).
    """
    if model_type == "xgb":
        params = dict(config.XGB_PARAMS)
        params["early_stopping_rounds"] = config.EARLY_STOPPING_ROUNDS
        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        best_iter = getattr(model, "best_iteration", params.get("n_estimators", 300))
        return model, best_iter

    elif model_type == "lgbm":
        lgbm = _get_lgbm()
        if lgbm is None:
            return None, 0
        params = dict(config.LGBM_PARAMS)
        cb = [lgbm.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False),
              lgbm.log_evaluation(period=0)]
        model = lgbm.LGBMClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=cb)
        best_iter = getattr(model, "best_iteration_", params.get("n_estimators", 300))
        return model, best_iter

    elif model_type == "catboost":
        cb = _get_catboost()
        if cb is None:
            return None, 0
        params = dict(config.CATBOOST_PARAMS)
        pool_train = cb.Pool(X_train, y_train)
        pool_val = cb.Pool(X_val, y_val)
        model = cb.CatBoostClassifier(**params)
        model.fit(pool_train, eval_set=pool_val,
                  early_stopping_rounds=config.EARLY_STOPPING_ROUNDS,
                  verbose=False)
        best_iter = getattr(model, "best_iteration_", params.get("iterations", 300))
        return model, best_iter

    else:
        raise ValueError(f"Unknown model type: {model_type}")


def rank_average(prob_arrays):
    """
    Combine predictions from multiple models via rank averaging.
    Each array is converted to percentile ranks, averaged, then mapped back.
    """
    if not prob_arrays:
        return np.array([0.5])
    if len(prob_arrays) == 1:
        probs = np.asarray(prob_arrays[0])
        from scipy.stats import rankdata
        return rankdata(probs, method="average") / len(probs)

    # Ensure all arrays same length
    n = len(prob_arrays[0])
    valid = [np.asarray(p) for p in prob_arrays if len(p) == n]
    if not valid:
        return np.asarray(prob_arrays[0])

    from scipy.stats import rankdata
    rank_sum = np.zeros(n)
    for probs in valid:
        ranks = rankdata(probs, method="average") / n
        rank_sum += ranks

    avg_ranks = rank_sum / len(valid)
    return avg_ranks


def rank_average_cdf(prob_arrays, val_cdfs, mtypes):
    """
    CDF-based rank averaging matching predict_ensemble_single behavior.
    Each model's probabilities are ranked against its validation CDF
    (row-independent, no timing).
    """
    if not prob_arrays:
        return np.array([0.5])

    n = len(prob_arrays[0])
    rank_sum = np.zeros(n)
    count_arr = np.zeros(n)

    for probs, mtype in zip(prob_arrays, mtypes):
        probs = np.asarray(probs, dtype=float)
        nan_mask = np.isnan(probs)
        if val_cdfs and mtype in val_cdfs:
            cdf = val_cdfs[mtype]
            ranks = np.full_like(probs, np.nan)
            valid = ~nan_mask
            if valid.any():
                ranks[valid] = (np.searchsorted(cdf, probs[valid]) + 1).astype(float) / (len(cdf) + 1)
        else:
            # No CDF available — use raw probability to avoid intra-batch timing
            ranks = probs.copy()  # NaN preserved naturally
        # Accumulate only non-NaN contributions per element
        finite = ~np.isnan(ranks)
        rank_sum = np.where(finite, rank_sum + ranks, rank_sum)
        count_arr += finite.astype(float)

    result = np.full(rank_sum.shape, np.nan)
    np.divide(rank_sum, count_arr, out=result, where=count_arr > 0)
    return result


def predict_ensemble(models_dict, X, feature_cols_dict=None, val_cdfs=None):
    """
    Get ensemble prediction from multiple model types.
    models_dict: {"xgb": model, "lgbm": model, "catboost": model}
    feature_cols_dict: {"xgb": [...], "lgbm": [...], ...} or None (use all)
    val_cdfs: {"xgb": sorted_array, ...} or None (fall back to intra-batch ranking)
    Returns: rank-averaged probability array.
    """
    prob_arrays = []
    mtypes = []

    for mtype, model in models_dict.items():
        if model is None:
            continue
        if feature_cols_dict and mtype in feature_cols_dict:
            cols = feature_cols_dict[mtype]
            X_model = X[cols] if hasattr(X, "columns") else X
        else:
            X_model = X

        try:
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_model)[:, 1]
            else:
                probs = model.predict(X_model)
            prob_arrays.append(probs)
            mtypes.append(mtype)
        except Exception:
            continue  # skip failed model

    if not prob_arrays:
        return np.full(len(X), np.nan)

    if val_cdfs:
        return rank_average_cdf(prob_arrays, val_cdfs, mtypes)
    # Fallback: raw probability average (no intra-batch ranking to avoid timing)
    # Per-element NaN-safe mean matching rank_average_cdf pattern
    stacked = np.array(prob_arrays, dtype=float)
    finite = ~np.isnan(stacked)
    counts = finite.sum(axis=0).astype(float)
    sums = np.where(finite, stacked, 0.0).sum(axis=0)
    result = np.full(sums.shape, np.nan)
    np.divide(sums, counts, out=result, where=counts > 0)
    return result


def predict_ensemble_single(models_dict, X_row, feature_cols_dict=None,
                            val_cdfs=None):
    """
    Predict for a single row (live trading). Returns scalar probability.
    X_row should be a 2D DataFrame (1 row) for predict_proba compatibility.

    If val_cdfs is provided (dict of {mtype: sorted_val_probs}), maps each
    model's raw probability to its percentile rank using the validation CDF,
    then averages ranks — matching the batch rank_average behavior.
    """
    probs = []
    mtypes = []
    for mtype, model in models_dict.items():
        if model is None:
            continue
        if feature_cols_dict and mtype in feature_cols_dict:
            cols = feature_cols_dict[mtype]
            X_model = X_row[cols] if hasattr(X_row, "columns") else X_row
        else:
            X_model = X_row

        try:
            # Preserve DataFrame column names so fitted models don't warn
            if hasattr(X_model, "to_frame"):
                X_2d = X_model.to_frame().T  # Series → 1-row DataFrame
            elif hasattr(X_model, "iloc"):
                X_2d = X_model  # Already a DataFrame
            else:
                X_2d = np.atleast_2d(X_model)
            p = float(model.predict_proba(X_2d)[:, 1][0])
            if not np.isnan(p):
                probs.append(p)
                mtypes.append(mtype)
        except Exception:
            continue

    if not probs:
        return np.nan

    # Use validation CDFs for rank-equivalent prediction (matches batch rank_average)
    if val_cdfs:
        rank_probs = []
        for p, mtype in zip(probs, mtypes):
            if mtype in val_cdfs:
                cdf = val_cdfs[mtype]
                rank_probs.append(float(np.searchsorted(cdf, p) + 1) / (len(cdf) + 1))
            else:
                rank_probs.append(p)
        return float(np.mean(rank_probs))

    return float(np.mean(probs))


def fit_calibrator(ensemble_probs, y_true):
    """
    Fit isotonic regression calibrator on validation predictions.
    Returns IsotonicRegression or None if insufficient data.
    """
    if len(ensemble_probs) < 20:
        return None

    cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    cal.fit(ensemble_probs, y_true)
    return cal


def apply_calibrator(calibrator, probs):
    """Apply isotonic calibrator to probability array. Pass-through if None.
    NaN values are preserved (not passed to IsotonicRegression)."""
    if calibrator is None:
        return probs
    mask = np.isnan(probs)
    if mask.all():
        return probs
    result = probs.copy()
    result[~mask] = calibrator.predict(probs[~mask])
    return result