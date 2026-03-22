"""
Optuna hyperparameter optimization for XGBoost.
Uses time-series-aware cross-validation (expanding window with purge/embargo).
"""
import asyncio
import numpy as np
import pandas as pd
import optuna
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

import config
from data import AsyncExecutor
from features import add_features
from labels import add_trend_aligned_labels
from train import select_features, purge_and_embargo
from utils import ensure_dir, symbol_to_filename, save_json

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial, ds, feature_cols):
    """Optuna objective: mean AUC across rolling validation windows."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "subsample": trial.suggest_float("subsample", 0.4, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 0.8),
        "min_child_weight": trial.suggest_int("min_child_weight", 10, 200),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
        "gamma": trial.suggest_float("gamma", 0.0, 1.0),
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": 42,
        "early_stopping_rounds": 25,
    }

    X = ds[feature_cols].astype(float)
    y = ds["y"].astype(int)
    n = len(ds)

    # Use first 10 rolling windows for speed
    min_train = config.MIN_TRAIN_BARS
    val_bars = config.VAL_BARS
    retrain_period = config.RETRAIN_PERIOD

    retrain_points = list(range(min_train + val_bars, n - config.H, retrain_period))[:10]
    if not retrain_points:
        return 0.5

    aucs = []
    for cutoff in retrain_points:
        val_start = cutoff - val_bars
        train_end = val_start
        idx_train = np.arange(train_end)
        idx_train = purge_and_embargo(idx_train, val_start=train_end, H=config.H)
        if len(idx_train) < 1000:
            continue

        X_train, y_train = X.iloc[idx_train], y.iloc[idx_train]
        X_val, y_val = X.iloc[val_start:cutoff], y.iloc[val_start:cutoff]

        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        p = model.predict_proba(X_val)[:, 1]
        try:
            auc = roc_auc_score(y_val, p)
        except ValueError:
            auc = 0.5
        aucs.append(auc)

        # Pruning: if already clearly bad, stop early
        if len(aucs) >= 3:
            trial.report(np.mean(aucs), len(aucs))
            if trial.should_prune():
                raise optuna.TrialPruned()

    return np.mean(aucs) if aucs else 0.5


async def run_optimization(n_trials=60):
    """Run Optuna optimization across a representative symbol."""
    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)

    # Use ETH as representative (large volume, liquid, good AUC range)
    symbol = "ETH/USDT"
    print(f"Optimizing on {symbol} with {n_trials} trials...")

    try:
        df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
                                          since_ms=config.TRAINING_START_MS)
        btc_df = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
                                              since_ms=config.TRAINING_START_MS)
        btc_dvol_df = await exec_.fetch_dvol(currency="BTC", limit=38000)
        funding = await exec_.fetch_funding_rates(symbol, limit=5000)
        oi = await exec_.fetch_open_interest(symbol, timeframe="1h", limit=5000)
        htf_dfs = {}
        for tf in config.HTF_TIMEFRAMES:
            htf_dfs[tf] = await exec_.fetch_ohlcv_full(symbol, tf, limit=config.training_limit_for_timeframe(tf),
                                                       since_ms=config.TRAINING_START_MS)
    finally:
        await exec_.close()

    df_feat, feature_cols = add_features(
        df, btc_df=btc_df, funding_df=funding, oi_df=oi, htf_dfs=htf_dfs,
        btc_dvol_df=btc_dvol_df,
    )

    ds = add_trend_aligned_labels(
        df_feat, config.H, config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT,
        config.TIME_LIMIT_EARLY, config.STALE_THRESHOLD,
        config.STALE_VOL_SENSITIVITY,
    )

    # Feature selection first
    X_all = ds[feature_cols].astype(float)
    y_all = ds["y"].astype(int)
    feature_cols = select_features(X_all, y_all, feature_cols)

    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=3),
    )
    study.optimize(lambda trial: objective(trial, ds, feature_cols), n_trials=n_trials)

    print(f"\nBest AUC: {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    # Save best params
    ensure_dir(config.MODEL_DIR)
    save_json(f"{config.MODEL_DIR}/best_params.json", {
        "auc": study.best_value,
        "params": study.best_params,
    })
    print(f"Saved to {config.MODEL_DIR}/best_params.json")

    return study.best_params


if __name__ == "__main__":
    asyncio.run(run_optimization())