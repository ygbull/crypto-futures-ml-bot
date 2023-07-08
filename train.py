import asyncio
import numpy as np
import pandas as pd
from joblib import dump
from xgboost import XGBClassifier
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import config
from data import AsyncExecutor
from features import add_features
from labels import add_trend_aligned_labels
from utils import ensure_dir, symbol_to_filename, save_json


def purge_and_embargo(train_idx: np.ndarray, val_start: int, H: int):
    purge_cut = max(0, val_start - H)
    return train_idx[train_idx < purge_cut]


def train_single_model(X_train, y_train, X_val, y_val):
    """Train one XGBoost model with early stopping. Returns (model, best_iter)."""
    pos_count = max(1, int(y_train.sum()))
    neg_count = max(1, len(y_train) - pos_count)

    params = dict(config.XGB_PARAMS)
    params["early_stopping_rounds"] = config.EARLY_STOPPING_ROUNDS

    model = XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    best_iter = getattr(model, "best_iteration", 0)
    return model, best_iter


def train_symbol_rolling(symbol, ds, feature_cols):
    """
    Rolling (expanding window) retraining.
    Produces multiple models, each trained on data up to a cutoff point.
    """
    print(f"\n=== Rolling training {symbol} ===")

    X = ds[feature_cols].astype(float)
    y = ds["y"].astype(int)
    n = len(ds)

    base_rate = float(y.mean())
    print(f"  Rows: {n}, base rate: {base_rate:.2%}")

    models_list = []  # [(cutoff_idx, model, base_rate, metrics), ...]

    min_train = config.MIN_TRAIN_BARS
    val_bars = config.VAL_BARS
    retrain_period = config.RETRAIN_PERIOD

    # Generate retrain points
    retrain_points = list(range(min_train + val_bars, n - config.H, retrain_period))
    if not retrain_points:
        # Fallback: single split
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

        X_train, y_train = X.iloc[idx_train_p], y.iloc[idx_train_p]
        X_val, y_val = X.iloc[val_start:cutoff], y.iloc[val_start:cutoff]

        model, best_iter = train_single_model(X_train, y_train, X_val, y_val)

        window_base_rate = float(y.iloc[:max(1, cutoff - config.H)].mean())

        from sklearn.metrics import roc_auc_score
        p_val = model.predict_proba(X_val)[:, 1]
        try:
            auc = float(roc_auc_score(y_val, p_val))
        except ValueError:
            auc = 0.5

        models_list.append({
            "cutoff_idx": cutoff,
            "model": model,
            "base_rate": window_base_rate,
            "best_iter": best_iter,
            "auc_val": auc,
            "train_size": len(X_train),
        })

    if not models_list:
        print(f"  ⚠️ No models produced for {symbol}")
        return None

    # Summary
    aucs = [m["auc_val"] for m in models_list]
    iters = [m["best_iter"] for m in models_list]
    print(f"  Models: {len(models_list)} | AUC range: [{min(aucs):.3f}, {max(aucs):.3f}] | "
          f"Trees range: [{min(iters)}, {max(iters)}]")

    return {
        "models_list": models_list,
        "feature_cols": feature_cols,
        "base_rate": base_rate,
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
    # Use only data up to the first rolling retrain cutoff, minus H to avoid
    first_test = config.MIN_TRAIN_BARS + config.VAL_BARS
    safe_end = first_test - config.H
    # For feature selection, use only pre-test data with a train/val split
    sel_train_end = int(safe_end * 0.7)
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
    from xgboost import XGBClassifier
    quick_model = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        subsample=0.5, colsample_bytree=0.5, min_child_weight=50,
        objective="binary:logistic", eval_metric="logloss",
        tree_method="hist", random_state=42, early_stopping_rounds=20,
    )
    quick_model.fit(
        X_sel[pruned].iloc[:sel_train_end], y_sel.iloc[:sel_train_end],
        eval_set=[(X_sel[pruned].iloc[sel_train_end:sel_val_end], y_sel.iloc[sel_train_end:sel_val_end])],
        verbose=False,
    )

    importances = quick_model.feature_importances_
    threshold = np.percentile(importances[importances > 0], 25) if (importances > 0).sum() > 0 else 0
    selected = [c for c, imp in zip(pruned, importances) if imp > threshold]

    if len(selected) < 10:
        selected = pruned  # fallback

    print(f"  Feature selection: {len(feature_cols)} → {len(pruned)} (corr prune) → {len(selected)} (importance) [using pre-test data only]")
    return selected


def prepare_and_train(symbol, df, btc_df, funding_df, oi_df, cross_dfs, htf_dfs=None):
    """Full pipeline for one symbol: features → labels → train. Runs in subprocess."""
    df_feat, feature_cols = add_features(
        df, btc_df=btc_df if symbol != "BTC/USDT" else None,
        funding_df=funding_df, oi_df=oi_df, cross_dfs=cross_dfs,
        htf_dfs=htf_dfs,
    )

    ds = add_trend_aligned_labels(
        df_feat, config.H,
        config.FEE_ENTRY, config.FEE_EXIT, config.FEE_MAKER,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT,
        config.TIME_LIMIT_EARLY, config.STALE_THRESHOLD,
    )

    if len(ds) < config.MIN_TRAIN_ROWS:
        print(f"⚠️ {symbol}: not enough rows ({len(ds)})")
        return None

    # Feature selection
    X_all = ds[feature_cols].astype(float)
    y_all = ds["y"].astype(int)
    feature_cols = select_features(X_all, y_all, feature_cols)

    if config.ROLLING_RETRAIN:
        result = train_symbol_rolling(symbol, ds, feature_cols)
    else:
        result = train_symbol_static(symbol, ds, feature_cols)

    if result is None:
        return None

    # Save
    ensure_dir(config.MODEL_DIR)
    fname = symbol_to_filename(symbol)
    dump(result, f"{config.MODEL_DIR}/{fname}.joblib")

    meta = {
        "symbol": symbol,
        "rolling": config.ROLLING_RETRAIN,
        "base_rate": result.get("base_rate", 0.40),
        "feature_cols": feature_cols,
    }
    if config.ROLLING_RETRAIN and "models_list" in result:
        meta["n_models"] = len(result["models_list"])
        meta["auc_range"] = [
            min(m["auc_val"] for m in result["models_list"]),
            max(m["auc_val"] for m in result["models_list"]),
        ]
    save_json(f"{config.MODEL_DIR}/{fname}.meta.json", meta)

    print(f"  ✅ Saved: {config.MODEL_DIR}/{fname}.joblib")
    return meta


async def fetch_symbol_data(exec_: AsyncExecutor, symbol: str, btc_df: pd.DataFrame):
    """Fetch all data for one symbol: OHLCV + funding + OI + cross-exchange."""
    print(f"  Fetching {symbol}...")

    if symbol == "BTC/USDT":
        ohlcv = btc_df
    else:
        ohlcv = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)

    # Fetch supplementary data concurrently
    funding_task = exec_.fetch_funding_rates(symbol, limit=5000)
    oi_task = exec_.fetch_open_interest(symbol, timeframe="1h", limit=5000)
    cross_task = exec_.fetch_cross_exchange_ohlcv(
        symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
        exchanges=config.CROSS_EXCHANGES
    )

    # HTF data (1h, 4h candles for multi-timeframe features)
    htf_tasks = {}
    for tf in config.HTF_TIMEFRAMES:
        htf_tasks[tf] = exec_.fetch_ohlcv_full(symbol, tf, limit=35000)

    funding, oi, cross = await asyncio.gather(funding_task, oi_task, cross_task)

    htf_dfs = {}
    for tf, task in htf_tasks.items():
        htf_dfs[tf] = await task

    print(f"  ✅ {symbol} data ready")
    return symbol, {"ohlcv": ohlcv, "funding": funding, "oi": oi, "cross": cross, "htf": htf_dfs}


async def fetch_all_data(exec_: AsyncExecutor):
    """Fetch all data with parallel I/O."""
    print("=" * 60)
    print("FETCHING DATA")
    print("=" * 60)

    # BTC first (needed for altcoin features)
    btc_df = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)

    # Fetch symbols with limited concurrency (respect rate limits)
    sem = asyncio.Semaphore(3)

    async def bounded_fetch(s):
        async with sem:
            return await fetch_symbol_data(exec_, s, btc_df)

    tasks = [bounded_fetch(s) for s in config.SYMBOLS]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    symbol_data = {}
    for r in results:
        if isinstance(r, Exception):
            print(f"  ⚠️ Fetch failed: {r}")
            continue
        sym, data = r
        symbol_data[sym] = data

    return btc_df, symbol_data


async def main():
    ensure_dir(config.MODEL_DIR)
    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)

    try:
        btc_df, symbol_data = await fetch_all_data(exec_)
    finally:
        await exec_.close()

    print(f"\n✅ Data fetched for {len(symbol_data)} symbols")

    # Train in parallel
    n_workers = min(len(config.SYMBOLS), mp.cpu_count())
    print(f"\n{'=' * 60}")
    print(f"TRAINING ({n_workers} cores, {'rolling' if config.ROLLING_RETRAIN else 'static'})")
    print(f"{'=' * 60}")

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {}
        for s in config.SYMBOLS:
            sd = symbol_data[s]
            if sd["ohlcv"].empty:
                continue
            future = pool.submit(
                prepare_and_train, s, sd["ohlcv"], btc_df,
                sd["funding"], sd["oi"], sd["cross"],
                sd.get("htf"),
            )
            futures[s] = future

        for s, future in futures.items():
            try:
                future.result()
            except Exception as e:
                print(f"❌ {s} failed: {e}")

    print("\n✅ All training complete.")


if __name__ == "__main__":
    asyncio.run(main())