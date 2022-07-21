import asyncio
import numpy as np
import pandas as pd
from joblib import dump
from xgboost import XGBClassifier

import config
from data import AsyncExecutor
from features import add_features
from labels import add_triple_barrier_labels
from utils import ensure_dir, symbol_to_filename, save_json


def walk_forward_indices(n: int, train_frac: float, val_frac: float, test_frac: float):
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)
    test_end = min(n, val_end + int(n * test_frac))
    return train_end, val_end, test_end


def purge_and_embargo(train_idx: np.ndarray, val_start: int, H: int, embargo: int):
    # Purge: remove samples with t >= val_start - H
    purge_cut = max(0, val_start - H)
    keep = train_idx[train_idx < purge_cut]

    # Embargo: optional, remove the earliest embargo range from val if you were doing CV folds.
    # Here we apply embargo conceptually in backtest; for training we already purged.
    _ = embargo
    return keep


def fit_xgb_best_effort(model, X_train, y_train, X_val=None, y_val=None):
    """
    Fit XGBClassifier across xgboost versions.
    Tries early stopping first, then callbacks, then plain fit.
    """
    # Some versions accept eval_set, others don't. We'll try progressively.
    if X_val is not None and y_val is not None:
        # 1) Try early_stopping_rounds (many versions)
        try:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
                early_stopping_rounds=80,
            )
            print("✅ Fit mode: early_stopping_rounds")
            return
        except TypeError:
            pass

        # 2) Try callbacks (your build rejects this, but keep for portability)
        try:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
                callbacks=[],
            )
            print("✅ Fit mode: callbacks")
            return
        except TypeError:
            pass

        # 3) Try eval_set without early stopping
        try:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            print("✅ Fit mode: eval_set (no early stopping)")
            return
        except TypeError:
            pass

    # 4) Plain fit
    model.fit(X_train, y_train)
    print("✅ Fit mode: plain fit")


async def train_symbol(symbol: str, exec_: AsyncExecutor, btc_df: pd.DataFrame | None):
    print(f"\n=== Training {symbol} ({config.TIMEFRAME}) ===")

    df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)
    if df.empty or len(df) < config.MIN_TRAIN_ROWS:
        print(f"⚠️ Not enough data for {symbol}: {len(df)}")
        return

    # features (merge BTC context if trading alts)
    df_feat, feature_cols = add_features(df, btc_df=btc_df if symbol != "BTC/USDT" else None)

    # labels
    ds = add_triple_barrier_labels(
        df_feat,
        H=config.H,
        fee_entry=config.FEE_ENTRY,  # Taker (0.05%)
        fee_exit=config.FEE_EXIT,  # Taker (0.05%)
        fee_maker=config.FEE_MAKER,  # <--- NEW ARGUMENT (0.02%)
        slippage_alpha=config.SLIPPAGE_ALPHA,
        sl_mult=config.SL_MULT,
        tp_mult=config.TP_MULT
    )

    if len(ds) < config.MIN_TRAIN_ROWS:
        print(f"⚠️ Not enough labeled rows after dropna: {len(ds)}")
        return

    X = ds[feature_cols].astype(float)
    y = ds["y"].astype(int)

    pos = float(y.mean())
    print(f"Label positive rate: {pos:.2%} (H={config.H}, fees={config.FEE_MAKER}+{config.FEE_TAKER})")

    n = len(ds)
    train_end, val_end, test_end = walk_forward_indices(n, config.TRAIN_FRAC, config.VAL_FRAC, config.TEST_FRAC)

    idx_all = np.arange(n)
    idx_train = idx_all[:train_end]
    idx_val = idx_all[train_end:val_end]
    idx_test = idx_all[val_end:test_end]

    # Purge parity near val boundary
    idx_train_p = purge_and_embargo(idx_train, val_start=train_end, H=config.H, embargo=config.EMBARGO)

    X_train, y_train = X.iloc[idx_train_p], y.iloc[idx_train_p]
    X_val, y_val = X.iloc[idx_val], y.iloc[idx_val]
    X_test, y_test = X.iloc[idx_test], y.iloc[idx_test]

    # imbalance
    pos_count = max(1, int(y_train.sum()))
    neg_count = max(1, int((len(y_train) - y_train.sum())))
    scale_pos_weight = neg_count / pos_count

    params = dict(config.XGB_PARAMS)
    params["scale_pos_weight"] = scale_pos_weight

    model = XGBClassifier(**params)
    fit_xgb_best_effort(model, X_train, y_train, X_val, y_val)

    # Quick diagnostics
    from sklearn.metrics import log_loss, roc_auc_score
    p_val = model.predict_proba(X_val)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    def safe_auc(y_true, p):
        # AUC undefined if only one class present
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return roc_auc_score(y_true, p)

    metrics = {
        "symbol": symbol,
        "rows_total": int(n),
        "rows_train": int(len(X_train)),
        "rows_val": int(len(X_val)),
        "rows_test": int(len(X_test)),
        "pos_rate_total": float(pos),
        "logloss_val": float(log_loss(y_val, p_val)),
        "auc_val": float(safe_auc(y_val, p_val)),
        "logloss_test": float(log_loss(y_test, p_test)),
        "auc_test": float(safe_auc(y_test, p_test)),
        "feature_cols": feature_cols,
    }

    ensure_dir(config.MODEL_DIR)
    fname = symbol_to_filename(symbol)
    dump(model, f"{config.MODEL_DIR}/{fname}.joblib")
    save_json(f"{config.MODEL_DIR}/{fname}.meta.json", metrics)

    print(f"✅ Saved: {config.MODEL_DIR}/{fname}.joblib")
    print(f"   Val logloss={metrics['logloss_val']:.4f} AUC={metrics['auc_val']:.3f}")
    print(f"   Test logloss={metrics['logloss_test']:.4f} AUC={metrics['auc_test']:.3f}")


async def main():
    ensure_dir(config.MODEL_DIR)

    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)

    # BTC context df (once)
    btc_df = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)

    try:
        for s in config.SYMBOLS:
            await train_symbol(s, exec_, btc_df=btc_df)
    finally:
        await exec_.close()


if __name__ == "__main__":
    asyncio.run(main())