"""
Compare model performance vs buy-and-hold for each symbol.
"""
import asyncio
import numpy as np
import pandas as pd
from joblib import load

import config
from data import AsyncExecutor
from features import add_features
from labels import add_trend_aligned_labels
from backtest import build_rolling_predictions, backtest_bidirectional_quant, remap_model_windows
from utils import symbol_to_filename


async def main():
    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)
    btc_df = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
                                          since_ms=config.TRAINING_START_MS)
    btc_dvol_df = await exec_.fetch_dvol(currency="BTC", limit=38000)

    print(f"{'Symbol':<12} {'Model ROI':>10} {'Buy&Hold':>10} {'Model PF':>9} {'Model WR':>9} {'Model DD':>9} {'B&H MaxDD':>10}")
    print("-" * 82)

    try:
        for symbol in config.SYMBOLS:
            fname = symbol_to_filename(symbol)
            saved = load(f"{config.MODEL_DIR}/{fname}.joblib")

            df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
                                              since_ms=config.TRAINING_START_MS)
            if df.empty:
                continue
            funding = await exec_.fetch_funding_rates(symbol, limit=5000)
            oi = await exec_.fetch_open_interest(symbol, timeframe="1h", limit=5000)
            htf_dfs = {}
            for tf in config.HTF_TIMEFRAMES:
                htf_dfs[tf] = await exec_.fetch_ohlcv_full(symbol, tf, limit=config.training_limit_for_timeframe(tf),
                                                             since_ms=config.TRAINING_START_MS)

            df_feat, feature_cols = add_features(
                df, btc_df=btc_df if symbol != "BTC/USDT" else None,
                funding_df=funding, oi_df=oi, htf_dfs=htf_dfs,
                btc_dvol_df=btc_dvol_df,
            )
            ds = add_trend_aligned_labels(
                df_feat, config.H, config.FEE_ENTRY, config.FEE_EXIT,
                config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT,
                config.TIME_LIMIT_EARLY, config.STALE_THRESHOLD,
                config.STALE_VOL_SENSITIVITY,
            )

            saved_feature_cols = saved.get("feature_cols", feature_cols)
            models_list = saved["models_list"]
            remapped = remap_model_windows(models_list, ds)
            if not remapped:
                continue  # skip symbol if all windows unremappable
            prob, base_rates = build_rolling_predictions(ds, remapped, saved_feature_cols, embargo=config.H + 1)

            first_cutoff = min(m["cutoff_idx"] for m in remapped)
            test_start = first_cutoff + config.H + 1
            test_ds = ds.iloc[test_start:].reset_index(drop=True)
            test_prob = prob[test_start:]
            test_br = base_rates[test_start:]

            if len(test_ds) == 0:
                continue

            # Model result
            res = backtest_bidirectional_quant(
                test_ds, test_prob, test_br, config.H,
                config.FEE_ENTRY, config.FEE_EXIT,
                config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT, config.COOLDOWN_BARS,
            )

            # Buy & Hold over same period
            bh_start = float(test_ds["close"].iloc[0])
            bh_end = float(test_ds["close"].iloc[-1])
            bh_return = (bh_end / bh_start - 1.0) * 100

            # Buy & Hold max drawdown
            prices = test_ds["close"].values
            peak = np.maximum.accumulate(prices)
            bh_dd = ((prices - peak) / peak).min() * 100

            print(f"{symbol:<12} {res['net_return']*100:>+9.1f}% {bh_return:>+9.1f}% {res['pf']:>8.2f} {res['win_rate']:>8.0%} {res['max_dd']*100:>+8.1f}% {bh_dd:>+9.1f}%")

    finally:
        await exec_.close()


if __name__ == "__main__":
    asyncio.run(main())