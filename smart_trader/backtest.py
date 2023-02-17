import asyncio
import numpy as np
import pandas as pd
from joblib import load

import config
from data import AsyncExecutor
from features import add_features
from labels import add_trend_aligned_labels
from utils import ensure_dir, symbol_to_filename


def backtest_bidirectional_quant(
        ds: pd.DataFrame,
        prob: np.ndarray,
        H: int,
        fee_entry: float,
        fee_exit: float,
        fee_maker: float,
        slippage_alpha: float,
        tau_in: float,
        sl_mult: float,
        tp_mult: float,
        cooldown_bars: int,
):
    n = len(ds)
    in_pos = False
    cooldown = 0
    trades = []

    initial_equity = 1000.0
    equity = initial_equity
    base_bet = 200.0  # Base bet size

    slippage_series = slippage_alpha * (ds["atr14"] / ds["close"])

    i = 0
    while i < n - (1 + H):
        if cooldown > 0: cooldown -= 1; i += 1; continue

        p = float(prob[i])

        if not in_pos:
            # Filters
            if config.NO_TRADE_LO < p < config.NO_TRADE_HI: i += 1; continue

            # ADX Filter
            if float(ds.loc[i, "adx14"]) < config.MIN_ADX: i += 1; continue

            # ENTRY SIGNAL
            if p >= tau_in:
                # --- 1. Determine Direction (Independent Logic) ---
                curr_close = float(ds.loc[i, "close"])
                curr_ema = float(ds.loc[i, "ema200"])

                direction = 1  # Default Long
                if config.ENABLE_SHORTS and config.USE_EMA_FILTER:
                    if not np.isnan(curr_ema) and curr_close < curr_ema:
                        direction = -1

                # --- 2. Calculate Position Size (Quant Sizing) ---
                # Scale = ((p - 0.5) / 0.5) * Scale_Factor
                raw_scale = ((p - 0.5) / 0.5) * config.POSITION_SIZE_SCALE
                scale = max(0.1, min(raw_scale, config.MAX_POSITION_SCALE))
                bet_amt = min(base_bet * scale, equity)

                # Execution Data
                entry_i = i + 1
                entry_time = ds.loc[entry_i, "timestamp"]
                entry_price = float(ds.loc[entry_i, "open"])
                entry_atr = float(ds.loc[i, "atr14"])

                # Barriers
                if direction == 1:
                    sl_price = entry_price - (entry_atr * sl_mult)
                    tp_price = entry_price + (entry_atr * tp_mult)
                else:
                    sl_price = entry_price + (entry_atr * sl_mult)
                    tp_price = entry_price - (entry_atr * tp_mult)

                exit_price = 0.0;
                exit_reason = "";
                exit_i = -1

                # Scan
                for bars_held in range(H):
                    curr_idx = entry_i + bars_held
                    if curr_idx >= n: break

                    c_row = ds.iloc[curr_idx]
                    c_low = float(c_row["low"])
                    c_high = float(c_row["high"])
                    c_close = float(c_row["close"])

                    if direction == 1:  # LONG
                        if c_low <= sl_price:
                            exit_price = sl_price; exit_i = curr_idx; exit_reason = "SL"; break
                        elif c_high >= tp_price:
                            exit_price = tp_price; exit_i = curr_idx; exit_reason = "TP"; break
                    else:  # SHORT
                        if c_high >= sl_price:
                            exit_price = sl_price; exit_i = curr_idx; exit_reason = "SL"; break
                        elif c_low <= tp_price:
                            exit_price = tp_price; exit_i = curr_idx; exit_reason = "TP"; break

                    # Stale Exit
                    if bars_held >= config.TIME_LIMIT_EARLY:
                        if direction == 1:
                            float_r = (c_close / entry_price) - 1.0
                        else:
                            float_r = (entry_price - c_close) / entry_price

                        if float_r < config.STALE_THRESHOLD:
                            exit_price = c_close;
                            exit_i = curr_idx;
                            exit_reason = "STALE";
                            break

                if exit_reason == "":
                    exit_i = entry_i + H
                    if exit_i < n:
                        exit_price = float(ds.loc[exit_i, "open"]); exit_reason = "TIME"
                    else:
                        exit_price = float(ds.iloc[-1]["close"]); exit_reason = "FORCE"

                # Costs & PnL
                s_eff = float(slippage_series.iloc[exit_i]) if (exit_i < n and exit_reason != "TP") else 0.0
                cost_exit = fee_maker if exit_reason == "TP" else fee_exit

                if direction == 1:
                    gross_r = (exit_price / entry_price) - 1.0
                else:
                    gross_r = (entry_price - exit_price) / entry_price

                net_r = gross_r - (fee_entry + cost_exit + s_eff)

                pnl_usd = bet_amt * net_r
                equity += pnl_usd

                trades.append({
                    "entry_t": str(entry_time),
                    "dir": "LONG" if direction == 1 else "SHORT",
                    "scale": scale,
                    "net_r": net_r,
                    "pnl_usd": pnl_usd,
                    "equity": equity
                })

                in_pos = False;
                cooldown = cooldown_bars;
                i = exit_i;
                continue
        i += 1

    # Metrics
    if not trades: return {"n_trades": 0, "net_return": 0.0, "pf": 0.0, "final_equity": 1000.0}

    pnls = np.array([t["pnl_usd"] for t in trades])
    wins = pnls[pnls > 0];
    losses = pnls[pnls <= 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else 99.9
    net = (trades[-1]["equity"] - initial_equity) / initial_equity

    return {
        "n_trades": len(trades),
        "net_return": net,
        "pf": pf,
        "final_equity": trades[-1]["equity"],
        "avg_scale": np.mean([t["scale"] for t in trades])
    }


async def run_symbol(symbol: str, exec_: AsyncExecutor, btc_df: pd.DataFrame | None):
    fname = symbol_to_filename(symbol)
    model = load(f"{config.MODEL_DIR}/{fname}.joblib")
    df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)
    if df.empty: return
    df_feat, feature_cols = add_features(df, btc_df=btc_df if symbol != "BTC/USDT" else None)

    # We still use add_trend_aligned_labels for TRAINING alignment, but backtest calculates its own direction
    ds = add_trend_aligned_labels(
        df_feat, config.H, config.FEE_ENTRY, config.FEE_EXIT, config.FEE_MAKER,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT
    )

    X = ds[feature_cols].astype(float)
    prob = model.predict_proba(X)[:, 1]

    test_start = int(len(ds) * (1.0 - config.TEST_FRAC - config.VAL_FRAC))

    res = backtest_bidirectional_quant(
        ds.iloc[test_start:].reset_index(drop=True),
        prob[test_start:],
        config.H, config.FEE_ENTRY, config.FEE_EXIT, config.FEE_MAKER,
        config.SLIPPAGE_ALPHA, config.TAU_IN, config.SL_MULT, config.TP_MULT, config.COOLDOWN_BARS
    )

    print(
        f"{symbol:10s} Trd:{res['n_trades']:3d} Net:{res['net_return'] * 100:6.2f}% PF:{res['pf']:.2f} Eq:${res['final_equity']:.0f} AvgScale:{res.get('avg_scale', 0):.2f}x")


async def main():
    ensure_dir(config.MODEL_DIR)
    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)
    btc_df = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)
    try:
        print("\n=== Bi-Directional Backtest + Quant Sizing ===")
        for s in config.SYMBOLS: await run_symbol(s, exec_, btc_df)
    finally:
        await exec_.close()


if __name__ == "__main__":
    asyncio.run(main())