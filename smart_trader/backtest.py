import asyncio
import numpy as np
import pandas as pd
from joblib import load

import config
from data import AsyncExecutor
from features import add_features
from labels import add_triple_barrier_labels
from utils import ensure_dir, symbol_to_filename


def backtest_triple_barrier_aligned(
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
    """
    Backtest using Triple Barrier logic that matches the Label generation.
    """
    n = len(ds)
    in_pos = False
    cooldown = 0
    trades = []

    # Dynamic slippage series
    slippage_series = slippage_alpha * (ds["atr14"] / ds["close"])

    i = 0
    while i < n - (1 + H):
        if cooldown > 0:
            cooldown -= 1
            i += 1
            continue

        # Probability from the model
        p = float(prob[i])

        if not in_pos:
            # No-Trade Zone
            if config.NO_TRADE_LO < p < config.NO_TRADE_HI:
                i += 1
                continue

            # Check if trend is strong enough
            # We use .get to be safe if adx14 is missing (though dropna should handle it)
            current_adx = float(ds.loc[i, "adx14"])
            if current_adx < config.MIN_ADX:
                i += 1
                continue  # Skip trade, market is too choppy

            # Trend Direction (EMA 200)
            if config.USE_EMA_FILTER:
                current_close = float(ds.loc[i, "close"])
                current_ema200 = float(ds.loc[i, "ema200"])
                # If EMA is NaN (start of data), skip or allow. Usually skip.
                if np.isnan(current_ema200) or current_close < current_ema200:
                    i += 1
                    continue

            # ENTRY SIGNAL
            if p >= tau_in:
                # Align perfectly with Label Logic
                # Decision at i, Entry at i+1
                entry_i = i + 1
                entry_time = ds.loc[entry_i, "timestamp"]
                entry_price = float(ds.loc[entry_i, "open"])

                # ATR from DECISION time (i) - Consistent with Label
                entry_atr = float(ds.loc[i, "atr14"])

                sl_price = entry_price - (entry_atr * sl_mult)
                tp_price = entry_price + (entry_atr * tp_mult)

                exit_price = 0.0
                exit_reason = ""
                exit_i = -1

                # Scan forward
                for bars_held in range(H):
                    curr_idx = entry_i + bars_held
                    if curr_idx >= n: break

                    curr_row = ds.iloc[curr_idx]
                    curr_low = float(curr_row["low"])
                    curr_high = float(curr_row["high"])
                    curr_close = float(curr_row["close"])  # Needed for stale check

                    # 1. Check Stop Loss (Conservative: SL first)
                    if curr_low <= sl_price:
                        exit_price = sl_price
                        exit_i = curr_idx
                        exit_reason = "SL"
                        break

                    # 2. Check Take Profit
                    elif curr_high >= tp_price:
                        exit_price = tp_price
                        exit_i = curr_idx
                        exit_reason = "TP"
                        break

                    # If we are halfway through time (H/2) and price hasn't moved much
                    if bars_held >= config.TIME_LIMIT_EARLY:
                        # Calculate floating return
                        floating_r = (curr_close / entry_price) - 1.0
                        if floating_r < config.STALE_THRESHOLD:
                            exit_price = curr_close  # Exit at Close of this bar
                            exit_i = curr_idx
                            exit_reason = "STALE"
                            break

                # Time Exit
                if exit_reason == "":
                    exit_i = entry_i + H
                    if exit_i < n:
                        exit_price = float(ds.loc[exit_i, "open"])
                        exit_reason = "TIME"
                    else:
                        exit_price = float(ds.iloc[-1]["close"])
                        exit_reason = "FORCE"

                # COSTS (Conservative Taker Entry)
                cost_entry = fee_entry

                # Exit Costs
                exit_slippage = float(slippage_series.iloc[exit_i]) if exit_i < n else 0.0

                if exit_reason == "TP":
                    cost_exit = fee_maker  # Maker fee
                    s_eff = 0.0
                else:
                    cost_exit = fee_exit  # Taker fee
                    s_eff = exit_slippage

                gross_r = (exit_price / entry_price) - 1.0
                net_r = gross_r - (cost_entry + cost_exit + s_eff)

                trades.append({
                    "entry_t": str(entry_time),
                    "exit_t": str(ds.loc[exit_i, "timestamp"] if exit_i < n else "END"),
                    "p": p,
                    "reason": exit_reason,
                    "net_r": net_r,
                })

                in_pos = False
                cooldown = cooldown_bars
                i = exit_i
                continue

        i += 1

    # Metrics
    if not trades:
        return {"n_trades": 0, "net_return": 0.0, "win_rate": 0.0, "profit_factor": 0.0}

    net_rs = np.array([t["net_r"] for t in trades])
    wins = net_rs[net_rs > 0]
    losses = net_rs[net_rs <= 0]

    net_return = float(np.prod(1.0 + net_rs) - 1.0)
    win_rate = float(len(wins) / len(trades))
    profit_factor = float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf")

    tp_hits = len([t for t in trades if t["reason"] == "TP"])
    sl_hits = len([t for t in trades if t["reason"] == "SL"])
    time_hits = len([t for t in trades if t["reason"] == "TIME"])

    return {
        "n_trades": len(trades),
        "net_return": net_return,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "tp_hits": tp_hits,
        "sl_hits": sl_hits,
        "time_hits": time_hits
    }


async def run_symbol(symbol: str, exec_: AsyncExecutor, btc_df: pd.DataFrame | None):
    fname = symbol_to_filename(symbol)
    model_path = f"{config.MODEL_DIR}/{fname}.joblib"
    try:
        model = load(model_path)
    except Exception:
        print(f"⚠️ Missing model for {symbol}")
        return

    df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)
    if df.empty: return

    df_feat, feature_cols = add_features(df, btc_df=btc_df if symbol != "BTC/USDT" else None)

    ds = add_triple_barrier_labels(
        df_feat,
        config.H,
        config.FEE_ENTRY,
        config.FEE_EXIT,
        config.FEE_MAKER,
        config.SLIPPAGE_ALPHA,
        config.SL_MULT,
        config.TP_MULT
    )

    X = ds[feature_cols].astype(float)
    prob = model.predict_proba(X)[:, 1]

    n = len(ds)
    test_start = int(n * (1.0 - config.TEST_FRAC - config.VAL_FRAC))

    ds_test = ds.iloc[test_start:].reset_index(drop=True)
    prob_test = prob[test_start:]

    res = backtest_triple_barrier_aligned(
        ds_test, prob_test,
        H=config.H,
        fee_entry=config.FEE_ENTRY,
        fee_exit=config.FEE_EXIT,
        fee_maker=config.FEE_MAKER,
        slippage_alpha=config.SLIPPAGE_ALPHA,
        tau_in=config.TAU_IN,
        sl_mult=config.SL_MULT,
        tp_mult=config.TP_MULT,
        cooldown_bars=config.COOLDOWN_BARS
    )

    print(
        f"{symbol:10s} "
        f"Trd:{res['n_trades']:3d} "
        f"Net:{res['net_return'] * 100:6.2f}% "
        f"PF:{res['profit_factor']:4.2f} "
        f"Win:{res['win_rate'] * 100:4.1f}% "
        f"[TP:{res['tp_hits']} SL:{res['sl_hits']} Tm:{res['time_hits']}]"
    )


async def main():
    ensure_dir(config.MODEL_DIR)
    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)
    btc_df = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)

    try:
        print(f"\n=== Triple Barrier Backtest (Aligned + Regime Filter ADX>{config.MIN_ADX}) ===")
        for s in config.SYMBOLS:
            await run_symbol(s, exec_, btc_df=btc_df)
    finally:
        await exec_.close()


if __name__ == "__main__":
    asyncio.run(main())