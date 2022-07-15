import asyncio
import numpy as np
import pandas as pd
from joblib import load

import config
from data import AsyncExecutor
from features import add_features
from labels import add_entry_aligned_labels_fixed_horizon
from utils import ensure_dir, symbol_to_filename


def backtest_triple_barrier(
        ds: pd.DataFrame,
        prob: np.ndarray,
        H: int,
        fee_entry: float,
        fee_exit: float,
        slippage_alpha: float,
        tau_in: float,
        sl_mult: float,
        tp_mult: float,
        cooldown_bars: int,
):
    """
    Backtest using Triple Barrier Method (Section 9.2 & 10 Option B):
    1. Upper Barrier: Take Profit (Entry + m*ATR)
    2. Lower Barrier: Stop Loss (Entry - k*ATR)
    3. Vertical Barrier: Time Exit (H bars)

    Intrabar Logic: Conservative (Stop Loss checked before Take Profit)
    """
    n = len(ds)
    in_pos = False
    cooldown = 0
    trades = []

    # Dynamic slippage series (calculated at each bar t)
    # Note: This is an estimation of volatility-based slippage
    atr_series = ds["atr14"]
    close_series = ds["close"]

    # Pre-calculate slippage factor series to avoid recalculating in loop
    # slippage_pct = alpha * (ATR / Close)
    slippage_series = slippage_alpha * (atr_series / close_series)

    i = 0
    while i < n - (1 + H):
        # Handle Cooldown
        if cooldown > 0:
            cooldown -= 1
            i += 1
            continue

        # Get Signal Probability
        p = float(prob[i])

        # Trade Logic
        if not in_pos:
            # 1. No-Trade Zone Check
            if config.NO_TRADE_LO < p < config.NO_TRADE_HI:
                i += 1
                continue

            # 2. Entry Signal
            if p >= tau_in:
                # --- ENTRY SETUP ---
                entry_i = i + 1
                entry_time = ds.loc[entry_i, "timestamp"]
                entry_price = float(ds.loc[entry_i, "open"])
                entry_atr = float(ds.loc[i, "atr14"])  # Use ATR from decision time (i) or entry (i+1)

                # Calculate Barriers (Section 9.2)
                # Stop Loss (Long)
                sl_price = entry_price - (entry_atr * sl_mult)
                # Take Profit (Long)
                tp_price = entry_price + (entry_atr * tp_mult)

                # --- SIMULATE HOLDING PERIOD (Intrabar Check) ---
                exit_price = 0.0
                exit_reason = ""
                exit_i = -1

                # Loop through the Horizon window
                # We check from entry_i (inclusive) because High/Low of entry bar matters
                # Limit is H bars or end of data
                for bars_held in range(H):
                    curr_idx = entry_i + bars_held

                    if curr_idx >= n:
                        break  # End of data

                    curr_row = ds.iloc[curr_idx]
                    curr_low = float(curr_row["low"])
                    curr_high = float(curr_row["high"])

                    # --- CONSERVATIVE LOGIC (Section 10) ---
                    # Check Stop Loss First
                    if curr_low <= sl_price:
                        exit_price = sl_price
                        exit_i = curr_idx
                        exit_reason = "SL"
                        break  # Stop loop, trade over

                    # Check Take Profit Second
                    elif curr_high >= tp_price:
                        exit_price = tp_price
                        exit_i = curr_idx
                        exit_reason = "TP"
                        break  # Stop loop, trade over

                # --- TIME EXIT (Vertical Barrier) ---
                if exit_reason == "":
                    # If we finished the loop without hitting SL or TP
                    exit_i = entry_i + H
                    if exit_i < n:
                        exit_price = float(ds.loc[exit_i, "open"])  # Exit at Open of next bar
                        exit_reason = "TIME"
                    else:
                        # Data ended before H, force close at last close
                        exit_price = float(ds.iloc[-1]["close"])
                        exit_i = n - 1
                        exit_reason = "FORCE"

                # --- COST CALCULATION ---
                # 1. Entry Fee (Maker - Limit Order)
                cost_entry = fee_entry

                # 2. Exit Fee & Slippage
                # If TP (Limit Order): Maker Fee, usually 0 slippage (price came to us)
                # If SL (Stop Market): Taker Fee + Volatility Slippage
                # If TIME (Market): Taker Fee + Volatility Slippage

                exit_slippage_pct = float(slippage_series.iloc[exit_i]) if exit_i < n else 0.0

                if exit_reason == "TP":
                    # Plan implies TP is a Limit order (Maker), minimal slippage
                    cost_exit = fee_entry  # Maker fee for TP
                elif exit_reason == "SL":
                    # Stop Market: Taker fee + Slippage
                    cost_exit = fee_exit + exit_slippage_pct
                else:
                    # Time Exit: Market Order: Taker fee + Slippage
                    cost_exit = fee_exit + exit_slippage_pct

                # Calculate Returns
                gross_r = (exit_price / entry_price) - 1.0
                net_r = gross_r - (cost_entry + cost_exit)

                trades.append({
                    "entry_t": str(entry_time),
                    "exit_t": str(ds.loc[exit_i, "timestamp"] if exit_i < n else "END"),
                    "p": p,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "reason": exit_reason,
                    "gross_r": gross_r,
                    "net_r": net_r,
                    "duration": exit_i - entry_i
                })

                # Set cooldown and advance iterator
                in_pos = False
                cooldown = cooldown_bars
                i = exit_i  # Jump to where the trade ended
                continue

        i += 1

    # --- METRICS CALCULATION ---
    if not trades:
        return {
            "trades": [],
            "net_return": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "n_trades": 0,
        }

    net_rs = np.array([t["net_r"] for t in trades], dtype=float)
    wins = net_rs[net_rs > 0]
    losses = net_rs[net_rs <= 0]

    net_return = float(np.prod(1.0 + net_rs) - 1.0)
    avg_net_r = float(net_rs.mean())
    win_rate = float((net_rs > 0).mean())

    total_win = wins.sum()
    total_loss = -losses.sum()
    profit_factor = float(total_win / total_loss) if total_loss > 0 else float("inf")

    # Sort trades by reason for stats
    tp_hits = len([t for t in trades if t["reason"] == "TP"])
    sl_hits = len([t for t in trades if t["reason"] == "SL"])
    time_exits = len([t for t in trades if t["reason"] == "TIME"])

    return {
        "trades": trades,
        "net_return": net_return,
        "avg_net_r": avg_net_r,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "n_trades": int(len(trades)),
        "tp_hits": tp_hits,
        "sl_hits": sl_hits,
        "time_exits": time_exits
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

    # Note: We still use the "Fixed Horizon" labels for training the prediction model
    # The Model predicts "Will it go up?", the Strategy manages "How we exit".
    X = df_feat[feature_cols].astype(float)
    prob = model.predict_proba(X)[:, 1]

    n = len(df_feat)
    # Backtest on the last Test portion + some validation data
    test_start = int(n * (1.0 - config.TEST_FRAC - config.VAL_FRAC))
    ds_test = df_feat.iloc[test_start:].reset_index(drop=True)
    prob_test = prob[test_start:]

    # Run Triple Barrier Backtest
    res = backtest_triple_barrier(
        ds_test, prob_test,
        H=config.H,
        fee_entry=config.FEE_MAKER,
        fee_exit=config.FEE_TAKER,
        slippage_alpha=config.SLIPPAGE_ALPHA,
        tau_in=config.TAU_IN,
        sl_mult=config.SL_MULT,
        tp_mult=config.TP_MULT,
        cooldown_bars=config.COOLDOWN_BARS,
    )

    print(
        f"{symbol:10s} "
        f"Trd:{res['n_trades']:3d} "
        f"Net:{res['net_return'] * 100:6.2f}% "
        f"PF:{res['profit_factor']:4.2f} "
        f"Win:{res['win_rate'] * 100:4.1f}% "
        f"[TP:{res['tp_hits']} SL:{res['sl_hits']} Tm:{res['time_exits']}]"
    )


async def main():
    ensure_dir(config.MODEL_DIR)
    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)
    btc_df = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)

    try:
        print(f"\n=== Triple Barrier Backtest (SL={config.SL_MULT}x, TP={config.TP_MULT}x) ===")
        for s in config.SYMBOLS:
            await run_symbol(s, exec_, btc_df=btc_df)
    finally:
        await exec_.close()


if __name__ == "__main__":
    asyncio.run(main())