import asyncio
import numpy as np
import pandas as pd
from joblib import load

import config
from data import AsyncExecutor
from features import add_features
from labels import add_entry_aligned_labels_fixed_horizon
from utils import ensure_dir, symbol_to_filename


def backtest_fixed_horizon(
        ds: pd.DataFrame,
        prob: np.ndarray,
        H: int,
        fee_per_side: float,
        slippage_alpha: float,
        tau_in: float,
        tau_out: float,
        cooldown_bars: int,
):
    """
    Fixed-horizon execution matching the label:
      - decide at time t (using features at t)
      - enter at O_{t+1}
      - exit at O_{t+1+H}
    No overlapping bets, cooldown after exit.
    """
    n = len(ds)
    in_pos = False
    cooldown = 0
    trades = []

    # use same cost model as label (conservative)
    s_t = slippage_alpha * (ds["atr14"] / ds["close"])
    b_t = 2.0 * fee_per_side + s_t

    i = 0
    while i < n - (1 + H):
        if cooldown > 0:
            cooldown -= 1
            i += 1
            continue

        p = float(prob[i])

        if not in_pos:
            # no-trade zone
            if config.NO_TRADE_LO < p < config.NO_TRADE_HI:
                i += 1
                continue

            if p >= tau_in:
                entry_i = i + 1
                exit_i = i + 1 + H

                entry = float(ds.loc[entry_i, "open"])
                exitp = float(ds.loc[exit_i, "open"])

                gross_r = (exitp / entry) - 1.0
                net_r = gross_r - float(b_t.iloc[i])

                trades.append({
                    "t": str(ds.loc[i, "timestamp"]),
                    "entry_t": str(ds.loc[entry_i, "timestamp"]),
                    "exit_t": str(ds.loc[exit_i, "timestamp"]),
                    "p": p,
                    "gross_r": gross_r,
                    "net_r": net_r,
                })

                in_pos = False  # fixed-horizon closes immediately in simulation
                cooldown = cooldown_bars
                i = exit_i  # jump to exit
                continue

        else:
            # In this fixed-horizon sim we don't maintain in_pos across bars.
            pass

        i += 1

    if not trades:
        return {
            "trades": [],
            "net_return": 0.0,
            "avg_net_r": 0.0,
            "win_rate": 0.0,
            "profit_factor": float("nan"),
        }

    net_rs = np.array([t["net_r"] for t in trades], dtype=float)
    wins = net_rs[net_rs > 0]
    losses = net_rs[net_rs <= 0]

    net_return = float(np.prod(1.0 + net_rs) - 1.0)
    avg_net_r = float(net_rs.mean())
    win_rate = float((net_rs > 0).mean())
    profit_factor = float(wins.sum() / (-losses.sum())) if losses.sum() < 0 else float("inf")

    return {
        "trades": trades,
        "net_return": net_return,
        "avg_net_r": avg_net_r,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "n_trades": int(len(trades)),
    }


async def run_symbol(symbol: str, exec_: AsyncExecutor, btc_df: pd.DataFrame | None):
    fname = symbol_to_filename(symbol)
    model_path = f"{config.MODEL_DIR}/{fname}.joblib"
    try:
        model = load(model_path)
    except Exception:
        print(f"⚠️ Missing model for {symbol}: {model_path} (train first)")
        return

    df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)
    if df.empty:
        print(f"⚠️ no data: {symbol}")
        return

    df_feat, feature_cols = add_features(df, btc_df=btc_df if symbol != "BTC/USDT" else None)
    ds = add_entry_aligned_labels_fixed_horizon(df_feat, config.H, config.FEE_PER_SIDE, config.SLIPPAGE_ALPHA)

    X = ds[feature_cols].astype(float)
    prob = model.predict_proba(X)[:, 1]

    # evaluate on the last TEST_FRAC portion for realism
    n = len(ds)
    test_start = int(n * (config.TRAIN_FRAC + config.VAL_FRAC))
    ds_test = ds.iloc[test_start:].reset_index(drop=True)
    prob_test = prob[test_start:]

    res = backtest_fixed_horizon(
        ds_test, prob_test,
        H=config.H,
        fee_per_side=config.FEE_PER_SIDE,
        slippage_alpha=config.SLIPPAGE_ALPHA,
        tau_in=config.TAU_IN,
        tau_out=config.TAU_OUT,
        cooldown_bars=config.COOLDOWN_BARS,
    )

    print(
        f"{symbol:10s}  trades={res.get('n_trades', 0):4d}  "
        f"net={res['net_return'] * 100:7.2f}%  "
        f"win={res['win_rate'] * 100:5.1f}%  "
        f"pf={res['profit_factor']:.2f}  "
        f"avg={res['avg_net_r'] * 100:6.3f}%"
    )


async def main():
    ensure_dir(config.MODEL_DIR)
    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)

    btc_df = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)

    try:
        for s in config.SYMBOLS:
            await run_symbol(s, exec_, btc_df=btc_df)
    finally:
        await exec_.close()


if __name__ == "__main__":
    asyncio.run(main())