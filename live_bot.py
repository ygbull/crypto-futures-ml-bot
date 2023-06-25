import asyncio
import os
import csv
import json
import numpy as np
import pandas as pd
from joblib import load

import config
from data import AsyncExecutor
from features import add_features
from utils import ensure_dir, now_str, symbol_to_filename

LOG_FILE = os.path.join(config.LOG_DIR, "live_log.csv")


def log_row(row):
    ensure_dir(config.LOG_DIR)
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(["ts_utc", "symbol", "price", "p", "tau", "signal", "reason",
                         "usdt", "pos_coin", "entry", "cooldown"])
        w.writerow(row)


class BotState:
    def __init__(self):
        self.positions = {}
        self.wallet = {"USDT": 1000.0}
        for s in config.SYMBOLS:
            self.wallet[s.split("/")[0]] = 0.0

    def ensure_symbol(self, symbol: str):
        if symbol not in self.positions:
            self.positions[symbol] = {
                "active": False,
                "entry_price": 0.0,
                "entry_time": None,
                "cooldown": 0,
            }


async def process_symbol(symbol: str, exec_: AsyncExecutor, state: BotState,
                         model_data: dict, btc_df_latest: pd.DataFrame | None):
    state.ensure_symbol(symbol)
    pos = state.positions[symbol]
    coin = symbol.split("/")[0]

    if pos["cooldown"] > 0:
        pos["cooldown"] -= 1

    df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=600)
    if df.empty or len(df) < 300:
        return

    df_feat, feat_cols = add_features(df, btc_df=btc_df_latest if symbol != "BTC/USDT" else None)
    if df_feat.empty:
        return

    last = df_feat.iloc[-1]
    X_last = df_feat.iloc[[-1]][feat_cols].astype(float)

    md = model_data.get(symbol)
    if md is None:
        return

    model = md["model"]
    base_rate = md.get("base_rate", 0.40)
    tau_in = base_rate + config.TAU_EDGE

    p = float(model.predict_proba(X_last)[0][1])
    price = float(last["close"])

    signal = "HOLD"
    reason = "Waiting"

    no_trade_lo = base_rate - 0.02
    no_trade_hi = base_rate + 0.01

    if not pos["active"]:
        if pos["cooldown"] == 0 and not (no_trade_lo < p < no_trade_hi):
            if p >= tau_in:
                signal = "BUY"
                reason = f"p={p:.3f} >= tau={tau_in:.3f}"
    else:
        tau_out = base_rate - 0.02
        if p <= tau_out:
            signal = "SELL"
            reason = f"p={p:.3f} <= tau_out={tau_out:.3f}"

    # Paper execution
    if signal == "BUY" and not pos["active"]:
        if config.USE_ALL_BALANCE:
            amt = state.wallet["USDT"] * 0.99
        else:
            amt = min(config.TRADE_AMOUNT_USDT, state.wallet["USDT"])

        if amt >= 10.0:
            qty = (amt * (1.0 - config.FEE_TAKER)) / price
            state.wallet["USDT"] -= amt
            state.wallet[coin] += qty

            pos["active"] = True
            pos["entry_price"] = price
            pos["entry_time"] = now_str()

    if signal == "SELL" and pos["active"]:
        qty = state.wallet[coin]
        gross = qty * price
        net = gross * (1.0 - config.FEE_TAKER)

        state.wallet["USDT"] += net
        state.wallet[coin] = 0.0

        pos["active"] = False
        pos["entry_price"] = 0.0
        pos["entry_time"] = None
        pos["cooldown"] = config.COOLDOWN_BARS

    log_row([
        now_str(), symbol, f"{price:.8f}", f"{p:.4f}", f"{tau_in:.4f}",
        signal, reason, f"{state.wallet['USDT']:.2f}",
        f"{state.wallet[coin]:.8f}", f"{pos['entry_price']:.8f}", str(pos["cooldown"]),
    ])

    if signal != "HOLD":
        print(f"{symbol} {signal} price={price:.6f} p={p:.3f} tau={tau_in:.3f} "
              f"usdt={state.wallet['USDT']:.2f} ({reason})")


async def main():
    # Load models (new format: dict with model + base_rate)
    model_data = {}
    for s in config.SYMBOLS:
        path = os.path.join(config.MODEL_DIR, f"{symbol_to_filename(s)}.joblib")
        if os.path.isfile(path):
            saved = load(path)
            if isinstance(saved, dict):
                model_data[s] = saved
            else:
                model_data[s] = {"model": saved, "base_rate": 0.40}

    if not model_data:
        raise RuntimeError("No models found. Run train.py first.")

    print(f"Loaded models for: {list(model_data.keys())}")

    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)
    state = BotState()

    try:
        while True:
            btc_df_latest = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=600)

            for s in config.SYMBOLS:
                await process_symbol(s, exec_, state, model_data, btc_df_latest)
                await asyncio.sleep(0.2)

            await asyncio.sleep(config.POLL_SECONDS)

    finally:
        await exec_.close()


if __name__ == "__main__":
    asyncio.run(main())