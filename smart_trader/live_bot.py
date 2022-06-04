import asyncio
import os
import csv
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
            w.writerow(["ts_utc", "symbol", "price", "p", "signal", "reason", "usdt", "pos_coin", "entry", "cooldown"])
        w.writerow(row)


class BotState:
    def __init__(self):
        self.positions = {}  # symbol -> dict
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


async def process_symbol(symbol: str, exec_: AsyncExecutor, state: BotState, models: dict,
                         btc_df_latest: pd.DataFrame | None):
    state.ensure_symbol(symbol)
    pos = state.positions[symbol]
    coin = symbol.split("/")[0]

    if pos["cooldown"] > 0:
        pos["cooldown"] -= 1

    # Pull enough bars to compute indicators safely
    df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=600)
    if df.empty or len(df) < 300:
        return

    df_feat, feat_cols = add_features(df, btc_df=btc_df_latest if symbol != "BTC/USDT" else None)
    if df_feat.empty:
        return

    # live inference on last CLOSED bar at time t
    last = df_feat.iloc[-1]
    X_last = df_feat.iloc[[-1]][feat_cols].astype(float)

    model = models.get(symbol)
    if model is None:
        return

    p = float(model.predict_proba(X_last)[0][1])
    price = float(last["close"])

    signal = "HOLD"
    reason = "Waiting"

    # Hysteresis + no-trade zone + cooldown + one-position-per-symbol
    if not pos["active"]:
        if pos["cooldown"] == 0 and not (config.NO_TRADE_LO < p < config.NO_TRADE_HI):
            if p >= config.TAU_IN:
                signal = "BUY"
                reason = f"p={p:.3f} >= {config.TAU_IN}"
    else:
        # For fixed-horizon live, you’d normally exit at time t+H open.
        # Here we keep it simple: allow probabilistic early exit.
        if p <= config.TAU_OUT:
            signal = "SELL"
            reason = f"p={p:.3f} <= {config.TAU_OUT}"

    # Paper execution
    if signal == "BUY" and (not pos["active"]):
        if config.USE_ALL_BALANCE:
            amt = state.wallet["USDT"] * 0.99
        else:
            amt = min(config.TRADE_AMOUNT_USDT, state.wallet["USDT"])

        if amt >= 10.0:
            qty = (amt * (1.0 - config.FEE_PER_SIDE)) / price
            state.wallet["USDT"] -= amt
            state.wallet[coin] += qty

            pos["active"] = True
            pos["entry_price"] = price
            pos["entry_time"] = now_str()

    if signal == "SELL" and pos["active"]:
        qty = state.wallet[coin]
        gross = qty * price
        net = gross * (1.0 - config.FEE_PER_SIDE)

        state.wallet["USDT"] += net
        state.wallet[coin] = 0.0

        pos["active"] = False
        pos["entry_price"] = 0.0
        pos["entry_time"] = None
        pos["cooldown"] = config.COOLDOWN_BARS

    log_row([
        now_str(),
        symbol,
        f"{price:.8f}",
        f"{p:.4f}",
        signal,
        reason,
        f"{state.wallet['USDT']:.2f}",
        f"{state.wallet[coin]:.8f}",
        f"{pos['entry_price']:.8f}",
        str(pos["cooldown"]),
    ])

    if signal != "HOLD":
        print(f"{symbol} {signal} price={price:.6f} p={p:.3f} usdt={state.wallet['USDT']:.2f} ({reason})")


async def main():
    # Load models
    models = {}
    for s in config.SYMBOLS:
        path = os.path.join(config.MODEL_DIR, f"{symbol_to_filename(s)}.joblib")
        if os.path.isfile(path):
            models[s] = load(path)

    if not models:
        raise RuntimeError("No models found. Run train.py first.")

    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)
    state = BotState()

    try:
        while True:
            # BTC context for this cycle (optional)
            btc_df_latest = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=600)

            for s in config.SYMBOLS:
                await process_symbol(s, exec_, state, models, btc_df_latest)
                await asyncio.sleep(0.2)

            await asyncio.sleep(config.POLL_SECONDS)

    finally:
        await exec_.close()


if __name__ == "__main__":
    asyncio.run(main())