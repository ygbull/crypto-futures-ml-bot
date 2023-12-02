import numpy as np
import pandas as pd

import config as _cfg
from trade_sim import simulate_trade, REASON_MAP


def add_trend_aligned_labels(
        df_feat: pd.DataFrame,
        H: int,
        fee_entry: float,
        fee_exit: float,
        slippage_alpha: float,
        sl_mult: float,
        tp_mult: float,
        time_limit_early: int = 0,
        stale_threshold: float = -0.003,
        stale_vol_sensitivity: float = 0.0,
        enable_shorts: bool = None,
        use_ema_filter: bool = None,
) -> pd.DataFrame:
    """
    Advanced Bi-Directional Labeling:
    - If Open > EMA200: Label based on LONG Triple Barrier.
    - If Open < EMA200: Label based on SHORT Triple Barrier.

    y = 1 if the Trend-Aligned trade hits TP before SL.
    """
    if enable_shorts is None:
        enable_shorts = _cfg.ENABLE_SHORTS
    if use_ema_filter is None:
        use_ema_filter = _cfg.USE_EMA_FILTER

    d = df_feat.copy()
    n = len(d)

    # Pre-calculate arrays
    open_arr = d["open"].values
    high_arr = d["high"].values
    low_arr = d["low"].values
    close_arr = d["close"].values
    atr_arr = d["atr14"].values
    ema_arr = d["ema200"].values  # Need EMA for direction

    slippage_factor = slippage_alpha * (d["atr14"] / d["close"])
    slippage_arr = slippage_factor.values

    # Vol-regime for dynamic STALE threshold (0=low vol, 1=high vol)
    vol_regime_arr = d["vol_regime_pct"].values if "vol_regime_pct" in d.columns else np.full(n, 0.5)

    labels = np.full(n, np.nan)
    directions = np.zeros(n, dtype=int)

    for i in range(n - (H + 1)):
        # 1. Decision Time Logic
        decision_idx = i
        entry_idx = i + 1

        # Determine Trend Direction at Decision Time
        ema_val = ema_arr[decision_idx]
        price_val = close_arr[decision_idx]

        if enable_shorts and use_ema_filter:
            if np.isnan(ema_val):
                direction = 1
            else:
                direction = -1 if price_val < ema_val else 1
        else:
            direction = 1

        directions[i] = direction

        # 2. Entry Setup (with slippage, matching backtest)
        entry_raw = open_arr[entry_idx]
        decision_atr = atr_arr[decision_idx]
        entry_slip = slippage_arr[entry_idx]

        if direction == 1:  # LONG
            entry_price = entry_raw * (1.0 + entry_slip)
            sl_price = entry_price - (decision_atr * sl_mult)
            tp_price = entry_price + (decision_atr * tp_mult)
        else:  # SHORT
            entry_price = entry_raw * (1.0 - entry_slip)
            sl_price = entry_price + (decision_atr * sl_mult)
            tp_price = entry_price - (decision_atr * tp_mult)

        # 3. Simulate trade via shared exit logic
        exit_price_sim, exit_idx_sim, reason_code, _mae = simulate_trade(
            high_arr, low_arr, close_arr, vol_regime_arr,
            entry_idx, H, n, direction, entry_price,
            sl_price, tp_price, time_limit_early, stale_threshold, stale_vol_sensitivity,
        )

        # Handle TIME exit (reason_code==0, exit_idx==-1): use open price of bar at entry_idx + H
        if reason_code == 0:
            exit_idx = entry_idx + H
            if exit_idx < n:
                exit_price = open_arr[exit_idx]
            else:
                exit_price = close_arr[n - 1]
            reason = "TIME"
        else:
            exit_price = exit_price_sim
            exit_idx = exit_idx_sim
            reason = REASON_MAP[reason_code]

        # 4. PnL Calculation
        cost_entry = fee_entry
        cost_exit = fee_exit
        s_eff = 0.0 if reason == "SL" else (slippage_arr[exit_idx] if exit_idx < n else 0.0)

        if direction == 1:
            gross_r = (exit_price / entry_price) - 1.0
        else:
            gross_r = (entry_price - exit_price) / entry_price

        net_r = gross_r - (cost_entry + cost_exit + s_eff)

        # 5. Target
        labels[i] = 1 if net_r > 0 else 0

    d["y"] = labels
    d["trade_dir"] = directions

    d = d.dropna(subset=["y"]).reset_index(drop=True)
    d["y"] = d["y"].astype(int)

    return d