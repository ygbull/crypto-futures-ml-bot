import numpy as np
import pandas as pd


def add_triple_barrier_labels(
        df_feat: pd.DataFrame,
        H: int,
        fee_entry: float,  # Usually Taker (Market Entry)
        fee_exit: float,  # Usually Taker (Stop Loss / Time Exit)
        fee_maker: float,  # <--- NEW: Maker (Take Profit Limit Exit)
        slippage_alpha: float,
        sl_mult: float,
        tp_mult: float
) -> pd.DataFrame:
    """
    Advanced Labeling:
    Simulates the EXACT Triple Barrier execution (SL/TP/Time) for every row.

    y = 1 if the strategy ends in profit > 0
    y = 0 otherwise
    """
    d = df_feat.copy()
    n = len(d)

    # Pre-calculate arrays for speed
    open_arr = d["open"].values
    high_arr = d["high"].values
    low_arr = d["low"].values
    close_arr = d["close"].values
    atr_arr = d["atr14"].values

    # Pre-calculate slippage factor: alpha * (ATR / Close)
    # We use this to estimate slippage at the exit bar
    slippage_factor = slippage_alpha * (d["atr14"] / d["close"])
    slippage_arr = slippage_factor.values

    labels = []

    # Loop because path-dependence (SL/TP) cannot be vectorized easily
    for i in range(n - (H + 1)):
        # 1. Decision at t (row i) -> Entry at Open(t+1)
        entry_idx = i + 1
        entry_price = open_arr[entry_idx]

        # Use ATR at decision time (row i) to define barriers
        decision_atr = atr_arr[i]

        sl_price = entry_price - (decision_atr * sl_mult)
        tp_price = entry_price + (decision_atr * tp_mult)

        exit_price = 0.0
        exit_idx = -1
        reason = "TIME"

        # 3. Scan forward H bars
        for k in range(H):
            curr = entry_idx + k
            if curr >= n: break

            c_low = low_arr[curr]
            c_high = high_arr[curr]

            # Conservative Order: Check SL first
            if c_low <= sl_price:
                exit_price = sl_price
                exit_idx = curr
                reason = "SL"
                break

            # Then Check TP
            if c_high >= tp_price:
                exit_price = tp_price
                exit_idx = curr
                reason = "TP"
                break

        # 4. Time Exit (if no barrier hit)
        if reason == "TIME":
            exit_idx = entry_idx + H
            if exit_idx < n:
                exit_price = open_arr[exit_idx]
            else:
                exit_price = close_arr[n - 1]

        # 5. Calculate Cost
        # Entry is TAKER (Market Buy)
        cost_entry = fee_entry

        # Exit Cost logic
        if reason == "TP":
            # TP is a Limit Order -> Maker Fee
            cost_exit = fee_maker
            s_exit = 0.0  # No slippage on limit order fill
        else:
            # SL or Time is Market Order -> Taker Fee
            cost_exit = fee_exit
            # Slippage depends on volatility at EXIT time
            s_exit = slippage_arr[exit_idx] if exit_idx < n else 0.0

        total_cost = cost_entry + cost_exit + s_exit

        # 6. Net Return
        gross_r = (exit_price / entry_price) - 1.0
        net_r = gross_r - total_cost

        # 7. Binary Target
        y = 1 if net_r > 0 else 0
        labels.append(y)

    # Pad the end with NaNs since we can't label the last H bars
    labels = labels + [np.nan] * (n - len(labels))

    d["y"] = labels

    # Drop rows where target is unknown
    d = d.dropna(subset=["y"]).reset_index(drop=True)
    d["y"] = d["y"].astype(int)

    return d