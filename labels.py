import numpy as np
import pandas as pd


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
) -> pd.DataFrame:
    """
    Advanced Bi-Directional Labeling:
    - If Open > EMA200: Label based on LONG Triple Barrier.
    - If Open < EMA200: Label based on SHORT Triple Barrier.

    y = 1 if the Trend-Aligned trade hits TP before SL.
    """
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

    labels = []
    directions = []  # Store '1' for Long, '-1' for Short to debug

    for i in range(n - (H + 1)):
        # 1. Decision Time Logic
        decision_idx = i
        entry_idx = i + 1

        # Determine Trend Direction at Decision Time
        # If EMA is NaN (start of data), default to Long (or skip)
        ema_val = ema_arr[decision_idx]
        price_val = close_arr[decision_idx]

        if np.isnan(ema_val):
            direction = 1  # Default Long
        else:
            direction = 1 if price_val > ema_val else -1

        directions.append(direction)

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
            sl_price = entry_price + (decision_atr * sl_mult)  # Stop is ABOVE entry
            tp_price = entry_price - (decision_atr * tp_mult)  # Target is BELOW entry

        exit_price = 0.0
        exit_idx = -1
        reason = "TIME"

        # 3. Scan forward
        for k in range(H):
            curr = entry_idx + k
            if curr >= n: break

            c_low = low_arr[curr]
            c_high = high_arr[curr]

            if direction == 1:  # LONG LOGIC
                if c_low <= sl_price:
                    exit_price = (sl_price + c_low) * 0.5;  # gap-through
                    exit_idx = curr;
                    reason = "SL";
                    break
                elif c_high >= tp_price:
                    exit_price = tp_price;
                    exit_idx = curr;
                    reason = "TP";
                    break
            else:  # SHORT LOGIC
                # Short Stop: High hits SL price
                if c_high >= sl_price:
                    exit_price = (sl_price + c_high) * 0.5;  # gap-through
                    exit_idx = curr;
                    reason = "SL";
                    break
                # Short TP: Low hits TP price
                elif c_low <= tp_price:
                    exit_price = tp_price;
                    exit_idx = curr;
                    reason = "TP";
                    break

            # STALE exit: cut losing trades early (matches backtest logic)
            if time_limit_early > 0 and k >= time_limit_early:
                c_close = close_arr[curr]
                if direction == 1:
                    float_r = (c_close / entry_price) - 1.0
                else:
                    float_r = (entry_price - c_close) / entry_price
                # Vol-scaled threshold: tighter in high-vol (more noise), looser in low-vol
                vol_pct = vol_regime_arr[curr] if curr < n else 0.5
                if np.isnan(vol_pct):
                    vol_pct = 0.5
                adj_threshold = stale_threshold * (1.0 + stale_vol_sensitivity * (vol_pct - 0.5))
                if float_r < adj_threshold:
                    exit_price = c_close;
                    exit_idx = curr;
                    reason = "STALE";
                    break

        # 4. Time Exit
        if reason == "TIME":
            exit_idx = entry_idx + H
            if exit_idx < n:
                exit_price = open_arr[exit_idx]
            else:
                exit_price = close_arr[n - 1]

        # 5. PnL Calculation
        # Entry Cost (Taker)
        cost_entry = fee_entry

        # Exit Cost — all exits use taker fee (live uses market orders for all exits including TP)
        cost_exit = fee_exit
        s_eff = 0.0 if reason == "SL" else (slippage_arr[exit_idx] if exit_idx < n else 0.0)

        # Gross Return
        if direction == 1:
            gross_r = (exit_price / entry_price) - 1.0
        else:
            # Short Return: (Entry - Exit) / Entry
            gross_r = (entry_price - exit_price) / entry_price

        net_r = gross_r - (cost_entry + cost_exit + s_eff)

        # 6. Target
        y = 1 if net_r > 0 else 0
        labels.append(y)

    # Pad end
    labels = labels + [np.nan] * (n - len(labels))
    d["y"] = labels

    # We also add 'trade_dir' feature so Backtest knows which way to trade!
    # Pad directions to match length
    directions = directions + [0] * (n - len(directions))
    d["trade_dir"] = directions

    d = d.dropna(subset=["y"]).reset_index(drop=True)
    d["y"] = d["y"].astype(int)

    return d