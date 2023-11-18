"""
Shared trade simulation logic used by labels.py, backtest.py, and backtest_portfolio.py.
Numba-compiled for performance. Provides a single source of truth for the offline
SL/TP/STALE/TIME exit logic (invariant #4, offline paths only; live_bot.py uses
check_exit() for tick-level real-time exit detection).
"""
import numpy as np

try:
    from numba import njit

    @njit(cache=True)
    def _simulate_trade_numba(
        high_arr, low_arr, close_arr, vol_regime_arr,
        entry_i, H, n, direction, entry_price,
        sl_price, tp_price, time_limit_early,
        stale_threshold, stale_vol_sensitivity,
    ):
        """
        Simulate trade exit within H bars.
        Returns (exit_price, exit_i, reason_code, mae).
        reason_code: 0=TIME, 1=SL, 2=TP, 3=STALE
        """
        mae = 0.0
        for k in range(H):
            curr = entry_i + k
            if curr >= n:
                break

            c_low = low_arr[curr]
            c_high = high_arr[curr]
            c_close = close_arr[curr]

            # MAE tracking
            if direction == 1:
                bar_worst = (c_low / entry_price) - 1.0
            else:
                bar_worst = (entry_price - c_high) / entry_price
            if bar_worst < mae:
                mae = bar_worst

            # SL/TP check
            if direction == 1:
                if c_low <= sl_price:
                    return (sl_price + c_low) * 0.5, curr, 1, mae
                elif c_high >= tp_price:
                    return tp_price, curr, 2, mae
            else:
                if c_high >= sl_price:
                    return (sl_price + c_high) * 0.5, curr, 1, mae
                elif c_low <= tp_price:
                    return tp_price, curr, 2, mae

            # STALE check
            if time_limit_early > 0 and k >= time_limit_early:
                if direction == 1:
                    float_r = (c_close / entry_price) - 1.0
                else:
                    float_r = (entry_price - c_close) / entry_price
                vol_pct = vol_regime_arr[curr] if curr < n else 0.5
                if vol_pct != vol_pct:  # NaN check (numba-compatible)
                    vol_pct = 0.5
                adj_stale = stale_threshold * (1.0 + stale_vol_sensitivity * (vol_pct - 0.5))
                if float_r < adj_stale:
                    return c_close, curr, 3, mae

        # No exit triggered -- TIME
        return 0.0, -1, 0, mae

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

    def _simulate_trade_numba(
        high_arr, low_arr, close_arr, vol_regime_arr,
        entry_i, H, n, direction, entry_price,
        sl_price, tp_price, time_limit_early,
        stale_threshold, stale_vol_sensitivity,
    ):
        """Pure-Python fallback (identical logic)."""
        mae = 0.0
        for k in range(H):
            curr = entry_i + k
            if curr >= n:
                break
            c_low = low_arr[curr]
            c_high = high_arr[curr]
            c_close = close_arr[curr]
            if direction == 1:
                bar_worst = (c_low / entry_price) - 1.0
            else:
                bar_worst = (entry_price - c_high) / entry_price
            if bar_worst < mae:
                mae = bar_worst
            if direction == 1:
                if c_low <= sl_price:
                    return (sl_price + c_low) * 0.5, curr, 1, mae
                elif c_high >= tp_price:
                    return tp_price, curr, 2, mae
            else:
                if c_high >= sl_price:
                    return (sl_price + c_high) * 0.5, curr, 1, mae
                elif c_low <= tp_price:
                    return tp_price, curr, 2, mae
            if time_limit_early > 0 and k >= time_limit_early:
                if direction == 1:
                    float_r = (c_close / entry_price) - 1.0
                else:
                    float_r = (entry_price - c_close) / entry_price
                vol_pct = vol_regime_arr[curr] if curr < n else 0.5
                if vol_pct != vol_pct:
                    vol_pct = 0.5
                adj_stale = stale_threshold * (1.0 + stale_vol_sensitivity * (vol_pct - 0.5))
                if float_r < adj_stale:
                    return c_close, curr, 3, mae
        return 0.0, -1, 0, mae


# Reason code mapping
REASON_MAP = {0: "TIME", 1: "SL", 2: "TP", 3: "STALE"}


def simulate_trade(high_arr, low_arr, close_arr, vol_regime_arr,
                   entry_i, H, n, direction, entry_price,
                   sl_price, tp_price, time_limit_early,
                   stale_threshold, stale_vol_sensitivity):
    """Public API. Returns (exit_price, exit_i, reason_code, mae)."""
    return _simulate_trade_numba(
        high_arr, low_arr, close_arr, vol_regime_arr,
        entry_i, H, n, direction, entry_price,
        sl_price, tp_price, time_limit_early,
        stale_threshold, stale_vol_sensitivity,
    )