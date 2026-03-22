"""
Pre-compute trade candidates and outcomes per symbol.
Used by the portfolio backtest to separate signal generation from portfolio-level constraints.
"""
import numpy as np
import pandas as pd

import config
from backtest import build_rolling_predictions
from trade_sim import simulate_trade, REASON_MAP


def precompute_candidates(symbol, ds, prob, base_rates, test_start,
                          btc_ds=None):
    """
    Pre-compute all trade candidates and their outcomes for a symbol.
    Uses identical simulation logic to backtest_bidirectional_quant.
    No cooldown or position tracking — those are handled at portfolio level.

    btc_ds: BTC price DataFrame used to compute regime (drawdown from running
    peak) at each signal. For BTC/USDT itself, its own ds is used.
    """
    n = len(ds)
    candidates = []
    slippage_series = config.SLIPPAGE_ALPHA * (ds["atr14"] / ds["close"])
    vol_regime_arr = ds["vol_regime_pct"].values if "vol_regime_pct" in ds.columns else np.full(n, 0.5)
    vol_regime_arr = np.where(np.isnan(vol_regime_arr), 0.5, vol_regime_arr)

    # --- Regime classification setup ---
    # Use BTC close prices to compute running peak and drawdown
    if symbol == "BTC/USDT":
        regime_prices = ds["close"].values.astype(float)
        regime_timestamps = ds["timestamp"].values
    elif btc_ds is not None:
        regime_prices = btc_ds["close"].values.astype(float)
        regime_timestamps = btc_ds["timestamp"].values
    else:
        regime_prices = None
        regime_timestamps = None

    if regime_prices is not None:
        regime_running_peak = np.maximum.accumulate(regime_prices)
        regime_dd = (regime_prices - regime_running_peak) / regime_running_peak
    else:
        regime_dd = None
    has_funding = "funding_rate" in ds.columns
    funding_arr = ds["funding_rate"].values if has_funding else None
    bar_minutes = config.BAR_MINUTES

    # Pre-extract numpy arrays for fast inner-loop access
    close_arr = ds["close"].values
    open_arr = ds["open"].values
    high_arr = ds["high"].values
    low_arr = ds["low"].values
    adx_arr = ds["adx14"].values
    ema_arr = ds["ema200"].values
    atr_arr = ds["atr14"].values
    slippage_arr = slippage_series.values
    ts_arr = ds["timestamp"].values
    date_arr = ts_arr.astype("datetime64[D]")

    # Vectorized signal pre-filter
    _range = slice(test_start, n - (1 + config.H))
    _p = prob[_range]
    _br = base_rates[_range]
    _valid = ~((_br - 0.02 < _p) & (_p < _br + 0.01))
    _valid &= (adx_arr[_range] >= config.MIN_ADX)    # NaN blocked (fail-closed, matches live bot)
    _valid &= (_p >= _br + config.TAU_EDGE)
    _signal_indices = np.where(_valid)[0] + test_start

    for i in _signal_indices:
        p = float(prob[i])
        br = float(base_rates[i])

        edge = (p - br) / (1.0 - br)

        # Direction
        curr_close = float(close_arr[i])
        curr_ema = float(ema_arr[i])
        direction = 1
        if config.ENABLE_SHORTS and config.USE_EMA_FILTER:
            if not np.isnan(curr_ema) and curr_close < curr_ema:
                direction = -1

        # Entry at next bar's open
        entry_i = i + 1
        entry_raw = float(open_arr[entry_i])
        entry_atr = float(atr_arr[i])
        entry_slip = float(slippage_arr[entry_i])

        if direction == 1:
            entry_price = entry_raw * (1.0 + entry_slip)
            sl_price = entry_price - (entry_atr * config.SL_MULT)
            tp_price = entry_price + (entry_atr * config.TP_MULT)
        else:
            entry_price = entry_raw * (1.0 - entry_slip)
            sl_price = entry_price + (entry_atr * config.SL_MULT)
            tp_price = entry_price - (entry_atr * config.TP_MULT)

        # Simulate trade outcome via shared exit logic
        exit_price_sim, exit_i_sim, reason_code, mae = simulate_trade(
            high_arr, low_arr, close_arr, vol_regime_arr,
            entry_i, config.H, n, direction, entry_price,
            sl_price, tp_price, config.TIME_LIMIT_EARLY,
            config.STALE_THRESHOLD, config.STALE_VOL_SENSITIVITY,
        )

        if reason_code == 0:  # TIME
            exit_i = entry_i + config.H
            if exit_i < n:
                exit_price = float(open_arr[exit_i])
                exit_reason = "TIME"
            else:
                exit_i = n - 1
                exit_price = float(close_arr[n - 1])
                exit_reason = "FORCE"
        else:
            exit_price = float(exit_price_sim)
            exit_i = int(exit_i_sim)
            exit_reason = REASON_MAP[reason_code]

        # Net return (same calculation as backtest.py)
        s_eff = 0.0 if exit_reason == "SL" else float(slippage_arr[exit_i])  # SL uses gap-through fill only
        cost_exit = config.FEE_EXIT  # all exits use taker fee (live uses market orders)
        gross_r = (exit_price / entry_price - 1.0) if direction == 1 else (entry_price - exit_price) / entry_price
        net_r = gross_r - (config.FEE_ENTRY + cost_exit + s_eff)

        # Funding costs
        if has_funding and exit_i > entry_i:
            bars_held_actual = exit_i - entry_i
            hold_minutes = bars_held_actual * bar_minutes
            n_settlements = hold_minutes / 480.0
            avg_funding = float(np.nanmean(funding_arr[entry_i:exit_i + 1]))
            if np.isnan(avg_funding):
                avg_funding = 0.0
            if direction == 1:
                net_r -= n_settlements * avg_funding
            else:
                net_r += n_settlements * avg_funding

        # --- Regime classification ---
        regime = "unknown"
        if regime_prices is not None and regime_timestamps is not None:
            sig_ts = np.datetime64(ts_arr[i])
            # Find closest BTC bar at or before signal time
            btc_idx = np.searchsorted(regime_timestamps, sig_ts, side="right") - 1
            btc_idx = max(0, min(btc_idx, len(regime_dd) - 1))
            dd_val = regime_dd[btc_idx]
            if dd_val > -0.05:
                regime = "euphoria"
            elif dd_val > -0.20:
                regime = "bull"
            elif dd_val > -0.40:
                regime = "correction"
            else:
                regime = "bear"

        # --- Bar-level mark-to-market (for portfolio DD scaling, no future drift) ---
        bar_mtm = {}
        # --- Daily mark-to-market (EOD unrealized return per calendar day) ---
        daily_mtm = {}
        # Precompute cumulative funding sum for O(k) instead of O(k²)
        _fund_cumsum = None
        if has_funding:
            _fund_slice = funding_arr[entry_i:exit_i + 1].copy()
            _nan_mask = np.isnan(_fund_slice)
            _fund_slice[_nan_mask] = 0.0
            _fund_cumsum = np.cumsum(_fund_slice)
            _count_cumsum = np.cumsum(~_nan_mask).astype(float)
        for b in range(max(1, exit_i - entry_i + 1)):
            bi = entry_i + b
            if bi >= n:
                break
            if bi == exit_i:
                # Exit bar: use actual realized net_r (not close-based approximation)
                unreal_net = net_r
            else:
                bar_close = float(close_arr[bi])
                if direction == 1:
                    unreal_gross = (bar_close / entry_price) - 1.0
                else:
                    unreal_gross = (entry_price - bar_close) / entry_price
                # Approximate unrealized net return (subtract entry+exit fees + funding)
                unreal_net = unreal_gross - (config.FEE_ENTRY + config.FEE_EXIT)
                if _fund_cumsum is not None and b > 0:
                    bars_so_far = b
                    hold_min = bars_so_far * bar_minutes
                    n_settle = hold_min / 480.0
                    cnt = _count_cumsum[b]
                    avg_fr = _fund_cumsum[b] / cnt if cnt > 0 else 0.0
                    if direction == 1:
                        unreal_net -= n_settle * avg_fr
                    else:
                        unreal_net += n_settle * avg_fr
            bar_mtm[ts_arr[bi]] = unreal_net          # bar-level key (no future drift)
            bar_date = pd.Timestamp(date_arr[bi])
            daily_mtm[bar_date] = unreal_net           # day-level key (last bar of day wins)

        candidates.append({
            "symbol": symbol,
            "signal_time": ts_arr[i],
            "exit_time": ts_arr[exit_i],
            "direction": direction,
            "edge": edge,
            "net_r": net_r,
            "mae": mae,
            "exit_reason": exit_reason,
            "bars_held": exit_i - entry_i,
            "regime": regime,
            "daily_mtm": daily_mtm,
            "bar_mtm": bar_mtm,
        })

    return candidates