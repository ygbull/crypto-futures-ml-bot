import asyncio
import numpy as np
import pandas as pd
from joblib import load

import config
from data import AsyncExecutor
from ensemble import predict_ensemble, apply_calibrator
from features import add_features
from labels import add_trend_aligned_labels
from utils import ensure_dir, symbol_to_filename


def build_rolling_predictions(ds, models_list, feature_cols, embargo=0):
    """
    Walk-forward prediction: for each bar, use the latest model
    whose cutoff_idx + embargo <= current bar. Simulates live rolling retraining.

    Supports ensemble models (multiple model types per window) and calibration.
    Falls back to single-model prediction for backward compatibility.
    """
    n = len(ds)
    X = ds[feature_cols].astype(float)
    prob = np.full(n, 0.5)
    base_rates = np.full(n, 0.40)

    sorted_models = sorted(models_list, key=lambda m: m["cutoff_idx"])

    if not sorted_models:
        return prob, base_rates

    for idx, m in enumerate(sorted_models):
        seg_start = m["cutoff_idx"] + embargo
        if idx + 1 < len(sorted_models):
            seg_end = sorted_models[idx + 1]["cutoff_idx"] + embargo
        else:
            seg_end = n

        if seg_start >= n or seg_end <= seg_start:
            continue

        seg_end = min(seg_end, n)
        X_seg = X.iloc[seg_start:seg_end]

        # Ensemble prediction (rank averaging across model types)
        if "models" in m and isinstance(m["models"], dict):
            # Filter by PREDICT_MODELS to match live bot behavior
            models_seg = {k: v for k, v in m["models"].items()
                          if k in config.PREDICT_MODELS and v is not None}
            if not models_seg:
                continue
            seg_probs = predict_ensemble(models_seg, X_seg, val_cdfs=m.get("val_cdfs"))
        elif "model" in m and m["model"] is not None:
            # Backward compat: single XGBoost model
            seg_probs = m["model"].predict_proba(X_seg.values)[:, 1]
        else:
            continue

        # Apply calibration if available (use subset calibrator when running fewer models)
        calibrator = m.get("calibrator")
        if "models" in m and isinstance(m["models"], dict):
            all_types = set(m["models"].keys())
            active_types = set(models_seg.keys()) if "models_seg" in dir() else all_types
            if active_types != all_types:
                subset_cals = m.get("subset_calibrators", {})
                if len(active_types) == 1:
                    single_type = next(iter(active_types))
                    calibrator = subset_cals.get(single_type)
                else:
                    calibrator = None
        if calibrator is not None and config.CALIBRATE_PROBS:
            seg_probs = apply_calibrator(calibrator, seg_probs)

        prob[seg_start:seg_end] = seg_probs
        base_rates[seg_start:seg_end] = m["base_rate"]

    return prob, base_rates


def backtest_bidirectional_quant(
        ds: pd.DataFrame,
        prob: np.ndarray,
        base_rates: np.ndarray,
        H: int,
        fee_entry: float,
        fee_exit: float,
        slippage_alpha: float,
        sl_mult: float,
        tp_mult: float,
        cooldown_bars: int,
):
    n = len(ds)
    cooldown = 0
    trades = []

    initial_equity = 1000.0
    equity = initial_equity
    base_bet = config.BASE_BET

    slippage_series = slippage_alpha * (ds["atr14"] / ds["close"])

    # Pre-extract funding rate and timestamp arrays for funding cost calc
    has_funding = "funding_rate" in ds.columns
    if has_funding:
        funding_arr = ds["funding_rate"].values
    ts_arr = ds["timestamp"].values if "timestamp" in ds.columns else None

    # Minutes per bar (for funding settlement counting)
    bar_minutes = config.BAR_MINUTES

    i = 0
    while i < n - (1 + H):
        if cooldown > 0:
            cooldown -= 1
            i += 1
            continue

        p = float(prob[i])
        br = float(base_rates[i])
        tau_in = br + config.TAU_EDGE

        no_trade_lo = br - 0.02
        no_trade_hi = br + 0.01

        if no_trade_lo < p < no_trade_hi:
            i += 1
            continue

        if float(ds.loc[i, "adx14"]) < config.MIN_ADX:
            i += 1
            continue

        if p >= tau_in:
            curr_close = float(ds.loc[i, "close"])
            curr_ema = float(ds.loc[i, "ema200"])

            direction = 1
            if config.ENABLE_SHORTS and config.USE_EMA_FILTER:
                if not np.isnan(curr_ema) and curr_close < curr_ema:
                    direction = -1

            edge = (p - br) / (1.0 - br)
            raw_scale = edge * config.POSITION_SIZE_SCALE
            scale = max(0.1, min(raw_scale, config.MAX_POSITION_SCALE))
            bet_amt = min(base_bet * scale, equity)
            if bet_amt < 10.0:  # minimum viable trade size (matches backtest_portfolio.py)
                i += 1
                continue

            entry_i = i + 1
            entry_time = ds.loc[entry_i, "timestamp"]
            entry_raw = float(ds.loc[entry_i, "open"])
            entry_atr = float(ds.loc[i, "atr14"])

            # --- REALISTIC: Entry slippage (market order spread) ---
            entry_slip = float(slippage_series.iloc[entry_i])
            if direction == 1:
                entry_price = entry_raw * (1.0 + entry_slip)  # buy higher
            else:
                entry_price = entry_raw * (1.0 - entry_slip)  # sell lower

            if direction == 1:
                sl_price = entry_price - (entry_atr * sl_mult)
                tp_price = entry_price + (entry_atr * tp_mult)
            else:
                sl_price = entry_price + (entry_atr * sl_mult)
                tp_price = entry_price - (entry_atr * tp_mult)

            exit_price = 0.0
            exit_reason = ""
            exit_i = -1

            for bars_held in range(H):
                curr_idx = entry_i + bars_held
                if curr_idx >= n:
                    break
                c_row = ds.iloc[curr_idx]
                c_low, c_high, c_close = float(c_row["low"]), float(c_row["high"]), float(c_row["close"])

                if direction == 1:
                    if c_low <= sl_price:
                        # --- REALISTIC: SL gap-through ---
                        # Fill at midpoint between SL and bar low (simulates slippage on stop)
                        gap_fill = (sl_price + c_low) * 0.5
                        exit_price, exit_i, exit_reason = gap_fill, curr_idx, "SL"; break
                    elif c_high >= tp_price:
                        exit_price, exit_i, exit_reason = tp_price, curr_idx, "TP"; break
                else:
                    if c_high >= sl_price:
                        # --- REALISTIC: SL gap-through ---
                        gap_fill = (sl_price + c_high) * 0.5
                        exit_price, exit_i, exit_reason = gap_fill, curr_idx, "SL"; break
                    elif c_low <= tp_price:
                        exit_price, exit_i, exit_reason = tp_price, curr_idx, "TP"; break

                if bars_held >= config.TIME_LIMIT_EARLY:
                    float_r = (c_close / entry_price - 1.0) if direction == 1 else (entry_price - c_close) / entry_price
                    vol_pct = float(c_row.get("vol_regime_pct", 0.5)) if "vol_regime_pct" in ds.columns else 0.5
                    if np.isnan(vol_pct):
                        vol_pct = 0.5
                    adj_stale = config.STALE_THRESHOLD * (1.0 + config.STALE_VOL_SENSITIVITY * (vol_pct - 0.5))
                    if float_r < adj_stale:
                        exit_price, exit_i, exit_reason = c_close, curr_idx, "STALE"; break

            if exit_reason == "":
                exit_i = entry_i + H
                if exit_i < n:
                    exit_price, exit_reason = float(ds.loc[exit_i, "open"]), "TIME"
                else:
                    exit_price, exit_reason = float(ds.iloc[-1]["close"]), "FORCE"

            # Exit slippage (all exits use market orders in live, including TP)
            s_eff = 0.0 if exit_reason == "SL" else (float(slippage_series.iloc[exit_i]) if exit_i < n else 0.0)
            cost_exit = fee_exit  # all exits use taker fee (live uses market orders)

            gross_r = (exit_price / entry_price - 1.0) if direction == 1 else (entry_price - exit_price) / entry_price
            net_r = gross_r - (fee_entry + cost_exit + s_eff)

            # --- REALISTIC: Funding costs ---
            # Positive funding rate = longs pay shorts
            # Count 8h settlements during holding period
            if has_funding and exit_i > entry_i:
                bars_held_actual = exit_i - entry_i
                hold_minutes = bars_held_actual * bar_minutes
                n_settlements = hold_minutes / 480.0  # 480 min = 8 hours
                # Average funding rate over holding period
                avg_funding = float(np.nanmean(funding_arr[entry_i:exit_i + 1]))
                if np.isnan(avg_funding):
                    avg_funding = 0.0
                if direction == 1:
                    net_r -= n_settlements * avg_funding   # longs pay
                else:
                    net_r += n_settlements * avg_funding   # shorts receive

            pnl_usd = bet_amt * net_r
            equity += pnl_usd

            trades.append({
                "entry_t": str(entry_time), "dir": "L" if direction == 1 else "S",
                "scale": scale, "net_r": net_r, "pnl_usd": pnl_usd,
                "equity": equity, "exit_reason": exit_reason,
            })

            cooldown = cooldown_bars
            i = exit_i
            continue
        i += 1

    if not trades:
        return {"n_trades": 0, "net_return": 0.0, "pf": 0.0, "final_equity": 1000.0,
                "sharpe": 0.0, "max_dd": 0.0, "win_rate": 0.0, "exit_reasons": {}}

    pnls = np.array([t["pnl_usd"] for t in trades])
    rets = np.array([t["net_r"] for t in trades])
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else 99.9
    net = (trades[-1]["equity"] - initial_equity) / initial_equity
    win_rate = len(wins) / len(pnls)

    # Daily equity curve including flat days (standard Sharpe method)
    trade_dates = pd.to_datetime([t["entry_t"] for t in trades])
    date_range = pd.date_range(
        start=ds["timestamp"].iloc[0].normalize(),
        end=ds["timestamp"].iloc[-1].normalize(),
        freq="D",
    )
    daily_pnl = pd.Series(0.0, index=date_range)
    for t in trades:
        day = pd.Timestamp(t["entry_t"]).normalize()
        if day in daily_pnl.index:
            daily_pnl.loc[day] += t["pnl_usd"]
    daily_equity = initial_equity + daily_pnl.cumsum()
    daily_returns = daily_equity.pct_change().fillna(0.0)
    sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(252)) \
        if daily_returns.std() > 0 else 0.0

    eq_curve = np.array([initial_equity] + [t["equity"] for t in trades])
    peak = np.maximum.accumulate(eq_curve)
    dd = (eq_curve - peak) / peak

    reasons = {}
    for t in trades:
        r = t["exit_reason"]
        reasons[r] = reasons.get(r, 0) + 1

    return {
        "n_trades": len(trades), "net_return": net, "pf": pf,
        "final_equity": trades[-1]["equity"],
        "avg_scale": np.mean([t["scale"] for t in trades]),
        "sharpe": sharpe, "max_dd": float(dd.min()), "win_rate": win_rate,
        "exit_reasons": reasons,
    }


async def run_symbol(symbol: str, exec_: AsyncExecutor, btc_df: pd.DataFrame | None, macro_df: pd.DataFrame | None = None):
    fname = symbol_to_filename(symbol)
    saved = load(f"{config.MODEL_DIR}/{fname}.joblib")

    # Fetch data
    df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)
    if df.empty:
        return

    funding = await exec_.fetch_funding_rates(symbol, limit=5000)
    oi = await exec_.fetch_open_interest(symbol, timeframe="1h", limit=5000)
    cross = await exec_.fetch_cross_exchange_ohlcv(
        symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
        exchanges=config.CROSS_EXCHANGES
    )
    taker_vol = await exec_.fetch_taker_volume(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)
    ls_ratio = await exec_.fetch_long_short_ratio(symbol, limit=5000)
    dvol = await exec_.fetch_dvol(currency=symbol.split("/")[0], limit=5000)
    liq = await exec_.fetch_liquidation_bars(symbol)

    # HTF data
    htf_dfs = {}
    for tf in config.HTF_TIMEFRAMES:
        htf_dfs[tf] = await exec_.fetch_ohlcv_full(symbol, tf, limit=35000)

    df_feat, feature_cols = add_features(
        df, btc_df=btc_df if symbol != "BTC/USDT" else None,
        funding_df=funding, oi_df=oi, cross_dfs=cross,
        taker_vol_df=taker_vol, ls_ratio_df=ls_ratio, htf_dfs=htf_dfs,
        dvol_df=dvol, macro_df=macro_df, liq_df=liq,
    )

    ds = add_trend_aligned_labels(
        df_feat, config.H, config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT,
        config.TIME_LIMIT_EARLY, config.STALE_THRESHOLD,
        config.STALE_VOL_SENSITIVITY,
    )

    # Use the feature_cols from training (after feature selection)
    saved_feature_cols = saved.get("feature_cols", feature_cols)

    # Handle rolling vs static model
    if isinstance(saved, dict) and "models_list" in saved:
        # Rolling: walk-forward predictions
        models_list = saved["models_list"]
        prob, base_rates = build_rolling_predictions(ds, models_list, saved_feature_cols, embargo=config.H)
    elif isinstance(saved, dict) and "model" in saved:
        # Static single model
        model = saved["model"]
        X = ds[saved_feature_cols].astype(float)
        prob = model.predict_proba(X)[:, 1]
        br = saved.get("base_rate", 0.40)
        base_rates = np.full(len(ds), br)
    else:
        print(f"  ⚠️ Unknown model format for {symbol}")
        return

    # Walk-forward: test from first model's cutoff + H embargo
    if isinstance(saved, dict) and "models_list" in saved:
        first_cutoff = min(m["cutoff_idx"] for m in saved["models_list"])
        test_start = first_cutoff + config.H
    else:
        test_start = int(len(ds) * (1.0 - config.TEST_FRAC - config.VAL_FRAC))

    test_prob = prob[test_start:]
    test_br = base_rates[test_start:]
    test_ds = ds.iloc[test_start:].reset_index(drop=True)

    if len(test_ds) == 0:
        print(f"  ⚠️ {symbol}: no test data")
        return

    # Diagnostics
    print(f"  {symbol} test bars: {len(test_ds)} | prob range: [{test_prob.min():.3f}, {test_prob.max():.3f}] "
          f"| mean br: {test_br.mean():.3f} | threshold: {test_br.mean() + config.TAU_EDGE:.3f}")

    res = backtest_bidirectional_quant(
        test_ds, test_prob, test_br,
        config.H, config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT, config.COOLDOWN_BARS,
    )

    exits = " ".join(f"{k}:{v}" for k, v in res.get("exit_reasons", {}).items())
    print(
        f"{symbol:10s} Trd:{res['n_trades']:3d} Net:{res['net_return'] * 100:+6.1f}% "
        f"PF:{res['pf']:.2f} WR:{res['win_rate']:.0%} "
        f"Sharpe:{res['sharpe']:.2f} MaxDD:{res['max_dd'] * 100:.1f}% "
        f"Eq:${res['final_equity']:.0f} [{exits}]"
    )


async def main():
    ensure_dir(config.MODEL_DIR)
    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE, use_pro=False)
    btc_df = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)
    macro_df = await exec_.fetch_macro_data()

    try:
        print("\n=== Walk-Forward Backtest (Rolling Models) ===")
        for s in config.SYMBOLS:
            await run_symbol(s, exec_, btc_df, macro_df)
    finally:
        await exec_.close()


if __name__ == "__main__":
    asyncio.run(main())