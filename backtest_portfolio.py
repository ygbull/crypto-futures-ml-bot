"""
Unified multi-symbol portfolio backtest.
- Pre-computes trade outcomes per symbol (same logic as backtest.py)
- Chronological portfolio walk-through with shared equity
- Compounding, max concurrent, bucket limits, circuit breaker
"""
import asyncio
import numpy as np
import pandas as pd
from joblib import load

import config
from data import AsyncExecutor
from features import add_features
from labels import add_trend_aligned_labels
from backtest import build_rolling_predictions
from utils import symbol_to_filename

# --- Portfolio config ---
MAX_CONCURRENT = 4
EQUITY_PER_TRADE = 0.08       # 8% of equity per trade
MAX_EQUITY_PER_TRADE = 0.15   # cap at 15% even with scaling
DD_CIRCUIT_BREAKER = 0.10     # halt if portfolio drops 10% from peak
DD_COOLDOWN_BARS = 96 * config.BAR_MULT  # ~1 day cooldown after circuit breaker

# Correlation buckets: limit positions per bucket
CORR_BUCKETS = {
    "btc_corr": ["BTC/USDT", "ETH/USDT", "SOL/USDT", "AVAX/USDT", "LINK/USDT"],
    "alt_major": ["BNB/USDT", "XRP/USDT", "ADA/USDT"],
    "meme_old": ["DOGE/USDT", "LTC/USDT"],
}
MAX_PER_BUCKET = 2


def get_bucket(symbol):
    for bucket, syms in CORR_BUCKETS.items():
        if symbol in syms:
            return bucket
    return "other"


def precompute_candidates(symbol, ds, prob, base_rates, test_start,
                          btc_ds=None, btc_test_start=None):
    """
    Pre-compute all trade candidates and their outcomes for a symbol.
    Uses identical simulation logic to backtest_bidirectional_quant.
    No cooldown or position tracking — those are handled at portfolio level.

    btc_ds / btc_test_start: BTC price DataFrame and its test_start index,
    used to compute regime (drawdown from running peak) at each signal.
    For BTC/USDT itself, its own ds is used.
    """
    n = len(ds)
    candidates = []
    slippage_series = config.SLIPPAGE_ALPHA * (ds["atr14"] / ds["close"])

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
    bar_minutes = 15

    for i in range(test_start, n - (1 + config.H)):
        p = float(prob[i])
        br = float(base_rates[i])

        # Signal filters (same as backtest_bidirectional_quant)
        no_trade_lo = br - 0.02
        no_trade_hi = br + 0.01
        if no_trade_lo < p < no_trade_hi:
            continue
        if float(ds.iloc[i]["adx14"]) < config.MIN_ADX:
            continue
        if p < br + config.TAU_EDGE:
            continue

        # Direction
        curr_close = float(ds.iloc[i]["close"])
        curr_ema = float(ds.iloc[i]["ema200"])
        direction = 1
        if config.ENABLE_SHORTS and config.USE_EMA_FILTER:
            if not np.isnan(curr_ema) and curr_close < curr_ema:
                direction = -1

        edge = (p - br) / (1.0 - br)

        # Entry at next bar's open
        entry_i = i + 1
        entry_raw = float(ds.iloc[entry_i]["open"])
        entry_atr = float(ds.iloc[i]["atr14"])
        entry_slip = float(slippage_series.iloc[entry_i])

        if direction == 1:
            entry_price = entry_raw * (1.0 + entry_slip)
            sl_price = entry_price - (entry_atr * config.SL_MULT)
            tp_price = entry_price + (entry_atr * config.TP_MULT)
        else:
            entry_price = entry_raw * (1.0 - entry_slip)
            sl_price = entry_price + (entry_atr * config.SL_MULT)
            tp_price = entry_price - (entry_atr * config.TP_MULT)

        # Simulate trade outcome
        exit_price = 0.0
        exit_reason = ""
        exit_i = -1

        for bars_held in range(config.H):
            curr_idx = entry_i + bars_held
            if curr_idx >= n:
                break
            c_row = ds.iloc[curr_idx]
            c_low = float(c_row["low"])
            c_high = float(c_row["high"])
            c_close = float(c_row["close"])

            if direction == 1:
                if c_low <= sl_price:
                    exit_price = (sl_price + c_low) * 0.5  # gap-through
                    exit_i = curr_idx; exit_reason = "SL"; break
                elif c_high >= tp_price:
                    exit_price = tp_price
                    exit_i = curr_idx; exit_reason = "TP"; break
            else:
                if c_high >= sl_price:
                    exit_price = (sl_price + c_high) * 0.5
                    exit_i = curr_idx; exit_reason = "SL"; break
                elif c_low <= tp_price:
                    exit_price = tp_price
                    exit_i = curr_idx; exit_reason = "TP"; break

            if bars_held >= config.TIME_LIMIT_EARLY:
                float_r = (c_close / entry_price - 1.0) if direction == 1 else (entry_price - c_close) / entry_price
                if float_r < config.STALE_THRESHOLD:
                    exit_price = c_close
                    exit_i = curr_idx; exit_reason = "STALE"; break

        if exit_reason == "":
            exit_i = entry_i + config.H
            if exit_i < n:
                exit_price = float(ds.iloc[exit_i]["open"])
                exit_reason = "TIME"
            else:
                exit_i = n - 1
                exit_price = float(ds.iloc[-1]["close"])
                exit_reason = "FORCE"

        # Net return (same calculation as backtest.py)
        s_eff = float(slippage_series.iloc[exit_i]) if exit_reason != "TP" else 0.0
        cost_exit = config.FEE_MAKER if exit_reason == "TP" else config.FEE_EXIT
        gross_r = (exit_price / entry_price - 1.0) if direction == 1 else (entry_price - exit_price) / entry_price
        net_r = gross_r - (config.FEE_ENTRY + cost_exit + s_eff)

        # Funding costs
        if has_funding and exit_i > entry_i:
            bars_held_actual = exit_i - entry_i
            hold_minutes = bars_held_actual * bar_minutes
            n_settlements = hold_minutes / 480.0
            avg_funding = float(np.nanmean(funding_arr[entry_i:exit_i + 1]))
            if direction == 1:
                net_r -= n_settlements * avg_funding
            else:
                net_r += n_settlements * avg_funding

        # --- Regime classification ---
        regime = "unknown"
        if regime_prices is not None and regime_timestamps is not None:
            sig_ts = ds.iloc[i]["timestamp"].to_datetime64()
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

        candidates.append({
            "symbol": symbol,
            "signal_time": ds.iloc[i]["timestamp"],
            "exit_time": ds.iloc[exit_i]["timestamp"],
            "direction": direction,
            "edge": edge,
            "net_r": net_r,
            "exit_reason": exit_reason,
            "bars_held": exit_i - entry_i,
            "regime": regime,
        })

    return candidates


def run_portfolio_backtest(all_candidates, initial_equity=1000.0, compounding=False):
    """
    Walk through candidates chronologically, applying portfolio constraints.
    Trade outcomes (net_r) are pre-computed; only position sizing depends on equity.

    compounding=False (fixed-bet mode): bet = BASE_BET * scale, capped at equity.
    compounding=True: bet = equity * fraction (original behaviour).
    """
    equity = initial_equity
    peak_equity = equity
    active = []  # {symbol, exit_time, bet_amt, net_r, ...}
    completed = []
    cooldown_until = {}  # symbol -> earliest next entry time
    circuit_breaker_until = None
    bar_minutes = 15

    for cand in all_candidates:
        ts = cand["signal_time"]

        # Close positions that have exited by now
        still_active = []
        for pos in active:
            if ts >= pos["exit_time"]:
                pnl = pos["bet_amt"] * pos["net_r"]
                equity += pnl
                peak_equity = max(peak_equity, equity)
                completed.append({
                    "symbol": pos["symbol"],
                    "entry_t": str(pos["signal_time"]),
                    "dir": "L" if pos["direction"] == 1 else "S",
                    "net_r": pos["net_r"], "pnl_usd": pnl, "equity": equity,
                    "exit_reason": pos["exit_reason"],
                    "bars_held": pos["bars_held"],
                    "regime": pos.get("regime", "unknown"),
                })
                cooldown_until[pos["symbol"]] = pos["exit_time"] + pd.Timedelta(
                    minutes=config.COOLDOWN_BARS * bar_minutes
                )
            else:
                still_active.append(pos)
        active = still_active

        # Circuit breaker check
        if peak_equity > 0:
            dd = (equity - peak_equity) / peak_equity
            if dd < -DD_CIRCUIT_BREAKER:
                circuit_breaker_until = ts + pd.Timedelta(
                    minutes=DD_COOLDOWN_BARS * bar_minutes
                )
        if circuit_breaker_until and ts < circuit_breaker_until:
            continue
        circuit_breaker_until = None

        # --- Constraints ---
        symbol = cand["symbol"]
        if any(a["symbol"] == symbol for a in active):
            continue
        if len(active) >= MAX_CONCURRENT:
            continue
        if symbol in cooldown_until and ts < cooldown_until[symbol]:
            continue

        bucket = get_bucket(symbol)
        bucket_count = sum(1 for a in active if get_bucket(a["symbol"]) == bucket)
        if bucket_count >= MAX_PER_BUCKET:
            continue

        # Position sizing
        if compounding:
            # Compounding: edge-scaled fraction of equity
            raw_frac = EQUITY_PER_TRADE * cand["edge"] * config.POSITION_SIZE_SCALE
            frac = max(0.01, min(raw_frac, MAX_EQUITY_PER_TRADE))
            bet_amt = equity * frac
        else:
            # Fixed-bet: BASE_BET * scale, capped at current equity
            scale = max(0.1, min(cand["edge"] * config.POSITION_SIZE_SCALE,
                                 config.MAX_POSITION_SCALE))
            bet_amt = min(config.BASE_BET * scale, equity)

        if bet_amt < 5.0:
            continue

        active.append({
            "symbol": symbol,
            "signal_time": ts,
            "exit_time": cand["exit_time"],
            "direction": cand["direction"],
            "net_r": cand["net_r"],
            "bet_amt": bet_amt,
            "exit_reason": cand["exit_reason"],
            "bars_held": cand["bars_held"],
            "regime": cand.get("regime", "unknown"),
        })

    # Close remaining active positions
    for pos in active:
        pnl = pos["bet_amt"] * pos["net_r"]
        equity += pnl
        completed.append({
            "symbol": pos["symbol"],
            "entry_t": str(pos["signal_time"]),
            "dir": "L" if pos["direction"] == 1 else "S",
            "net_r": pos["net_r"], "pnl_usd": pnl, "equity": equity,
            "exit_reason": pos["exit_reason"],
            "bars_held": pos["bars_held"],
            "regime": pos.get("regime", "unknown"),
        })

    if not completed:
        return {"n_trades": 0, "net_return": 0.0, "pf": 0.0, "sharpe": 0.0,
                "max_dd": 0.0, "final_equity": initial_equity, "win_rate": 0.0}

    pnls = np.array([t["pnl_usd"] for t in completed])
    rets = np.array([t["net_r"] for t in completed])
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else 99.9

    # --- Daily equity curve (includes flat days) ---
    # Build day-by-day equity: on days with trade closures, equity changes;
    # on days without, equity stays flat.
    trade_dates = pd.to_datetime([t["entry_t"] for t in completed])
    first_day = all_candidates[0]["signal_time"]
    last_day = all_candidates[-1]["signal_time"]
    date_range = pd.date_range(
        start=pd.Timestamp(first_day).normalize(),
        end=pd.Timestamp(last_day).normalize(),
        freq="D",
    )

    # Map each trade's PnL to the day it closed (approximated by entry_t)
    daily_pnl = pd.Series(0.0, index=date_range)
    for t in completed:
        day = pd.Timestamp(t["entry_t"]).normalize()
        if day in daily_pnl.index:
            daily_pnl.loc[day] += t["pnl_usd"]

    daily_equity = initial_equity + daily_pnl.cumsum()
    daily_returns = daily_equity.pct_change().fillna(0.0)

    # Sharpe on daily returns including flat days (standard method)
    sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(252)) \
        if daily_returns.std() > 0 else 0.0

    # Max DD on daily equity curve
    eq_peak = daily_equity.cummax()
    daily_dd = (daily_equity - eq_peak) / eq_peak
    max_dd = float(daily_dd.min())

    return {
        "n_trades": len(completed),
        "net_return": (equity - initial_equity) / initial_equity,
        "pf": pf,
        "final_equity": equity,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "win_rate": len(wins) / len(pnls),
        "trades": completed,
    }


def _print_result_block(result, label, sizing_desc):
    """Print a single backtest result summary block."""
    print(f"\n{'='*60}")
    print(f"PORTFOLIO BACKTEST -- {label}")
    print(f"  ({len(config.SYMBOLS)} symbols, unified equity)")
    print(f"{'='*60}")
    print(f"  Max concurrent: {MAX_CONCURRENT}")
    print(f"  Position sizing: {sizing_desc}")
    print(f"  Circuit breaker: {DD_CIRCUIT_BREAKER*100:.0f}% drawdown")
    print(f"  Bucket limit: {MAX_PER_BUCKET} per bucket")
    print(f"\n  Trades:        {result['n_trades']}")
    print(f"  Net Return:    {result['net_return']*100:+.1f}%")
    print(f"  Final Equity:  ${result['final_equity']:.0f}")
    print(f"  Profit Factor: {result['pf']:.2f}")
    print(f"  Win Rate:      {result['win_rate']:.0%}")
    print(f"  Sharpe:        {result['sharpe']:.2f}")
    print(f"  Max Drawdown:  {result['max_dd']*100:.1f}%")


async def main():
    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)
    btc_df = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)

    all_candidates = []
    bh_info = {}  # symbol -> (ds, test_start) for B&H comparison
    btc_ds_global = None   # BTC's labelled ds, used for regime classification
    btc_test_start = None

    try:
        for symbol in config.SYMBOLS:
            fname = symbol_to_filename(symbol)
            saved = load(f"{config.MODEL_DIR}/{fname}.joblib")

            df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT)
            if df.empty:
                continue
            funding = await exec_.fetch_funding_rates(symbol, limit=5000)
            oi = await exec_.fetch_open_interest(symbol, timeframe="1h", limit=5000)
            cross = await exec_.fetch_cross_exchange_ohlcv(
                symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
                exchanges=config.CROSS_EXCHANGES
            )
            htf_dfs = {}
            for tf in config.HTF_TIMEFRAMES:
                htf_dfs[tf] = await exec_.fetch_ohlcv_full(symbol, tf, limit=35000)

            df_feat, feature_cols = add_features(
                df, btc_df=btc_df if symbol != "BTC/USDT" else None,
                funding_df=funding, oi_df=oi, cross_dfs=cross, htf_dfs=htf_dfs,
            )
            ds = add_trend_aligned_labels(
                df_feat, config.H, config.FEE_ENTRY, config.FEE_EXIT, config.FEE_MAKER,
                config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT,
                config.TIME_LIMIT_EARLY, config.STALE_THRESHOLD,
            )

            saved_feature_cols = saved.get("feature_cols", feature_cols)
            models_list = saved["models_list"]
            prob, base_rates = build_rolling_predictions(
                ds, models_list, saved_feature_cols, embargo=config.H
            )

            first_cutoff = min(m["cutoff_idx"] for m in models_list)
            test_start = first_cutoff + config.H

            # Keep BTC ds for regime classification of other symbols
            if symbol == "BTC/USDT":
                btc_ds_global = ds
                btc_test_start = test_start

            candidates = precompute_candidates(
                symbol, ds, prob, base_rates, test_start,
                btc_ds=btc_ds_global, btc_test_start=btc_test_start,
            )
            all_candidates.extend(candidates)
            print(f"  {symbol}: {len(candidates)} candidates (test from bar {test_start})")

            bh_info[symbol] = (ds, test_start)
    finally:
        await exec_.close()

    # Sort by signal time
    all_candidates.sort(key=lambda x: x["signal_time"])
    print(f"\nTotal candidates: {len(all_candidates)}")

    # --- Run backtest TWICE: fixed-bet (honest) and compounding (reference) ---
    result_fixed = run_portfolio_backtest(all_candidates, initial_equity=1000.0,
                                         compounding=False)
    result_compound = run_portfolio_backtest(all_candidates, initial_equity=1000.0,
                                            compounding=True)

    # Use fixed-bet as the primary result for breakdowns
    result = result_fixed

    # ---- Side-by-side summary ----
    _print_result_block(
        result_fixed, "FIXED-BET (honest)",
        f"BASE_BET=${config.BASE_BET:.0f} * edge-scale, cap at equity",
    )
    _print_result_block(
        result_compound, "COMPOUNDING (reference)",
        f"{EQUITY_PER_TRADE*100:.0f}% of equity "
        f"(edge-scaled, cap {MAX_EQUITY_PER_TRADE*100:.0f}%)",
    )

    print(f"\n{'='*60}")
    print(f"  SIDE-BY-SIDE COMPARISON")
    print(f"{'='*60}")
    print(f"  {'Metric':<16} {'Fixed-Bet':>12} {'Compounding':>12}")
    print(f"  {'-'*40}")
    for key, fmt in [("n_trades", "{:>12d}"), ("net_return", "{:>+11.1f}%"),
                     ("final_equity", "${:>10.0f}"), ("pf", "{:>12.2f}"),
                     ("win_rate", "{:>11.0%}"), ("sharpe", "{:>12.2f}"),
                     ("max_dd", "{:>+11.1f}%")]:
        v1, v2 = result_fixed[key], result_compound[key]
        if key in ("net_return", "max_dd"):
            s1 = f"{v1*100:>+11.1f}%"
            s2 = f"{v2*100:>+11.1f}%"
        elif key == "win_rate":
            s1 = f"{v1:>11.0%}"
            s2 = f"{v2:>11.0%}"
        elif key == "n_trades":
            s1 = f"{v1:>12d}"
            s2 = f"{v2:>12d}"
        elif key == "final_equity":
            s1 = f"${v1:>10.0f}"
            s2 = f"${v2:>10.0f}"
        else:
            s1 = f"{v1:>12.2f}"
            s2 = f"{v2:>12.2f}"
        print(f"  {key:<16} {s1} {s2}")

    # ---- Detailed breakdowns (using fixed-bet result) ----
    if "trades" in result and result["trades"]:
        tdf = pd.DataFrame(result["trades"])
        tdf["entry_dt"] = pd.to_datetime(tdf["entry_t"])

        # Per-symbol breakdown
        print(f"\n  Per-symbol breakdown:")
        for sym in config.SYMBOLS:
            grp = tdf[tdf["symbol"] == sym]
            if len(grp) == 0:
                print(f"    {sym:<12}   0 trades")
                continue
            sym_pnl = grp["pnl_usd"].sum()
            sym_wr = (grp["pnl_usd"] > 0).mean()
            print(f"    {sym:<12} {len(grp):3d} trades  "
                  f"PnL: ${sym_pnl:+.0f}  WR: {sym_wr:.0%}")

        # Yearly breakdown
        tdf["year"] = tdf["entry_dt"].dt.year
        print(f"\n  Yearly breakdown:")
        for year, grp in tdf.groupby("year"):
            yr_pnl = grp["pnl_usd"].sum()
            yr_wr = (grp["pnl_usd"] > 0).mean()
            print(f"    {year}: {len(grp):3d} trades  "
                  f"PnL: ${yr_pnl:+.0f}  WR: {yr_wr:.0%}")

        # Quarterly breakdown
        tdf["quarter"] = tdf["entry_dt"].dt.to_period("Q")
        print(f"\n  Quarterly breakdown:")
        for qtr, grp in tdf.groupby("quarter"):
            q_pnl = grp["pnl_usd"].sum()
            q_wr = (grp["pnl_usd"] > 0).mean()
            q_wins = grp[grp["pnl_usd"] > 0]["pnl_usd"].sum()
            q_losses_sum = grp[grp["pnl_usd"] <= 0]["pnl_usd"].sum()
            q_pf = q_wins / -q_losses_sum if q_losses_sum < 0 else 99.9
            print(f"    {qtr}: {len(grp):3d} trades  "
                  f"PnL: ${q_pnl:+.0f}  WR: {q_wr:.0%}  PF: {q_pf:.2f}")

        # Exit reasons
        print(f"\n  Exit reasons:")
        for reason, count in tdf["exit_reason"].value_counts().items():
            print(f"    {reason}: {count}")

        # --- Regime breakdown ---
        if "regime" in tdf.columns:
            print(f"\n  {'='*60}")
            print(f"  REGIME BREAKDOWN (BTC drawdown from running peak)")
            print(f"  {'='*60}")
            print(f"  {'Regime':<14} {'Trades':>6} {'Win Rate':>9} "
                  f"{'PF':>7} {'Net PnL':>10}")
            print(f"  {'-'*48}")
            for regime in ["euphoria", "bull", "correction", "bear", "unknown"]:
                rg = tdf[tdf["regime"] == regime]
                if len(rg) == 0:
                    continue
                r_pnl = rg["pnl_usd"].sum()
                r_wr = (rg["pnl_usd"] > 0).mean()
                r_wins = rg[rg["pnl_usd"] > 0]["pnl_usd"].sum()
                r_losses_sum = rg[rg["pnl_usd"] <= 0]["pnl_usd"].sum()
                r_pf = r_wins / -r_losses_sum if r_losses_sum < 0 else 99.9
                print(f"  {regime:<14} {len(rg):>6} {r_wr:>8.0%} "
                      f"{r_pf:>7.2f} ${r_pnl:>+9.0f}")

        # --- Rolling 90-day Sharpe ---
        print(f"\n  {'='*60}")
        print(f"  ROLLING 90-DAY SHARPE")
        print(f"  {'='*60}")
        tdf_sorted = tdf.sort_values("entry_dt").reset_index(drop=True)
        trade_dates = tdf_sorted["entry_dt"].values
        trade_rets = tdf_sorted["net_r"].values
        window_days = 90
        window_td = np.timedelta64(window_days, "D")

        sharpe_windows = []
        # Slide over each trade as potential window start
        n_trades = len(tdf_sorted)
        for start_idx in range(n_trades):
            start_date = trade_dates[start_idx]
            end_date = start_date + window_td
            # Find trades within the window
            mask = (trade_dates >= start_date) & (trade_dates < end_date)
            w_rets = trade_rets[mask]
            if len(w_rets) < 5:  # need at least 5 trades for meaningful Sharpe
                continue
            w_std = w_rets.std()
            if w_std > 0:
                # Annualise: scale by trades/year within this window
                days_span = (trade_dates[mask][-1] - start_date) / np.timedelta64(1, "D")
                if days_span > 0:
                    tpy = len(w_rets) / (days_span / 365.25)
                else:
                    tpy = 1.0
                w_sharpe = w_rets.mean() / w_std * np.sqrt(tpy)
            else:
                w_sharpe = 0.0
            sharpe_windows.append(w_sharpe)

        if sharpe_windows:
            sw = np.array(sharpe_windows)
            neg_count = int((sw < 0).sum())
            print(f"  Windows evaluated: {len(sw)}")
            print(f"  Min Sharpe:  {sw.min():.2f}")
            print(f"  Max Sharpe:  {sw.max():.2f}")
            print(f"  Mean Sharpe: {sw.mean():.2f}")
            print(f"  Windows with Sharpe < 0: {neg_count} "
                  f"({neg_count/len(sw)*100:.0f}%)")
        else:
            print("  Not enough trades for 90-day rolling Sharpe analysis.")

    # Buy & Hold comparison for ALL symbols + equal-weight portfolio
    if bh_info:
        print(f"\n  {'='*60}")
        print(f"  BUY & HOLD COMPARISON (same test period per symbol)")
        print(f"  {'='*60}")
        print(f"  {'Symbol':<12} {'B&H Return':>10} {'B&H MaxDD':>10}")
        print(f"  {'-'*34}")

        bh_returns = []
        for sym in config.SYMBOLS:
            if sym not in bh_info:
                continue
            ds, ts = bh_info[sym]
            bh_start = float(ds.iloc[ts]["close"])
            bh_end = float(ds.iloc[-1]["close"])
            bh_ret = (bh_end / bh_start - 1.0)
            prices = ds["close"].values[ts:]
            bh_peak = np.maximum.accumulate(prices)
            bh_dd = ((prices - bh_peak) / bh_peak).min()
            bh_returns.append(bh_ret)
            print(f"  {sym:<12} {bh_ret*100:>+9.1f}% {bh_dd*100:>+9.1f}%")

        # Equal-weight B&H portfolio: invest equally in all coins
        if bh_returns:
            eq_weight_ret = np.mean(bh_returns)
            # Compute equal-weight portfolio drawdown using daily-rebalanced approximation
            # Collect aligned price series for all symbols
            all_prices = []
            common_start = max(bh_info[s][1] for s in bh_info)
            for sym in config.SYMBOLS:
                if sym not in bh_info:
                    continue
                ds, ts = bh_info[sym]
                prices = ds["close"].values[common_start:]
                all_prices.append(prices / prices[0])  # normalize to 1.0
            min_len = min(len(p) for p in all_prices)
            all_prices = np.array([p[:min_len] for p in all_prices])
            eq_portfolio = all_prices.mean(axis=0)  # equal-weight
            eq_peak = np.maximum.accumulate(eq_portfolio)
            eq_dd = ((eq_portfolio - eq_peak) / eq_peak).min()
            eq_ret = eq_portfolio[-1] - 1.0

            print(f"  {'-'*34}")
            print(f"  {'EQ-WEIGHT':<12} {eq_ret*100:>+9.1f}% {eq_dd*100:>+9.1f}%")
            print(f"  {'FIXED-BET':<12} {result_fixed['net_return']*100:>+9.1f}% "
                  f"{result_fixed['max_dd']*100:>+9.1f}%")
            print(f"  {'COMPOUNDING':<12} {result_compound['net_return']*100:>+9.1f}% "
                  f"{result_compound['max_dd']*100:>+9.1f}%")
            print(f"\n  Model (fixed-bet) vs Equal-Weight B&H:")
            print(f"    Return: {result_fixed['net_return']*100:+.1f}% vs "
                  f"{eq_ret*100:+.1f}% "
                  f"({result_fixed['net_return']*100 - eq_ret*100:+.1f}%)")
            print(f"    Max DD: {result_fixed['max_dd']*100:.1f}% vs "
                  f"{eq_dd*100:.1f}% "
                  f"({result_fixed['max_dd']*100 - eq_dd*100:+.1f}%)")


if __name__ == "__main__":
    asyncio.run(main())