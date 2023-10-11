"""
Unified multi-symbol portfolio backtest.
- Pre-computes trade outcomes per symbol (same logic as backtest.py)
- Chronological portfolio walk-through with shared equity
- Compounding, max concurrent, bucket limits, gradual drawdown scaling
- Kelly sizing, volatility targeting, dynamic correlation limits
"""
import json
from collections import deque
import numpy as np
import pandas as pd
from joblib import load

import config
from backtest import build_rolling_predictions
from utils import symbol_to_filename

# --- Portfolio config ---
MAX_CONCURRENT = config.MAX_CONCURRENT
EQUITY_PER_TRADE = 0.08       # 8% of equity per trade
MAX_EQUITY_PER_TRADE = 0.15   # cap at 15% even with scaling
FRAC_PER_TRADE = 0.02         # 2% of equity (flat fractional, no edge scaling)

MAX_PER_BUCKET = config.MAX_PER_BUCKET
get_bucket = config.get_bucket


# ── Risk management helpers ──────────────────────────────


def compute_kelly_fraction(recent_trades):
    """Half-Kelly sizing from rolling trade outcomes. Returns bet fraction of equity."""
    if len(recent_trades) < config.KELLY_LOOKBACK:
        return FRAC_PER_TRADE  # cold start: flat 2% until enough history

    wins = [t for t in recent_trades if t > 0]
    losses = [t for t in recent_trades if t <= 0]

    if not wins or not losses:
        return config.KELLY_MIN_FRAC

    p = len(wins) / len(recent_trades)
    avg_win = np.mean(wins)
    avg_loss = abs(np.mean(losses))

    if avg_loss == 0:
        return config.KELLY_MIN_FRAC

    b = avg_win / avg_loss  # payoff ratio
    q = 1.0 - p
    kelly_f = (p * b - q) / b  # full Kelly
    half_kelly = kelly_f / 2.0

    return max(config.KELLY_MIN_FRAC, min(half_kelly, config.KELLY_MAX_FRAC))


def compute_vol_scale(daily_returns_deque):
    """Scale factor to target constant annualized volatility."""
    if len(daily_returns_deque) < 10:
        return 1.0  # not enough data, use default sizing

    rets = np.array(daily_returns_deque)
    realized_vol = float(np.std(rets, ddof=1) * np.sqrt(252))

    if realized_vol <= 0 or np.isnan(realized_vol):
        return 1.0

    scale = config.TARGET_VOL / realized_vol
    return max(config.VOL_SCALE_MIN, min(scale, config.VOL_SCALE_MAX))


def compute_dd_scale(equity, peak_equity):
    """Gradual drawdown scaling. Returns multiplier [0.0, 1.0]."""
    if peak_equity <= 0:
        return 1.0

    dd = (equity - peak_equity) / peak_equity  # negative when in drawdown

    if dd >= 0:
        return 1.0
    elif dd > config.DD_REDUCE_START:
        # Not yet at reduction threshold
        return 1.0
    elif dd > config.DD_REDUCE_FULL:
        # Linear reduction from 1.0 at DD_REDUCE_START to 0.25 at DD_REDUCE_FULL
        span = config.DD_REDUCE_FULL - config.DD_REDUCE_START  # negative span
        frac = (dd - config.DD_REDUCE_START) / span  # 0 at start, 1 at full
        return 1.0 - 0.75 * frac  # 1.0 → 0.25
    elif dd > config.DD_HALT:
        # Linear reduction from 0.25 at DD_REDUCE_FULL to 0.0 at DD_HALT
        span = config.DD_HALT - config.DD_REDUCE_FULL
        frac = (dd - config.DD_REDUCE_FULL) / span
        return 0.25 * (1.0 - frac)  # 0.25 → 0.0
    else:
        return 0.0  # halted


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
        mae = 0.0  # max adverse excursion (worst unrealised return, negative)

        for bars_held in range(config.H):
            curr_idx = entry_i + bars_held
            if curr_idx >= n:
                break
            c_row = ds.iloc[curr_idx]
            c_low = float(c_row["low"])
            c_high = float(c_row["high"])
            c_close = float(c_row["close"])

            # Track MAE: worst unrealised return at bar low (long) / high (short)
            if direction == 1:
                bar_worst = (c_low / entry_price) - 1.0
            else:
                bar_worst = (entry_price - c_high) / entry_price
            mae = min(mae, bar_worst)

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
                vol_pct = vol_regime_arr[curr_idx] if curr_idx < n else 0.5
                adj_stale = config.STALE_THRESHOLD * (1.0 + config.STALE_VOL_SENSITIVITY * (vol_pct - 0.5))
                if float_r < adj_stale:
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
        s_eff = 0.0 if exit_reason == "SL" else float(slippage_series.iloc[exit_i])  # SL uses gap-through fill only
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

        # --- Daily mark-to-market (EOD unrealized return per calendar day) ---
        daily_mtm = {}
        for b in range(max(1, exit_i - entry_i + 1)):
            bi = entry_i + b
            if bi >= n:
                break
            bar_date = pd.Timestamp(ds.iloc[bi]["timestamp"]).normalize()
            bar_close = float(ds.iloc[bi]["close"])
            if direction == 1:
                unreal_gross = (bar_close / entry_price) - 1.0
            else:
                unreal_gross = (entry_price - bar_close) / entry_price
            # Approximate unrealized net return (subtract entry+exit fees)
            unreal_net = unreal_gross - (config.FEE_ENTRY + config.FEE_EXIT)
            daily_mtm[bar_date] = unreal_net  # last bar of day wins

        candidates.append({
            "symbol": symbol,
            "signal_time": ds.iloc[i]["timestamp"],
            "exit_time": ds.iloc[exit_i]["timestamp"],
            "direction": direction,
            "edge": edge,
            "net_r": net_r,
            "mae": mae,
            "exit_reason": exit_reason,
            "bars_held": exit_i - entry_i,
            "regime": regime,
            "daily_mtm": daily_mtm,
        })

    return candidates


def run_portfolio_backtest(all_candidates, initial_equity=1000.0, sizing="fixed"):
    """
    Walk through candidates chronologically, applying portfolio constraints.
    Trade outcomes (net_r) are pre-computed; only position sizing depends on equity.

    sizing="fixed": bet = BASE_BET * scale, capped at equity.
    sizing="compounding": bet = equity * edge-scaled fraction.
    sizing="fractional": bet = equity * FRAC_PER_TRADE (flat 2%, no edge scaling).
    """
    equity = initial_equity
    peak_equity = equity
    active = []  # {symbol, exit_time, bet_amt, net_r, mae, ...}
    completed = []
    cooldown_until = {}  # symbol -> earliest next entry time
    bar_minutes = config.BAR_MINUTES

    # Mark-to-market drawdown tracking
    mtm_worst = 0.0

    # Risk management state
    recent_trade_returns = deque(maxlen=config.KELLY_LOOKBACK)  # for Kelly sizing
    daily_portfolio_returns = deque(maxlen=config.VOL_LOOKBACK_DAYS)  # for vol targeting
    last_equity_date = None  # track daily returns
    prev_day_equity = initial_equity

    for cand in all_candidates:
        ts = cand["signal_time"]
        current_day = pd.Timestamp(ts).normalize()

        # Close positions that have exited by now (BEFORE daily return tracking)
        still_active = []
        for pos in active:
            if ts >= pos["exit_time"]:
                pnl = pos["bet_amt"] * pos["net_r"]
                equity += pnl
                peak_equity = max(peak_equity, equity)
                completed.append({
                    "symbol": pos["symbol"],
                    "entry_t": str(pos["signal_time"]),
                    "exit_t": str(pos["exit_time"]),
                    "dir": "L" if pos["direction"] == 1 else "S",
                    "net_r": pos["net_r"], "pnl_usd": pnl, "equity": equity,
                    "bet_amt": pos["bet_amt"],
                    "exit_reason": pos["exit_reason"],
                    "bars_held": pos["bars_held"],
                    "regime": pos.get("regime", "unknown"),
                    "daily_mtm": pos.get("daily_mtm", {}),
                })
                cooldown_until[pos["symbol"]] = pos["exit_time"] + pd.Timedelta(
                    minutes=config.COOLDOWN_BARS * bar_minutes
                )
                # Track trade return for Kelly sizing (strictly causal — only after exit)
                recent_trade_returns.append(pos["net_r"])
            else:
                still_active.append(pos)
        active = still_active

        # --- Track daily portfolio returns for vol targeting ---
        # Record single daily return for the gap (not one per day with artificial zeros)
        if last_equity_date is not None and current_day > last_equity_date:
            if prev_day_equity > 0:
                day_ret = (equity - prev_day_equity) / prev_day_equity
                daily_portfolio_returns.append(day_ret)
            prev_day_equity = equity
        last_equity_date = current_day

        # --- Mark-to-market DD estimate ---
        if active:
            unrealised_worst = sum(pos["bet_amt"] * pos["mae"] for pos in active)
            mtm_equity = equity + unrealised_worst
            if peak_equity > 0:
                mtm_dd = (mtm_equity - peak_equity) / peak_equity
                mtm_worst = min(mtm_worst, mtm_dd)

        # --- Gradual drawdown scaling (replaces binary circuit breaker) ---
        dd_scale = compute_dd_scale(equity, peak_equity)
        if dd_scale <= 0:
            continue  # halted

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

        # --- Position sizing ---
        if sizing == "kelly":
            kelly_frac = compute_kelly_fraction(list(recent_trade_returns))
            bet_amt = equity * kelly_frac
        elif sizing == "compounding":
            raw_frac = EQUITY_PER_TRADE * cand["edge"] * config.POSITION_SIZE_SCALE
            frac = max(0.01, min(raw_frac, MAX_EQUITY_PER_TRADE))
            bet_amt = equity * frac
        elif sizing == "fractional":
            bet_amt = equity * FRAC_PER_TRADE
        else:  # "fixed"
            scale = max(0.1, min(cand["edge"] * config.POSITION_SIZE_SCALE,
                                 config.MAX_POSITION_SCALE))
            bet_amt = min(config.BASE_BET * scale, equity)

        # Apply vol targeting and drawdown scaling
        vol_scale = compute_vol_scale(daily_portfolio_returns)
        bet_amt *= vol_scale * dd_scale

        if bet_amt < 10.0:
            continue

        active.append({
            "symbol": symbol,
            "signal_time": ts,
            "exit_time": cand["exit_time"],
            "direction": cand["direction"],
            "net_r": cand["net_r"],
            "mae": cand.get("mae", 0.0),
            "bet_amt": bet_amt,
            "exit_reason": cand["exit_reason"],
            "bars_held": cand["bars_held"],
            "regime": cand.get("regime", "unknown"),
            "daily_mtm": cand.get("daily_mtm", {}),
        })

    # Close remaining active positions
    for pos in active:
        pnl = pos["bet_amt"] * pos["net_r"]
        equity += pnl
        completed.append({
            "symbol": pos["symbol"],
            "entry_t": str(pos["signal_time"]),
            "exit_t": str(pos["exit_time"]),
            "dir": "L" if pos["direction"] == 1 else "S",
            "net_r": pos["net_r"], "pnl_usd": pnl, "equity": equity,
            "bet_amt": pos["bet_amt"],
            "exit_reason": pos["exit_reason"],
            "bars_held": pos["bars_held"],
            "regime": pos.get("regime", "unknown"),
            "daily_mtm": pos.get("daily_mtm", {}),
        })

    if not completed:
        return {"n_trades": 0, "net_return": 0.0, "pf": 0.0, "sharpe": 0.0,
                "max_dd": 0.0, "mtm_dd": 0.0, "final_equity": initial_equity,
                "win_rate": 0.0}

    pnls = np.array([t["pnl_usd"] for t in completed])
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else 99.9

    # --- Daily mark-to-market equity curve ---
    first_day = pd.Timestamp(all_candidates[0]["signal_time"]).normalize()
    last_exit = max(
        (pd.Timestamp(t["exit_t"]).normalize() for t in completed),
        default=first_day,
    )
    last_day = max(
        pd.Timestamp(all_candidates[-1]["signal_time"]).normalize(),
        last_exit,
    )
    date_range = pd.date_range(start=first_day, end=last_day, freq="D")

    # Realized PnL attributed to exit date
    exit_pnl = pd.Series(0.0, index=date_range)
    for t in completed:
        exit_d = pd.Timestamp(t["exit_t"]).normalize()
        if exit_d in exit_pnl.index:
            exit_pnl.loc[exit_d] += t["pnl_usd"]
    realized_eq = initial_equity + exit_pnl.cumsum()

    # Unrealized PnL for active positions (entry_d up to but not including exit_d)
    unrealized = pd.Series(0.0, index=date_range)
    for t in completed:
        entry_d = pd.Timestamp(t["entry_t"]).normalize()
        exit_d = pd.Timestamp(t["exit_t"]).normalize()
        daily_mtm = t.get("daily_mtm", {})
        bet_amt = t["bet_amt"]
        day = entry_d
        while day < exit_d:
            if day in unrealized.index:
                unrealized.loc[day] += bet_amt * daily_mtm.get(day, 0.0)
            day += pd.Timedelta(days=1)

    daily_equity = realized_eq + unrealized
    daily_returns = daily_equity.pct_change().fillna(0.0)

    sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(252)) \
        if daily_returns.std() > 0 else 0.0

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
        "mtm_dd": float(mtm_worst),
        "win_rate": len(wins) / len(pnls),
        "trades": completed,
        "daily_returns": daily_returns,
    }


def _print_result_block(result, label, sizing_desc):
    """Print a single backtest result summary block."""
    print(f"\n{'='*60}")
    print(f"PORTFOLIO BACKTEST -- {label}")
    print(f"  ({len(config.SYMBOLS)} symbols, unified equity)")
    print(f"{'='*60}")
    print(f"  Max concurrent: {MAX_CONCURRENT}")
    print(f"  Position sizing: {sizing_desc}")
    print(f"  DD scaling: reduce from {config.DD_REDUCE_START*100:.0f}%, "
          f"halt at {config.DD_HALT*100:.0f}%")
    print(f"  Vol target: {config.TARGET_VOL*100:.0f}% annualized")
    print(f"  Bucket limit: {MAX_PER_BUCKET} per bucket")
    print(f"\n  Trades:        {result['n_trades']}")
    print(f"  Net Return:    {result['net_return']*100:+.1f}%")
    print(f"  Final Equity:  ${result['final_equity']:.0f}")
    print(f"  Profit Factor: {result['pf']:.2f}")
    print(f"  Win Rate:      {result['win_rate']:.0%}")
    print(f"  Sharpe:        {result['sharpe']:.2f}")
    print(f"  Max Drawdown:  {result['max_dd']*100:.1f}%")
    if "mtm_dd" in result and result["mtm_dd"] < 0:
        print(f"  Mark-to-Mkt DD:{result['mtm_dd']*100:.1f}%  (intraday worst)")


def main():
    PREPARED_DIR = config.PREPARED_DIR

    all_candidates = []
    bh_info = {}  # symbol -> (ds, test_start) for B&H comparison
    btc_ds_global = None   # BTC's labelled ds, used for regime classification
    btc_test_start = None

    for symbol in config.SYMBOLS:
        fname = symbol_to_filename(symbol)
        parquet_path = f"{PREPARED_DIR}/{fname}.parquet"
        meta_path = f"{PREPARED_DIR}/{fname}_meta.json"
        model_path = f"{config.MODEL_DIR}/{fname}.joblib"

        try:
            ds = pd.read_parquet(parquet_path)
            with open(meta_path) as f:
                meta = json.load(f)
        except FileNotFoundError:
            print(f"  ⚠️ {symbol}: no prepared data, skipping")
            continue

        saved = load(model_path)
        saved_feature_cols = saved.get("feature_cols", meta["feature_cols"])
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

    # Sort by signal time
    all_candidates.sort(key=lambda x: x["signal_time"])
    print(f"\nTotal candidates: {len(all_candidates)}")

    # --- Run backtest with 4 sizing modes ---
    result_fixed = run_portfolio_backtest(all_candidates, initial_equity=1000.0,
                                         sizing="fixed")
    result_compound = run_portfolio_backtest(all_candidates, initial_equity=1000.0,
                                            sizing="compounding")
    result_frac = run_portfolio_backtest(all_candidates, initial_equity=1000.0,
                                        sizing="fractional")
    result_kelly = run_portfolio_backtest(all_candidates, initial_equity=1000.0,
                                         sizing="kelly")

    # Use fractional as the primary result for breakdowns (most honest)
    result = result_frac

    # ---- Side-by-side summary ----
    _print_result_block(
        result_fixed, "FIXED-BET",
        f"BASE_BET=${config.BASE_BET:.0f} * edge-scale + vol_target + DD_scale",
    )
    _print_result_block(
        result_compound, "COMPOUNDING",
        f"{EQUITY_PER_TRADE*100:.0f}% of equity "
        f"(edge-scaled, cap {MAX_EQUITY_PER_TRADE*100:.0f}%) + vol_target + DD_scale",
    )
    _print_result_block(
        result_frac, "FRACTIONAL",
        f"{FRAC_PER_TRADE*100:.0f}% of equity per trade (flat) + vol_target + DD_scale",
    )
    _print_result_block(
        result_kelly, "HALF-KELLY",
        f"Half-Kelly from last {config.KELLY_LOOKBACK} trades + vol_target + DD_scale",
    )

    print(f"\n{'='*60}")
    print(f"  SIDE-BY-SIDE COMPARISON")
    print(f"{'='*60}")
    print(f"  {'Metric':<16} {'Fixed':>11} {'Compound':>11} {'Frac':>11} {'Kelly':>11}")
    print(f"  {'-'*60}")
    for key in ["n_trades", "net_return", "final_equity", "pf",
                "win_rate", "sharpe", "max_dd", "mtm_dd"]:
        vals = []
        for r in [result_fixed, result_compound, result_frac, result_kelly]:
            v = r.get(key, 0.0)
            if key in ("net_return", "max_dd", "mtm_dd"):
                vals.append(f"{v*100:>+10.1f}%")
            elif key == "win_rate":
                vals.append(f"{v:>10.0%}")
            elif key == "n_trades":
                vals.append(f"{v:>11d}")
            elif key == "final_equity":
                vals.append(f"${v:>9.0f}")
            else:
                vals.append(f"{v:>11.2f}")
        print(f"  {key:<16} {vals[0]} {vals[1]} {vals[2]} {vals[3]}")

    # --- Stress test: worst case if all MAX_CONCURRENT positions hit SL ---
    print(f"\n{'='*60}")
    print(f"  STRESS TEST")
    print(f"{'='*60}")
    # Compute average SL loss from actual SL trades
    if result["trades"]:
        sl_trades = [t for t in result["trades"] if t["exit_reason"] == "SL"]
        if sl_trades:
            avg_sl_loss = np.mean([t["net_r"] for t in sl_trades])
        else:
            avg_sl_loss = -(config.SL_MULT * 0.01 + config.FEE_ENTRY + config.FEE_EXIT)
    else:
        avg_sl_loss = -(config.SL_MULT * 0.01 + config.FEE_ENTRY + config.FEE_EXIT)
    # Fractional: if all MAX_CONCURRENT hit SL simultaneously
    frac_loss = MAX_CONCURRENT * FRAC_PER_TRADE * avg_sl_loss
    fixed_loss = MAX_CONCURRENT * config.BASE_BET * config.MAX_POSITION_SCALE * avg_sl_loss
    print(f"  Scenario: all {MAX_CONCURRENT} positions hit SL simultaneously")
    print(f"  Avg SL net_r:          {avg_sl_loss:+.4f}")
    print(f"  Fractional ({FRAC_PER_TRADE*100:.0f}% ea): {frac_loss*100:+.1f}% of equity")
    print(f"  Fixed-bet (worst):     ${fixed_loss:+.0f} "
          f"(${config.BASE_BET * config.MAX_POSITION_SCALE:.0f} * {MAX_CONCURRENT})")
    # Correlated crash: what if SL gap-through doubles the loss
    crash_frac_loss = MAX_CONCURRENT * FRAC_PER_TRADE * avg_sl_loss * 2.0
    print(f"  Correlated crash (2x): {crash_frac_loss*100:+.1f}% of equity (fractional)")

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

        # --- Rolling 90-day Sharpe (daily portfolio returns) ---
        print(f"\n  {'='*60}")
        print(f"  ROLLING 90-DAY SHARPE")
        print(f"  {'='*60}")
        daily_rets = result.get("daily_returns")
        if daily_rets is not None and len(daily_rets) >= 90:
            window = 90
            sharpe_arr = []
            for i in range(window, len(daily_rets)):
                w = daily_rets.iloc[i - window:i]
                if w.std() > 0:
                    s = w.mean() / w.std() * np.sqrt(252)
                else:
                    s = 0.0
                sharpe_arr.append(s)

            if sharpe_arr:
                sw = np.array(sharpe_arr)
                neg_count = int((sw < 0).sum())
                print(f"  Windows evaluated: {len(sw)}")
                print(f"  Min Sharpe:  {sw.min():.2f}")
                print(f"  Max Sharpe:  {sw.max():.2f}")
                print(f"  Mean Sharpe: {sw.mean():.2f}")
                print(f"  Windows with Sharpe < 0: {neg_count} "
                      f"({neg_count/len(sw)*100:.0f}%)")
            else:
                print("  Not enough data for 90-day rolling Sharpe analysis.")
        else:
            print("  Not enough data for 90-day rolling Sharpe analysis.")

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
            print(f"  {'FRACTIONAL':<12} {result_frac['net_return']*100:>+9.1f}% "
                  f"{result_frac['max_dd']*100:>+9.1f}%")
            print(f"\n  Model (fractional) vs Equal-Weight B&H:")
            print(f"    Return: {result_frac['net_return']*100:+.1f}% vs "
                  f"{eq_ret*100:+.1f}% "
                  f"({result_frac['net_return']*100 - eq_ret*100:+.1f}%)")
            print(f"    Max DD: {result_frac['max_dd']*100:.1f}% vs "
                  f"{eq_dd*100:.1f}% "
                  f"({result_frac['max_dd']*100 - eq_dd*100:+.1f}%)")
            if result_frac.get("mtm_dd", 0) < 0:
                print(f"    MtM DD: {result_frac['mtm_dd']*100:.1f}% "
                      f"(mark-to-market, worst intraday)")


if __name__ == "__main__":
    main()