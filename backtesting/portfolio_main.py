"""Portfolio backtest CLI: load data, run all sizing modes, print reports."""
import concurrent.futures
import json
import multiprocessing as mp
import os
import numpy as np
import pandas as pd
from joblib import load

import config
from backtest import build_rolling_predictions, remap_model_windows
from utils import symbol_to_filename
from backtesting.candidates import precompute_candidates
from backtesting.portfolio import (
    run_portfolio_backtest,
    MAX_CONCURRENT, EQUITY_PER_TRADE, MAX_EQUITY_PER_TRADE,
    FRAC_PER_TRADE, MAX_PER_BUCKET, get_bucket,
)


RECENT_WINDOW_DAYS = int(os.environ.get("RECENT_DAYS", 35))

# --- Fork-based parallel portfolio simulation ---
# Global set before fork so children inherit via copy-on-write (no serialization)
_ALL_CANDIDATES = None


def _run_portfolio_mode(sizing):
    """Worker for parallel portfolio backtest (reads fork-inherited global)."""
    return run_portfolio_backtest(_ALL_CANDIDATES, 1000.0, sizing)


def _print_recent_window(tdf, result, days=RECENT_WINDOW_DAYS):
    """
    Detailed breakdown of the last N days of backtest trades.
    Designed for comparison against a live bot running on EC2.
    Uses fractional-mode trades (passed as tdf).
    """
    tdf = tdf.copy()
    tdf["entry_dt"] = pd.to_datetime(tdf["entry_t"])
    tdf["exit_dt"] = pd.to_datetime(tdf["exit_t"])

    window_end = tdf["entry_dt"].max()
    window_start = window_end - pd.Timedelta(days=days)
    recent = tdf[tdf["entry_dt"] >= window_start].copy()

    date_from = window_start.strftime("%Y-%m-%d")
    date_to = window_end.strftime("%Y-%m-%d")

    print(f"\n{'='*60}")
    print(f"  RECENT {days}-DAY DETAIL  ({date_from} → {date_to})")
    print(f"  [For comparison with live bot — fractional mode]")
    print(f"{'='*60}")

    if recent.empty:
        print(f"  No trades entered in this window.")
        return

    # --- Summary stats ---
    n = len(recent)
    wr = (recent["pnl_usd"] > 0).mean()
    net_pnl = recent["pnl_usd"].sum()
    win_rows = recent[recent["pnl_usd"] > 0]
    loss_rows = recent[recent["pnl_usd"] <= 0]
    pf = (win_rows["pnl_usd"].sum() / -loss_rows["pnl_usd"].sum()
          if not loss_rows.empty and loss_rows["pnl_usd"].sum() < 0 else 99.9)
    avg_win_r = win_rows["net_r"].mean() * 100 if not win_rows.empty else 0.0
    avg_loss_r = loss_rows["net_r"].mean() * 100 if not loss_rows.empty else 0.0

    print(f"  Trades: {n}   WR: {wr:.0%}   PF: {pf:.2f}   Net PnL: ${net_pnl:+.1f}")
    if avg_loss_r != 0:
        wl = abs(avg_win_r / avg_loss_r)
        print(f"  Avg win: {avg_win_r:+.2f}%   Avg loss: {avg_loss_r:+.2f}%   "
              f"W/L: {wl:.2f}x")

    # Sharpe for the window using daily_returns from result
    dr = result.get("daily_returns")
    if dr is not None:
        w_dr = dr[dr.index >= pd.Timestamp(window_start.date())]
        if len(w_dr) > 1 and w_dr.std() > 0:
            w_sharpe = w_dr.mean() / w_dr.std() * np.sqrt(252)
            print(f"  Sharpe (window):  {w_sharpe:.2f}")

    # Exit reasons
    exit_counts = recent["exit_reason"].value_counts()
    exit_str = "   ".join(f"{r}: {c}" for r, c in exit_counts.items())
    print(f"  Exits:  {exit_str}")

    # Long vs short breakdown
    longs = (recent["dir"] == "L").sum()
    shorts = (recent["dir"] == "S").sum()
    long_wr = (recent[recent["dir"] == "L"]["pnl_usd"] > 0).mean() if longs > 0 else 0.0
    short_wr = (recent[recent["dir"] == "S"]["pnl_usd"] > 0).mean() if shorts > 0 else 0.0
    print(f"  Direction: L {longs} ({long_wr:.0%} WR)   S {shorts} ({short_wr:.0%} WR)")

    # Avg hold time
    avg_bars = ((recent["exit_dt"] - recent["entry_dt"])
                .dt.total_seconds()
                .div(config.BAR_MINUTES * 60)
                .mean())
    print(f"  Avg hold: {avg_bars:.1f} bars ({avg_bars * config.BAR_MINUTES / 60:.1f}h)")

    # --- Per-symbol breakdown ---
    print(f"\n  Per-symbol:")
    print(f"  {'Symbol':<12} {'Trades':>6} {'WR':>5} {'PF':>5} {'PnL':>8}")
    print(f"  {'-'*40}")
    for sym in config.SYMBOLS:
        grp = recent[recent["symbol"] == sym]
        if grp.empty:
            continue
        sym_pnl = grp["pnl_usd"].sum()
        sym_wr = (grp["pnl_usd"] > 0).mean()
        sym_wins = grp[grp["pnl_usd"] > 0]["pnl_usd"].sum()
        sym_loss = grp[grp["pnl_usd"] <= 0]["pnl_usd"].sum()
        sym_pf = sym_wins / -sym_loss if sym_loss < 0 else 99.9
        print(f"  {sym:<12} {len(grp):>6} {sym_wr:>4.0%} {sym_pf:>5.2f} "
              f"${sym_pnl:>+7.1f}")

    # --- Daily closed-PnL table ---
    recent["exit_date"] = recent["exit_dt"].dt.normalize()
    exit_dates = pd.date_range(
        start=recent["exit_date"].min(),
        end=recent["exit_date"].max(),
        freq="D",
    )
    by_exit = recent.groupby("exit_date")

    print(f"\n  Daily PnL (closed trades, by exit date):")
    print(f"  {'Date':<12} {'Closed':>6} {'Wins':>4} {'Day PnL':>9} {'Equity':>9}")
    print(f"  {'-'*44}")
    running_pnl = 0.0
    for d in exit_dates:
        if d not in by_exit.groups:
            # No exits this day — still show equity if we have a previous value
            continue
        grp = by_exit.get_group(d)
        day_pnl = grp["pnl_usd"].sum()
        running_pnl += day_pnl
        day_wins = int((grp["pnl_usd"] > 0).sum())
        eq = float(grp["equity"].iloc[-1])  # equity after last exit of the day
        pnl_sign = "+" if day_pnl >= 0 else ""
        print(f"  {d.strftime('%Y-%m-%d'):<12} {len(grp):>6} {day_wins:>4} "
              f"  ${pnl_sign}{day_pnl:.1f}".ljust(12) +
              f"  ${eq:>8.0f}")

    # --- Individual trade log ---
    print(f"\n  Trade log:")
    hdr = (f"  {'Entry':<13} {'Exit':<13} {'Symbol':<10} "
           f"{'D':1} {'Bars':>4} {'Reason':<6} {'Net R':>7} {'PnL':>7}  Regime")
    print(hdr)
    print(f"  {'-'*70}")
    for _, t in recent.sort_values("entry_dt").iterrows():
        entry_s = t["entry_dt"].strftime("%m-%d %H:%M")
        exit_s = t["exit_dt"].strftime("%m-%d %H:%M")
        bars = int((t["exit_dt"] - t["entry_dt"]).total_seconds()
                   / (config.BAR_MINUTES * 60))
        nr_s = f"{t['net_r'] * 100:+.2f}%"
        pnl_s = f"${t['pnl_usd']:+.1f}"
        regime = t.get("regime", "")
        print(f"  {entry_s:<13} {exit_s:<13} {t['symbol']:<10} "
              f"{t['dir']:1} {bars:>4} {t['exit_reason']:<6} "
              f"{nr_s:>7} {pnl_s:>7}  {regime}")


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


def _process_symbol(symbol):
    """Process one symbol: load data/model, build predictions, generate candidates.
    Designed for parallel execution via ProcessPoolExecutor."""
    fname = symbol_to_filename(symbol)
    parquet_path = f"{config.PREPARED_DIR}/{fname}.parquet"
    meta_path = f"{config.PREPARED_DIR}/{fname}_meta.json"
    model_path = f"{config.MODEL_DIR}/{fname}.joblib"

    try:
        ds = pd.read_parquet(parquet_path)
        with open(meta_path) as f:
            meta = json.load(f)
    except FileNotFoundError:
        return symbol, [], None

    saved = load(model_path)
    saved_feature_cols = saved.get("feature_cols", meta["feature_cols"])
    models_list = saved["models_list"]
    remapped = remap_model_windows(models_list, ds)
    if not remapped:
        return symbol, [], None  # skip symbol if all windows unremappable
    prob, base_rates = build_rolling_predictions(
        ds, remapped, saved_feature_cols, embargo=config.H + 1
    )

    first_cutoff = min(m["cutoff_idx"] for m in remapped)
    test_start = first_cutoff + config.H + 1

    # BTC data for regime classification (each worker loads independently)
    if symbol == "BTC/USDT":
        btc_ds = ds
    else:
        _btc_parquet = f"{config.PREPARED_DIR}/{symbol_to_filename('BTC/USDT')}.parquet"
        btc_ds = pd.read_parquet(_btc_parquet) if os.path.exists(_btc_parquet) else None

    candidates = precompute_candidates(
        symbol, ds, prob, base_rates, test_start, btc_ds=btc_ds,
    )

    return symbol, candidates, test_start


def main():
    PREPARED_DIR = config.PREPARED_DIR

    all_candidates = []
    bh_info = {}  # symbol -> (ds, test_start) for B&H comparison

    # Check BTC data exists (workers load it independently for regime classification)
    _btc_parquet = f"{PREPARED_DIR}/{symbol_to_filename('BTC/USDT')}.parquet"
    if not os.path.exists(_btc_parquet):
        print("  \u26a0\ufe0f WARNING: No BTC prepared data found \u2014 regime breakdown will show 'unknown'."
              " Run prepare.py to generate BTC_USDT.parquet.")

    # --- Parallel candidate generation (per-symbol, embarrassingly parallel) ---
    n_workers = min(len(config.SYMBOLS), max(1, os.cpu_count() - 1))
    test_starts = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_process_symbol, sym): sym for sym in config.SYMBOLS}
        for future in concurrent.futures.as_completed(futures):
            sym = futures[future]
            try:
                symbol, candidates, test_start = future.result()
            except Exception as e:
                print(f"  \u26a0\ufe0f {sym}: failed \u2014 {e}")
                continue
            if test_start is None:
                print(f"  \u26a0\ufe0f {symbol}: no prepared data, skipping")
                continue
            all_candidates.extend(candidates)
            test_starts[symbol] = test_start
            print(f"  {symbol}: {len(candidates)} candidates (test from bar {test_start})")

    # Reload parquets for B&H comparison (cheap I/O, avoids cross-process serialization)
    for symbol in config.SYMBOLS:
        if symbol in test_starts:
            fname = symbol_to_filename(symbol)
            ds = pd.read_parquet(f"{PREPARED_DIR}/{fname}.parquet")
            bh_info[symbol] = (ds, test_starts[symbol])

    # Sort by signal time, with SYMBOLS order as tiebreaker for determinism
    # (parallel candidate generation returns in non-deterministic order)
    _sym_order = {s: i for i, s in enumerate(config.SYMBOLS)}
    all_candidates.sort(key=lambda x: (x["signal_time"], _sym_order.get(x["symbol"], 999)))
    print(f"\nTotal candidates: {len(all_candidates)}")

    # --- Run backtest with 4 sizing modes (parallel via fork, no serialization) ---
    global _ALL_CANDIDATES
    _ALL_CANDIDATES = all_candidates
    sizing_modes = ["fixed", "compounding", "fractional", "kelly"]
    try:
        ctx = mp.get_context("fork")
        with ctx.Pool(len(sizing_modes)) as pool:
            results = pool.map(_run_portfolio_mode, sizing_modes)
        result_fixed, result_compound, result_frac, result_kelly = results
    except Exception:
        # Fallback to sequential if fork unavailable (e.g. Windows)
        result_fixed = run_portfolio_backtest(all_candidates, 1000.0, "fixed")
        result_compound = run_portfolio_backtest(all_candidates, 1000.0, "compounding")
        result_frac = run_portfolio_backtest(all_candidates, 1000.0, "fractional")
        result_kelly = run_portfolio_backtest(all_candidates, 1000.0, "kelly")
    finally:
        _ALL_CANDIDATES = None  # free reference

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

    # --- Recent window detail for live bot comparison ---
    if "trades" in result_frac and result_frac["trades"]:
        tdf_frac = pd.DataFrame(result_frac["trades"])
        _print_recent_window(tdf_frac, result_frac)


if __name__ == "__main__":
    main()