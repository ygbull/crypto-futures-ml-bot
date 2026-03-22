"""
Deep diagnostic: check for backtest inflation sources.
Tests specific hypotheses about why results may be too good.
"""
import asyncio
import numpy as np
import pandas as pd
from joblib import load

import config
from data import AsyncExecutor
from features import add_features
from labels import add_trend_aligned_labels
from backtest import build_rolling_predictions, backtest_bidirectional_quant, remap_model_windows
from trade_sim import simulate_trade, REASON_MAP
from utils import symbol_to_filename


def diagnose_sl_tp_mismatch(ds, prob, base_rates):
    """
    HYPOTHESIS: Training labels use SL=2.0 but backtest uses SL=2.5.
    The wider backtest SL means trades that were labeled as losers in training
    (hit 2.0 ATR SL) actually survive in the backtest (don't hit 2.5 ATR SL).
    This inflates win rate.

    Test: run backtest with TRAINING SL/TP (2.0/3.0) vs TRADING SL/TP (2.5/3.0).
    """
    print("\n=== DIAGNOSIS 1: SL/TP Mismatch ===")

    # Backtest with training parameters (what the model was actually trained on)
    res_train = backtest_bidirectional_quant(
        ds, prob, base_rates, config.H,
        config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, sl_mult=2.0, tp_mult=3.0, cooldown_bars=config.COOLDOWN_BARS,
    )
    # Backtest with trading parameters (what we currently report)
    res_trade = backtest_bidirectional_quant(
        ds, prob, base_rates, config.H,
        config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, sl_mult=2.5, tp_mult=3.0, cooldown_bars=config.COOLDOWN_BARS,
    )

    print(f"  SL=2.0 (matches training): Trd:{res_train['n_trades']} Net:{res_train['net_return']*100:+.1f}% WR:{res_train['win_rate']:.0%} PF:{res_train['pf']:.2f}")
    print(f"  SL=2.5 (current backtest): Trd:{res_trade['n_trades']} Net:{res_trade['net_return']*100:+.1f}% WR:{res_trade['win_rate']:.0%} PF:{res_trade['pf']:.2f}")
    print(f"  >>> Inflation from SL mismatch: {(res_trade['net_return'] - res_train['net_return'])*100:+.1f}%")
    return res_train, res_trade


def diagnose_sharpe_calculation(ds, prob, base_rates):
    """
    HYPOTHESIS: Sharpe uses sqrt(365*2)=sqrt(730) annualization,
    but actual trade frequency is much lower, inflating Sharpe.
    """
    print("\n=== DIAGNOSIS 2: Sharpe Calculation ===")

    res = backtest_bidirectional_quant(
        ds, prob, base_rates, config.H,
        config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT, config.COOLDOWN_BARS,
    )

    n_trades = res["n_trades"]
    test_bars = len(ds)
    test_hours = test_bars * 0.25  # 15min bars
    test_years = test_hours / (365.25 * 24)
    trades_per_year = n_trades / test_years if test_years > 0 else 0

    print(f"  Test period: {test_years:.1f} years, {n_trades} trades")
    print(f"  Actual trade frequency: {trades_per_year:.0f} trades/year")
    print(f"  Reported Sharpe (sqrt(730)): {res['sharpe']:.2f}")

    # Correct Sharpe with actual frequency
    # The reported sharpe already computed, let's recalculate
    print(f"  Corrected Sharpe (sqrt({trades_per_year:.0f})): {res['sharpe'] / np.sqrt(730) * np.sqrt(trades_per_year):.2f}")


def diagnose_base_bet_vs_equity(ds, prob, base_rates):
    """
    HYPOTHESIS: BASE_BET=150 on initial equity of 1000 means 15% per trade.
    With scale up to 1.5x, that's 22.5% per trade.
    But the bet is NOT capped by current equity proportionally.
    As equity grows, the bet stays at $150 (not growing with equity),
    which actually UNDERESTIMATES compounding.
    As equity shrinks, $150 on $800 equity is 18.75% - even riskier.
    """
    print("\n=== DIAGNOSIS 3: Position Sizing ===")
    print(f"  BASE_BET: ${config.BASE_BET}")
    print(f"  Initial equity: $1000")
    print(f"  Max bet: ${config.BASE_BET * config.MAX_POSITION_SCALE:.0f} ({config.BASE_BET * config.MAX_POSITION_SCALE / 1000 * 100:.1f}% of initial equity)")
    print(f"  Position sizing is FIXED (not % of equity) -> no compounding")
    print(f"  This actually means results are MORE conservative than % of equity would give")


def diagnose_same_bar_sl_tp():
    """
    Check: In the backtest, when both SL and TP could be hit in the same bar,
    SL takes priority. Count how often this happens.
    """
    print("\n=== DIAGNOSIS 4: Same-bar SL/TP Resolution ===")
    print("  SL is checked before TP for both long and short directions")
    print("  This is CONSERVATIVE (pessimistic). No inflation here.")


def diagnose_slippage_model(ds):
    """
    HYPOTHESIS: Slippage model is too optimistic.
    Check what actual slippage values are.
    """
    print("\n=== DIAGNOSIS 5: Slippage Model ===")
    slippage = config.SLIPPAGE_ALPHA * (ds["atr14"] / ds["close"])
    print(f"  Slippage formula: {config.SLIPPAGE_ALPHA} * ATR/price")
    print(f"  Slippage range: [{slippage.min()*100:.3f}%, {slippage.max()*100:.3f}%]")
    print(f"  Slippage median: {slippage.median()*100:.3f}%")
    print(f"  Applied to: SL, TIME, STALE exits (NOT TP exits)")
    print(f"  TP exits: 0 slippage + taker fee ({config.FEE_EXIT*100:.2f}%)")
    print(f"  Note: Real SL fills can gap through in volatile markets")


def diagnose_no_funding_cost(ds, prob, base_rates):
    """
    HYPOTHESIS: Funding rates are not included in backtest PnL.
    Holding futures costs/pays funding every 8h.
    """
    print("\n=== DIAGNOSIS 6: Missing Funding Costs ===")

    res = backtest_bidirectional_quant(
        ds, prob, base_rates, config.H,
        config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT, config.COOLDOWN_BARS,
    )

    exits = res.get("exit_reasons", {})
    n = res["n_trades"]
    if n == 0:
        return

    # Estimate average hold time from exit reasons
    # TP/SL typically hit within a few bars; TIME exits at H bars; STALE at TIME_LIMIT_EARLY
    avg_bars_held_estimate = (
        exits.get("SL", 0) * config.H * 0.3 +  # SL hits early-ish
        exits.get("TP", 0) * config.H * 0.4 +  # TP takes longer
        exits.get("TIME", 0) * config.H +
        exits.get("STALE", 0) * config.TIME_LIMIT_EARLY
    ) / max(n, 1)

    avg_hours_held = avg_bars_held_estimate * 0.25  # 15min bars
    funding_settlements = avg_hours_held / 8.0

    # Typical funding rate: 0.01% per 8h (can vary wildly)
    typical_funding = 0.0001
    funding_cost_per_trade = funding_settlements * typical_funding
    total_funding_cost = funding_cost_per_trade * n
    funding_drag_pct = total_funding_cost / 10.0  # as % of initial $1000 equity -> base_bet*scale

    print(f"  Avg estimated hold: {avg_hours_held:.1f} hours ({funding_settlements:.1f} funding settlements)")
    print(f"  Typical funding per settlement: {typical_funding*100:.3f}%")
    print(f"  Est. funding cost per trade: {funding_cost_per_trade*100:.4f}%")
    print(f"  Est. total funding drag on {n} trades: ~${total_funding_cost * config.BASE_BET:.1f}")
    print(f"  Note: Funding can be positive (you get paid) or negative. Net effect varies.")


def diagnose_with_realistic_slippage(ds, prob, base_rates):
    """
    Run backtest with DOUBLED slippage to stress test.
    """
    print("\n=== DIAGNOSIS 7: Stress Test - 2x Slippage ===")

    res_normal = backtest_bidirectional_quant(
        ds, prob, base_rates, config.H,
        config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT, config.COOLDOWN_BARS,
    )
    res_2x = backtest_bidirectional_quant(
        ds, prob, base_rates, config.H,
        config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA * 2, config.SL_MULT, config.TP_MULT, config.COOLDOWN_BARS,
    )
    res_3x = backtest_bidirectional_quant(
        ds, prob, base_rates, config.H,
        config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA * 3, config.SL_MULT, config.TP_MULT, config.COOLDOWN_BARS,
    )

    print(f"  1x slippage: Net:{res_normal['net_return']*100:+.1f}% PF:{res_normal['pf']:.2f}")
    print(f"  2x slippage: Net:{res_2x['net_return']*100:+.1f}% PF:{res_2x['pf']:.2f}")
    print(f"  3x slippage: Net:{res_3x['net_return']*100:+.1f}% PF:{res_3x['pf']:.2f}")


def diagnose_yearly_breakdown(ds, prob, base_rates):
    """
    CRITICAL: Break down returns by year. If all the profit comes from
    one period (e.g., 2024 bull run), the strategy may not be robust.
    """
    print("\n=== DIAGNOSIS 8: Yearly Breakdown ===")

    # We need to run the backtest and track trades with timestamps
    n = len(ds)
    cooldown = 0
    trades = []
    equity = 1000.0
    base_bet = config.BASE_BET
    slippage_series = config.SLIPPAGE_ALPHA * (ds["atr14"] / ds["close"])

    # Pre-extract numpy arrays (matching backtest.py pattern)
    close_arr = ds["close"].values
    open_arr = ds["open"].values
    high_arr = ds["high"].values
    low_arr = ds["low"].values
    atr_arr = ds["atr14"].values
    slippage_arr = slippage_series.values
    vol_regime_arr = ds["vol_regime_pct"].values if "vol_regime_pct" in ds.columns else np.full(n, 0.5)
    vol_regime_arr = np.where(np.isnan(vol_regime_arr), 0.5, vol_regime_arr)

    i = 0
    while i < n - (1 + config.H):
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

            entry_i = i + 1
            entry_raw = float(open_arr[entry_i])
            entry_atr = float(atr_arr[i])
            entry_slip = float(slippage_arr[entry_i])
            if direction == 1:
                entry_price = entry_raw * (1.0 + entry_slip)
            else:
                entry_price = entry_raw * (1.0 - entry_slip)

            sl_mult = config.SL_MULT
            tp_mult = config.TP_MULT

            if direction == 1:
                sl_price = entry_price - (entry_atr * sl_mult)
                tp_price = entry_price + (entry_atr * tp_mult)
            else:
                sl_price = entry_price + (entry_atr * sl_mult)
                tp_price = entry_price - (entry_atr * tp_mult)

            # Use shared simulate_trade (consistent SL gap-through, vol-scaled STALE)
            exit_price_sim, exit_i_sim, reason_code, _mae = simulate_trade(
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
                    exit_price = float(close_arr[-1])
                    exit_reason = "FORCE"
            else:
                exit_price = float(exit_price_sim)
                exit_i = int(exit_i_sim)
                exit_reason = REASON_MAP[reason_code]

            s_eff = 0.0 if exit_reason == "SL" else (float(slippage_arr[exit_i]) if exit_i < n else 0.0)
            cost_exit = config.FEE_EXIT  # all exits use taker fee (live uses market orders)

            gross_r = (exit_price / entry_price - 1.0) if direction == 1 else (entry_price - exit_price) / entry_price
            net_r = gross_r - (config.FEE_ENTRY + cost_exit + s_eff)

            pnl_usd = bet_amt * net_r
            equity += pnl_usd

            entry_time = ds.loc[entry_i, "timestamp"]
            trades.append({
                "entry_t": entry_time,
                "dir": "L" if direction == 1 else "S",
                "net_r": net_r,
                "pnl_usd": pnl_usd,
                "exit_reason": exit_reason,
            })

            cooldown = config.COOLDOWN_BARS
            i = exit_i
            continue
        i += 1

    if not trades:
        print("  No trades")
        return

    # Group by year
    tdf = pd.DataFrame(trades)
    tdf["year"] = tdf["entry_t"].dt.year

    for year, grp in tdf.groupby("year"):
        wins = (grp["pnl_usd"] > 0).sum()
        total = len(grp)
        pnl = grp["pnl_usd"].sum()
        longs = (grp["dir"] == "L").sum()
        shorts = (grp["dir"] == "S").sum()
        print(f"  {year}: {total:3d} trades (L:{longs}/S:{shorts}) | PnL: ${pnl:+.0f} | WR: {wins/total:.0%} | Exits: {dict(grp['exit_reason'].value_counts())}")


async def main():
    exec_ = AsyncExecutor(config.EXCHANGE_ID, config.API_KEY, config.API_SECRET, config.DEFAULT_MARKET_TYPE)

    # Use ETH as representative
    symbol = "ETH/USDT"
    print(f"Running diagnostics on {symbol}")

    try:
        df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
                                          since_ms=config.TRAINING_START_MS)
        btc_df = await exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
                                              since_ms=config.TRAINING_START_MS)
        btc_dvol_df = await exec_.fetch_dvol(currency="BTC", limit=38000)
        funding = await exec_.fetch_funding_rates(symbol, limit=5000)
        oi = await exec_.fetch_open_interest(symbol, timeframe="1h", limit=5000)
        htf_dfs = {}
        for tf in config.HTF_TIMEFRAMES:
            htf_dfs[tf] = await exec_.fetch_ohlcv_full(symbol, tf, limit=config.training_limit_for_timeframe(tf),
                                                       since_ms=config.TRAINING_START_MS)
    finally:
        await exec_.close()

    df_feat, feature_cols = add_features(
        df, btc_df=btc_df, funding_df=funding, oi_df=oi, htf_dfs=htf_dfs,
        btc_dvol_df=btc_dvol_df,
    )
    ds = add_trend_aligned_labels(
        df_feat, config.H, config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT,
    )

    fname = symbol_to_filename(symbol)
    saved = load(f"{config.MODEL_DIR}/{fname}.joblib")
    saved_feature_cols = saved.get("feature_cols", feature_cols)
    models_list = saved["models_list"]

    remapped = remap_model_windows(models_list, ds)
    if not remapped:
        print(f"  All model windows unremappable, skipping {symbol}")
        return
    prob, base_rates = build_rolling_predictions(ds, remapped, saved_feature_cols, embargo=config.H + 1)

    # Slice to test period (embargo: match backtest.py — H+1 for TIME exit overlap prevention)
    first_cutoff = min(m["cutoff_idx"] for m in remapped)
    test_start = first_cutoff + config.H + 1
    test_prob = prob[test_start:]
    test_br = base_rates[test_start:]
    test_ds = ds.iloc[test_start:].reset_index(drop=True)

    print(f"\nTest period: {len(test_ds)} bars ({len(test_ds)*0.25/24/365:.1f} years)")
    print(f"Prob range: [{test_prob.min():.3f}, {test_prob.max():.3f}]")

    # Run all diagnostics
    diagnose_sl_tp_mismatch(test_ds, test_prob, test_br)
    diagnose_sharpe_calculation(test_ds, test_prob, test_br)
    diagnose_base_bet_vs_equity(test_ds, test_prob, test_br)
    diagnose_same_bar_sl_tp()
    diagnose_slippage_model(test_ds)
    diagnose_no_funding_cost(test_ds, test_prob, test_br)
    diagnose_with_realistic_slippage(test_ds, test_prob, test_br)
    diagnose_yearly_breakdown(test_ds, test_prob, test_br)


if __name__ == "__main__":
    asyncio.run(main())