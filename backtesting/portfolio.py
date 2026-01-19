"""
Portfolio-level backtest simulation and CLI entry point.
Walks through pre-computed candidates chronologically with shared equity,
applying position sizing, risk management, and portfolio constraints.
"""
import json
import os
from bisect import bisect_right
from collections import deque
import numpy as np
import pandas as pd
from joblib import load

import config
from backtest import build_rolling_predictions
from risk import compute_kelly_fraction, compute_vol_scale, compute_dd_scale
from utils import symbol_to_filename
from backtesting.candidates import precompute_candidates

# --- Portfolio config ---
MAX_CONCURRENT = config.MAX_CONCURRENT
EQUITY_PER_TRADE = 0.08       # 8% of equity per trade
MAX_EQUITY_PER_TRADE = 0.15   # cap at 15% even with scaling
FRAC_PER_TRADE = 0.02         # 2% of equity (flat fractional, no edge scaling)

MAX_PER_BUCKET = config.MAX_PER_BUCKET
get_bucket = config.get_bucket


def _bar_mtm_at(bar_mtm_keys, bar_mtm, ts):
    """Lookup unrealized return at the most recent bar at or before *ts*.

    bar_mtm_keys: sorted list of bar timestamps for this position.
    bar_mtm: dict {bar_ts: unrealized_net_return}.
    ts: current signal timestamp.

    Returns 0.0 if no bar exists at or before *ts*.
    """
    if not bar_mtm_keys:
        return 0.0
    idx = bisect_right(bar_mtm_keys, ts) - 1
    if idx >= 0:
        return bar_mtm[bar_mtm_keys[idx]]
    return 0.0


def _settle_exits(active, equity, completed, cooldown_until,
                   recent_trade_returns, bar_minutes, up_to_ts):
    """Settle positions whose exit_time <= up_to_ts.
    Mutates completed, cooldown_until, recent_trade_returns in place.
    Returns (still_active, updated_equity)."""
    still = []
    for pos in active:
        if pd.Timestamp(up_to_ts) >= pd.Timestamp(pos["exit_time"]):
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
            cooldown_until[pos["symbol"]] = pd.Timestamp(pos["exit_time"]) + pd.Timedelta(
                minutes=config.COOLDOWN_BARS * bar_minutes
            )
            recent_trade_returns.append(pos["net_r"])
        else:
            still.append(pos)
    return still, equity


def _load_corr_matrix():
    """Load pre-computed correlation matrix for dynamic correlation guard."""
    path = f"{config.PREPARED_DIR}/correlation_matrix.parquet"
    if os.path.exists(path):
        return pd.read_parquet(path)
    return None


def _check_dynamic_corr(symbol, active, corr_df, ts):
    """Return True if entry is allowed (avg |corr| with open positions <= threshold).
    Falls back to allowing entry if no correlation data is available."""
    if corr_df is None or corr_df.empty or not active:
        return True
    active_symbols = [a["symbol"] for a in active]
    # Ensure tz-compatible comparison (corr_df may have UTC timestamps)
    ts_cmp = pd.Timestamp(ts)
    if corr_df["timestamp"].dt.tz is not None and ts_cmp.tz is None:
        ts_cmp = ts_cmp.tz_localize("UTC")
    recent = corr_df[corr_df["timestamp"] <= ts_cmp]
    if recent.empty:
        return True
    latest_ts = recent["timestamp"].max()
    latest = recent[recent["timestamp"] == latest_ts]
    corrs = []
    for active_sym in active_symbols:
        pair = latest[
            ((latest["symbol_a"] == symbol) & (latest["symbol_b"] == active_sym)) |
            ((latest["symbol_a"] == active_sym) & (latest["symbol_b"] == symbol))
        ]
        if not pair.empty:
            c = abs(float(pair.iloc[0]["correlation"]))
            if np.isfinite(c):
                corrs.append(c)
    if not corrs:
        return True
    return np.mean(corrs) <= config.CORR_ENTRY_THRESHOLD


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

    # Dynamic correlation guard
    corr_df = _load_corr_matrix()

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

        # ── Close out all COMPLETE days since last, then settle within current day ──
        if last_equity_date is not None and current_day > last_equity_date:
            close_day = last_equity_date
            while close_day < current_day:
                eod = close_day + pd.Timedelta(hours=23, minutes=59, seconds=59,
                                               microseconds=999999)
                active, equity = _settle_exits(active, equity, completed,
                    cooldown_until, recent_trade_returns, bar_minutes, eod)
                _eod_dt64 = np.datetime64(eod)
                _unrealized = sum(
                    pos["bet_amt"] * _bar_mtm_at(pos["_bar_mtm_keys"], pos["bar_mtm"], _eod_dt64)
                    for pos in active
                ) if active else 0.0
                _mtm_eq = equity + _unrealized
                if prev_day_equity > 0:
                    daily_portfolio_returns.append(
                        (_mtm_eq - prev_day_equity) / prev_day_equity)
                prev_day_equity = _mtm_eq
                close_day += pd.Timedelta(days=1)
            last_equity_date = current_day
        elif last_equity_date is None:
            prev_day_equity = equity
            last_equity_date = current_day

        # Settle exits up to this candidate's exact timestamp (within current day)
        active, equity = _settle_exits(active, equity, completed,
            cooldown_until, recent_trade_returns, bar_minutes, ts)

        # --- MTM peak update (AFTER all exits processed, active list complete) ---
        if active:
            _unrealized_for_peak = sum(
                pos["bet_amt"] * _bar_mtm_at(
                    pos["_bar_mtm_keys"], pos["bar_mtm"], ts)
                for pos in active
            )
            peak_equity = max(peak_equity, equity + _unrealized_for_peak)
        else:
            peak_equity = max(peak_equity, equity)

        # --- Mark-to-market equity ---
        if active:
            unrealised_current = sum(
                pos["bet_amt"] * _bar_mtm_at(
                    pos["_bar_mtm_keys"], pos["bar_mtm"], ts)
                for pos in active
            )
            mtm_equity = equity + unrealised_current
            # MTM worst tracking (uses MAE for worst-case intraday)
            unrealised_worst = sum(pos["bet_amt"] * pos["mae"] for pos in active)
            mtm_worst_equity = equity + unrealised_worst
            if peak_equity > 0:
                mtm_dd = (mtm_worst_equity - peak_equity) / peak_equity
                mtm_worst = min(mtm_worst, mtm_dd)
        else:
            mtm_equity = equity

        # Update peak from current MTM (captures intra-bar peaks)
        peak_equity = max(peak_equity, mtm_equity)

        # --- Gradual drawdown scaling (using MTM equity and MTM peak) ---
        dd_scale = compute_dd_scale(mtm_equity, peak_equity)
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

        # Dynamic correlation guard
        if not _check_dynamic_corr(symbol, active, corr_df, ts):
            continue

        # --- Position sizing (uses MTM equity) ---
        if sizing == "kelly":
            kelly_frac = compute_kelly_fraction(list(recent_trade_returns))
            bet_amt = mtm_equity * kelly_frac
        elif sizing == "compounding":
            raw_frac = EQUITY_PER_TRADE * cand["edge"] * config.POSITION_SIZE_SCALE
            frac = max(0.01, min(raw_frac, MAX_EQUITY_PER_TRADE))
            bet_amt = mtm_equity * frac
        elif sizing == "fractional":
            bet_amt = mtm_equity * FRAC_PER_TRADE
        else:  # "fixed"
            scale = max(0.1, min(cand["edge"] * config.POSITION_SIZE_SCALE,
                                 config.MAX_POSITION_SCALE))
            bet_amt = min(config.BASE_BET * scale, mtm_equity)

        # Apply vol targeting and drawdown scaling
        vol_scale = compute_vol_scale(daily_portfolio_returns)
        bet_amt *= vol_scale * dd_scale

        if bet_amt < 10.0:
            continue

        _bar_mtm = cand.get("bar_mtm", {})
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
            "bar_mtm": _bar_mtm,
            "_bar_mtm_keys": sorted(_bar_mtm.keys()),
        })

    # ── Close out the final day ──
    if last_equity_date is not None:
        eod = last_equity_date + pd.Timedelta(hours=23, minutes=59, seconds=59,
                                               microseconds=999999)
        active, equity = _settle_exits(active, equity, completed,
            cooldown_until, recent_trade_returns, bar_minutes, eod)
        _eod_dt64 = np.datetime64(eod)
        _unrealized = sum(
            pos["bet_amt"] * _bar_mtm_at(pos["_bar_mtm_keys"], pos["bar_mtm"], _eod_dt64)
            for pos in active
        ) if active else 0.0
        _mtm_eq = equity + _unrealized
        if prev_day_equity > 0:
            daily_portfolio_returns.append(
                (_mtm_eq - prev_day_equity) / prev_day_equity)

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
                "win_rate": 0.0, "_daily_portfolio_returns": list(daily_portfolio_returns)}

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
        "_daily_portfolio_returns": list(daily_portfolio_returns),
    }

