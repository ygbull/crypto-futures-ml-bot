"""Shared risk management: Kelly sizing, volatility targeting, drawdown scaling.

Used by both live_bot.py and backtest_portfolio.py to ensure parity.
"""
import numpy as np
import config


def compute_kelly_fraction(recent_returns):
    """Half-Kelly sizing from rolling trade outcomes. Returns bet fraction of equity."""
    if len(recent_returns) < config.KELLY_LOOKBACK:
        return 0.02  # cold start: flat 2% until enough history

    wins = [r for r in recent_returns if r > 0]
    losses = [r for r in recent_returns if r <= 0]

    if not wins or not losses:
        return config.KELLY_MIN_FRAC

    p = len(wins) / len(recent_returns)
    avg_win = np.mean(wins)
    avg_loss = abs(np.mean(losses))

    if avg_loss == 0:
        return config.KELLY_MIN_FRAC

    b = avg_win / avg_loss  # payoff ratio
    kelly_f = (p * b - (1.0 - p)) / b  # full Kelly
    half_kelly = kelly_f / 2.0

    return max(config.KELLY_MIN_FRAC, min(half_kelly, config.KELLY_MAX_FRAC))


def compute_vol_scale(daily_returns):
    """Scale factor to target constant annualized volatility."""
    if len(daily_returns) < 10:
        return 1.0

    rets = np.array(list(daily_returns)[-config.VOL_LOOKBACK_DAYS:])
    realized_vol = float(np.std(rets, ddof=1) * np.sqrt(252))

    if realized_vol <= 0 or np.isnan(realized_vol):
        return 1.0

    scale = config.TARGET_VOL / realized_vol
    return max(config.VOL_SCALE_MIN, min(scale, config.VOL_SCALE_MAX))


def compute_dd_scale(equity, peak_equity):
    """Gradual drawdown scaling. Returns multiplier [0.0, 1.0].

    1.0 at 0% DD, linear 1.0 → 0.25 from DD_REDUCE_START to DD_REDUCE_FULL,
    linear 0.25 → 0.0 from DD_REDUCE_FULL to DD_HALT, 0.0 below DD_HALT.
    """
    if peak_equity <= 0:
        return 1.0

    dd = (equity - peak_equity) / peak_equity

    if dd >= 0:
        return 1.0
    elif dd > config.DD_REDUCE_START:
        return 1.0
    elif dd > config.DD_REDUCE_FULL:
        span = config.DD_REDUCE_FULL - config.DD_REDUCE_START
        frac = (dd - config.DD_REDUCE_START) / span
        return 1.0 - 0.75 * frac
    elif dd > config.DD_HALT:
        span = config.DD_HALT - config.DD_REDUCE_FULL
        frac = (dd - config.DD_REDUCE_FULL) / span
        return 0.25 * (1.0 - frac)
    else:
        return 0.0