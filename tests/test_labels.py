import os
import numpy as np
import pandas as pd
import pytest

from labels import add_trend_aligned_labels


def _make_ohlcv(n=500, start_price=100.0, atr_val=2.0, trend="flat"):
    """Generate synthetic OHLCV data with EMA-friendly structure."""
    np.random.seed(42)
    timestamps = pd.date_range("2024-01-01", periods=n, freq="15min")
    prices = np.full(n, start_price, dtype=float)

    if trend == "up":
        prices = start_price + np.cumsum(np.random.normal(0.05, 0.5, n))
    elif trend == "down":
        prices = start_price + np.cumsum(np.random.normal(-0.05, 0.5, n))
    else:
        prices = start_price + np.cumsum(np.random.normal(0, 0.5, n))

    prices = np.maximum(prices, 1.0)  # keep positive

    df = pd.DataFrame({
        "timestamp": timestamps,
        "open": prices,
        "high": prices + np.random.uniform(0, atr_val, n),
        "low": prices - np.random.uniform(0, atr_val, n),
        "close": prices + np.random.normal(0, 0.3, n),
        "volume": np.random.uniform(1000, 5000, n),
        "atr14": np.full(n, atr_val),
        "ema200": np.full(n, start_price),  # flat EMA for controlled tests
    })
    df["close"] = np.maximum(df["close"], 0.5)
    df["low"] = np.minimum(df["low"], df["close"])
    df["high"] = np.maximum(df["high"], df["close"])
    return df


def test_labels_output_shape():
    df = _make_ohlcv(500)
    H = 12
    result = add_trend_aligned_labels(df, H, 0.0005, 0.0005, 0.0002, 0.05, 2.0, 3.0)
    # Should have fewer rows than input (last H+1 rows dropped as NaN)
    assert len(result) < len(df)
    assert "y" in result.columns
    assert "trade_dir" in result.columns


def test_labels_binary():
    df = _make_ohlcv(500)
    result = add_trend_aligned_labels(df, 12, 0.0005, 0.0005, 0.05, 2.0, 3.0)
    assert set(result["y"].unique()).issubset({0, 1})


def test_labels_direction_uses_ema():
    """When price > EMA200, direction should be long (1). When below, short (-1)."""
    df = _make_ohlcv(500, start_price=100.0)
    # Set EMA well below price -> expect long trades
    df["ema200"] = 50.0
    result = add_trend_aligned_labels(df, 12, 0.0005, 0.0005, 0.05, 2.0, 3.0)
    # All directions should be 1 (long) since price >> EMA
    assert (result["trade_dir"] == 1).all()

    # Set EMA well above price -> expect short trades
    df["ema200"] = 200.0
    result = add_trend_aligned_labels(df, 12, 0.0005, 0.0005, 0.05, 2.0, 3.0)
    assert (result["trade_dir"] == -1).all()


def test_labels_no_nan_in_y():
    df = _make_ohlcv(500)
    result = add_trend_aligned_labels(df, 12, 0.0005, 0.0005, 0.05, 2.0, 3.0)
    assert result["y"].isna().sum() == 0


def test_labels_base_rate_reasonable():
    """Base rate should be between 10% and 90% for random data."""
    df = _make_ohlcv(1000)
    result = add_trend_aligned_labels(df, 12, 0.0005, 0.0005, 0.05, 2.0, 3.0)
    base_rate = result["y"].mean()
    assert 0.10 < base_rate < 0.90


def test_labels_wider_tp_means_fewer_wins():
    """Wider TP should generally produce fewer y=1 labels."""
    df = _make_ohlcv(2000)
    result_tight = add_trend_aligned_labels(df, 12, 0.0005, 0.0005, 0.05, 2.0, 2.0)
    result_wide = add_trend_aligned_labels(df, 12, 0.0005, 0.0005, 0.05, 2.0, 10.0)
    # Wider TP is harder to hit, so fewer wins expected
    assert result_wide["y"].mean() <= result_tight["y"].mean()


# ── Bug 8: SL exits should not double-count slippage ──

def test_sl_exit_no_double_slippage():
    """Bug 8: For SL exits, gap-through fill already models slippage.
    s_eff must be 0 for SL exits to avoid double-counting.
    Verify in labels.py, backtest.py, and backtest_portfolio.py."""
    files_to_check = ['labels.py', 'backtest.py', 'backtest_portfolio.py']

    for fname in files_to_check:
        fpath = os.path.join(os.path.dirname(__file__), '..', fname)
        with open(fpath) as f:
            src = f.read()

        # After fix: s_eff should be set to 0.0 for SL exits
        # Look for the s_eff assignment line and verify it handles SL
        lines = src.split('\n')
        found_s_eff = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith('s_eff') and '=' in stripped:
                if 'slippage_series' in stripped or 'slippage_arr' in stripped:
                    found_s_eff = True
                    # This is the s_eff assignment line — it must handle SL specially
                    # Check for '"SL"' (the exit reason string), not 'sl' which matches 'slippage'
                    assert '"SL"' in stripped or "'SL'" in stripped, (
                        f"Bug 8: {fname} line {i+1}: s_eff is applied uniformly "
                        f"to all exit types including SL. For SL exits, gap-through "
                        f"fill already models slippage — s_eff must be 0 for SL. "
                        f"Line: {stripped}"
                    )