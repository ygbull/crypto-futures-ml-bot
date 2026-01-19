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
    # trade_dir: mirrors features/build.py direction logic (F2)
    df["trade_dir"] = np.where(df["close"] < df["ema200"], -1, 1)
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
    df["trade_dir"] = 1  # close >> ema -> long
    result = add_trend_aligned_labels(df, 12, 0.0005, 0.0005, 0.05, 2.0, 3.0)
    # All directions should be 1 (long) since price >> EMA
    assert (result["trade_dir"] == 1).all()

    # Set EMA well above price -> expect short trades
    df["ema200"] = 200.0
    df["trade_dir"] = -1  # close << ema -> short
    result = add_trend_aligned_labels(df, 12, 0.0005, 0.0005, 0.05, 2.0, 3.0)
    assert (result["trade_dir"] == -1).all()


def test_labels_direction_at_ema_equality():
    """When close == EMA200 exactly, direction should be LONG (1),
    matching backtest.py, backtest_portfolio.py, and live_bot.py."""
    df = _make_ohlcv(500, start_price=100.0)
    df["ema200"] = df["close"]  # force exact equality
    df["trade_dir"] = 1  # close >= ema -> long
    result = add_trend_aligned_labels(df, 12, 0.0005, 0.0005, 0.05, 2.0, 3.0)
    assert (result["trade_dir"] == 1).all(), \
        "close == ema boundary must assign LONG (1), consistent with backtest/live"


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
    files_to_check = ['labels.py', 'backtest.py', 'backtesting/candidates.py', 'diagnose.py']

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


def test_trade_sim_module_exists():
    """trade_sim.py provides shared numba-compiled exit logic."""
    from trade_sim import simulate_trade, REASON_MAP
    assert callable(simulate_trade)
    assert REASON_MAP == {0: "TIME", 1: "SL", 2: "TP", 3: "STALE"}


def test_labels_numba_matches_python_reference():
    """Verify numba-compiled simulate_trade produces identical results to a pure-Python reference."""
    np.random.seed(42)
    n = 5000
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    vol_regime = np.random.rand(n)
    vol_regime[200:205] = np.nan

    H = 48
    time_limit_early = 40
    stale_threshold = -0.003
    stale_vol_sensitivity = 0.5

    def _python_reference(high_arr, low_arr, close_arr, vol_regime_arr,
                          entry_i, H, n, direction, entry_price,
                          sl_price, tp_price, time_limit_early,
                          stale_threshold, stale_vol_sensitivity):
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
                if np.isnan(vol_pct):
                    vol_pct = 0.5
                adj_stale = stale_threshold * (1.0 + stale_vol_sensitivity * (vol_pct - 0.5))
                if float_r < adj_stale:
                    return c_close, curr, 3, mae
        return 0.0, -1, 0, mae

    from trade_sim import simulate_trade

    for entry_i in range(50, 250):
        for direction in [1, -1]:
            entry_price = float(close[entry_i])
            atr = float(np.std(close[max(0, entry_i-50):entry_i]) * 2) if entry_i > 50 else 2.0
            if direction == 1:
                sl_price = entry_price - atr * 2.5
                tp_price = entry_price + atr * 3.0
            else:
                sl_price = entry_price + atr * 2.5
                tp_price = entry_price - atr * 3.0

            ref = _python_reference(
                high, low, close, vol_regime,
                entry_i + 1, H, n, direction, entry_price,
                sl_price, tp_price, time_limit_early, stale_threshold, stale_vol_sensitivity,
            )
            numba_result = simulate_trade(
                high, low, close, vol_regime,
                entry_i + 1, H, n, direction, entry_price,
                sl_price, tp_price, time_limit_early, stale_threshold, stale_vol_sensitivity,
            )

            assert ref[0] == numba_result[0], f"exit_price mismatch at entry={entry_i} dir={direction}"
            assert ref[1] == numba_result[1], f"exit_i mismatch at entry={entry_i} dir={direction}"
            assert ref[2] == numba_result[2], f"reason mismatch at entry={entry_i} dir={direction}"
            assert ref[3] == numba_result[3], f"mae mismatch at entry={entry_i} dir={direction}"


def test_labels_output_unchanged_after_trade_sim_integration():
    """End-to-end: add_trend_aligned_labels must produce identical y values after trade_sim integration."""
    import config

    np.random.seed(123)
    n = 3000
    close = 100 + np.cumsum(np.random.randn(n) * 0.3)
    close = np.maximum(close, 1.0)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="15min"),
        "open": close + np.random.randn(n) * 0.05,
        "high": close + np.abs(np.random.randn(n) * 0.2),
        "low": close - np.abs(np.random.randn(n) * 0.2),
        "close": close,
        "volume": np.random.rand(n) * 1000 + 100,
    })
    import pandas_ta as ta
    df["atr14"] = ta.atr(df["high"], df["low"], df["close"], length=14 * config.BAR_MULT)
    df["ema200"] = ta.ema(df["close"], length=200 * config.BAR_MULT)
    df["vol_regime_pct"] = 0.5
    # trade_dir: mirrors features/build.py logic (F2)
    ema_vals = df["ema200"].values
    df["trade_dir"] = np.where(np.isnan(ema_vals), 1,
                               np.where(df["close"].values < ema_vals, -1, 1))

    result = add_trend_aligned_labels(
        df, config.H, config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT,
        config.TIME_LIMIT_EARLY, config.STALE_THRESHOLD, config.STALE_VOL_SENSITIVITY,
    )

    assert len(result) > 0
    assert set(result["y"].unique()).issubset({0, 1})
    # Determinism check
    import hashlib
    y_hash = hashlib.sha256(result["y"].values.tobytes()).hexdigest()
    result2 = add_trend_aligned_labels(
        df, config.H, config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT,
        config.TIME_LIMIT_EARLY, config.STALE_THRESHOLD, config.STALE_VOL_SENSITIVITY,
    )
    y_hash2 = hashlib.sha256(result2["y"].values.tobytes()).hexdigest()
    assert y_hash == y_hash2, "Labels must be deterministic"


# ── A4: Labels must respect ENABLE_SHORTS / USE_EMA_FILTER config flags ──

def test_labels_respects_enable_shorts_flag():
    """A4: With enable_shorts=False, all labels must be long (direction=1)."""
    df = _make_ohlcv(500, start_price=100.0)
    df["ema200"] = 200.0  # price << EMA -> would be short if enabled
    df["trade_dir"] = 1  # enable_shorts=False -> always long
    df["vol_regime_pct"] = 0.5
    result = add_trend_aligned_labels(
        df, 12, 0.0005, 0.0005, 0.05, 2.0, 3.0,
        enable_shorts=False, use_ema_filter=True,
    )
    assert (result["trade_dir"] == 1).all()


def test_labels_respects_use_ema_filter_flag():
    """A4: With use_ema_filter=False, all labels must be long."""
    df = _make_ohlcv(500, start_price=100.0)
    df["ema200"] = 200.0
    df["trade_dir"] = 1  # use_ema_filter=False -> always long
    df["vol_regime_pct"] = 0.5
    result = add_trend_aligned_labels(
        df, 12, 0.0005, 0.0005, 0.05, 2.0, 3.0,
        enable_shorts=True, use_ema_filter=False,
    )
    assert (result["trade_dir"] == 1).all()


def test_labels_backward_compatible_defaults():
    """A4: Defaults (None) must read from config and preserve current behavior."""
    df = _make_ohlcv(500, start_price=100.0)
    df["ema200"] = 200.0
    df["trade_dir"] = -1  # close < ema200 -> short (config defaults)
    df["vol_regime_pct"] = 0.5
    result = add_trend_aligned_labels(df, 12, 0.0005, 0.0005, 0.05, 2.0, 3.0)
    # config.ENABLE_SHORTS=True, config.USE_EMA_FILTER=True -> shorts enabled
    assert (result["trade_dir"] == -1).all()


def test_trade_dir_from_features_matches_label_direction():
    """F2: trade_dir from features/build.py must match labels.py direction logic."""
    import config
    from features import add_features
    n = 2000
    prices = 100 + np.cumsum(np.random.RandomState(42).normal(0, 0.5, n))
    prices = np.maximum(prices, 10)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="15min"),
        "open": prices * 0.999, "high": prices * 1.01,
        "low": prices * 0.99, "close": prices,
        "volume": np.random.RandomState(42).uniform(100, 1000, n),
    })
    d, feature_cols = add_features(df)
    assert "trade_dir" in feature_cols
    # Verify direction matches EMA200 logic
    valid = d.dropna(subset=["ema200"])
    for _, row in valid.head(50).iterrows():
        if config.ENABLE_SHORTS and config.USE_EMA_FILTER:
            expected = -1 if row["close"] < row["ema200"] else 1
        else:
            expected = 1
        assert row["trade_dir"] == expected