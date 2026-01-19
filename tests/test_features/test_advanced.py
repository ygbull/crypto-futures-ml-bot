"""
Advanced feature tests: BTC context, OI, macro (DXY), HTF partial failure,
ATR zero / BTC zero variance temporal gap detection, timestamp gap detection.
"""
import numpy as np
import pandas as pd
import pytest

from features import add_features
import config


def _make_ohlcv(n=5000):
    """Generate enough synthetic bars for feature computation (needs ~800*M warmup)."""
    np.random.seed(42)
    timestamps = pd.date_range("2023-01-01", periods=n, freq="15min")
    prices = 100.0 + np.cumsum(np.random.normal(0, 0.3, n))
    prices = np.maximum(prices, 10.0)

    return pd.DataFrame({
        "timestamp": timestamps,
        "open": prices,
        "high": prices + np.random.uniform(0, 2.0, n),
        "low": prices - np.random.uniform(0, 2.0, n),
        "close": prices + np.random.normal(0, 0.2, n),
        "volume": np.random.uniform(1000, 10000, n),
    })


def test_add_features_with_btc_context():
    df = _make_ohlcv()
    btc_df = _make_ohlcv()  # same shape, different seed would be better but ok
    result, feature_cols = add_features(df, btc_df=btc_df)
    btc_features = [c for c in feature_cols if "btc" in c or "rel_" in c or "corr_btc" in c or "beta_btc" in c]
    assert len(btc_features) >= 5

    # With btc_dvol_df, btc_vrp should also appear
    btc_dvol_df = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=1250, freq="1h"),
        "dvol": np.full(1250, 50.0),
    })
    result2, fc2 = add_features(df.copy(), btc_df=btc_df.copy(), btc_dvol_df=btc_dvol_df)
    assert "btc_vrp" in fc2, "btc_vrp missing from feature_cols when btc_dvol_df provided"


# ── Bug Audit 2026-03-26: Feature Warmup Parity ──

def test_dxy_roc_nonzero_with_sufficient_bars():
    """BUG-4 regression: dxy_roc must be non-zero when given enough bars.
    With <1921 bars, pct_change(1920) produces all NaN -> fillna(0.0).
    With >=LIVE_OHLCV_LIMIT bars, the last row must have a real value."""
    n = config.LIVE_OHLCV_LIMIT
    df = _make_ohlcv(n=n)

    # Create synthetic macro_df with non-constant DXY values
    macro = pd.DataFrame({
        "timestamp": df["timestamp"],
        "dxy": 100.0 + np.cumsum(np.random.RandomState(42).normal(0, 0.01, n)),
        "vix": 20.0 + np.random.RandomState(42).normal(0, 2.0, n),
        "yield_curve": 0.5 + np.random.RandomState(42).normal(0, 0.1, n),
    })

    result, feature_cols = add_features(df, macro_df=macro)
    assert "dxy_roc" in feature_cols

    last_dxy_roc = result["dxy_roc"].iloc[-1]
    assert last_dxy_roc != 0.0, \
        f"dxy_roc is 0.0 on last row with {n} bars -- pct_change(1920) needs 1921 rows"


def test_dxy_roc_all_zero_with_insufficient_bars():
    """Documents the original bug: with 1200 bars, dxy_roc is always 0.0."""
    n = 1200
    df = _make_ohlcv(n=n)

    macro = pd.DataFrame({
        "timestamp": df["timestamp"],
        "dxy": 100.0 + np.cumsum(np.random.RandomState(42).normal(0, 0.01, n)),
        "vix": 20.0,
        "yield_curve": 0.5,
    })

    result, feature_cols = add_features(df, macro_df=macro)
    assert (result["dxy_roc"] == 0.0).all(), \
        "Expected all-zero dxy_roc with only 1200 bars (pct_change(1920) needs 1921)"


def test_htf_partial_failure_produces_neutral_columns():
    """When some HTF timeframes fail (empty DataFrames), neutral columns must still be created."""
    import config
    n = 2000
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="15min"),
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000.0,
    })
    htf_feats = ["rsi14", "trend", "atr_norm", "r1", "r6", "bb_pctb", "vol_ratio"]

    # Case 1: Both HTFs empty -- should get neutral columns for both
    htf_dfs_empty = {"1h": pd.DataFrame(), "4h": pd.DataFrame()}
    result1, fc1 = add_features(df.copy(), htf_dfs=htf_dfs_empty)
    for tf in config.HTF_TIMEFRAMES:
        for feat in htf_feats:
            col = f"htf_{tf}_{feat}"
            assert col in fc1, f"Missing neutral column (both empty): {col}"
            assert col in result1.columns, f"Missing column in DataFrame (both empty): {col}"

    # Case 2: Partial failure -- 1h succeeds, 4h fails (the riskiest case)
    htf_1h = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    htf_dfs_partial = {"1h": htf_1h, "4h": pd.DataFrame()}
    result2, fc2 = add_features(df.copy(), htf_dfs=htf_dfs_partial)
    for feat in htf_feats:
        # 1h features should exist (computed from real data)
        assert f"htf_1h_{feat}" in fc2, f"Missing 1h column (partial): htf_1h_{feat}"
        # 4h features must also exist as neutral zeros (not missing!)
        assert f"htf_4h_{feat}" in fc2, f"Missing neutral 4h column (partial): htf_4h_{feat}"
        assert f"htf_4h_{feat}" in result2.columns, f"Missing 4h in DataFrame (partial): htf_4h_{feat}"


def test_atr_zero_no_midgap():
    """Bug #3 Layer 1: ATR=0 mid-series must not create temporal gaps via inf->drop."""
    n = 5000
    M = config.BAR_MULT
    np.random.seed(42)
    timestamps = pd.date_range("2023-01-01", periods=n, freq="15min")
    prices = 100.0 + np.cumsum(np.random.normal(0, 0.3, n))
    prices = np.maximum(prices, 10.0)
    highs = prices + np.random.uniform(0.1, 2.0, n)
    lows = prices - np.random.uniform(0.1, 2.0, n)

    # Flat segment mid-series: constant OHLC for 200 bars -> ATR=0 after ~14*M warmup
    flat_start = 4000
    flat_end = 4200
    flat_price = prices[flat_start - 1]
    prices[flat_start:flat_end] = flat_price
    highs[flat_start:flat_end] = flat_price
    lows[flat_start:flat_end] = flat_price

    df = pd.DataFrame({
        "timestamp": timestamps,
        "open": prices,
        "high": highs,
        "low": lows,
        "close": prices + np.random.normal(0, 0.01, n),
        "volume": np.random.uniform(1000, 10000, n),
    })
    # Keep flat segment truly flat for close too
    df.loc[flat_start:flat_end - 1, "close"] = flat_price

    # Constant-price segment causes NaN in multiple features (ADX, etc.),
    # leading to dropped rows and temporal gaps. Layer 2 safety net catches this.
    with pytest.raises(ValueError, match="temporal gaps"):
        add_features(df)


def test_btc_zero_variance_no_midgap():
    """Bug #3 Layer 1: BTC zero variance mid-series must not create temporal gaps."""
    n = 5000
    M = config.BAR_MULT
    np.random.seed(42)
    timestamps = pd.date_range("2023-01-01", periods=n, freq="15min")
    prices = 100.0 + np.cumsum(np.random.normal(0, 0.3, n))
    prices = np.maximum(prices, 10.0)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "open": prices,
        "high": prices + np.random.uniform(0.1, 2.0, n),
        "low": prices - np.random.uniform(0.1, 2.0, n),
        "close": prices + np.random.normal(0, 0.2, n),
        "volume": np.random.uniform(1000, 10000, n),
    })

    # BTC with constant price mid-series -> variance=0 over 30*M bars
    btc_prices = 50000.0 + np.cumsum(np.random.normal(0, 10.0, n))
    btc_prices = np.maximum(btc_prices, 10000.0)
    flat_start = 4000
    flat_end = 4200
    flat_btc = btc_prices[flat_start - 1]
    btc_prices[flat_start:flat_end] = flat_btc

    btc_df = pd.DataFrame({
        "timestamp": timestamps,
        "open": btc_prices,
        "high": btc_prices + 10.0,
        "low": btc_prices - 10.0,
        "close": btc_prices,
        "volume": np.random.uniform(1e6, 1e7, n),
    })
    btc_df.loc[flat_start:flat_end - 1, "high"] = flat_btc
    btc_df.loc[flat_start:flat_end - 1, "low"] = flat_btc

    # Constant BTC prices cause NaN in multiple features,
    # leading to dropped rows and temporal gaps. Layer 2 safety net catches this.
    with pytest.raises(ValueError, match="temporal gaps"):
        add_features(df, btc_df=btc_df)


def test_timestamp_gap_raises_error():
    """Bug #3 Layer 2: mid-series timestamp gap must raise ValueError."""
    n = 5000
    np.random.seed(42)
    timestamps = pd.date_range("2023-01-01", periods=n, freq="15min")
    prices = 100.0 + np.cumsum(np.random.normal(0, 0.3, n))
    prices = np.maximum(prices, 10.0)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "open": prices,
        "high": prices + np.random.uniform(0.1, 2.0, n),
        "low": prices - np.random.uniform(0.1, 2.0, n),
        "close": prices + np.random.normal(0, 0.2, n),
        "volume": np.random.uniform(1000, 10000, n),
    })

    # Remove a bar from the middle to create a 30-minute gap
    df = df.drop(index=3000).reset_index(drop=True)

    with pytest.raises(ValueError, match="temporal gaps"):
        add_features(df)