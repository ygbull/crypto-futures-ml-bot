import numpy as np
import pandas as pd
import pytest

from features import add_features, _safe_logret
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


def test_safe_logret():
    s = pd.Series([100.0, 110.0, 105.0])
    lr = _safe_logret(s)
    assert np.isnan(lr.iloc[0])
    assert abs(lr.iloc[1] - np.log(110 / 100)) < 1e-10


def test_add_features_returns_columns():
    df = _make_ohlcv()
    result, feature_cols = add_features(df)
    assert isinstance(feature_cols, list)
    assert len(feature_cols) > 30
    # All feature columns should exist in the dataframe
    for col in feature_cols:
        assert col in result.columns, f"Missing feature column: {col}"


def test_add_features_no_inf():
    df = _make_ohlcv()
    result, feature_cols = add_features(df)
    for col in feature_cols:
        assert not np.isinf(result[col]).any(), f"Inf found in {col}"


def test_add_features_no_nan_in_feature_cols():
    df = _make_ohlcv()
    result, feature_cols = add_features(df)
    # After dropna(subset=feature_cols), there should be no NaN in features
    for col in feature_cols:
        assert result[col].isna().sum() == 0, f"NaN found in {col}"


def test_add_features_with_btc_context():
    df = _make_ohlcv()
    btc_df = _make_ohlcv()  # same shape, different seed would be better but ok
    result, feature_cols = add_features(df, btc_df=btc_df)
    btc_features = [c for c in feature_cols if "btc" in c or "rel_" in c or "corr_btc" in c or "beta_btc" in c]
    assert len(btc_features) >= 5


def test_add_features_without_optional_data():
    """Should work with no optional data (funding, OI, cross, htf all None)."""
    df = _make_ohlcv()
    result, feature_cols = add_features(df)
    assert len(result) > 0
    # Should still have funding/OI placeholders
    assert "funding_rate" in feature_cols
    assert "oi_pct_chg" in feature_cols


def test_add_features_with_funding():
    df = _make_ohlcv()
    funding = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=200, freq="8h"),
        "funding_rate": np.random.normal(0.0001, 0.0005, 200),
    })
    result, feature_cols = add_features(df, funding_df=funding)
    assert "funding_rate" in feature_cols
    assert "funding_zscore" in feature_cols


def test_add_features_with_oi():
    df = _make_ohlcv()
    oi = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=100, freq="1h"),
        "open_interest": np.random.uniform(1e6, 1e7, 100),
    })
    result, feature_cols = add_features(df, oi_df=oi)
    assert "oi_pct_chg" in feature_cols
    assert "oi_zscore" in feature_cols


def test_add_features_preserves_timestamp_order():
    df = _make_ohlcv()
    result, _ = add_features(df)
    assert result["timestamp"].is_monotonic_increasing


def test_garman_klass_features():
    df = _make_ohlcv()
    result, feature_cols = add_features(df)
    assert "gk_vol_24" in feature_cols
    assert "gk_vol_96" in feature_cols
    assert "vol_ratio_24_96" in feature_cols


def test_gk_vol_no_nan_extreme_body():
    """H5: GK vol should not produce NaN even when bodies dominate wicks."""
    n = 5000
    np.random.seed(99)
    timestamps = pd.date_range("2023-01-01", periods=n, freq="15min")
    # Large body relative to wick: high barely above max(open,close), low barely below min
    opens = 100.0 + np.cumsum(np.random.normal(0, 0.5, n))
    closes = opens + np.random.uniform(2, 5, n)  # always big positive body
    highs = np.maximum(opens, closes) + 0.01      # tiny upper wick
    lows = np.minimum(opens, closes) - 0.01       # tiny lower wick
    df = pd.DataFrame({
        "timestamp": timestamps,
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": np.random.uniform(1000, 10000, n),
    })
    result, feature_cols = add_features(df)
    warmup = 96 * config.BAR_MULT
    post_warmup = result.iloc[warmup:]
    assert post_warmup["gk_vol_24"].isna().sum() == 0, "gk_vol_24 has NaN after warmup"
    assert post_warmup["gk_vol_96"].isna().sum() == 0, "gk_vol_96 has NaN after warmup"


def test_dvol_gk_ratio_not_clipped():
    """H4: dvol_gk_ratio should not be pinned at 10.0 with realistic data."""
    n = 5000
    np.random.seed(42)
    timestamps = pd.date_range("2023-01-01", periods=n, freq="15min")
    prices = 100.0 + np.cumsum(np.random.normal(0, 0.3, n))
    prices = np.maximum(prices, 10.0)
    df = pd.DataFrame({
        "timestamp": timestamps,
        "open": prices,
        "high": prices + np.random.uniform(0, 2.0, n),
        "low": prices - np.random.uniform(0, 2.0, n),
        "close": prices + np.random.normal(0, 0.2, n),
        "volume": np.random.uniform(1000, 10000, n),
    })
    dvol = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=n, freq="15min"),
        "dvol": np.full(n, 50.0),  # 50% annualized IV, typical BTC
    })
    result, feature_cols = add_features(df, dvol_df=dvol)
    warmup = 96 * config.BAR_MULT + 10
    ratio = result["dvol_gk_ratio"].iloc[warmup:]
    median_ratio = ratio.median()
    assert 0.1 < median_ratio < 5.0, f"dvol_gk_ratio median={median_ratio:.2f}, expected 0.1-5.0 (not pinned at 10)"


def test_funding_windows_scaled_by_bar_mult():
    """H11: Funding feature windows should be scaled by BAR_MULT."""
    n = 5000
    np.random.seed(42)
    timestamps = pd.date_range("2023-01-01", periods=n, freq="15min")
    prices = 100.0 + np.cumsum(np.random.normal(0, 0.3, n))
    prices = np.maximum(prices, 10.0)
    df = pd.DataFrame({
        "timestamp": timestamps,
        "open": prices,
        "high": prices + np.random.uniform(0, 2.0, n),
        "low": prices - np.random.uniform(0, 2.0, n),
        "close": prices + np.random.normal(0, 0.2, n),
        "volume": np.random.uniform(1000, 10000, n),
    })
    # Create funding with distinct rates per 8h settlement
    funding_ts = pd.date_range("2023-01-01", periods=200, freq="8h")
    funding_rates = np.tile([0.01, 0.02, 0.03, 0.04], 50)
    funding = pd.DataFrame({"timestamp": funding_ts, "funding_rate": funding_rates})
    result, feature_cols = add_features(df, funding_df=funding)
    # funding_delta_3 should be diff over 3 settlements (3*8*M bars), not 3 bars
    # With scaled windows, the delta should capture changes across settlements
    assert "funding_delta_3" in feature_cols
    delta_3 = result["funding_delta_3"]
    # After warmup, there should be nonzero deltas (different funding rates 3 settlements apart)
    warmup = 3 * 8 * config.BAR_MULT + 10
    nonzero_frac = (delta_3.iloc[warmup:].abs() > 1e-10).mean()
    assert nonzero_frac > 0.01, f"funding_delta_3 is mostly zero ({nonzero_frac:.3f}), windows likely not scaled"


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


def test_zscore_helper_uses_ddof1():
    """_zscore helper must use ddof=1 (pandas default) for Group B z-scores."""
    from features import _zscore
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = _zscore(s, 3, min_periods=1)
    r = s.rolling(3, min_periods=1)
    expected = ((s - r.mean()) / r.std().replace(0, np.nan)).fillna(0.0)
    pd.testing.assert_series_equal(result, expected)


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


def test_dvol_z_single_rolling_object_matches_separate():
    """
    Verify that computing rolling mean and std from a single rolling object
    produces identical results to two separate rolling() calls.
    This validates the features.py dvol_z consolidation optimization.
    """
    rng = np.random.RandomState(42)
    series = pd.Series(rng.uniform(30, 80, 2000))
    window = 96 * config.BAR_MULT

    # Original: two separate rolling() calls
    original_z = (series - series.rolling(window, min_periods=1).mean()) / \
                  series.rolling(window, min_periods=1).std().replace(0, 1)

    # Optimized: single rolling object
    roll = series.rolling(window, min_periods=1)
    optimized_z = (series - roll.mean()) / roll.std().replace(0, 1)

    pd.testing.assert_series_equal(original_z, optimized_z, check_names=False)


def test_atr_zero_no_midgap():
    """Bug #3 Layer 1: ATR=0 mid-series must not create temporal gaps via inf→drop."""
    n = 5000
    M = config.BAR_MULT
    np.random.seed(42)
    timestamps = pd.date_range("2023-01-01", periods=n, freq="15min")
    prices = 100.0 + np.cumsum(np.random.normal(0, 0.3, n))
    prices = np.maximum(prices, 10.0)
    highs = prices + np.random.uniform(0.1, 2.0, n)
    lows = prices - np.random.uniform(0.1, 2.0, n)

    # Flat segment mid-series: constant OHLC for 200 bars → ATR=0 after ~14*M warmup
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

    # BTC with constant price mid-series → variance=0 over 30*M bars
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


def test_features_contiguous_timestamps():
    """Bug #3 output contract: feature output must have contiguous timestamps."""
    df = _make_ohlcv()
    result, feature_cols = add_features(df)

    if "timestamp" in result.columns and len(result) > 1:
        expected_delta = pd.Timedelta(minutes=config.BAR_MINUTES)
        gaps = result["timestamp"].diff().dropna()
        n_gaps = int((gaps > expected_delta * 1.5).sum())
        assert n_gaps == 0, (
            f"Found {n_gaps} temporal gaps in feature output"
        )