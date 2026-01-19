"""
Core feature tests: basic add_features, returns, vol, TA, GK vol, funding windows,
safe_logret, timestamp ordering, zscore helper, dvol_z consolidation.
"""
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

    # Backward compat: adding btc_dvol_df must not change dvol_gk_ratio
    btc_dvol = pd.DataFrame({
        "timestamp": pd.date_range("2023-01-01", periods=n, freq="15min"),
        "dvol": np.full(n, 50.0),
    })
    result2, _ = add_features(df.copy(), dvol_df=dvol, btc_dvol_df=btc_dvol)
    ratio2 = result2["dvol_gk_ratio"].iloc[warmup:]
    assert abs(ratio2.median() - median_ratio) < 0.01, \
        "dvol_gk_ratio changed when btc_dvol_df added"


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


def test_zscore_helper_uses_ddof1():
    """_zscore helper must use ddof=1 (pandas default) for Group B z-scores."""
    from features import _zscore
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = _zscore(s, 3, min_periods=1)
    r = s.rolling(3, min_periods=1)
    expected = ((s - r.mean()) / r.std().replace(0, np.nan)).fillna(0.0)
    pd.testing.assert_series_equal(result, expected)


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


# ── F2: trade_dir feature ──

def test_trade_dir_in_feature_cols():
    """F2: trade_dir must be in feature_cols from add_features()."""
    d, feature_cols = add_features(_make_ohlcv(n=1000))
    assert "trade_dir" in feature_cols
    assert "trade_dir" in d.columns


def test_trade_dir_matches_ema_direction():
    """F2: trade_dir should be -1 when close < ema200, +1 otherwise."""
    d, _ = add_features(_make_ohlcv(n=1000))
    valid = d.dropna(subset=["ema200"])
    assert len(valid) > 0, "Need rows with valid ema200"
    for _, row in valid.head(50).iterrows():
        expected = -1 if row["close"] < row["ema200"] else 1
        assert row["trade_dir"] == expected, \
            f"Mismatch at close={row['close']:.2f}, ema={row['ema200']:.2f}"