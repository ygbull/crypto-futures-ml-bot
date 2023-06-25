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