"""
BTC Variance Risk Premium (btc_vrp) feature tests.
Tests feature computation, defaults, parity between live/offline paths, and warmup behavior.
"""
import numpy as np
import pandas as pd
import pytest

from features import add_features
import config

M = config.BAR_MULT


def _make_ohlcv(n=5000, seed=42):
    """Generate synthetic OHLCV bars."""
    np.random.seed(seed)
    timestamps = pd.date_range("2023-01-01", periods=n, freq=f"{config.BAR_MINUTES}min", tz="UTC")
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


def _make_btc_dvol(timestamps, dvol_value=50.0):
    """Create synthetic BTC DVOL DataFrame at hourly resolution."""
    # Subsample to hourly (every 4th bar at 15m)
    hourly_ts = timestamps[::4]
    return pd.DataFrame({
        "timestamp": hourly_ts,
        "dvol": np.full(len(hourly_ts), dvol_value),
    })


def test_btc_vrp_in_feature_cols():
    """btc_vrp must appear in feature_cols when btc_dvol_df is provided."""
    df = _make_ohlcv()
    btc_df = _make_ohlcv(seed=99)
    btc_dvol_df = _make_btc_dvol(df["timestamp"])
    result, feature_cols = add_features(df, btc_df=btc_df, btc_dvol_df=btc_dvol_df)
    assert "btc_vrp" in feature_cols
    assert "btc_vrp" in result.columns


def test_btc_vrp_defaults_zero_without_dvol():
    """btc_vrp must be 0.0 when btc_dvol_df is None."""
    df = _make_ohlcv()
    result, feature_cols = add_features(df)
    assert "btc_vrp" in feature_cols
    assert (result["btc_vrp"] == 0.0).all(), "btc_vrp should be 0.0 when btc_dvol_df is None"


def test_btc_vrp_no_nan_after_warmup():
    """btc_vrp must have no NaN after 30-day warmup period."""
    df = _make_ohlcv(n=5000)
    btc_df = _make_ohlcv(n=5000, seed=99)
    btc_dvol_df = _make_btc_dvol(df["timestamp"])
    result, feature_cols = add_features(df, btc_df=btc_df, btc_dvol_df=btc_dvol_df)
    # 30-day GK vol warmup = 30 * 24 * M = 2880 bars, plus some feature warmup margin
    warmup = 30 * 24 * M + 100
    post_warmup = result.iloc[warmup:]
    if len(post_warmup) > 0:
        assert post_warmup["btc_vrp"].isna().sum() == 0, \
            f"btc_vrp has {post_warmup['btc_vrp'].isna().sum()} NaN after warmup"


def test_btc_vrp_is_dvol_minus_rv():
    """btc_vrp should approximately equal btc_dvol - btc_rv_30d_annual."""
    n = 5000
    df = _make_ohlcv(n=n)
    btc_df = _make_ohlcv(n=n, seed=99)
    dvol_val = 60.0
    btc_dvol_df = _make_btc_dvol(df["timestamp"], dvol_value=dvol_val)
    result, _ = add_features(df, btc_df=btc_df, btc_dvol_df=btc_dvol_df)

    # Independently compute BTC 30-day GK realized vol
    btc_sorted = btc_df.sort_values("timestamp")
    log_hl = np.log(btc_sorted["high"] / btc_sorted["low"])
    log_co = np.log(btc_sorted["close"] / btc_sorted["open"])
    gk = 0.5 * log_hl**2 - (2.0 * np.log(2.0) - 1.0) * log_co**2
    gk_vol_30d = gk.rolling(30 * 24 * M).mean().clip(lower=0).pipe(np.sqrt)
    rv_annual = gk_vol_30d * 100.0 * np.sqrt(365.25 * 24 * M)

    # After warmup, btc_vrp should be approximately dvol_val - rv_annual
    warmup = 30 * 24 * M + 100
    # Get the last few rows where both should be valid
    if len(result) > warmup + 10:
        last_vrp = result["btc_vrp"].iloc[-10:].mean()
        last_rv = rv_annual.iloc[-10:].mean()
        expected_vrp = dvol_val - last_rv
        assert abs(last_vrp - expected_vrp) < 5.0, \
            f"btc_vrp={last_vrp:.2f} != expected {expected_vrp:.2f} (dvol={dvol_val}, rv={last_rv:.2f})"


def test_btc_vrp_does_not_change_existing_dvol_features():
    """Adding btc_dvol_df must not alter dvol, dvol_z, dvol_change, dvol_gk_ratio."""
    df = _make_ohlcv()
    btc_df = _make_ohlcv(seed=99)

    # Baseline: no btc_dvol_df
    result_base, _ = add_features(df.copy(), btc_df=btc_df.copy())

    # With btc_dvol_df
    btc_dvol_df = _make_btc_dvol(df["timestamp"])
    result_new, _ = add_features(df.copy(), btc_df=btc_df.copy(), btc_dvol_df=btc_dvol_df)

    # Existing DVOL features must be identical
    for col in ["dvol", "dvol_z", "dvol_change", "dvol_gk_ratio"]:
        pd.testing.assert_series_equal(
            result_base[col].reset_index(drop=True),
            result_new[col].reset_index(drop=True),
            check_names=False,
            obj=f"{col} changed when btc_dvol_df added",
        )


def test_btc_vrp_no_inf():
    """btc_vrp must not contain inf values."""
    df = _make_ohlcv()
    btc_df = _make_ohlcv(seed=99)
    btc_dvol_df = _make_btc_dvol(df["timestamp"])
    result, _ = add_features(df, btc_df=btc_df, btc_dvol_df=btc_dvol_df)
    assert not np.isinf(result["btc_vrp"]).any(), "btc_vrp contains inf values"


def test_btc_vrp_live_parity():
    """btc_vrp must produce same result via btc_enriched path vs btc_df-only path."""
    from features import _safe_logret

    n = 5000
    df = _make_ohlcv(n=n)
    btc_df = _make_ohlcv(n=n, seed=99)
    btc_dvol_df = _make_btc_dvol(df["timestamp"])

    # Path 1: offline (btc_df only, no btc_enriched) — prepare/backtest path
    result_offline, _ = add_features(df.copy(), btc_df=btc_df.copy(), btc_dvol_df=btc_dvol_df)

    # Path 2: live (btc_enriched with btc_rv_30d_annual) — live bot path
    _btc_sorted = btc_df.sort_values("timestamp")
    _btc = _btc_sorted[["timestamp", "close", "volume"]].copy()
    _btc = _btc.rename(columns={"close": "btc_close", "volume": "btc_volume"})
    _btc["btc_r1"] = _safe_logret(_btc["btc_close"])
    _btc["btc_r12"] = np.log(_btc["btc_close"] / _btc["btc_close"].shift(12 * M))
    _btc["btc_vol_96"] = _btc["btc_r1"].rolling(96 * M).std(ddof=0)

    # BTC 30-day GK realized vol (same formula as plan)
    _btc_log_hl = np.log(_btc_sorted["high"] / _btc_sorted["low"])
    _btc_log_co = np.log(_btc_sorted["close"] / _btc_sorted["open"])
    _btc_gk = 0.5 * _btc_log_hl**2 - (2.0 * np.log(2.0) - 1.0) * _btc_log_co**2
    _btc_gk_vol_30d = _btc_gk.rolling(30 * 24 * M).mean().clip(lower=0).pipe(np.sqrt)
    _btc["btc_rv_30d_annual"] = (_btc_gk_vol_30d * 100.0 * np.sqrt(365.25 * 24 * M)).values

    btc_enriched = _btc

    result_live, _ = add_features(
        df.copy(), btc_df=btc_df.copy(), btc_enriched=btc_enriched,
        btc_dvol_df=btc_dvol_df,
    )

    # btc_vrp should be identical (or within float tolerance)
    pd.testing.assert_series_equal(
        result_offline["btc_vrp"].reset_index(drop=True),
        result_live["btc_vrp"].reset_index(drop=True),
        check_names=False,
        atol=1e-10,
        obj="btc_vrp live vs offline parity",
    )


def test_btc_rv_needs_sufficient_bars():
    """With insufficient BTC bars, btc_rv_30d_annual falls back to 0.0 → btc_vrp = btc_dvol."""
    rv_window = 30 * 24 * config.BAR_MULT  # 30-day GK vol warmup
    n = max(5000, rv_window + 2000)
    df = _make_ohlcv(n=n)
    # Insufficient BTC bars for 30-day GK vol
    btc_df = _make_ohlcv(n=rv_window // 2, seed=99)
    dvol_val = 55.0
    btc_dvol_df = _make_btc_dvol(df["timestamp"], dvol_value=dvol_val)

    result, _ = add_features(df, btc_df=btc_df, btc_dvol_df=btc_dvol_df)

    # With insufficient BTC bars, btc_rv_30d_annual should be 0.0 for recent rows
    # (after merge_asof, the RV column may have NaN → ffill → fillna(0.0))
    # So btc_vrp = dvol_val - 0.0 = dvol_val for those rows
    # Check the last few rows
    last_vrp = result["btc_vrp"].iloc[-5:]
    # btc_vrp should be approximately dvol_val (since RV is 0.0)
    assert (last_vrp > dvol_val - 1.0).all(), \
        f"With insufficient BTC bars, btc_vrp should be ~{dvol_val}, got {last_vrp.values}"
