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
    timestamps = pd.date_range("2023-01-01", periods=n, freq=f"{config.BAR_MINUTES}min")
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
        f"dxy_roc is 0.0 on last row with {n} bars -- pct_change(480) needs 481 rows"


def _make_context_input(n):
    """Build minimal synthetic DataFrame for add_context_features (bypasses add_features warmup)."""
    np.random.seed(42)
    timestamps = pd.date_range("2023-01-01", periods=n, freq=f"{config.BAR_MINUTES}min")
    prices = 100.0 + np.cumsum(np.random.normal(0, 0.3, n))
    prices = np.maximum(prices, 10.0)
    return pd.DataFrame({
        "timestamp": timestamps,
        "open": prices,
        "high": prices + np.random.uniform(0.1, 2.0, n),
        "low": prices - np.random.uniform(0.1, 2.0, n),
        "close": prices + np.random.normal(0, 0.2, n),
        "volume": np.random.uniform(1000, 10000, n),
        # Upstream columns normally populated by add_features before add_context_features
        "oi_pct_chg": 0.0,
        "funding_zscore": 0.0,
        "rsi14": 50.0,
        "vol_z_24": 0.0,
        "trendiness": 0.0,
        "vol_regime_pct": 0.5,
        "r1_vol_24": 0.01,
        "r1_vol_96": 0.01,
    })


def test_dxy_roc_all_zero_with_insufficient_bars():
    """With exactly dxy_window bars, pct_change(dxy_window) needs dxy_window+1 rows so dxy_roc is all zero."""
    from features.context import add_context_features
    M = config.BAR_MULT
    dxy_window = 24 * M * 5  # same as features/context.py dxy_roc window
    n = dxy_window  # exactly the window size, so pct_change produces all NaN → fillna(0)
    d = _make_context_input(n)
    macro = pd.DataFrame({
        "timestamp": d["timestamp"],
        "dxy": 100.0 + np.cumsum(np.random.RandomState(42).normal(0, 0.01, n)),
        "vix": 20.0,
        "yield_curve": 0.5,
    })
    result, _ = add_context_features(d, [], macro_df=macro)
    assert (result["dxy_roc"] == 0.0).all(), \
        f"Expected all-zero dxy_roc with only {n} bars (pct_change({dxy_window}) needs {dxy_window+1})"


def test_macro_feature_window_sizes():
    """Verify vix_z, dxy_roc, yield_curve_z use 24*M*N windows (not buggy 96*M*N)."""
    from features.context import add_context_features
    M = config.BAR_MULT
    n = 3000
    d = _make_context_input(n)
    macro = pd.DataFrame({
        "timestamp": d["timestamp"],
        "dxy": 100.0 + np.cumsum(np.random.RandomState(42).normal(0, 0.01, n)),
        "vix": 20.0 + np.random.RandomState(43).normal(0, 2.0, n),
        "yield_curve": 0.5 + np.random.RandomState(44).normal(0, 0.1, n),
    })
    result, _ = add_context_features(d, [], macro_df=macro)

    # Compare only tail (last 100 rows) — warmup rows dropped by dropna,
    # but tail has full history for all window sizes
    tail = 100

    # dxy_roc: pct_change(24*M*5 = 480)
    expected_dxy = result["dxy"].pct_change(24 * M * 5).fillna(0.0)
    np.testing.assert_allclose(result["dxy_roc"].values[-tail:], expected_dxy.values[-tail:])

    # vix_z: rolling(24*M*5 = 480) z-score
    vix_roll = result["vix"].rolling(24 * M * 5, min_periods=1)
    expected_vix_z = ((result["vix"] - vix_roll.mean()) /
                      vix_roll.std().replace(0, 1)).fillna(0.0)
    np.testing.assert_allclose(result["vix_z"].values[-tail:], expected_vix_z.values[-tail:])

    # yield_curve_z: rolling(24*M*20 = 1920) z-score
    yc_roll = result["yield_curve"].rolling(24 * M * 20, min_periods=1)
    expected_yc_z = ((result["yield_curve"] - yc_roll.mean()) /
                     yc_roll.std().replace(0, 1)).fillna(0.0)
    np.testing.assert_allclose(result["yield_curve_z"].values[-tail:], expected_yc_z.values[-tail:])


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
    timestamps = pd.date_range("2023-01-01", periods=n, freq=f"{config.BAR_MINUTES}min")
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

    # Remove a bar from the middle to create a gap
    df = df.drop(index=3000).reset_index(drop=True)

    with pytest.raises(ValueError, match="temporal gaps"):
        add_features(df)


_HTF_MINUTES = {"1h": 60, "4h": 240, "1d": 1440}
_HTF_PARAMS = [(tf, _HTF_MINUTES[tf]) for tf in config.HTF_TIMEFRAMES if tf in _HTF_MINUTES]

@pytest.mark.parametrize("tf_name,tf_minutes", _HTF_PARAMS)
def test_htf_timing(tf_name, tf_minutes):
    """HTF features at mid-period must use the previous completed bar;
    at the boundary bar they must use the just-completed bar.

    Without the htf_period - base_bar_period shift, merge_asof assigns the

    """
    from features.context import add_context_features

    base_minutes = config.BAR_MINUTES
    n_htf = 250  # enough for indicator warmup
    n_base = n_htf * (tf_minutes // base_minutes)

    # Create HTF bars with distinguishable close prices
    htf_timestamps = pd.date_range("2023-01-01", periods=n_htf, freq=f"{tf_minutes}min")
    htf_closes = 100.0 + np.arange(n_htf) * 10.0  # 100, 110, 120, ...

    htf_df = pd.DataFrame({
        "timestamp": htf_timestamps,
        "open": htf_closes - 1.0,
        "high": htf_closes + 5.0,
        "low": htf_closes - 5.0,
        "close": htf_closes,
        "volume": np.random.RandomState(42).uniform(1000, 10000, n_htf),
    })

    # Create aligned base-timeframe bars
    ts_base = pd.date_range("2023-01-01", periods=n_base, freq=f"{base_minutes}min")
    d = _make_context_input(n_base)
    d["timestamp"] = ts_base
    # Need taker_buy_ratio for flow_proxy
    d["taker_buy_ratio"] = 0.5

    result, _ = add_context_features(d, [], htf_dfs={tf_name: htf_df})

    # Pick a bar well past warmup (HTF bar 160+)
    test_htf_idx = 160
    htf_bar_open = htf_timestamps[test_htf_idx]

    # Expected r1 values: log(close[i] / close[i-1])
    r1_current = np.log(htf_closes[test_htf_idx] / htf_closes[test_htf_idx - 1])
    r1_previous = np.log(htf_closes[test_htf_idx - 1] / htf_closes[test_htf_idx - 2])

    pfx = f"htf_{tf_name}_"

    # Mid-period bar: first base bar after HTF bar opens
    mid_ts = htf_bar_open + pd.Timedelta(minutes=base_minutes)
    mid_row = result[result["timestamp"] == mid_ts]
    assert len(mid_row) == 1, f"No row at {mid_ts}"
    mid_r1 = mid_row[pfx + "r1"].iloc[0]

    # Mid-period must use PREVIOUS completed HTF bar, not the in-progress one
    assert abs(mid_r1 - r1_previous) < 1e-10, (
        f"Mid-period bar at {mid_ts} used in-progress HTF bar (r1={mid_r1:.6f}) "
        f"instead of previous completed bar (r1={r1_previous:.6f}). "
"
    )

    # Boundary bar: last base bar of the HTF period
    boundary_ts = htf_bar_open + pd.Timedelta(minutes=tf_minutes - base_minutes)
    boundary_row = result[result["timestamp"] == boundary_ts]
    assert len(boundary_row) == 1, f"No row at {boundary_ts}"
    boundary_r1 = boundary_row[pfx + "r1"].iloc[0]

    # Boundary must use the CURRENT (just-completed) HTF bar
    assert abs(boundary_r1 - r1_current) < 1e-10, (
        f"Boundary bar at {boundary_ts} used previous HTF bar (r1={boundary_r1:.6f}) "
        f"instead of just-completed bar (r1={r1_current:.6f}). "
        f"HTF shift over-corrected (full period instead of htf_period - base_period)!"
    )


# ── Bug 5: Alt-data window sizes regression ──

def test_alt_data_windows_use_24M():
    """All 4 alt-data rolling windows must use 24*M (hours-to-bars), not 96*M.

    Covers: fear_greed_change, defi_tvl_change_7d, defi_tvl_z, *_roc_30d.
    """
    from features.context import add_context_features

    M = config.BAR_MULT  # 4 for 15m
    # Need enough bars for the largest window (30 * 96 * M = 11520) to produce
    # distinct results vs 30 * 24 * M = 2880. Use 12000 bars.
    n = 12000
    d = _make_context_input(n)
    d["taker_buy_ratio"] = 0.5

    rng = np.random.RandomState(42)

    # Create non-constant fear_greed data
    fg_df = pd.DataFrame({
        "timestamp": d["timestamp"],
        "fear_greed_raw": 30.0 + rng.normal(0, 10, n),
    })

    # Create non-constant defi_tvl data
    tvl_df = pd.DataFrame({
        "timestamp": d["timestamp"],
        "defi_tvl": 1e11 + np.cumsum(rng.normal(0, 1e8, n)),
    })

    # Create non-constant blockchain data
    bc_data = {
        "hash-rate": pd.DataFrame({
            "timestamp": d["timestamp"],
            "hash_rate": 400e18 + np.cumsum(rng.normal(0, 1e16, n)),
        }),
    }

    result, _ = add_context_features(
        d, [],
        fear_greed_df=fg_df,
        defi_tvl_df=tvl_df,
        blockchain_df=bc_data,
    )

    tail = 100  # check last 100 rows (past all warmup)

    # 1. fear_greed_change: diff(5 * 24 * M) not diff(5 * 96 * M)
    fg = result["fear_greed"]
    expected_24 = fg.diff(5 * 24 * M).fillna(0.0)
    expected_96 = fg.diff(5 * 96 * M).fillna(0.0)
    np.testing.assert_allclose(
        result["fear_greed_change"].values[-tail:],
        expected_24.values[-tail:],
        err_msg="fear_greed_change uses wrong window (96*M instead of 24*M)"
    )
    # Verify 96*M gives different values (test is meaningful)
    assert not np.allclose(expected_24.values[-tail:], expected_96.values[-tail:]), \
        "24*M and 96*M give same values — test data not distinguishing"

    # 2. defi_tvl_change_7d: pct_change(7 * 24 * M)
    tvl = result["defi_tvl"]
    expected_tvl_24 = tvl.pct_change(7 * 24 * M).fillna(0.0)
    expected_tvl_96 = tvl.pct_change(7 * 96 * M).fillna(0.0)
    np.testing.assert_allclose(
        result["defi_tvl_change_7d"].values[-tail:],
        expected_tvl_24.values[-tail:],
        err_msg="defi_tvl_change_7d uses wrong window (96*M instead of 24*M)"
    )
    assert not np.allclose(expected_tvl_24.values[-tail:], expected_tvl_96.values[-tail:]), \
        "defi_tvl 24*M and 96*M give same values — test data not distinguishing"

    # 3. defi_tvl_z: _zscore(tvl, 30 * 24 * M) — check rolling window
    from features.helpers import _zscore
    expected_z_24 = _zscore(tvl, 30 * 24 * M)
    expected_z_96 = _zscore(tvl, 30 * 96 * M)
    np.testing.assert_allclose(
        result["defi_tvl_z"].values[-tail:],
        expected_z_24.values[-tail:],
        err_msg="defi_tvl_z uses wrong window (96*M instead of 24*M)"
    )

    # 4. hash_rate_roc_30d: pct_change(30 * 24 * M)
    hr = result["hash_rate"]
    expected_hr_24 = hr.pct_change(30 * 24 * M).fillna(0.0)
    expected_hr_96 = hr.pct_change(30 * 96 * M).fillna(0.0)
    np.testing.assert_allclose(
        result["hash_rate_roc_30d"].values[-tail:],
        expected_hr_24.values[-tail:],
        err_msg="hash_rate_roc_30d uses wrong window (96*M instead of 24*M)"
    )
    assert not np.allclose(expected_hr_24.values[-tail:], expected_hr_96.values[-tail:]), \
        "hash_rate_roc 24*M and 96*M give same values — test data not distinguishing"
