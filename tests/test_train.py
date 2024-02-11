import numpy as np
import pandas as pd
import pytest
import config
from joblib import dump

from train import purge_and_embargo, select_features


def test_purge_removes_bars_near_val():
    train_idx = np.arange(100)
    H = 10
    val_start = 80
    result = purge_and_embargo(train_idx, val_start, H)
    # Should remove H+1 bars (accounts for TIME exit's +1 bar beyond horizon)
    assert result.max() < val_start - H - 1
    assert len(result) == val_start - H - 1


def test_purge_with_zero_val_start():
    train_idx = np.arange(50)
    result = purge_and_embargo(train_idx, val_start=0, H=10)
    assert len(result) == 0


def test_purge_preserves_early_data():
    train_idx = np.arange(1000)
    result = purge_and_embargo(train_idx, val_start=900, H=48)
    assert len(result) == 900 - 48 - 1
    assert result[0] == 0
    assert result[-1] == 900 - 48 - 2


def test_select_features_reduces_count():
    """Feature selection should reduce feature count (via corr pruning + importance)."""
    np.random.seed(42)
    n = 30000  # need enough for MIN_TRAIN_BARS + VAL_BARS

    # Create correlated features (should get pruned)
    base = np.random.randn(n)
    X = pd.DataFrame({
        "f1": base,
        "f2": base + np.random.randn(n) * 0.01,  # highly correlated with f1
        "f3": np.random.randn(n),
        "f4": np.random.randn(n),
        "f5": np.random.randn(n),
        "f6": np.random.randn(n),
        "f7": np.random.randn(n),
        "f8": np.random.randn(n),
        "f9": np.random.randn(n),
        "f10": np.random.randn(n),
        "f11": np.random.randn(n),
        "f12": np.random.randn(n),
    })
    y = pd.Series(np.random.randint(0, 2, n))
    feature_cols = list(X.columns)

    selected = select_features(X, y, feature_cols)
    # Should have removed at least f1 or f2 (correlated)
    assert len(selected) < len(feature_cols)


def test_select_features_minimum_threshold():
    """If too few features survive, should fallback to pruned set."""
    np.random.seed(42)
    n = 30000
    # All random noise — importance model can't find signal
    X = pd.DataFrame({f"f{i}": np.random.randn(n) for i in range(15)})
    y = pd.Series(np.random.randint(0, 2, n))
    feature_cols = list(X.columns)

    selected = select_features(X, y, feature_cols)
    # Should return at least 10 features (the fallback threshold)
    assert len(selected) >= 10


def test_numpy_indexing_matches_pandas_iloc():
    """
    Verify that X.values[idx] produces identical arrays to X.iloc[idx].values.
    This validates the train.py optimization of replacing pandas iloc with
    numpy indexing in the rolling window loop.
    """
    rng = np.random.RandomState(42)
    n, ncols = 5000, 30
    X = pd.DataFrame(rng.randn(n, ncols), columns=[f"f{i}" for i in range(ncols)])

    # Fancy indexing (like purged train indices)
    idx = np.array([0, 5, 10, 100, 500, 1000, 2000, 4999])
    X_np = X.values.astype(float)

    pandas_result = X.iloc[idx].values
    numpy_result = X_np[idx]
    np.testing.assert_array_equal(pandas_result, numpy_result)

    # Slice indexing (like validation splits)
    pandas_slice = X.iloc[100:500].values
    numpy_slice = X_np[100:500]
    np.testing.assert_array_equal(pandas_slice, numpy_slice)

    # Verify dtypes match
    assert pandas_result.dtype == numpy_result.dtype


def test_train_hoists_arange_outside_loop():
    """Performance invariant: np.arange(n) must be computed once, not per window."""
    import inspect
    from train import train_symbol_rolling
    source = inspect.getsource(train_symbol_rolling)
    lines = source.split("\n")
    arange_line = next((i for i, l in enumerate(lines) if "np.arange(n)" in l), None)
    for_line = next((i for i, l in enumerate(lines) if "for cutoff in retrain_points" in l), None)
    assert arange_line is not None, "Must have np.arange(n)"
    assert for_line is not None, "Must have for-loop"
    assert arange_line < for_line, "np.arange(n) must be BEFORE the loop, not inside"


def test_incremental_skips_existing_windows(tmp_path):
    """
    Incremental mode must skip windows that already exist in the saved model
    and only train new ones.
    """
    from train import train_symbol_rolling

    # Create minimal dataset large enough for 2+ windows
    n = config.MIN_TRAIN_BARS + config.VAL_BARS + config.RETRAIN_PERIOD * 3 + config.H + 100
    rng = np.random.RandomState(42)
    prices = 100.0 + np.cumsum(rng.normal(0, 0.1, n))
    prices = np.maximum(prices, 10.0)
    feature_cols = [f"f{i}" for i in range(10)]

    ds = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=n, freq="15min"),
        "open": prices, "high": prices + 1, "low": prices - 1,
        "close": prices, "volume": rng.uniform(100, 1000, n),
        "atr14": np.full(n, 2.0), "adx14": rng.uniform(15, 40, n),
        "ema200": prices - 5.0, "vol_regime_pct": np.full(n, 0.5),
        "y": rng.randint(0, 2, n),
        **{f: rng.randn(n) for f in feature_cols},
    })

    # Full train
    result_full = train_symbol_rolling("TEST/USDT", ds, feature_cols)
    assert result_full is not None
    n_full = len(result_full["models_list"])
    assert n_full >= 2, f"Need at least 2 windows, got {n_full}"

    # Incremental: pass existing models_list, should train 0 new windows
    # Patch ensemble_train to verify no training calls are made
    from unittest.mock import patch
    with patch('training.core.ensemble_train') as mock_train:
        result_incr = train_symbol_rolling(
            "TEST/USDT", ds, feature_cols,
            existing_models_list=result_full["models_list"],
        )
        assert mock_train.call_count == 0, "No models should be trained when all windows exist"
    assert result_incr is not None
    n_incr = len(result_incr["models_list"])
    assert n_incr == n_full, f"Incremental should reuse all {n_full} windows, got {n_incr}"


def test_incremental_trains_only_new_windows(tmp_path):
    """
    When data has grown, incremental must train new windows and append them.
    """
    from train import train_symbol_rolling

    rng = np.random.RandomState(42)
    feature_cols = [f"f{i}" for i in range(10)]

    def _make_ds(n):
        prices = 100.0 + np.cumsum(rng.normal(0, 0.1, n))
        prices = np.maximum(prices, 10.0)
        return pd.DataFrame({
            "timestamp": pd.date_range("2022-01-01", periods=n, freq="15min"),
            "open": prices, "high": prices + 1, "low": prices - 1,
            "close": prices, "volume": rng.uniform(100, 1000, n),
            "atr14": np.full(n, 2.0), "adx14": rng.uniform(15, 40, n),
            "ema200": prices - 5.0, "vol_regime_pct": np.full(n, 0.5),
            "y": rng.randint(0, 2, n),
            **{f: rng.randn(n) for f in feature_cols},
        })

    # Train on shorter dataset
    n_short = config.MIN_TRAIN_BARS + config.VAL_BARS + config.RETRAIN_PERIOD * 3 + config.H + 100
    ds_short = _make_ds(n_short)
    result_short = train_symbol_rolling("TEST/USDT", ds_short, feature_cols)
    n_windows_short = len(result_short["models_list"])

    # Train incrementally on longer dataset (add 2 retrain periods of data)
    n_long = n_short + config.RETRAIN_PERIOD * 2
    rng = np.random.RandomState(42)  # reset for same base data
    ds_long = _make_ds(n_long)
    result_incr = train_symbol_rolling(
        "TEST/USDT", ds_long, feature_cols,
        existing_models_list=result_short["models_list"],
    )
    n_windows_incr = len(result_incr["models_list"])

    assert n_windows_incr > n_windows_short, (
        f"Longer data should produce more windows: {n_windows_incr} vs {n_windows_short}"
    )
    # First n_windows_short windows should be reused (same cutoff_idx)
    for i in range(n_windows_short):
        assert result_incr["models_list"][i]["cutoff_idx"] == \
               result_short["models_list"][i]["cutoff_idx"]


def test_incremental_detects_feature_col_mismatch(tmp_path):
    """Feature col mismatch must force full retrain."""
    from train import _check_incremental_compat
    from joblib import dump

    saved = {
        "feature_cols": ["f1", "f2", "f3"],
        "config_hash": "abc",
        "models_list": [{"cutoff_idx": 7000}],
    }
    dump(saved, tmp_path / "model.joblib")

    result = _check_incremental_compat(
        str(tmp_path / "model.joblib"),
        current_feature_cols=["f1", "f2", "f4"],  # f3 → f4
        current_config_hash="abc",
    )
    assert result is None, "Feature col mismatch must prevent reuse"


def test_incremental_detects_config_hash_mismatch(tmp_path):
    """Config hash mismatch (e.g. changed XGB_PARAMS) must force full retrain."""
    from train import _check_incremental_compat
    from joblib import dump

    saved = {
        "feature_cols": ["f1", "f2"],
        "config_hash": "old_hash",
        "models_list": [{"cutoff_idx": 7000}],
    }
    dump(saved, tmp_path / "model.joblib")

    result = _check_incremental_compat(
        str(tmp_path / "model.joblib"),
        current_feature_cols=["f1", "f2"],
        current_config_hash="new_hash",  # config changed
    )
    assert result is None, "Config hash mismatch must prevent reuse"


def test_incremental_compat_returns_models_when_match(tmp_path):
    """Compatible saved model must return existing models_list."""
    from train import _check_incremental_compat
    from joblib import dump

    models_list = [{"cutoff_idx": 7000}, {"cutoff_idx": 8000}]
    saved = {
        "feature_cols": ["f1", "f2"],
        "config_hash": "same_hash",
        "models_list": models_list,
    }
    dump(saved, tmp_path / "model.joblib")

    result = _check_incremental_compat(
        str(tmp_path / "model.joblib"),
        current_feature_cols=["f1", "f2"],
        current_config_hash="same_hash",
    )
    assert result is not None, "Compatible model must return models_list"
    assert len(result) == 2


def test_incremental_cli_flag():
    """Verify train.py accepts --incremental flag."""
    import train
    import inspect
    source = inspect.getsource(train.main)
    assert "incremental" in source, "main() must handle --incremental flag"