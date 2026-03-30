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


def test_incremental_after_pruning_only_trains_forward(tmp_path):
    """
    After --max-windows pruning, incremental must only train windows AFTER the
    last existing cutoff, NOT re-train previously pruned old windows.
    """
    from train import train_symbol_rolling
    from unittest.mock import patch

    # Create a full training result with many windows
    n = config.MIN_TRAIN_BARS + config.VAL_BARS + config.RETRAIN_PERIOD * 5 + config.H + 100
    rng = np.random.RandomState(42)
    feature_cols = [f"f{i}" for i in range(10)]
    prices = 100.0 + np.cumsum(rng.normal(0, 0.1, n))
    prices = np.maximum(prices, 10.0)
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
    all_windows = result_full["models_list"]
    assert len(all_windows) >= 4, f"Need at least 4 windows, got {len(all_windows)}"

    # Simulate --max-windows pruning: keep only last 2 windows
    pruned = all_windows[-2:]
    max_existing_cutoff = max(m["cutoff_idx"] for m in pruned)

    # Incremental on same data: should train 0 new windows
    # (all remaining cutoffs are BEFORE the pruned windows, not after)
    with patch('training.core.ensemble_train') as mock_train:
        result_incr = train_symbol_rolling(
            "TEST/USDT", ds, feature_cols,
            existing_models_list=pruned,
        )
        assert mock_train.call_count == 0, (
            f"Pruned old windows should NOT be re-trained; "
            f"got {mock_train.call_count} training calls"
        )
    assert len(result_incr["models_list"]) == 2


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
    """Verify train.py accepts --incremental, --strict, --incremental-strict flags."""
    import train
    import inspect
    source = inspect.getsource(train.main)
    assert "incremental" in source, "main() must handle --incremental flag"
    assert "--strict" in source, "main() must handle --strict flag"
    assert "--incremental-strict" in source, "main() must handle --incremental-strict flag"


# ---- _try_load_incremental tests ----


def test_try_load_incremental_success(tmp_path):
    """Compatible saved model returns (cols, models_list, None)."""
    from train import _try_load_incremental

    saved = {
        "feature_cols": ["f1", "f2", "f3"],
        "config_hash": "abc123",
        "models_list": [{"cutoff_idx": 7000}, {"cutoff_idx": 8000}],
    }
    dump(saved, tmp_path / "model.joblib")

    cols, models, reason, _ = _try_load_incremental(
        str(tmp_path / "model.joblib"),
        available_cols=["f1", "f2", "f3", "f4", "f5"],
        current_config_hash="abc123",
    )
    assert cols == ["f1", "f2", "f3"]
    assert len(models) == 2
    assert reason is None


def test_try_load_incremental_missing_model(tmp_path):
    """No .joblib file returns failure reason."""
    from train import _try_load_incremental

    cols, models, reason, _ = _try_load_incremental(
        str(tmp_path / "nonexistent.joblib"),
        available_cols=["f1"],
        current_config_hash="abc",
    )
    assert cols is None
    assert models is None
    assert "no existing model" in reason


def test_try_load_incremental_config_mismatch(tmp_path):
    """Config hash mismatch returns failure reason."""
    from train import _try_load_incremental

    saved = {
        "feature_cols": ["f1", "f2"],
        "config_hash": "old_hash",
        "models_list": [{"cutoff_idx": 7000}],
    }
    dump(saved, tmp_path / "model.joblib")

    cols, models, reason, _ = _try_load_incremental(
        str(tmp_path / "model.joblib"),
        available_cols=["f1", "f2"],
        current_config_hash="new_hash",
    )
    assert cols is None
    assert "config hash" in reason


def test_try_load_incremental_missing_cols(tmp_path):
    """Saved cols not in available data returns failure reason."""
    from train import _try_load_incremental

    saved = {
        "feature_cols": ["f1", "f2", "f3"],
        "config_hash": "abc",
        "models_list": [{"cutoff_idx": 7000}],
    }
    dump(saved, tmp_path / "model.joblib")

    cols, models, reason, _ = _try_load_incremental(
        str(tmp_path / "model.joblib"),
        available_cols=["f1", "f4"],  # f2, f3 missing
        current_config_hash="abc",
    )
    assert cols is None
    assert "missing" in reason


def test_try_load_incremental_no_models_list(tmp_path):
    """Model without models_list (old format) returns failure reason."""
    from train import _try_load_incremental

    saved = {
        "feature_cols": ["f1", "f2"],
        "config_hash": "abc",
        "model": "some_model",  # old format, no models_list
    }
    dump(saved, tmp_path / "model.joblib")

    cols, models, reason, _ = _try_load_incremental(
        str(tmp_path / "model.joblib"),
        available_cols=["f1", "f2"],
        current_config_hash="abc",
    )
    assert cols is None
    assert "no models_list" in reason


def test_try_load_incremental_returns_trained_at(tmp_path):
    """4th return value is the trained_at from the saved model."""
    from train import _try_load_incremental

    saved = {
        "feature_cols": ["f1", "f2"],
        "config_hash": "abc",
        "models_list": [{"cutoff_idx": 7000}],
        "trained_at": "2026-04-01T00:00:00+00:00",
    }
    dump(saved, tmp_path / "model.joblib")

    cols, models, reason, trained_at = _try_load_incremental(
        str(tmp_path / "model.joblib"),
        available_cols=["f1", "f2"],
        current_config_hash="abc",
    )
    assert reason is None
    assert trained_at == "2026-04-01T00:00:00+00:00"


def test_training_start_date_in_config_hash():
    """Changing TRAINING_START_DATE must change config hash."""
    from train import _training_config_hash
    from unittest.mock import patch

    hash1 = _training_config_hash()
    with patch.object(config, "TRAINING_START_DATE", "2023-01-01"):
        hash2 = _training_config_hash()
    assert hash1 != hash2, "TRAINING_START_DATE change must alter config hash"


def test_alt_data_excluded_before_selection():
    """ALT_DATA_FEATURES must be excluded BEFORE entering select_features().

    Bug 4: constant alt-data features participate in correlation pruning and
    importance ranking, perturbing ordinal ranks of real features. They must
    be filtered from the input to select_features(), not just from its output.
    """
    from unittest.mock import patch
    from training.core import _run_feature_selection, ALT_DATA_FEATURES

    # Create synthetic dataset with normal features + all alt-data features
    n = 30000
    rng = np.random.RandomState(42)

    normal_features = [f"f{i}" for i in range(20)]
    alt_features = list(ALT_DATA_FEATURES)
    all_features = normal_features + alt_features

    data = {col: rng.randn(n) for col in normal_features}
    # Alt-data features are constant (as they are in practice)
    for col in alt_features:
        data[col] = 0.0
    data["y"] = rng.randint(0, 2, n)

    ds = pd.DataFrame(data)

    # Patch select_features to capture what columns it receives
    captured_cols = []

    def mock_select_features(X, y, feature_cols):
        captured_cols.append(list(feature_cols))
        # Return a subset (normal behavior)
        return feature_cols[:10]

    with patch("training.core.select_features", side_effect=mock_select_features):
        result = _run_feature_selection(ds, all_features)

    assert len(captured_cols) == 1, "select_features should be called exactly once"
    cols_passed = captured_cols[0]

    # Assert NO alt-data features were passed to select_features
    unexpected = set(cols_passed) & ALT_DATA_FEATURES
    assert len(unexpected) == 0, (
        f"ALT_DATA_FEATURES unexpected into select_features(): {unexpected}. "
        f"They must be filtered BEFORE selection, not just after."
    )

    # Assert the result also contains no alt-data features
    result_unexpected = set(result) & ALT_DATA_FEATURES
    assert len(result_unexpected) == 0, f"Alt-data in result: {result_unexpected}"


def test_training_data_limit_not_in_config_hash():
    """Changing TRAINING_DATA_LIMIT (now dynamic) must NOT change config hash."""
    from train import _training_config_hash
    from unittest.mock import patch

    hash1 = _training_config_hash()
    with patch.object(config, "TRAINING_DATA_LIMIT", config.TRAINING_DATA_LIMIT + 10000):
        hash2 = _training_config_hash()
    assert hash1 == hash2, "TRAINING_DATA_LIMIT change must NOT alter config hash"


def test_prepared_start_ts_mismatch_returns_reason(tmp_path):
    """Mismatched prepared_start_ts returns incompatibility reason."""
    from train import _try_load_incremental

    saved = {
        "feature_cols": ["f1", "f2"],
        "config_hash": "abc",
        "models_list": [{"cutoff_idx": 7000}],
        "prepared_start_ts": "2022-01-01 00:00:00+00:00",
    }
    dump(saved, tmp_path / "model.joblib")

    cols, models, reason, _ = _try_load_incremental(
        str(tmp_path / "model.joblib"),
        available_cols=["f1", "f2"],
        current_config_hash="abc",
        current_prepared_start_ts="2022-06-01 00:00:00+00:00",
    )
    assert cols is None
    assert "prepared_start_ts changed" in reason


def test_prepared_start_ts_match_allows_incremental(tmp_path):
    """Matching prepared_start_ts allows incremental to proceed."""
    from train import _try_load_incremental

    saved = {
        "feature_cols": ["f1", "f2"],
        "config_hash": "abc",
        "models_list": [{"cutoff_idx": 7000}],
        "prepared_start_ts": "2022-01-01 00:00:00+00:00",
    }
    dump(saved, tmp_path / "model.joblib")

    cols, models, reason, _ = _try_load_incremental(
        str(tmp_path / "model.joblib"),
        available_cols=["f1", "f2"],
        current_config_hash="abc",
        current_prepared_start_ts="2022-01-01 00:00:00+00:00",
    )
    assert reason is None
    assert cols == ["f1", "f2"]


def test_prepared_start_ts_none_skips_check(tmp_path):
    """current_prepared_start_ts=None (default) skips the check for backward compat."""
    from train import _try_load_incremental

    saved = {
        "feature_cols": ["f1", "f2"],
        "config_hash": "abc",
        "models_list": [{"cutoff_idx": 7000}],
        "prepared_start_ts": "2022-01-01 00:00:00+00:00",
    }
    dump(saved, tmp_path / "model.joblib")

    cols, models, reason, _ = _try_load_incremental(
        str(tmp_path / "model.joblib"),
        available_cols=["f1", "f2"],
        current_config_hash="abc",
        # No current_prepared_start_ts — should skip check
    )
    assert reason is None
    assert cols == ["f1", "f2"]


def test_prepared_start_ts_tz_naive_vs_aware(tmp_path):
    """Timezone-naive and timezone-aware timestamps that represent the same time should match."""
    from train import _try_load_incremental

    saved = {
        "feature_cols": ["f1", "f2"],
        "config_hash": "abc",
        "models_list": [{"cutoff_idx": 7000}],
        "prepared_start_ts": "2022-01-01 00:00:00",  # tz-naive
    }
    dump(saved, tmp_path / "model.joblib")

    cols, models, reason, _ = _try_load_incremental(
        str(tmp_path / "model.joblib"),
        available_cols=["f1", "f2"],
        current_config_hash="abc",
        current_prepared_start_ts="2022-01-01 00:00:00+00:00",  # tz-aware
    )
    assert reason is None


# ---- Feature selection lock tests ----


def test_incremental_reuses_saved_feature_cols(tmp_path):
    """Incremental mode must reuse saved feature_cols, not run select_features()."""
    from unittest.mock import patch, MagicMock

    feature_cols = ["f1", "f2", "f3"]
    raw_feature_cols = ["f1", "f2", "f3", "f4", "f5"]
    models_list = [{"cutoff_idx": 7000, "auc_val": 0.6}]

    # Save a model with known feature_cols
    saved_model = {
        "feature_cols": feature_cols,
        "config_hash": None,  # will be patched
        "models_list": models_list,
    }
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    dump(saved_model, model_dir / "TEST_USDT.joblib")

    # Create prepared data
    prep_dir = tmp_path / "prepared"
    prep_dir.mkdir()
    n = 1000
    rng = np.random.RandomState(42)
    ds = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=n, freq="15min"),
        "y": rng.randint(0, 2, n),
        **{f: rng.randn(n) for f in raw_feature_cols},
    })
    ds.to_parquet(prep_dir / "TEST_USDT.parquet")
    import json as _json
    with open(prep_dir / "TEST_USDT_meta.json", "w") as f:
        _json.dump({"feature_cols": raw_feature_cols}, f)

    # Patch the saved model's config_hash to match
    saved_model["config_hash"] = "fake_hash"
    dump(saved_model, model_dir / "TEST_USDT.joblib")

    with patch("training.worker.config") as mock_config, \
         patch("training.worker._training_config_hash", return_value="fake_hash"), \
         patch("training.worker.select_features") as mock_select, \
         patch("training.worker.train_symbol_rolling") as mock_train, \
         patch("training.worker.PREPARED_DIR", str(prep_dir)):

        mock_config.MODEL_DIR = str(model_dir)
        mock_config.ROLLING_RETRAIN = True

        mock_train.return_value = {
            "models_list": models_list,
            "base_rate": 0.4,
            "trained_at": "2026-01-01T00:00:00",
            "feature_cols": feature_cols,
            "config_hash": "fake_hash",
        }

        from training.worker import load_and_train as _lat
        _lat("TEST/USDT", n_workers=1, incremental=True)

        # select_features must NOT have been called
        mock_select.assert_not_called()
        # train_symbol_rolling must have been called with saved feature_cols
        call_args = mock_train.call_args
        assert call_args[0][2] == feature_cols  # 3rd positional arg = feature_cols


def test_incremental_fallback_runs_feature_selection(tmp_path):
    """When no saved model exists, incremental falls back to running select_features()."""
    from unittest.mock import patch

    raw_feature_cols = ["f1", "f2", "f3"]

    # Create prepared data (no saved model)
    prep_dir = tmp_path / "prepared"
    prep_dir.mkdir()
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    n = 1000
    rng = np.random.RandomState(42)
    ds = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=n, freq="15min"),
        "y": rng.randint(0, 2, n),
        **{f: rng.randn(n) for f in raw_feature_cols},
    })
    ds.to_parquet(prep_dir / "TEST_USDT.parquet")
    import json as _json
    with open(prep_dir / "TEST_USDT_meta.json", "w") as f:
        _json.dump({"feature_cols": raw_feature_cols}, f)

    with patch("training.worker.config") as mock_config, \
         patch("training.worker._run_feature_selection", return_value=["f1", "f2"]) as mock_fs, \
         patch("training.worker.train_symbol_rolling") as mock_train, \
         patch("training.worker.PREPARED_DIR", str(prep_dir)):

        mock_config.MODEL_DIR = str(model_dir)
        mock_config.ROLLING_RETRAIN = True

        mock_train.return_value = {
            "models_list": [{"cutoff_idx": 7000, "auc_val": 0.6}],
            "base_rate": 0.4,
            "trained_at": "2026-01-01T00:00:00",
            "feature_cols": ["f1", "f2"],
            "config_hash": "hash",
        }

        from training.worker import load_and_train as _lat
        _lat("TEST/USDT", n_workers=1, incremental=True)

        # _run_feature_selection must have been called (fallback)
        mock_fs.assert_called_once()


# ---- IncrementalIncompatibleError tests ----


def test_incremental_strict_raises_on_missing_model(tmp_path):
    """--incremental-strict raises when no saved model exists."""
    from train import IncrementalIncompatibleError
    from unittest.mock import patch

    prep_dir = tmp_path / "prepared"
    prep_dir.mkdir()
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    n = 1000
    rng = np.random.RandomState(42)
    ds = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=n, freq="15min"),
        "y": rng.randint(0, 2, n),
        "f1": rng.randn(n),
    })
    ds.to_parquet(prep_dir / "TEST_USDT.parquet")
    import json as _json
    with open(prep_dir / "TEST_USDT_meta.json", "w") as f:
        _json.dump({"feature_cols": ["f1"]}, f)

    with patch("training.worker.config") as mock_config, \
         patch("training.worker.PREPARED_DIR", str(prep_dir)):
        mock_config.MODEL_DIR = str(model_dir)

        from training.worker import load_and_train as _lat
        with pytest.raises(IncrementalIncompatibleError) as exc_info:
            _lat("TEST/USDT", incremental=True, incremental_strict=True)
        assert "no existing model" in str(exc_info.value)


def test_incremental_strict_raises_on_config_mismatch(tmp_path):
    """--incremental-strict raises when config hash changed."""
    from train import IncrementalIncompatibleError
    from unittest.mock import patch

    prep_dir = tmp_path / "prepared"
    prep_dir.mkdir()
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    saved = {
        "feature_cols": ["f1"],
        "config_hash": "old_hash",
        "models_list": [{"cutoff_idx": 7000}],
    }
    dump(saved, model_dir / "TEST_USDT.joblib")

    n = 1000
    rng = np.random.RandomState(42)
    ds = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=n, freq="15min"),
        "y": rng.randint(0, 2, n),
        "f1": rng.randn(n),
    })
    ds.to_parquet(prep_dir / "TEST_USDT.parquet")
    import json as _json
    with open(prep_dir / "TEST_USDT_meta.json", "w") as f:
        _json.dump({"feature_cols": ["f1"]}, f)

    with patch("training.worker.config") as mock_config, \
         patch("training.worker._training_config_hash", return_value="new_hash"), \
         patch("training.worker.PREPARED_DIR", str(prep_dir)):
        mock_config.MODEL_DIR = str(model_dir)

        from training.worker import load_and_train as _lat
        with pytest.raises(IncrementalIncompatibleError) as exc_info:
            _lat("TEST/USDT", incremental=True, incremental_strict=True)
        assert "config hash" in str(exc_info.value)


def test_incremental_without_strict_falls_back(tmp_path):
    """Without --incremental-strict, incompatibility falls back to full retrain."""
    from unittest.mock import patch

    prep_dir = tmp_path / "prepared"
    prep_dir.mkdir()
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    saved = {
        "feature_cols": ["f1"],
        "config_hash": "old_hash",
        "models_list": [{"cutoff_idx": 7000}],
    }
    dump(saved, model_dir / "TEST_USDT.joblib")

    n = 1000
    rng = np.random.RandomState(42)
    ds = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=n, freq="15min"),
        "y": rng.randint(0, 2, n),
        "f1": rng.randn(n),
    })
    ds.to_parquet(prep_dir / "TEST_USDT.parquet")
    import json as _json
    with open(prep_dir / "TEST_USDT_meta.json", "w") as f:
        _json.dump({"feature_cols": ["f1"]}, f)

    with patch("training.worker.config") as mock_config, \
         patch("training.worker._training_config_hash", return_value="new_hash"), \
         patch("training.worker._run_feature_selection", return_value=["f1"]) as mock_fs, \
         patch("training.worker.train_symbol_rolling") as mock_train, \
         patch("training.worker.PREPARED_DIR", str(prep_dir)):

        mock_config.MODEL_DIR = str(model_dir)
        mock_config.ROLLING_RETRAIN = True

        mock_train.return_value = {
            "models_list": [{"cutoff_idx": 7000, "auc_val": 0.6}],
            "base_rate": 0.4,
            "trained_at": "2026-01-01T00:00:00",
            "feature_cols": ["f1"],
            "config_hash": "new_hash",
        }

        from training.worker import load_and_train as _lat
        # Should NOT raise — falls back to full retrain
        _lat("TEST/USDT", incremental=True, incremental_strict=False)
        mock_fs.assert_called_once()


# ---- Exit code tests ----


def test_main_returns_0_on_success():
    """All symbols succeed -> exit code 0."""
    from unittest.mock import patch
    from training.worker import main as _main

    with patch("training.worker.load_and_train", return_value={"base_rate": 0.4}), \
         patch("training.worker.config") as mock_config, \
         patch("training.worker.PREPARED_DIR", "/tmp/prepared"), \
         patch("training.worker.ensure_dir"), \
         patch("sys.argv", ["train.py"]):
        mock_config.SYMBOLS = ["SYM/USDT"]
        mock_config.XGB_PARAMS = {"nthread": 2}
        mock_config.ROLLING_RETRAIN = True
        # Pretend prepared data exists
        with patch("os.path.exists", return_value=True):
            result = _main()
    assert result == 0


def test_main_returns_1_on_all_failures():
    """All symbols fail -> exit code 1."""
    from unittest.mock import patch
    from training.worker import main as _main

    def _fail(*a, **kw):
        raise RuntimeError("boom")

    with patch("training.worker.load_and_train", side_effect=_fail), \
         patch("training.worker.config") as mock_config, \
         patch("training.worker.PREPARED_DIR", "/tmp/prepared"), \
         patch("training.worker.ensure_dir"), \
         patch("sys.argv", ["train.py"]):
        mock_config.SYMBOLS = ["SYM/USDT"]
        mock_config.XGB_PARAMS = {"nthread": 2}
        mock_config.ROLLING_RETRAIN = True
        with patch("os.path.exists", return_value=True):
            result = _main()
    assert result == 1


def test_main_returns_2_on_partial_with_strict():
    """Some symbols fail with --strict -> exit code 2."""
    from unittest.mock import patch
    from training.worker import main as _main

    call_count = [0]
    def _partial(*a, **kw):
        call_count[0] += 1
        if call_count[0] == 1:
            return {"base_rate": 0.4}
        raise RuntimeError("boom")

    with patch("training.worker.load_and_train", side_effect=_partial), \
         patch("training.worker.config") as mock_config, \
         patch("training.worker.PREPARED_DIR", "/tmp/prepared"), \
         patch("training.worker.ensure_dir"), \
         patch("training.worker.mp") as mock_mp, \
         patch("sys.argv", ["train.py", "--strict"]):
        mock_config.SYMBOLS = ["SYM1/USDT", "SYM2/USDT"]
        mock_config.XGB_PARAMS = {"nthread": 2}
        mock_config.ROLLING_RETRAIN = True
        mock_mp.cpu_count.return_value = 2  # force n_workers=1
        with patch("os.path.exists", return_value=True):
            result = _main()
    assert result == 2


def test_main_returns_0_on_partial_without_strict():
    """Some symbols fail without --strict -> exit code 0 (backward compat)."""
    from unittest.mock import patch
    from training.worker import main as _main

    call_count = [0]
    def _partial(*a, **kw):
        call_count[0] += 1
        if call_count[0] == 1:
            return {"base_rate": 0.4}
        raise RuntimeError("boom")

    with patch("training.worker.load_and_train", side_effect=_partial), \
         patch("training.worker.config") as mock_config, \
         patch("training.worker.PREPARED_DIR", "/tmp/prepared"), \
         patch("training.worker.ensure_dir"), \
         patch("training.worker.mp") as mock_mp, \
         patch("sys.argv", ["train.py"]):
        mock_config.SYMBOLS = ["SYM1/USDT", "SYM2/USDT"]
        mock_config.XGB_PARAMS = {"nthread": 2}
        mock_config.ROLLING_RETRAIN = True
        mock_mp.cpu_count.return_value = 2  # force n_workers=1
        with patch("os.path.exists", return_value=True):
            result = _main()
    assert result == 0


def test_main_returns_3_on_incompatible():
    """IncrementalIncompatibleError -> exit code 3."""
    from unittest.mock import patch
    from training.worker import main as _main
    from train import IncrementalIncompatibleError

    def _incompat(*a, **kw):
        raise IncrementalIncompatibleError("SYM/USDT", "config hash changed")

    with patch("training.worker.load_and_train", side_effect=_incompat), \
         patch("training.worker.config") as mock_config, \
         patch("training.worker.PREPARED_DIR", "/tmp/prepared"), \
         patch("training.worker.ensure_dir"), \
         patch("sys.argv", ["train.py", "--incremental"]):
        mock_config.SYMBOLS = ["SYM/USDT"]
        mock_config.XGB_PARAMS = {"nthread": 2}
        mock_config.ROLLING_RETRAIN = True
        with patch("os.path.exists", return_value=True):
            result = _main()
    assert result == 3


def test_status_3_dominates_other_failures():
    """Status 3 (incompatible) dominates status 1/2 (failures)."""
    from unittest.mock import patch
    from training.worker import main as _main
    from train import IncrementalIncompatibleError

    call_count = [0]
    def _mixed(*a, **kw):
        call_count[0] += 1
        if call_count[0] == 1:
            raise IncrementalIncompatibleError("SYM1/USDT", "config changed")
        raise RuntimeError("boom")

    with patch("training.worker.load_and_train", side_effect=_mixed), \
         patch("training.worker.config") as mock_config, \
         patch("training.worker.PREPARED_DIR", "/tmp/prepared"), \
         patch("training.worker.ensure_dir"), \
         patch("training.worker.mp") as mock_mp, \
         patch("sys.argv", ["train.py", "--incremental", "--strict"]):
        mock_config.SYMBOLS = ["SYM1/USDT", "SYM2/USDT"]
        mock_config.XGB_PARAMS = {"nthread": 2}
        mock_config.ROLLING_RETRAIN = True
        mock_mp.cpu_count.return_value = 2  # force n_workers=1
        with patch("os.path.exists", return_value=True):
            result = _main()
    assert result == 3


# ---- _run_feature_selection test ----


def test_run_feature_selection_strips_alt_data():
    """_run_feature_selection strips ALT_DATA_FEATURES from the result."""
    from unittest.mock import patch
    from train import _run_feature_selection, ALT_DATA_FEATURES

    all_cols = ["f1", "f2", "fear_greed", "defi_tvl_change_7d", "f3"]
    rng = np.random.RandomState(42)
    n = 100
    ds = pd.DataFrame({
        "y": rng.randint(0, 2, n),
        **{c: rng.randn(n) for c in all_cols},
    })

    with patch("training.core.select_features", return_value=all_cols):
        result = _run_feature_selection(ds, all_cols)

    assert "fear_greed" not in result
    assert "defi_tvl_change_7d" not in result
    assert "f1" in result
    assert "f2" in result
    assert "f3" in result


# ── F3: Sliding window cap ──

def test_sliding_window_caps_train_size(monkeypatch):
    """F3: With MAX_TRAIN_BARS set, training window must not exceed cap."""
    monkeypatch.setattr(config, "MAX_TRAIN_BARS", 5000)
    from training.core import train_symbol_rolling

    n = config.MIN_TRAIN_BARS + config.VAL_BARS + config.RETRAIN_PERIOD * 5 + config.H + 100
    rng = np.random.RandomState(42)
    feature_cols = [f"f{i}" for i in range(10)]
    prices = 100.0 + np.cumsum(rng.normal(0, 0.1, n))
    prices = np.maximum(prices, 10.0)
    ds = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=n, freq="15min"),
        "open": prices, "high": prices + 1, "low": prices - 1,
        "close": prices, "volume": rng.uniform(100, 1000, n),
        "atr14": np.full(n, 2.0), "adx14": rng.uniform(15, 40, n),
        "ema200": prices - 5.0, "vol_regime_pct": np.full(n, 0.5),
        "y": rng.randint(0, 2, n),
        **{f: rng.randn(n) for f in feature_cols},
    })

    result = train_symbol_rolling("TEST/USDT", ds, feature_cols)
    assert result is not None
    for m in result["models_list"]:
        assert m["train_size"] <= 5000 + 100, \
            f"Window train_size {m['train_size']} exceeds MAX_TRAIN_BARS=5000"


def test_sliding_window_none_preserves_expanding(monkeypatch):
    """F3: MAX_TRAIN_BARS=None must preserve current expanding behavior."""
    monkeypatch.setattr(config, "MAX_TRAIN_BARS", None)
    from training.core import train_symbol_rolling

    n = config.MIN_TRAIN_BARS + config.VAL_BARS + config.RETRAIN_PERIOD * 3 + config.H + 100
    rng = np.random.RandomState(42)
    feature_cols = [f"f{i}" for i in range(10)]
    prices = 100.0 + np.cumsum(rng.normal(0, 0.1, n))
    prices = np.maximum(prices, 10.0)
    ds = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=n, freq="15min"),
        "open": prices, "high": prices + 1, "low": prices - 1,
        "close": prices, "volume": rng.uniform(100, 1000, n),
        "atr14": np.full(n, 2.0), "adx14": rng.uniform(15, 40, n),
        "ema200": prices - 5.0, "vol_regime_pct": np.full(n, 0.5),
        "y": rng.randint(0, 2, n),
        **{f: rng.randn(n) for f in feature_cols},
    })

    result = train_symbol_rolling("TEST/USDT", ds, feature_cols)
    assert result is not None
    last_window = result["models_list"][-1]
    # Expanding from bar 0 → train_size should be much larger than MIN_TRAIN_BARS
    assert last_window["train_size"] > config.MIN_TRAIN_BARS


def test_retrain_period_in_config_hash(monkeypatch):
    """Phase 2: Changing RETRAIN_PERIOD must change config hash (force full retrain)."""
    from training.core import _training_config_hash
    h1 = _training_config_hash()
    monkeypatch.setattr(config, "RETRAIN_PERIOD", config.RETRAIN_PERIOD + 100)
    h2 = _training_config_hash()
    assert h1 != h2, "Config hash must change when RETRAIN_PERIOD changes"


def test_max_train_bars_in_config_hash(monkeypatch):
    """F3: Changing MAX_TRAIN_BARS must change config hash (force full retrain)."""
    from training.core import _training_config_hash
    monkeypatch.setattr(config, "MAX_TRAIN_BARS", None)
    h1 = _training_config_hash()
    monkeypatch.setattr(config, "MAX_TRAIN_BARS", 5000)
    h2 = _training_config_hash()
    assert h1 != h2, "Config hash must change when MAX_TRAIN_BARS changes"


def test_max_train_bars_none_preserves_hash(monkeypatch):
    """F3: MAX_TRAIN_BARS=None must not change existing config hash."""
    from training.core import _training_config_hash
    # Hash without attribute (simulates old code)
    monkeypatch.setattr(config, "MAX_TRAIN_BARS", None)
    h_none = _training_config_hash()
    # Hash should be deterministic
    h_none2 = _training_config_hash()
    assert h_none == h_none2


def test_training_config_hash_includes_max_features():
    """Bug 4: _training_config_hash must include MAX_FEATURES_PER_MODEL so that
    changing the feature cap triggers a full retrain in incremental mode."""
    from training.core import _training_config_hash

    orig = config.MAX_FEATURES_PER_MODEL
    try:
        config.MAX_FEATURES_PER_MODEL = 60
        hash_60 = _training_config_hash()

        config.MAX_FEATURES_PER_MODEL = 50
        hash_50 = _training_config_hash()
    finally:
        config.MAX_FEATURES_PER_MODEL = orig

    assert hash_60 != hash_50, \
        "Config hash must change when MAX_FEATURES_PER_MODEL changes"


def test_training_config_hash_includes_label_params():
    """Bug 2: _training_config_hash must include all label-defining parameters."""
    from training.core import _training_config_hash

    label_params = [
        ("SL_MULT", 99.0),
        ("TP_MULT", 99.0),
        ("STALE_THRESHOLD", -0.999),
        ("STALE_VOL_SENSITIVITY", 99.0),
        ("TIME_LIMIT_EARLY", 999),
        ("ENABLE_SHORTS", not config.ENABLE_SHORTS),
        ("USE_EMA_FILTER", not config.USE_EMA_FILTER),
        ("FEE_ENTRY", 0.999),
        ("FEE_EXIT", 0.999),
        ("SLIPPAGE_ALPHA", 0.999),
    ]
    baseline = _training_config_hash()
    for param_name, new_val in label_params:
        orig = getattr(config, param_name)
        try:
            setattr(config, param_name, new_val)
            changed = _training_config_hash()
        finally:
            setattr(config, param_name, orig)
        assert changed != baseline, \
            f"Changing {param_name} did not change config hash"


# ── F4: Multi-model feature selection ──

def test_select_features_uses_multiple_model_types():
    """F4: Feature selection must use all available model types, not just XGB."""
    import inspect
    src = inspect.getsource(select_features)
    assert "get_available_model_types" in src or "model_types" in src, \
        "select_features must reference multiple model types"


def test_select_features_aggregates_importance():
    """F4: With multiple model types, features selected by aggregate rank."""
    np.random.seed(42)
    n = 30000
    X = pd.DataFrame({f"f{i}": np.random.randn(n) for i in range(15)})
    y = pd.Series(np.random.randint(0, 2, n))
    selected = select_features(X, y, list(X.columns))
    assert len(selected) >= 10


def test_trade_dir_survives_feature_selection():
    """F4: trade_dir must not be pruned by correlation with px_over_ema200."""
    np.random.seed(42)
    n = 30000
    base = np.random.randn(n)
    X = pd.DataFrame({
        "px_over_ema200": base,
        "trade_dir": np.where(base > 0, 1, -1),  # correlated with px_over_ema200
        **{f"f{i}": np.random.randn(n) for i in range(12)},
    })
    y = pd.Series(np.random.randint(0, 2, n))
    selected = select_features(X, y, list(X.columns))
    assert "trade_dir" in selected, "trade_dir must survive feature selection (PROTECTED_FEATURES)"


# ── Bug Audit 2026-04-04: Metadata mismatch after --max-windows pruning ──


def test_metadata_updated_after_max_windows_pruning(tmp_path):
    """Bug 3: After --max-windows pruning, .meta.json must reflect the pruned
    model count and AUC range, not the full pre-pruning values."""
    from unittest.mock import patch
    import json as _json

    feature_cols = ["f1", "f2"]
    raw_feature_cols = ["f1", "f2", "f3"]

    # Create a saved model with 2 windows (existing)
    models_list_existing = [
        {"cutoff_idx": 1000, "auc_val": 0.55, "models": {}},
        {"cutoff_idx": 2000, "auc_val": 0.58, "models": {}},
    ]
    saved_model = {
        "feature_cols": feature_cols,
        "config_hash": "fake_hash",
        "models_list": models_list_existing,
    }
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    dump(saved_model, model_dir / "TEST_USDT.joblib")

    # Create prepared data
    prep_dir = tmp_path / "prepared"
    prep_dir.mkdir()
    n = 1000
    rng = np.random.RandomState(42)
    ds = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=n, freq="15min"),
        "y": rng.randint(0, 2, n),
        **{f: rng.randn(n) for f in raw_feature_cols},
    })
    ds.to_parquet(prep_dir / "TEST_USDT.parquet")
    with open(prep_dir / "TEST_USDT_meta.json", "w") as f:
        _json.dump({"feature_cols": raw_feature_cols}, f)

    # Training returns 5 windows total
    models_list_5 = [
        {"cutoff_idx": 1000 * (i + 1), "auc_val": 0.60 + 0.02 * i, "models": {}}
        for i in range(5)
    ]

    with patch("training.worker.config") as mock_config, \
         patch("training.worker._training_config_hash", return_value="fake_hash"), \
         patch("training.worker.select_features") as mock_select, \
         patch("training.worker.train_symbol_rolling") as mock_train, \
         patch("training.worker.PREPARED_DIR", str(prep_dir)):

        mock_config.MODEL_DIR = str(model_dir)
        mock_config.ROLLING_RETRAIN = True

        mock_train.return_value = {
            "models_list": list(models_list_5),  # copy to avoid mutation issues
            "base_rate": 0.4,
            "trained_at": "2026-01-01T00:00:00",
            "feature_cols": feature_cols,
            "config_hash": "fake_hash",
        }

        from training.worker import load_and_train as _lat
        _lat("TEST/USDT", n_workers=1, incremental=True, max_windows=3)

    # Read the saved metadata
    meta_path = model_dir / "TEST_USDT.meta.json"
    with open(meta_path) as f:
        meta = _json.load(f)

    # After pruning to 3 windows, metadata must show n_models=3
    assert meta["n_models"] == 3, (
        f"Metadata n_models should be 3 after pruning, got {meta['n_models']}"
    )
    # AUC range should be from the LAST 3 windows only (indices 2,3,4)
    expected_min_auc = 0.60 + 0.02 * 2  # = 0.64
    expected_max_auc = 0.60 + 0.02 * 4  # = 0.68
    assert abs(meta["auc_range"][0] - expected_min_auc) < 0.001, (
        f"auc_range[0] should be {expected_min_auc}, got {meta['auc_range'][0]}"
    )
    assert abs(meta["auc_range"][1] - expected_max_auc) < 0.001, (
        f"auc_range[1] should be {expected_max_auc}, got {meta['auc_range'][1]}"
    )