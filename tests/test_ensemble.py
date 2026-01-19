"""Tests for ensemble.py: rank averaging, calibration.

Mocks xgboost/lightgbm/catboost if not installed locally.
"""
import sys
import types

# Mock ML libraries not installed locally
for mod_name in ["xgboost", "lightgbm", "catboost"]:
    if mod_name not in sys.modules:
        mock = types.ModuleType(mod_name)
        # Provide minimal XGBClassifier stub for ensemble.py import
        if mod_name == "xgboost":
            mock.XGBClassifier = type("XGBClassifier", (), {})
        sys.modules[mod_name] = mock

import numpy as np
import pytest

from ensemble import rank_average, rank_average_cdf, predict_ensemble, predict_ensemble_single, fit_calibrator, apply_calibrator


def test_rank_average_single_model():
    """Rank average with 1 model should preserve relative ordering."""
    probs = [np.array([0.3, 0.5, 0.7, 0.9])]
    result = rank_average(probs)
    assert result.shape == (4,)
    assert np.all(np.diff(result) > 0)


def test_rank_average_multiple_models():
    """Rank average with 3 models should combine rankings."""
    probs = [
        np.array([0.4, 0.5, 0.6]),
        np.array([0.3, 0.7, 0.5]),
        np.array([0.45, 0.55, 0.65]),
    ]
    result = rank_average(probs)
    assert result.shape == (3,)
    assert np.all((result >= 0) & (result <= 1))


def test_rank_average_identical_models():
    """If all models agree, rank average should preserve their ordering."""
    base = np.array([0.2, 0.4, 0.6, 0.8])
    probs = [base, base.copy(), base.copy()]
    result = rank_average(probs)
    assert np.all(np.diff(result) > 0)


def test_predict_ensemble_single():
    """Single-row prediction should return a scalar probability."""
    class MockModel:
        n_features_in_ = 3
        def predict_proba(self, X):
            return np.array([[0.4, 0.6]])
    models = {"xgb": MockModel(), "lgbm": MockModel()}
    X = np.zeros((1, 3))
    p = predict_ensemble_single(models, X)
    assert isinstance(p, float)
    assert 0.0 <= p <= 1.0


def test_fit_calibrator_sufficient_data():
    """Calibrator should fit with enough data."""
    np.random.seed(42)
    probs = np.sort(np.random.uniform(0.3, 0.7, 50))
    labels = (probs > 0.5).astype(int)
    cal = fit_calibrator(probs, labels)
    assert cal is not None


def test_fit_calibrator_insufficient_data():
    """Calibrator should return None with too few samples."""
    cal = fit_calibrator(np.array([0.5] * 5), np.array([1] * 5))
    assert cal is None


def test_apply_calibrator():
    """Calibrator should transform probabilities."""
    np.random.seed(42)
    probs = np.sort(np.random.uniform(0.3, 0.7, 50))
    labels = (probs > 0.5).astype(int)
    cal = fit_calibrator(probs, labels)
    if cal is not None:
        result = apply_calibrator(cal, probs)
        assert result.shape == probs.shape
        assert np.all((result >= 0) & (result <= 1))


# ── C1: CDF-based ranking unification tests ──

def test_rank_average_cdf_matches_single_row():
    """C1: CDF-ranked batch output should match single-row CDF prediction for each row."""
    class MockModel:
        def __init__(self, offset=0.0):
            self._offset = offset
        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0] - self._offset,
                                    X[:, 0] + self._offset])

    models = {"xgb": MockModel(0.0), "lgbm": MockModel(0.05)}
    # Build val_cdfs from some validation data
    val_X = np.random.RandomState(42).uniform(0.2, 0.8, (100, 1))
    val_cdfs = {}
    for mtype, model in models.items():
        val_cdfs[mtype] = np.sort(model.predict_proba(val_X)[:, 1])

    # Batch prediction with CDF ranking
    test_X = np.array([[0.3], [0.5], [0.7], [0.9]])
    batch_result = predict_ensemble(models, test_X, val_cdfs=val_cdfs)

    # Single-row predictions
    for i in range(len(test_X)):
        single_result = predict_ensemble_single(models, test_X[i:i+1], val_cdfs=val_cdfs)
        assert abs(batch_result[i] - single_result) < 1e-6, \
            f"Row {i}: batch={batch_result[i]:.6f} vs single={single_result:.6f}"


def test_rank_average_cdf_no_timing():
    """C1: CDF-ranked output for row A should not change when batch composition changes."""
    probs_xgb = np.array([0.3, 0.5, 0.7])
    probs_lgbm = np.array([0.35, 0.55, 0.65])
    val_cdfs = {
        "xgb": np.sort(np.random.RandomState(42).uniform(0.2, 0.8, 100)),
        "lgbm": np.sort(np.random.RandomState(43).uniform(0.2, 0.8, 100)),
    }

    # Batch [A, B, C]
    result_abc = rank_average_cdf([probs_xgb, probs_lgbm], val_cdfs, ["xgb", "lgbm"])

    # Batch [A, B] (row C removed)
    result_ab = rank_average_cdf(
        [probs_xgb[:2], probs_lgbm[:2]], val_cdfs, ["xgb", "lgbm"]
    )

    # Row A's output should be identical regardless of batch
    assert abs(result_abc[0] - result_ab[0]) < 1e-10, \
        f"Row A differs: {result_abc[0]} vs {result_ab[0]} (timing detected)"


def test_predict_ensemble_with_val_cdfs_range():
    """C1: CDF-ranked outputs should be in [1/(n+1), n/(n+1)] range."""
    class MockModel:
        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    models = {"xgb": MockModel()}
    n_val = 100
    val_cdfs = {"xgb": np.sort(np.random.RandomState(42).uniform(0.2, 0.8, n_val))}

    test_X = np.random.RandomState(99).uniform(0.1, 0.9, (50, 1))
    result = predict_ensemble(models, test_X, val_cdfs=val_cdfs)

    lo = 1.0 / (n_val + 1)
    hi = (n_val + 1) / (n_val + 1)  # values beyond CDF range can reach 1.0
    assert np.all(result >= lo - 1e-10), f"Min {result.min()} below {lo}"
    assert np.all(result <= hi + 1e-10), f"Max {result.max()} above {hi}"
    # Verify it's NOT using legacy range where min would be 1/n
    # CDF range uses 1/(n+1) as minimum step
    assert result.min() < 0.02, "Min value too high — may not be using CDF ranking"


def test_predict_ensemble_without_val_cdfs_backward_compat():
    """Without val_cdfs, predict_ensemble should use raw probability averaging."""
    class MockModel:
        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    models = {"xgb": MockModel()}
    test_X = np.array([[0.3], [0.5], [0.7], [0.9]])

    result = predict_ensemble(models, test_X)  # no val_cdfs
    # After H4 fix: raw average, values should match input probs
    expected = test_X[:, 0]
    np.testing.assert_allclose(result, expected, atol=0.01)


def test_predict_ensemble_no_val_cdfs_uses_raw_average():
    """Without val_cdfs, predict_ensemble should return raw probability average,
    NOT intra-batch rankdata (which causes timing bias)."""
    class MockModel:
        def __init__(self, probs):
            self._probs = probs
        def predict_proba(self, X):
            return np.column_stack([1 - self._probs, self._probs])

    probs_a = np.array([0.1, 0.9, 0.5])
    probs_b = np.array([0.2, 0.8, 0.4])

    expected = np.mean([probs_a, probs_b], axis=0)

    models = {"xgb": MockModel(probs_a), "lgbm": MockModel(probs_b)}
    X_dummy = np.zeros((3, 1))
    result = predict_ensemble(models, X_dummy, val_cdfs=None)

    np.testing.assert_allclose(result, expected, atol=0.01)


# ── Bug 6: CDF Fallback Uses Intra-Batch timing ──

def test_rank_average_cdf_missing_cdf_uses_raw_probs():
    """When a model type is missing from val_cdfs, fallback should use raw probs (no intra-batch ranking)."""
    raw = np.array([0.1, 0.5, 0.9])
    prob_arrays = [raw]
    mtypes = ["unknown_model"]
    val_cdfs = {"xgb": np.array([0.2, 0.4, 0.6, 0.8])}  # no "unknown_model" key

    result = rank_average_cdf(prob_arrays, val_cdfs, mtypes)

    # Should return raw probabilities, not intra-batch ranks
    np.testing.assert_allclose(result, raw, atol=1e-10,
        err_msg="Missing CDF should use raw probs, not intra-batch ranking (timing)")

    # Verify row-independence: changing other rows shouldn't affect first row
    raw2 = np.array([0.1, 0.2])  # different batch composition
    result2 = rank_average_cdf([raw2], val_cdfs, mtypes)
    assert abs(result[0] - result2[0]) < 1e-10, \
        "First row's output changed with batch composition — timing detected"


# ── Bug 10: Batch predict_ensemble NaN Propagation ──

def test_predict_ensemble_partial_nan_per_row_handling():
    """Batch predict_ensemble should handle per-row NaN without dropping entire model."""
    models = {"bad": _FeatureNaNModel(), "good": _ConstModel(0.7)}
    X = np.array([[0.3, 0], [1.0, 0], [0.6, 0]])
    val_X = np.random.RandomState(42).uniform(0.2, 0.8, (100, 2))
    val_cdfs = {}
    for mtype, model in models.items():
        val_cdfs[mtype] = np.sort(model.predict_proba(val_X)[:, 1])

    result = predict_ensemble(models, X, val_cdfs=val_cdfs)

    # No NaN in output (ConstModel covers all rows)
    assert not np.any(np.isnan(result)), f"Output contains NaN: {result}"
    # Shape correct
    assert result.shape == (3,)
    # Values in valid range
    assert np.all((result >= 0) & (result <= 1))

    # Per-row batch must match single-row prediction
    for i in range(3):
        single = predict_ensemble_single(models, X[i:i+1], val_cdfs=val_cdfs)
        assert abs(result[i] - single) < 1e-6, \
            f"Row {i}: batch={result[i]:.6f} vs single={single:.6f}"


# ── A1: Model failure must return NaN, not 0.5 ──

def test_predict_ensemble_single_all_fail_returns_nan():
    """A1: All-model failure must return NaN, not 0.5."""
    class FailModel:
        def predict_proba(self, X):
            raise RuntimeError("model crashed")
    models = {"xgb": FailModel(), "lgbm": FailModel(), "catboost": FailModel()}
    p = predict_ensemble_single(models, np.zeros((1, 3)))
    assert np.isnan(p), f"Expected NaN, got {p}"


def test_predict_ensemble_single_all_nan_returns_nan():
    """A1: All-NaN predictions must return NaN, not 0.5."""
    class NaNModel:
        def predict_proba(self, X):
            return np.array([[0.5, float("nan")]])
    models = {"xgb": NaNModel(), "lgbm": NaNModel()}
    p = predict_ensemble_single(models, np.zeros((1, 3)))
    assert np.isnan(p), f"Expected NaN, got {p}"


# ── F6: Batch predict_ensemble must return NaN on all-fail (parity with single-row) ──

def test_predict_ensemble_batch_all_fail_returns_nan():
    """F6: Batch predict_ensemble must return NaN (not 0.5) when all models fail."""
    class FailModel:
        def predict_proba(self, X):
            raise RuntimeError("model crashed")
    models = {"xgb": FailModel(), "lgbm": FailModel()}
    result = predict_ensemble(models, np.zeros((5, 3)))
    assert np.all(np.isnan(result)), f"Expected all NaN, got {result}"


def test_predict_ensemble_batch_all_nan_returns_nan():
    """F6: Batch predict_ensemble must return NaN when all models produce NaN."""
    class NaNModel:
        def predict_proba(self, X):
            n = X.shape[0]
            probs = np.full(n, float("nan"))
            return np.column_stack([1 - probs, probs])
    models = {"xgb": NaNModel(), "lgbm": NaNModel()}
    result = predict_ensemble(models, np.zeros((4, 2)))
    assert np.all(np.isnan(result)), f"Expected all NaN, got {result}"


def test_backtest_vectorized_filter_rejects_nan():
    """F6: NaN predictions must be blocked by the vectorized signal filter (IEEE 754)."""
    prob = np.array([0.6, np.nan, 0.7, np.nan, 0.65])
    br = np.full(5, 0.45)
    valid = prob >= br + 0.05  # NaN >= anything → False
    assert not valid[1] and not valid[3], "NaN must be rejected by >= comparison"
    assert valid[0] and valid[2] and valid[4], "Valid probs should pass"


def test_apply_calibrator_passes_nan_through():
    """F6: apply_calibrator must return NaN for NaN input, not crash IsotonicRegression."""
    np.random.seed(42)
    probs = np.sort(np.random.uniform(0.3, 0.7, 50))
    cal = fit_calibrator(probs, (probs > 0.5).astype(int))
    assert cal is not None
    nan_input = np.array([0.3, np.nan, 0.6, np.nan])
    result = apply_calibrator(cal, nan_input)
    assert np.isnan(result[1]) and np.isnan(result[3]), "NaN inputs must pass through"
    assert not np.isnan(result[0]) and not np.isnan(result[2]), "Valid inputs must be calibrated"


def test_rank_average_cdf_nan_propagation():
    """F6: rank_average_cdf must propagate NaN, not silently treat as max-rank."""
    probs_with_nan = np.array([0.3, np.nan, 0.7])
    val_cdfs = {"xgb": np.sort(np.random.RandomState(42).uniform(0.2, 0.8, 100))}
    result = rank_average_cdf([probs_with_nan], val_cdfs, ["xgb"])
    assert np.isnan(result[1]), f"NaN input should produce NaN output, got {result[1]}"
    assert not np.isnan(result[0]) and not np.isnan(result[2])


# ── Bug 1: Per-row NaN handling parity tests ──

# Feature-dependent mock: NaN depends on X[:,0] value, not batch position.
# This ensures single-row calls produce the same NaN pattern as batch calls.

class _FeatureNaNModel:
    """Returns NaN when X[:,0] == 1.0, otherwise uses X[:,0] as probability."""
    def predict_proba(self, X):
        probs = np.where(X[:, 0] == 1.0, float("nan"), X[:, 0])
        return np.column_stack([1 - probs, probs])


class _ConstModel:
    """Always returns constant probability."""
    def __init__(self, p=0.7):
        self._p = p
    def predict_proba(self, X):
        probs = np.full(X.shape[0], self._p)
        return np.column_stack([1 - probs, probs])


def test_predict_ensemble_partial_nan_keeps_good_rows():
    """Bug 1: Partial NaN model should not be dropped entirely (fallback path)."""
    models = {"bad": _FeatureNaNModel(), "good": _ConstModel(0.7)}
    # Row 0: bad=0.3, good=0.7; Row 1: bad=NaN, good=0.7; Row 2: bad=0.6, good=0.7
    X = np.array([[0.3, 0], [1.0, 0], [0.6, 0]])

    # No val_cdfs → fallback path (NaN-safe mean)
    result = predict_ensemble(models, X)

    assert result.shape == (3,)
    assert not np.any(np.isnan(result)), f"Output contains NaN: {result}"
    # Batch must match per-row single predictions
    for i in range(3):
        single = predict_ensemble_single(models, X[i:i+1])
        assert abs(result[i] - single) < 1e-6, \
            f"Row {i}: batch={result[i]:.6f} vs single={single:.6f}"


def test_predict_ensemble_partial_nan_with_val_cdfs():
    """Bug 1: Partial NaN with val_cdfs, batch must match single-row for each row."""
    models = {"bad": _FeatureNaNModel(), "good": _ConstModel(0.7)}
    X = np.array([[0.3, 0], [1.0, 0], [0.6, 0]])
    val_X = np.random.RandomState(42).uniform(0.2, 0.8, (100, 2))
    val_cdfs = {}
    for mtype, model in models.items():
        val_cdfs[mtype] = np.sort(model.predict_proba(val_X)[:, 1])

    result = predict_ensemble(models, X, val_cdfs=val_cdfs)

    assert result.shape == (3,)
    assert not np.any(np.isnan(result))
    for i in range(3):
        single = predict_ensemble_single(models, X[i:i+1], val_cdfs=val_cdfs)
        assert abs(result[i] - single) < 1e-6, \
            f"Row {i}: batch={result[i]:.6f} vs single={single:.6f}"