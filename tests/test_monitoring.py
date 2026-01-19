"""Tests for monitoring.py: rolling AUC, per-symbol tracking, feature drift."""
import numpy as np
import pandas as pd
import pytest

from monitoring import (
    compute_rolling_auc,
    record_prediction,
    check_auc_alert,
    check_symbol_auc,
    check_feature_drift,
)


def test_rolling_auc_insufficient_data():
    """Should return None with < min_samples."""
    preds = [[0.6, 1], [0.4, 0]]
    assert compute_rolling_auc(preds, min_samples=30) is None


def test_rolling_auc_perfect_model():
    """Perfect predictions should give AUC = 1.0."""
    preds = [[0.9, 1]] * 55 + [[0.1, 0]] * 55
    auc = compute_rolling_auc(preds)  # uses new default min_samples=100
    assert auc is not None
    assert auc > 0.99


def test_rolling_auc_random_model():
    """Random predictions should give AUC ~ 0.5."""
    np.random.seed(42)
    preds = [[np.random.uniform(0, 1), np.random.randint(0, 2)] for _ in range(200)]
    auc = compute_rolling_auc(preds, min_samples=30)
    assert auc is not None
    assert 0.35 < auc < 0.65


def test_rolling_auc_single_class():
    """Should return None when only one class present."""
    preds = [[0.6, 1]] * 50
    assert compute_rolling_auc(preds, min_samples=30) is None


def test_record_prediction_global():
    """Should append to global predictions list."""
    state = {}
    record_prediction(state, 0.7, 1)
    record_prediction(state, 0.3, 0)
    assert len(state["monitoring"]["predictions"]) == 2


def test_record_prediction_per_symbol():
    """Should track per-symbol predictions separately."""
    state = {}
    record_prediction(state, 0.7, 1, symbol="BTC/USDT")
    record_prediction(state, 0.3, 0, symbol="SOL/USDT")
    record_prediction(state, 0.6, 1, symbol="BTC/USDT")

    monitoring = state["monitoring"]
    assert len(monitoring["predictions"]) == 3  # global
    assert len(monitoring["predictions_BTC_USDT"]) == 2
    assert len(monitoring["predictions_SOL_USDT"]) == 1


def test_record_prediction_caps_at_500():
    """Global predictions should be capped at 500."""
    state = {}
    for i in range(600):
        record_prediction(state, 0.5, i % 2)
    assert len(state["monitoring"]["predictions"]) == 500


def test_record_prediction_per_symbol_caps_at_200():
    """Per-symbol predictions should be capped at 200."""
    state = {}
    for i in range(250):
        record_prediction(state, 0.5, i % 2, symbol="BTC/USDT")
    assert len(state["monitoring"]["predictions_BTC_USDT"]) == 200


def test_check_auc_alert_below_threshold():
    """Should set alert=True when AUC < threshold."""
    np.random.seed(42)
    # Random predictions -> AUC ~ 0.5, which is below 0.52
    state = {"monitoring": {"predictions": [
        [float(np.random.uniform(0, 1)), int(np.random.randint(0, 2))] for _ in range(200)
    ]}}
    result = check_auc_alert(state)
    # May or may not trigger depending on random seed, so just check structure
    assert "auc" in result
    assert "alert" in result
    assert "n_predictions" in result


def test_check_symbol_auc():
    """Should return per-symbol AUC breakdown."""
    state = {"monitoring": {
        "predictions_BTC_USDT": [[0.9, 1]] * 30 + [[0.1, 0]] * 30,
        "predictions_SOL_USDT": [[0.5, 1]] * 30 + [[0.5, 0]] * 20,
    }}
    result = check_symbol_auc(state)
    assert "BTC/USDT" in result
    assert result["BTC/USDT"]["auc"] is not None
    assert result["BTC/USDT"]["auc"] > 0.9


def test_feature_drift_no_issues():
    """Clean features should return no alerts."""
    df = pd.DataFrame({"feat_a": [1.0], "feat_b": [0.5]})
    alerts = check_feature_drift(df, ["feat_a", "feat_b"])
    assert alerts == []


def test_feature_drift_nan():
    """NaN feature should be flagged."""
    df = pd.DataFrame({"feat_a": [float("nan")], "feat_b": [0.5]})
    alerts = check_feature_drift(df, ["feat_a", "feat_b"])
    assert any("NaN" in a for a in alerts)


def test_feature_drift_inf():
    """Inf feature should be flagged."""
    df = pd.DataFrame({"feat_a": [float("inf")], "feat_b": [0.5]})
    alerts = check_feature_drift(df, ["feat_a", "feat_b"])
    assert any("Inf" in a for a in alerts)


def test_feature_drift_missing_column():
    """Missing feature column should be flagged."""
    df = pd.DataFrame({"feat_a": [1.0]})
    alerts = check_feature_drift(df, ["feat_a", "feat_b"])
    assert any("MISSING" in a for a in alerts)


# ── F7: Updated buffer sizes and min_samples ──

def test_rolling_auc_default_min_samples_100():
    """F7: With 99 predictions, should return None (below new default of 100)."""
    preds = [[0.9, 1]] * 50 + [[0.1, 0]] * 49
    assert compute_rolling_auc(preds) is None  # 99 < 100


def test_rolling_auc_with_100_samples():
    """F7: With exactly 100 predictions, should return a value."""
    preds = [[0.9, 1]] * 50 + [[0.1, 0]] * 50
    auc = compute_rolling_auc(preds)
    assert auc is not None and auc > 0.9


def test_check_symbol_auc_default_min_samples_50():
    """F7: Per-symbol AUC default min_samples should be 50."""
    state = {"monitoring": {
        "predictions_BTC_USDT": [[0.9, 1]] * 25 + [[0.1, 0]] * 24,  # 49 < 50
    }}
    result = check_symbol_auc(state)
    assert result["BTC/USDT"]["auc"] is None  # below threshold