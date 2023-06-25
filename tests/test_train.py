import numpy as np
import pandas as pd
import pytest

from train import purge_and_embargo, select_features


def test_purge_removes_bars_near_val():
    train_idx = np.arange(100)
    H = 10
    val_start = 80
    result = purge_and_embargo(train_idx, val_start, H)
    # Should remove bars from val_start-H to end
    assert result.max() < val_start - H
    assert len(result) == val_start - H


def test_purge_with_zero_val_start():
    train_idx = np.arange(50)
    result = purge_and_embargo(train_idx, val_start=0, H=10)
    assert len(result) == 0


def test_purge_preserves_early_data():
    train_idx = np.arange(1000)
    result = purge_and_embargo(train_idx, val_start=900, H=48)
    assert len(result) == 900 - 48
    assert result[0] == 0
    assert result[-1] == 900 - 48 - 1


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