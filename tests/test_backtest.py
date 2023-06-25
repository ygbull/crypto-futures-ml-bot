import numpy as np
import pandas as pd
import pytest

from backtest import build_rolling_predictions, backtest_bidirectional_quant
import config


def _make_test_ds(n=5000):
    """Minimal dataframe with columns needed by backtest."""
    np.random.seed(42)
    prices = 100.0 + np.cumsum(np.random.normal(0, 0.3, n))
    prices = np.maximum(prices, 10.0)
    atr = np.full(n, 2.0)

    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="15min"),
        "open": prices,
        "high": prices + np.random.uniform(0, 1.5, n),
        "low": prices - np.random.uniform(0, 1.5, n),
        "close": prices,
        "volume": np.random.uniform(1000, 5000, n),
        "atr14": atr,
        "adx14": np.random.uniform(15, 40, n),
        "ema200": prices - 5.0,  # slightly below -> long bias
    })


def _make_mock_model():
    """Create a simple mock model with predict_proba."""
    class MockModel:
        def predict_proba(self, X):
            n = X.shape[0]
            # Return probabilities that alternate between bullish and neutral
            p = np.random.RandomState(42).uniform(0.3, 0.8, n)
            return np.column_stack([1 - p, p])
    return MockModel()


def test_build_rolling_predictions_shape():
    ds = _make_test_ds(1000)
    feature_cols = ["atr14", "adx14"]
    models_list = [
        {"cutoff_idx": 100, "model": _make_mock_model(), "base_rate": 0.40},
        {"cutoff_idx": 500, "model": _make_mock_model(), "base_rate": 0.42},
    ]
    prob, base_rates = build_rolling_predictions(ds, models_list, feature_cols)
    assert prob.shape == (1000,)
    assert base_rates.shape == (1000,)


def test_build_rolling_predictions_default_before_first_model():
    ds = _make_test_ds(1000)
    feature_cols = ["atr14", "adx14"]
    models_list = [
        {"cutoff_idx": 500, "model": _make_mock_model(), "base_rate": 0.40},
    ]
    prob, base_rates = build_rolling_predictions(ds, models_list, feature_cols)
    # Before first model cutoff, probabilities should be default 0.5
    assert all(prob[:500] == 0.5)
    # After cutoff, should be model predictions (not 0.5)
    assert not all(prob[500:] == 0.5)


def test_build_rolling_predictions_base_rates_segments():
    ds = _make_test_ds(1000)
    feature_cols = ["atr14", "adx14"]
    models_list = [
        {"cutoff_idx": 200, "model": _make_mock_model(), "base_rate": 0.35},
        {"cutoff_idx": 600, "model": _make_mock_model(), "base_rate": 0.45},
    ]
    prob, base_rates = build_rolling_predictions(ds, models_list, feature_cols)
    assert base_rates[300] == 0.35  # in first model segment
    assert base_rates[700] == 0.45  # in second model segment


def test_build_rolling_predictions_empty_models():
    ds = _make_test_ds(100)
    prob, base_rates = build_rolling_predictions(ds, [], ["atr14"])
    assert all(prob == 0.5)
    assert all(base_rates == 0.40)


def test_backtest_no_trades_when_low_prob():
    ds = _make_test_ds(2000)
    n = len(ds)
    # All probabilities at 0.4 -> below any reasonable threshold
    prob = np.full(n, 0.40)
    base_rates = np.full(n, 0.40)

    result = backtest_bidirectional_quant(
        ds, prob, base_rates, H=48,
        fee_entry=0.0005, fee_exit=0.0005, fee_maker=0.0002,
        slippage_alpha=0.05, sl_mult=2.5, tp_mult=3.0, cooldown_bars=32,
    )
    assert result["n_trades"] == 0
    assert result["final_equity"] == 1000.0


def test_backtest_produces_trades_with_high_prob():
    ds = _make_test_ds(2000)
    n = len(ds)
    # High probabilities -> should trigger trades
    prob = np.full(n, 0.70)
    base_rates = np.full(n, 0.40)

    result = backtest_bidirectional_quant(
        ds, prob, base_rates, H=48,
        fee_entry=0.0005, fee_exit=0.0005, fee_maker=0.0002,
        slippage_alpha=0.05, sl_mult=2.5, tp_mult=3.0, cooldown_bars=32,
    )
    assert result["n_trades"] > 0
    assert "exit_reasons" in result


def test_backtest_exit_reasons_valid():
    ds = _make_test_ds(3000)
    n = len(ds)
    prob = np.full(n, 0.65)
    base_rates = np.full(n, 0.40)

    result = backtest_bidirectional_quant(
        ds, prob, base_rates, H=48,
        fee_entry=0.0005, fee_exit=0.0005, fee_maker=0.0002,
        slippage_alpha=0.05, sl_mult=2.5, tp_mult=3.0, cooldown_bars=32,
    )
    valid_reasons = {"SL", "TP", "TIME", "STALE", "FORCE"}
    for reason in result["exit_reasons"]:
        assert reason in valid_reasons


def test_backtest_metrics_ranges():
    ds = _make_test_ds(3000)
    n = len(ds)
    prob = np.full(n, 0.65)
    base_rates = np.full(n, 0.40)

    result = backtest_bidirectional_quant(
        ds, prob, base_rates, H=48,
        fee_entry=0.0005, fee_exit=0.0005, fee_maker=0.0002,
        slippage_alpha=0.05, sl_mult=2.5, tp_mult=3.0, cooldown_bars=32,
    )
    assert 0.0 <= result["win_rate"] <= 1.0
    assert result["max_dd"] <= 0.0  # drawdown is negative
    assert result["final_equity"] > 0  # shouldn't go bankrupt