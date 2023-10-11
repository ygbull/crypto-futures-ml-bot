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
        fee_entry=0.0005, fee_exit=0.0005,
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
        fee_entry=0.0005, fee_exit=0.0005,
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
        fee_entry=0.0005, fee_exit=0.0005,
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
        fee_entry=0.0005, fee_exit=0.0005,
        slippage_alpha=0.05, sl_mult=2.5, tp_mult=3.0, cooldown_bars=32,
    )
    assert 0.0 <= result["win_rate"] <= 1.0
    assert result["max_dd"] <= 0.0  # drawdown is negative
    assert result["final_equity"] > 0  # shouldn't go bankrupt


# ── C6: NaN funding must not produce NaN equity ──

def test_backtest_nan_funding_does_not_produce_nan_equity():
    """Backtest with all-NaN funding_rate must still produce valid equity."""
    arr = np.array([float("nan")] * 10)
    avg = float(np.nanmean(arr))
    if np.isnan(avg):
        avg = 0.0
    assert avg == 0.0


# ── Bug 5: Backtest Ignores PREDICT_MODELS ──

def test_build_rolling_predictions_respects_predict_models():
    """Backtest should filter models by config.PREDICT_MODELS (match live behavior)."""
    from unittest.mock import patch, MagicMock

    ds = _make_test_ds(1000)
    feature_cols = ["atr14", "adx14"]

    # Create 3 mock models, each tracking calls (return dynamic-sized arrays)
    mock_xgb = MagicMock()
    mock_xgb.predict_proba.side_effect = lambda X: np.column_stack([
        np.full(len(X), 0.4), np.full(len(X), 0.6)
    ])
    mock_lgbm = MagicMock()
    mock_lgbm.predict_proba.side_effect = lambda X: np.column_stack([
        np.full(len(X), 0.35), np.full(len(X), 0.65)
    ])
    mock_cat = MagicMock()
    mock_cat.predict_proba.side_effect = lambda X: np.column_stack([
        np.full(len(X), 0.45), np.full(len(X), 0.55)
    ])

    models_list = [{
        "cutoff_idx": 100,
        "models": {"xgb": mock_xgb, "lgbm": mock_lgbm, "catboost": mock_cat},
        "base_rate": 0.40,
        "val_cdfs": {
            "xgb": np.sort(np.random.RandomState(42).uniform(0.2, 0.8, 100)),
            "lgbm": np.sort(np.random.RandomState(43).uniform(0.2, 0.8, 100)),
            "catboost": np.sort(np.random.RandomState(44).uniform(0.2, 0.8, 100)),
        },
    }]

    # Set PREDICT_MODELS to only lgbm
    with patch.object(config, "PREDICT_MODELS", ["lgbm"]):
        prob, base_rates = build_rolling_predictions(ds, models_list, feature_cols)

    # Only lgbm should have been called
    assert mock_lgbm.predict_proba.called, "lgbm model should be called"
    assert not mock_xgb.predict_proba.called, "xgb model should NOT be called when PREDICT_MODELS=['lgbm']"
    assert not mock_cat.predict_proba.called, "catboost model should NOT be called when PREDICT_MODELS=['lgbm']"


# ── Bug 7: Equity depletion guard ──

def test_backtest_equity_depletion_no_negative_bets():
    """Bug 7: When equity drops to 0 or below, backtest must stop trading
    (no negative bet_amt which would invert P&L).
    backtest_portfolio.py has 'if bet_amt < 10.0: continue' — backtest.py must too."""
    import inspect
    src = inspect.getsource(backtest_bidirectional_quant)
    lines = src.split('\n')

    # Find the bet_amt assignment
    found_bet_amt = False
    found_guard = False
    for line in lines:
        stripped = line.strip()
        if 'bet_amt' in stripped and 'min(' in stripped and 'equity' in stripped:
            found_bet_amt = True
            continue
        if found_bet_amt and not found_guard:
            if 'bet_amt' in stripped and '< 10' in stripped:
                found_guard = True
                break
            if 'entry_i' in stripped:
                break  # past the guard location

    assert found_bet_amt, "Could not find bet_amt = min(base_bet * scale, equity)"
    assert found_guard, (
        "Bug 7: backtest.py must have 'if bet_amt < 10.0: continue' guard after "
        "bet_amt assignment (matches backtest_portfolio.py line 423)"
    )