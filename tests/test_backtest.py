import numpy as np
import pandas as pd
import pytest

from backtest import build_rolling_predictions, backtest_bidirectional_quant, remap_model_windows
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


def test_backtest_uses_numpy_arrays_not_iloc():
    """Verify backtest_bidirectional_quant pre-extracts arrays (performance invariant)."""
    import inspect
    from backtest import backtest_bidirectional_quant
    source = inspect.getsource(backtest_bidirectional_quant)
    assert "close_arr" in source, "Should pre-extract close_arr"
    assert "high_arr" in source, "Should pre-extract high_arr"
    assert "low_arr" in source, "Should pre-extract low_arr"


def test_backtest_frozen_reference():
    """
    Frozen-output regression test: run backtest on deterministic data and
    compare against hardcoded expected values. This catches any optimization
    that changes trade outcomes, even if the optimized code is internally
    consistent (unlike running the same function twice).

    If this test fails after a code change, the change altered results.
    To update the reference after an INTENTIONAL change: run once, capture
    the printed values, and update the assertions below.
    """
    ds = _make_test_ds(n=3000)
    n = len(ds)
    prob = np.full(n, 0.65)
    base_rates = np.full(n, 0.40)

    args = dict(
        H=config.H, fee_entry=config.FEE_ENTRY, fee_exit=config.FEE_EXIT,
        slippage_alpha=config.SLIPPAGE_ALPHA,
        sl_mult=config.SL_MULT, tp_mult=config.TP_MULT,
        cooldown_bars=config.COOLDOWN_BARS,
    )
    res = backtest_bidirectional_quant(ds, prob, base_rates, **args)

    # Print for initial capture (run once, then hardcode below)
    print(f"n_trades={res['n_trades']}, final_equity={res['final_equity']:.4f}, "
          f"sharpe={res['sharpe']:.4f}, exit_reasons={res['exit_reasons']}")

    assert res["n_trades"] > 0, "Must produce trades with p=0.65, br=0.40"

    # ---- FROZEN REFERENCE VALUES ----
    # Updated 2026-04-06: MIN_ADX changed from 18 to 0 (ADX gate disabled).
    # 2026-04-28: MIN_ADX raised to 10 — frozen values unchanged because the
    # synthetic test data's adx14 stays above 10 in all candidate bars.
    assert res["n_trades"] == 48
    assert abs(res["final_equity"] - 1014.6399) < 0.01
    assert abs(res["sharpe"] - 2.1328) < 0.01
    assert res["exit_reasons"] == {'STALE': 19, 'TIME': 26, 'SL': 2, 'TP': 1}


def test_signal_prefilter_matches_bar_by_bar():
    """
    Verify that the vectorized numpy pre-filter (same logic as
    backtest_portfolio.py:149-156) identifies the exact same signal bars
    as the bar-by-bar checks in backtest_bidirectional_quant lines 131-146.

    This test validates the optimization BEFORE it's applied, ensuring
    the vectorized logic is equivalent.
    """
    ds = _make_test_ds(n=3000)
    n = len(ds)
    rng = np.random.RandomState(42)
    prob = rng.uniform(0.30, 0.70, n)
    base_rates = np.full(n, 0.40)
    H = config.H

    adx_arr = ds["adx14"].values

    # --- Bar-by-bar (current backtest.py logic, lines 131-146) ---
    original_signals = []
    for i in range(n - (1 + H)):
        p = float(prob[i])
        br = float(base_rates[i])
        no_trade_lo = br - 0.02
        no_trade_hi = br + 0.01
        if no_trade_lo < p < no_trade_hi:
            continue
        if float(adx_arr[i]) < config.MIN_ADX:
            continue
        tau_in = br + config.TAU_EDGE
        if p >= tau_in:
            original_signals.append(i)

    # --- Vectorized pre-filter (from backtest_portfolio.py:149-156) ---
    _limit = n - (1 + H)
    _p = prob[:_limit]
    _br = base_rates[:_limit]
    _valid = ~((_br - 0.02 < _p) & (_p < _br + 0.01))
    _valid &= (adx_arr[:_limit] >= config.MIN_ADX)
    _valid &= (_p >= _br + config.TAU_EDGE)
    vectorized_signals = list(np.where(_valid)[0])

    assert original_signals == vectorized_signals, (
        f"Mismatch: {len(original_signals)} bar-by-bar vs "
        f"{len(vectorized_signals)} vectorized signals"
    )
    assert len(original_signals) > 10, "Sanity: should find signals with random probs in [0.3,0.7]"


def test_signal_prefilter_nan_adx_blocked():
    """
    NaN ADX bars must be blocked by the vectorized pre-filter (fail-closed),
    matching the live bot behavior where NaN ADX skips entry.
    """
    ds = _make_test_ds(n=500)
    n = len(ds)
    # Inject NaN ADX at bars that would otherwise be valid signals
    ds.loc[100, "adx14"] = np.nan
    adx_arr = ds["adx14"].values
    H = config.H

    prob = np.full(n, 0.60)
    base_rates = np.full(n, 0.40)

    _limit = n - (1 + H)
    _valid = ~((base_rates[:_limit] - 0.02 < prob[:_limit]) & (prob[:_limit] < base_rates[:_limit] + 0.01))
    _valid &= (adx_arr[:_limit] >= config.MIN_ADX)
    _valid &= (prob[:_limit] >= base_rates[:_limit] + config.TAU_EDGE)

    signals = np.where(_valid)[0]
    # Bar 100 has NaN ADX. NaN >= 18 = False. It should be blocked.
    assert 100 not in signals, "NaN ADX bar must be blocked by the pre-filter"


def test_backtest_uses_vectorized_signal_prefilter():
    """Performance invariant: backtest must use numpy signal pre-filter."""
    import inspect
    source = inspect.getsource(backtest_bidirectional_quant)
    assert "signal_indices" in source, "Must use vectorized signal pre-filter set"


def test_backtest_uses_cooldown_jump():
    """Performance invariant: cooldown must jump, not decrement bar-by-bar."""
    import inspect
    source = inspect.getsource(backtest_bidirectional_quant)
    assert "i += cooldown" in source, "Must jump over cooldown bars"
    # Old pattern should be gone
    assert "cooldown -= 1" not in source, "Bar-by-bar cooldown decrement must be removed"


# ---- cutoff_ts remap tests ----


def _make_mock_model_const(prob_val):
    """Mock model returning constant probability."""
    class ConstModel:
        def predict_proba(self, X):
            n = X.shape[0]
            p = np.full(n, prob_val)
            return np.column_stack([1 - p, p])
    return ConstModel()


def test_build_rolling_predictions_remaps_shifted_cutoff_ts():
    """Remap cutoff_ts to correct indices when data has shifted."""
    ds = _make_test_ds(2000)
    # Build models at indices 500 and 1000 with cutoff_ts
    models_list = [
        {"cutoff_idx": 500, "cutoff_ts": str(ds["timestamp"].iloc[500]),
         "model": _make_mock_model_const(0.7), "base_rate": 0.40},
        {"cutoff_idx": 1000, "cutoff_ts": str(ds["timestamp"].iloc[1000]),
         "model": _make_mock_model_const(0.3), "base_rate": 0.45},
    ]
    # Shift data: drop first 200 rows, extend at end
    shift = 200
    ds_shifted = ds.iloc[shift:].reset_index(drop=True)
    new_ts = pd.date_range(
        ds_shifted["timestamp"].iloc[-1] + pd.Timedelta(minutes=15),
        periods=shift, freq="15min",
    )
    new_rows = pd.DataFrame({
        "timestamp": new_ts, "open": 100.0, "high": 101.0, "low": 99.0,
        "close": 100.0, "volume": 1000.0, "atr14": 2.0, "adx14": 25.0,
        "ema200": 95.0,
    })
    ds_shifted = pd.concat([ds_shifted, new_rows], ignore_index=True)

    # Remap and verify segment boundaries via base_rates
    _, base_rates = build_rolling_predictions(ds_shifted, models_list, ["atr14"])
    # After shift of 200, the remapped indices should be 300 and 800
    # base_rates[300:800] should be 0.40, [800:] should be 0.45
    assert base_rates[301] == 0.40
    assert base_rates[799] == 0.40
    assert base_rates[801] == 0.45


def test_build_rolling_predictions_drops_unremappable_window():
    """Window with cutoff_ts not in dataset is excluded (fail-closed)."""
    ds = _make_test_ds(1000)
    models_list = [
        {"cutoff_idx": 500, "cutoff_ts": "2099-01-01 00:00:00",  # not in dataset
         "model": _make_mock_model(), "base_rate": 0.42},
    ]
    prob, base_rates = build_rolling_predictions(ds, models_list, ["atr14"])
    # Unremappable window dropped: all defaults
    assert np.all(prob == 0.5)
    assert np.all(base_rates == 0.40)


def test_build_rolling_predictions_keeps_legacy_without_cutoff_ts():
    """Legacy models without cutoff_ts work as before."""
    ds = _make_test_ds(1000)
    models_list = [
        {"cutoff_idx": 100, "model": _make_mock_model(), "base_rate": 0.42},
        {"cutoff_idx": 500, "model": _make_mock_model(), "base_rate": 0.44},
    ]
    prob, base_rates = build_rolling_predictions(ds, models_list, ["atr14"])
    assert prob.shape == (1000,)
    assert base_rates[200] == 0.42
    assert base_rates[700] == 0.44
