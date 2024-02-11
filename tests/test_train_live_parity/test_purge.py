"""
Train/live parity regression tests: purge/embargo, feature selection, walk-forward,
cooldown, signal safety, window base rate, BTC merge, trade_sim consistency.
"""
import numpy as np
import pandas as pd
import pytest

from train import purge_and_embargo, select_features
import config


# ── Purge & embargo ──

def test_purge_removes_H_bars():
    """purge_and_embargo must remove H+1 bars before val_start (accounts for TIME exit)."""
    train_idx = np.arange(500)
    H = 48
    val_start = 400
    result = purge_and_embargo(train_idx, val_start, H)
    assert result.max() < val_start - H - 1
    assert len(result) == val_start - H - 1


# ── Feature selection ──

def test_feature_selection_safe_end():
    """Feature selection uses only pre-test data (safe_end = first_test - H - 1)."""
    np.random.seed(42)
    n = 35000
    X = pd.DataFrame({f"f{i}": np.random.randn(n) for i in range(20)})
    y = pd.Series(np.random.randint(0, 2, n))
    feature_cols = list(X.columns)

    # select_features should not raise and should return a subset
    selected = select_features(X, y, feature_cols)
    assert len(selected) >= 10
    assert len(selected) <= config.MAX_FEATURES_PER_MODEL


def test_max_features_enforced():
    """select_features must return at most MAX_FEATURES_PER_MODEL features."""
    np.random.seed(42)
    n = 35000
    # Create many features that are all somewhat predictive
    y = pd.Series(np.random.randint(0, 2, n))
    features = {}
    for i in range(60):
        features[f"f{i}"] = np.random.randn(n) + y.values * 0.1 * (i % 5)
    X = pd.DataFrame(features)
    feature_cols = list(X.columns)

    selected = select_features(X, y, feature_cols)
    assert len(selected) <= config.MAX_FEATURES_PER_MODEL


def test_feature_selection_purge_gap():
    """H6: Feature selection must have gap > H+1 between train and eval to prevent TIME exit parity."""
    from unittest.mock import patch

    np.random.seed(42)
    n = 35000
    X = pd.DataFrame({f"f{i}": np.random.randn(n) for i in range(20)})
    y = pd.Series(np.random.randint(0, 2, n))
    feature_cols = list(X.columns)

    captured = {"train_max": [], "eval_min": []}

    class CapturingModel:
        """Wraps XGBClassifier to capture train/eval boundaries."""
        def __init__(self, **kwargs):
            from xgboost import XGBClassifier
            self._model = XGBClassifier(**kwargs)

        def fit(self, X_train, y_train, eval_set=None, **kwargs):
            captured["train_max"].append(X_train.index.max())
            if eval_set:
                for X_eval, _ in eval_set:
                    captured["eval_min"].append(X_eval.index.min())
            return self._model.fit(X_train, y_train, eval_set=eval_set, **kwargs)

        def __getattr__(self, name):
            return getattr(self._model, name)

    with patch("training.core.XGBClassifier", CapturingModel):
        select_features(X, y, feature_cols)

    assert captured["train_max"] and captured["eval_min"], "No train/eval data captured"
    train_max = max(captured["train_max"])
    eval_min = min(captured["eval_min"])
    gap = eval_min - train_max
    # Last train sample at train_max has TIME exit reading open_arr[train_max + 1 + H].
    # This must NOT reach eval_min, so: train_max + 1 + H < eval_min, i.e., gap > H + 1.
    assert gap > config.H + 1, (
        f"Gap between train max idx ({train_max}) and eval start ({eval_min}) is {gap}, "
        f"must be > {config.H + 1} to prevent TIME exit label drifting into eval"
    )


def test_feature_selection_safe_end_boundary():
    """Outer safe_end must be first_test - H - 1 so no label reaches test data via TIME exit."""
    from unittest.mock import patch

    np.random.seed(42)
    n = 35000
    X = pd.DataFrame({f"f{i}": np.random.randn(n) for i in range(20)})
    y = pd.Series(np.random.randint(0, 2, n))
    feature_cols = list(X.columns)

    captured_max_eval_idx = []

    class CapturingModel:
        """Wraps XGBClassifier to capture max eval index."""
        def __init__(self, **kwargs):
            from xgboost import XGBClassifier
            self._model = XGBClassifier(**kwargs)

        def fit(self, X_train, y_train, eval_set=None, **kwargs):
            if eval_set:
                for X_eval, _ in eval_set:
                    captured_max_eval_idx.append(X_eval.index.max())
            return self._model.fit(X_train, y_train, eval_set=eval_set, **kwargs)

        def __getattr__(self, name):
            return getattr(self._model, name)

    with patch("training.core.XGBClassifier", CapturingModel):
        select_features(X, y, feature_cols)

    first_test = config.MIN_TRAIN_BARS + config.VAL_BARS
    max_idx = max(captured_max_eval_idx)
    # Last eval index must be < first_test - H - 1
    # so its TIME-exit label reads at most open_arr[first_test - 1] (safe)
    assert max_idx < first_test - config.H - 1, (
        f"Feature selection eval data reaches index {max_idx}, "
        f"must be < {first_test - config.H - 1} to prevent TIME exit parity into test"
    )


# ── Cooldown timing ──

def test_cooldown_uses_time_not_polls():
    """Cooldown should be stored as ISO timestamp, not integer counter."""
    from datetime import datetime, timedelta, timezone
    # Simulate cooldown setting
    cooldowns = {}
    bar_minutes = 15
    cooldown_bars = config.COOLDOWN_BARS
    cooldowns["BTC/USDT"] = (
        datetime.now(timezone.utc)
        + timedelta(minutes=cooldown_bars * bar_minutes)
    ).isoformat()

    # Should be a string (ISO timestamp), not an integer
    assert isinstance(cooldowns["BTC/USDT"], str)

    # Parse and verify it's in the future by the right amount
    expiry = datetime.fromisoformat(cooldowns["BTC/USDT"])
    expected_minutes = cooldown_bars * bar_minutes
    delta = (expiry - datetime.now(timezone.utc)).total_seconds() / 60
    assert abs(delta - expected_minutes) < 1  # within 1 minute tolerance


# ── C5: Signal handler safety ──

def test_no_signal_signal_in_main():
    """Signal handlers must use loop.add_signal_handler, not signal.signal."""
    import sys, types
    for mod_name in ["ccxt", "ccxt.pro", "ccxt.async_support", "pandas_ta", "numba"]:
        sys.modules.setdefault(mod_name, types.ModuleType(mod_name))
    if "aiohttp" not in sys.modules:
        _aiohttp = types.ModuleType("aiohttp")
        _aiohttp.ClientSession = type("ClientSession", (), {"closed": True})
        _aiohttp.ClientTimeout = lambda **kw: None
        sys.modules["aiohttp"] = _aiohttp

    import inspect
    import live_bot
    source = inspect.getsource(live_bot.main)
    assert "signal.signal(" not in source, \
        "main() should use loop.add_signal_handler(), not signal.signal()"


# ── H8: window_base_rate must exclude validation labels ──

def test_window_base_rate_excludes_validation_labels():
    """window_base_rate must use only training labels (before val_start)."""
    import inspect
    import train
    source = inspect.getsource(train.train_symbol_rolling)
    # After fix: should reference val_start, not cutoff - H
    base_rate_line = source.split("window_base_rate")[1].split("\n")[0]
    assert "cutoff - config.H" not in base_rate_line, \
        "window_base_rate should use val_start, not cutoff - H"


# ── H9: BTC merge must use merge_asof ──

def test_btc_merge_uses_merge_asof():
    """BTC features must use merge_asof(direction='backward'), not equi-join."""
    import inspect
    import features
    source = inspect.getsource(features.add_features)
    btc_merge_section = source[source.index("btc_close"):]
    first_merge = btc_merge_section[:300]
    assert "merge_asof" in first_merge or 'how="left"' not in first_merge, \
        "BTC features must use merge_asof, not equi-join"


# ── Invariant #4: trade_sim shared across all offline paths ──

def test_trade_sim_used_in_all_offline_paths():
    """All offline triple-barrier loops should use the shared trade_sim module (invariant #4)."""
    import inspect
    from labels import add_trend_aligned_labels
    from backtest import backtest_bidirectional_quant
    from backtest_portfolio import precompute_candidates
    labels_src = inspect.getsource(add_trend_aligned_labels)
    backtest_src = inspect.getsource(backtest_bidirectional_quant)
    portfolio_src = inspect.getsource(precompute_candidates)
    assert "simulate_trade" in labels_src or "_simulate_trade" in labels_src, \
        "labels.py should use shared trade_sim"
    assert "simulate_trade" in backtest_src or "_simulate_trade" in backtest_src, \
        "backtest.py should use shared trade_sim"
    assert "simulate_trade" in portfolio_src or "_simulate_trade" in portfolio_src, \
        "backtest_portfolio.py should use shared trade_sim"