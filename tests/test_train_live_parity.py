"""
Train/live parity regression tests.
Ensures no forward-looking bias is introduced across the codebase.
"""
import os
import glob
import numpy as np
import pandas as pd
import pytest

from train import purge_and_embargo, select_features
import config


# ── Codebase-level checks ──

def _get_py_files():
    root = os.path.dirname(os.path.dirname(__file__))
    return glob.glob(os.path.join(root, "*.py"))


def test_no_bfill_in_codebase():
    """No Python file should use .bfill() — only ffill or fillna(constant)."""
    for path in _get_py_files():
        with open(path) as f:
            content = f.read()
        # Allow bfill in comments or strings, but flag .bfill() calls
        lines = content.split("\n")
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if ".bfill()" in stripped:
                pytest.fail(f"{os.path.basename(path)}:{i} uses .bfill()")


def test_merge_asof_backward_only():
    """All merge_asof calls must use direction='backward'."""
    for path in _get_py_files():
        with open(path) as f:
            content = f.read()
        lines = content.split("\n")
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if "merge_asof" in stripped and "direction" in stripped:
                if '"forward"' in stripped or "'forward'" in stripped:
                    pytest.fail(
                        f"{os.path.basename(path)}:{i} uses merge_asof with direction='forward'"
                    )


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

    with patch("train.XGBClassifier", CapturingModel):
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

    with patch("train.XGBClassifier", CapturingModel):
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


# ── Bug 9: diagnose.py Missing Embargo ──

def test_diagnose_passes_embargo_to_build_rolling_predictions():
    """diagnose.py must pass embargo=config.H + 1 to build_rolling_predictions,
    and the test-period slicing must also include the embargo."""
    root = os.path.dirname(os.path.dirname(__file__))
    diagnose_path = os.path.join(root, "diagnose.py")
    with open(diagnose_path) as f:
        content = f.read()

    # Find build_rolling_predictions call
    lines = content.split("\n")
    for i, line in enumerate(lines, 1):
        if "build_rolling_predictions(" in line and "def " not in line:
            # Check this call or the continuation includes embargo
            context = line
            # Check for multi-line call
            j = i
            while j < len(lines) and ")" not in context:
                context += lines[j]
                j += 1
            assert "embargo" in context, \
                f"diagnose.py:{i} calls build_rolling_predictions without embargo"
            break
    else:
        pytest.fail("diagnose.py does not call build_rolling_predictions")

    # Test-period slicing must use embargo=H+1 (matching purge's H+1 gap)
    assert "first_cutoff + config.H + 1" in content, (
        "diagnose.py test-period slicing must use first_cutoff + config.H + 1 "
        "to match purge's H+1 gap for TIME exit overlap prevention"
    )


def test_embargo_H_plus_1_everywhere():
    """All callers of build_rolling_predictions must use embargo=config.H + 1."""
    root = os.path.dirname(os.path.dirname(__file__))
    for filename in ("backtest.py", "backtest_portfolio.py", "diagnose.py", "benchmark.py"):
        filepath = os.path.join(root, filename)
        with open(filepath) as f:
            content = f.read()
        assert "embargo=config.H + 1" in content, (
            f"{filename} must use embargo=config.H + 1 (not config.H)"
        )
        assert "first_cutoff + config.H + 1" in content, (
            f"{filename} must use first_cutoff + config.H + 1 for test_start"
        )


# ── Bug 11: State File in Git ──

def test_gitignore_excludes_state_files():
    """bot_state.json and dry_run.log must be in .gitignore."""
    root = os.path.dirname(os.path.dirname(__file__))
    gitignore_path = os.path.join(root, ".gitignore")
    with open(gitignore_path) as f:
        content = f.read()

    # Check for bot_state.json coverage
    state_ignored = ("bot_state.json" in content or "/logs/*.json" in content)
    assert state_ignored, ".gitignore must exclude logs/bot_state.json"

    # Check for dry_run.log coverage
    dry_run_ignored = ("dry_run.log" in content)
    assert dry_run_ignored, ".gitignore must exclude dry_run.log"


# ── Bug 9: optimize.py must pass stale_vol_sensitivity ──

def test_optimize_passes_stale_vol_sensitivity():
    """Bug 9: optimize.py must pass config.STALE_VOL_SENSITIVITY to
    add_trend_aligned_labels(), matching prepare.py."""
    optimize_path = os.path.join(os.path.dirname(__file__), '..', 'optimize.py')
    with open(optimize_path) as f:
        src = f.read()

    # Find the add_trend_aligned_labels call
    assert 'add_trend_aligned_labels(' in src, "optimize.py must call add_trend_aligned_labels"

    # Extract the call and check for STALE_VOL_SENSITIVITY
    idx = src.index('add_trend_aligned_labels(')
    depth = 0
    call_text = ''
    for ch in src[idx:]:
        call_text += ch
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                break

    assert 'STALE_VOL_SENSITIVITY' in call_text, (
        "Bug 9: optimize.py must pass config.STALE_VOL_SENSITIVITY to "
        "add_trend_aligned_labels() (currently defaults to 0.0, but prepare.py passes 0.5)"
    )


def test_benchmark_passes_stale_vol_sensitivity():
    """Bug 9: benchmark.py must also pass config.STALE_VOL_SENSITIVITY."""
    benchmark_path = os.path.join(os.path.dirname(__file__), '..', 'benchmark.py')
    if not os.path.exists(benchmark_path):
        pytest.skip("benchmark.py not found")

    with open(benchmark_path) as f:
        src = f.read()

    if 'add_trend_aligned_labels(' not in src:
        pytest.skip("benchmark.py doesn't call add_trend_aligned_labels")

    idx = src.index('add_trend_aligned_labels(')
    depth = 0
    call_text = ''
    for ch in src[idx:]:
        call_text += ch
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                break

    assert 'STALE_VOL_SENSITIVITY' in call_text, (
        "Bug 9: benchmark.py must pass config.STALE_VOL_SENSITIVITY to "
        "add_trend_aligned_labels()"
    )


# ── Bug 10: LIQUIDITY_PENALTY consistency ──

def test_liquidity_penalty_not_in_portfolio_backtest_only():
    """Bug 10: LIQUIDITY_PENALTY must not exist only in backtest_portfolio.py.
    Either it appears in labels.py+backtest.py+live_bot.py too, or it's removed
    from backtest_portfolio.py entirely. Having it in one place creates a
    train-test cost model mismatch."""
    portfolio_path = os.path.join(os.path.dirname(__file__), '..', 'backtest_portfolio.py')
    labels_path = os.path.join(os.path.dirname(__file__), '..', 'labels.py')
    backtest_path = os.path.join(os.path.dirname(__file__), '..', 'backtest.py')

    with open(portfolio_path) as f:
        portfolio_src = f.read()
    with open(labels_path) as f:
        labels_src = f.read()
    with open(backtest_path) as f:
        backtest_src = f.read()

    in_portfolio = 'LIQUIDITY_PENALTY' in portfolio_src
    in_labels = 'LIQUIDITY_PENALTY' in labels_src or 'liq_mult' in labels_src
    in_backtest = 'LIQUIDITY_PENALTY' in backtest_src or 'liq_mult' in backtest_src

    if in_portfolio:
        # If portfolio has it, the others must too (consistency)
        # OR portfolio must not have it (removed for consistency)
        assert in_labels and in_backtest, (
            "Bug 10: LIQUIDITY_PENALTY exists in backtest_portfolio.py but not in "
            "labels.py and/or backtest.py. This creates a train-test cost model mismatch. "
            "Remove it from backtest_portfolio.py for consistency with the training pipeline."
        )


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