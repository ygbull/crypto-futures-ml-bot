"""
Train/live parity regression tests: codebase-level source code checks.
No bfill, merge_asof backward-only, embargo everywhere, .gitignore,
stale_vol_sensitivity, liquidity penalty consistency.
"""
import os
import glob
import pytest


# ── Codebase-level checks ──

def _get_py_files():
    root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    all_files = glob.glob(os.path.join(root, "**/*.py"), recursive=True)
    return [
        f for f in all_files
        if os.sep + "tests" + os.sep not in f
        and "__pycache__" not in f
    ]


def test_no_bfill_in_codebase():
    """No Python file should use .bfill() -- only ffill or fillna(constant)."""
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


# ── Bug 9: diagnose.py Missing Embargo ──

def test_diagnose_passes_embargo_to_build_rolling_predictions(repo_root):
    """diagnose.py must pass embargo=config.H + 1 to build_rolling_predictions,
    and the test-period slicing must also include the embargo."""
    diagnose_path = os.path.join(repo_root, "diagnose.py")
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


def test_embargo_H_plus_1_everywhere(repo_root):
    """All callers of build_rolling_predictions must use embargo=config.H + 1."""
    files = [
        ("backtest.py", os.path.join(repo_root, "backtest.py")),
        ("backtesting/portfolio_main.py", os.path.join(repo_root, "backtesting", "portfolio_main.py")),
        ("diagnose.py", os.path.join(repo_root, "diagnose.py")),
        ("benchmark.py", os.path.join(repo_root, "benchmark.py")),
    ]
    for filename, filepath in files:
        with open(filepath) as f:
            content = f.read()
        assert "embargo=config.H + 1" in content, (
            f"{filename} must use embargo=config.H + 1 (not config.H)"
        )
        assert "first_cutoff + config.H + 1" in content, (
            f"{filename} must use first_cutoff + config.H + 1 for test_start"
        )


# ── Bug 11: State File in Git ──

def test_gitignore_excludes_state_files(repo_root):
    """bot_state.json and dry_run.log must be in .gitignore."""
    gitignore_path = os.path.join(repo_root, ".gitignore")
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
    optimize_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        'optimize.py',
    )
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
    benchmark_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        'benchmark.py',
    )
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
    root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    portfolio_candidates_path = os.path.join(root, 'backtesting', 'candidates.py')
    portfolio_main_path = os.path.join(root, 'backtesting', 'portfolio.py')
    labels_path = os.path.join(root, 'labels.py')
    backtest_path = os.path.join(root, 'backtest.py')

    with open(portfolio_candidates_path) as f:
        portfolio_src = f.read()
    with open(portfolio_main_path) as f:
        portfolio_src += f.read()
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


def test_feature_selection_val_bounded_by_min_train_bars():
    """sel_val_end must be bounded by MIN_TRAIN_BARS to prevent overlap with
    first rolling validation window."""
    import inspect
    import training.core as tc
    source = inspect.getsource(tc.select_features)
    assert "MIN_TRAIN_BARS" in source, (
        "select_features must reference MIN_TRAIN_BARS to bound sel_val_end"
    )


def test_cutoff_ts_stored_in_model_windows():
    """Each model window must store cutoff_ts alongside cutoff_idx."""
    import inspect
    import training.core as tc
    source = inspect.getsource(tc.train_symbol_rolling)
    assert '"cutoff_ts"' in source or "'cutoff_ts'" in source, (
        "train_symbol_rolling must store cutoff_ts in each model window "
        "to prevent index drift during incremental training"
    )


def test_training_start_date_in_config_hash():
    """TRAINING_START_DATE must be included in _training_config_hash()."""
    import inspect
    import training.core as tc
    source = inspect.getsource(tc._training_config_hash)
    assert "TRAINING_START_DATE" in source, (
        "TRAINING_START_DATE must be in _training_config_hash() — "
        "changing it shifts the data window without triggering full retrain"
    )
    assert "TRAINING_DATA_LIMIT" not in source, (
        "TRAINING_DATA_LIMIT must NOT be in _training_config_hash() — "
        "it is now dynamically computed from TRAINING_START_DATE"
    )


def test_all_build_rolling_callers_use_remap():
    """All callers of build_rolling_predictions must use remap_model_windows
    before computing first_cutoff."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    callers = ["backtest.py", "diagnose.py", "benchmark.py"]
    # portfolio_main.py is in backtesting/
    callers_with_path = [
        os.path.join(root, f) for f in callers
    ] + [os.path.join(root, "backtesting", "portfolio_main.py")]

    for path in callers_with_path:
        with open(path) as f:
            content = f.read()
        if "build_rolling_predictions" in content and "def build_rolling_predictions" not in content:
            assert "remap_model_windows" in content, (
                f"{os.path.basename(path)} calls build_rolling_predictions but "
                f"does not use remap_model_windows"
            )


def test_remap_incremental_windows_does_not_mutate_originals():
    """Bug 5: remap_incremental_windows must not mutate original model dicts
    (matches copy-first pattern in backtest.py:25)."""
    import copy
    import numpy as np
    import pandas as pd
    from training.core import remap_incremental_windows

    timestamps = pd.date_range("2024-01-01", periods=100, freq="15min")
    ds = pd.DataFrame({"timestamp": timestamps, "close": np.random.randn(100)})

    original_models = [
        {"cutoff_idx": 25, "cutoff_ts": str(timestamps[20]), "auc_val": 0.6},
        {"cutoff_idx": 55, "cutoff_ts": str(timestamps[50]), "auc_val": 0.7},
    ]
    frozen = copy.deepcopy(original_models)

    remap_incremental_windows(original_models, ds)

    for i, orig in enumerate(original_models):
        assert orig["cutoff_idx"] == frozen[i]["cutoff_idx"], (
            f"Bug 5: remap_incremental_windows mutated original[{i}]['cutoff_idx'] "
            f"from {frozen[i]['cutoff_idx']} to {orig['cutoff_idx']}"
        )


def test_global_base_rate_uses_training_data_only():
    """Bug 4: top-level base_rate in train_symbol_rolling must use y[:min_train],
    not full y.mean() which drifts forward data into legacy/fallback paths."""
    import ast, inspect
    import training.core as tc

    source = inspect.getsource(tc.train_symbol_rolling)
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "base_rate"):
            segment = ast.get_source_segment(source, node)
            if segment and "y.mean()" in segment:
                pytest.fail(
                    "Bug 4: base_rate = float(y.mean()) uses ALL data. "
                    "Must slice to training data only."
                )
            break