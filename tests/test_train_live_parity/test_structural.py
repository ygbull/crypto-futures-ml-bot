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