"""Tests for diagnose.py bug fixes (Bugs 5-8 from BUG_AUDIT_REPORT.md)."""
import os
import inspect


ROOT = os.path.dirname(os.path.dirname(__file__))


def _read_source(fname):
    with open(os.path.join(ROOT, fname)) as f:
        return f.read()


# ── Bug 5: diagnose yearly breakdown must use shared simulate_trade ──

def test_diagnose_yearly_uses_simulate_trade():
    """The yearly breakdown must delegate to trade_sim.simulate_trade()
    instead of a manual for-loop simulation."""
    src = _read_source("diagnose.py")
    assert "simulate_trade(" in src, (
        "diagnose.py must call simulate_trade() from trade_sim "
        "for consistent SL gap-through and STALE vol-scaling"
    )

    # The old manual simulation loop should be gone
    fn_src = _read_source("diagnose.py")
    # Find diagnose_yearly_breakdown function body
    start = fn_src.index("def diagnose_yearly_breakdown")
    # Find next def or end of file
    next_def = fn_src.find("\ndef ", start + 1)
    fn_body = fn_src[start:next_def] if next_def != -1 else fn_src[start:]
    assert "for bars_held in range(config.H)" not in fn_body, (
        "diagnose_yearly_breakdown still has a manual simulation loop; "
        "it should use simulate_trade() instead"
    )


def test_diagnose_yearly_sl_slippage_exempt():
    """s_eff must exempt SL exits (matching labels.py/backtest.py),
    not TP exits as the old code did."""
    src = _read_source("diagnose.py")
    lines = src.split('\n')
    found_s_eff = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('s_eff') and '=' in stripped:
            if 'slippage_arr' in stripped or 'slippage_series' in stripped:
                found_s_eff = True
                assert '"SL"' in stripped or "'SL'" in stripped, (
                    f"diagnose.py line {i+1}: s_eff must exempt SL exits "
                    f"(== 'SL' check), not TP exits. Got: {stripped}"
                )
    assert found_s_eff, "No s_eff assignment with slippage found in diagnose.py"


# ── Bug 7: diagnose yearly breakdown must apply entry slippage ──

def test_diagnose_yearly_entry_slippage_applied():
    """Entry price must include direction-dependent slippage,
    matching backtest.py and labels.py."""
    src = _read_source("diagnose.py")
    start = src.index("def diagnose_yearly_breakdown")
    next_def = src.find("\ndef ", start + 1)
    fn_body = src[start:next_def] if next_def != -1 else src[start:]

    assert "entry_slip" in fn_body or "(1.0 +" in fn_body, (
        "diagnose_yearly_breakdown must apply entry slippage "
        "(entry_slip variable or 1.0 + slippage factor)"
    )


# ── Bug 8: diagnose test period must include embargo ──

def test_diagnose_test_period_has_embargo():
    """Test period slicing must add config.H embargo after first_cutoff,
    matching backtest.py:347."""
    src = _read_source("diagnose.py")
    lines = src.split('\n')

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("test_prob") and "prob[" in stripped:
            # This is the test period slicing line — must include embargo
            assert "config.H" in stripped or "test_start" in stripped, (
                f"diagnose.py line {i+1}: test_prob slicing must include "
                f"embargo (+ config.H). Got: {stripped}"
            )
            break
    else:
        # test_prob might use a test_start variable — check that test_start includes embargo
        found = False
        for i, line in enumerate(lines):
            if "test_start" in line and "first_cutoff" in line:
                assert "config.H + 1" in line or "+ H + 1" in line, (
                    f"diagnose.py line {i+1}: test_start must include embargo H+1"
                )
                found = True
                break
        assert found, "Could not find test period slicing in diagnose.py"


def test_diagnose_test_start_matches_backtest():
    """Both diagnose.py and backtest.py must use first_cutoff + config.H + 1
    for the test period start (H+1 matches purge's H+1 gap for TIME exits)."""
    bt_src = _read_source("backtest.py")
    diag_src = _read_source("diagnose.py")

    # backtest.py must have first_cutoff + config.H + 1
    assert "first_cutoff + config.H + 1" in bt_src, (
        "backtest.py must use first_cutoff + config.H + 1 for test_start"
    )

    # diagnose.py must have the same pattern
    assert "first_cutoff + config.H + 1" in diag_src, (
        "diagnose.py must use first_cutoff + config.H + 1 for test_start, "
        "matching backtest.py"
    )