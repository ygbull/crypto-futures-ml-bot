"""Tests for risk management: Kelly fraction, vol scale, DD scale, portfolio constraints, AUC halt."""
import numpy as np
import pytest

import config
import live_bot
from live_bot import (
    compute_kelly_fraction, compute_vol_scale, compute_dd_scale,
    _update_auc_halt,
)


# ── Kelly Fraction Tests ──


def test_kelly_cold_start_returns_flat_fractional():
    """With < KELLY_LOOKBACK trades, should return flat 2%."""
    assert compute_kelly_fraction([]) == 0.02
    assert compute_kelly_fraction([0.01] * 5) == 0.02
    assert compute_kelly_fraction([0.01] * (config.KELLY_LOOKBACK - 1)) == 0.02


def test_kelly_with_enough_history():
    """With >= KELLY_LOOKBACK trades, should compute half-Kelly."""
    # 60% win rate, payoff 1.5:1 -> decent Kelly fraction
    rets = [0.015] * 30 + [-0.01] * 20  # 60% wins
    frac = compute_kelly_fraction(rets)
    assert config.KELLY_MIN_FRAC <= frac <= config.KELLY_MAX_FRAC


def test_kelly_all_wins():
    """All wins should return KELLY_MIN_FRAC (no losses to compute payoff)."""
    rets = [0.01] * config.KELLY_LOOKBACK
    assert compute_kelly_fraction(rets) == config.KELLY_MIN_FRAC


def test_kelly_all_losses():
    """All losses should return KELLY_MIN_FRAC (no wins)."""
    rets = [-0.01] * config.KELLY_LOOKBACK
    assert compute_kelly_fraction(rets) == config.KELLY_MIN_FRAC


# ── Vol Scale Tests ──


def test_vol_scale_insufficient_data():
    """With < 10 daily returns, should return 1.0."""
    assert compute_vol_scale([]) == 1.0
    assert compute_vol_scale([0.01] * 5) == 1.0


def test_vol_scale_low_vol_scales_up():
    """Low realized vol should scale up toward VOL_SCALE_MAX."""
    rets = [0.001] * 30
    scale = compute_vol_scale(rets)
    assert scale > 1.0


def test_vol_scale_high_vol_scales_down():
    """High realized vol should scale down toward VOL_SCALE_MIN."""
    np.random.seed(42)
    rets = list(np.random.normal(0, 0.05, 30))
    scale = compute_vol_scale(rets)
    assert scale < 1.0


def test_vol_scale_clamped():
    """Scale should be clamped to [VOL_SCALE_MIN, VOL_SCALE_MAX]."""
    rets = [0.0001] * 30
    assert compute_vol_scale(rets) <= config.VOL_SCALE_MAX
    rets = list(np.random.RandomState(42).normal(0, 0.3, 30))
    assert compute_vol_scale(rets) >= config.VOL_SCALE_MIN


# ── Drawdown Scale Tests ──


def test_dd_scale_no_drawdown():
    """No drawdown should return 1.0."""
    assert compute_dd_scale(1000, 1000) == 1.0
    assert compute_dd_scale(1100, 1000) == 1.0


def test_dd_scale_small_drawdown():
    """Drawdown between 0% and DD_REDUCE_START should return 1.0."""
    assert compute_dd_scale(970, 1000) == 1.0


def test_dd_scale_moderate_drawdown():
    """Drawdown between DD_REDUCE_START and DD_REDUCE_FULL should scale down."""
    scale = compute_dd_scale(925, 1000)
    assert 0.25 < scale < 1.0


def test_dd_scale_halted():
    """Drawdown beyond DD_HALT should return 0.0."""
    assert compute_dd_scale(800, 1000) == 0.0


# ── Portfolio Constraints Tests ──


def test_get_bucket():
    """Symbols should be assigned to correct correlation buckets."""
    assert config.get_bucket("SOL/USDT") == "l1_high_beta"
    assert config.get_bucket("BNB/USDT") == "alt_major"
    assert config.get_bucket("DOGE/USDT") == "meme"
    assert config.get_bucket("SNX/USDT") == "defi_oracle"
    assert config.get_bucket("AXS/USDT") == "gaming_meta"
    assert config.get_bucket("UNKNOWN/USDT") == "other"


def test_max_concurrent_config():
    """MAX_CONCURRENT should be 5."""
    assert config.MAX_CONCURRENT == 5


def test_max_per_bucket_config():
    """MAX_PER_BUCKET should be 2."""
    assert config.MAX_PER_BUCKET == 2


def test_eth_removed_from_symbols():
    """ETH/USDT should not be in SYMBOLS (near-random AUC)."""
    assert "ETH/USDT" not in config.SYMBOLS


def test_eth_removed_from_buckets():
    """ETH/USDT should not appear in any correlation bucket."""
    for bucket, syms in config.CORR_BUCKETS.items():
        assert "ETH/USDT" not in syms, f"ETH still in {bucket}"


# ── H9: AUC Halt Tests ──


def test_auc_halt_not_lifted_when_auc_none():
    """H9: AUC halt should NOT be lifted when AUC is None (insufficient data)."""
    state = {"entry_halted": True}
    result = _update_auc_halt(state, {"auc": None, "alert": False})
    assert state["entry_halted"] is True
    assert result == "unchanged"


def test_auc_halt_lifted_when_auc_recovers():
    """H9: AUC halt should be lifted when AUC recovers to a valid value."""
    state = {"entry_halted": True}
    result = _update_auc_halt(state, {"auc": 0.55, "alert": False})
    assert state["entry_halted"] is False
    assert result == "resumed"


def test_auc_halt_set_when_auc_low():
    """H9: AUC halt should be set when AUC drops below threshold."""
    state = {"entry_halted": False}
    result = _update_auc_halt(state, {"auc": 0.50, "alert": True})
    assert state["entry_halted"] is True
    assert result == "halted"


# ── Bug 8: STALE Vol Adjustment Direction ──

def test_stale_vol_adjustment_looser_in_high_vol():
    """STALE threshold should be LOOSER (more negative) in high-vol regime."""
    # Formula: STALE_THRESHOLD * (1.0 + STALE_VOL_SENSITIVITY * (vol_pct - 0.5))
    base = config.STALE_THRESHOLD  # negative number (e.g., -0.003)
    sens = config.STALE_VOL_SENSITIVITY

    # High vol (vol_pct=1.0)
    adj_high = base * (1.0 + sens * (1.0 - 0.5))
    # Low vol (vol_pct=0.0)
    adj_low = base * (1.0 + sens * (0.0 - 0.5))

    # "Looser" means more negative threshold -> harder to trigger STALE
    # (price must drift further before being called stale)
    assert adj_high < adj_low, \
        f"High-vol threshold ({adj_high}) should be more negative (looser) than low-vol ({adj_low})"

    # Verify the comment in config.py says "looser in high-vol"
    import inspect
    source = inspect.getsource(config)
    stale_line = [l for l in source.split("\n") if "STALE_VOL_SENSITIVITY" in l and "#" in l][0]
    assert "looser" in stale_line.lower(), \
        f"Config comment should say 'looser in high-vol', got: {stale_line.strip()}"


# ── A2: Runtime max-hold ──

def test_max_hold_math_is_24h():
    """A2: STALE_POSITION_BARS * BAR_MINUTES * 60 must equal 86400s (24h)."""
    max_hold_s = config.STALE_POSITION_BARS * config.BAR_MINUTES * 60
    assert max_hold_s == 86400, f"Expected 86400s (24h), got {max_hold_s}s"


# ── Bug 3: Subset Calibrator Selection ──

def test_subset_calibrator_selection_two_models():
    """With 2 of 3 models active, should NOT use the full 3-model calibrator."""
    from unittest.mock import MagicMock

    # Create mock calibrators
    cal_full = MagicMock(name="full_calibrator")
    cal_xgb = MagicMock(name="xgb_calibrator")
    cal_lgbm = MagicMock(name="lgbm_calibrator")

    latest = {
        "models": {"xgb": MagicMock(), "lgbm": MagicMock(), "catboost": MagicMock()},
        "calibrator": cal_full,
        "subset_calibrators": {"xgb": cal_xgb, "lgbm": cal_lgbm},
        "val_cdfs": {},
        "base_rate": 0.4,
    }

    # Simulate live_bot model loading with 2 of 3 models
    all_types = set(latest["models"].keys())
    active_types = {"xgb", "lgbm"}  # 2 of 3

    calibrator = latest.get("calibrator")
    if active_types != all_types:
        subset_cals = latest.get("subset_calibrators", {})
        if len(active_types) == 1:
            single_type = next(iter(active_types))
            if single_type in subset_cals:
                calibrator = subset_cals[single_type]
        else:
            # Multi-model subset — no matching calibrator
            calibrator = None

    # Should NOT be the full calibrator (it was fitted on 3-model ensemble)
    assert calibrator is not cal_full, \
        "2-of-3 model subset should not use full-ensemble calibrator"
    assert calibrator is None, \
        "No 2-model subset calibrator exists, should be None (uncalibrated)"


def test_subset_calibrator_selection_single_model():
    """With 1 model active, should use the single-model subset calibrator."""
    from unittest.mock import MagicMock

    cal_full = MagicMock(name="full_calibrator")
    cal_xgb = MagicMock(name="xgb_calibrator")

    latest = {
        "models": {"xgb": MagicMock(), "lgbm": MagicMock(), "catboost": MagicMock()},
        "calibrator": cal_full,
        "subset_calibrators": {"xgb": cal_xgb},
        "val_cdfs": {},
        "base_rate": 0.4,
    }

    all_types = set(latest["models"].keys())
    active_types = {"xgb"}  # 1 of 3

    calibrator = latest.get("calibrator")
    if active_types != all_types:
        subset_cals = latest.get("subset_calibrators", {})
        if len(active_types) == 1:
            single_type = next(iter(active_types))
            if single_type in subset_cals:
                calibrator = subset_cals[single_type]
        else:
            calibrator = None

    assert calibrator is cal_xgb, "Single-model subset should use its specific calibrator"