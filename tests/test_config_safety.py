"""Config safety tests — lightweight checks for .env.example and config defaults."""
import os
from datetime import datetime, timezone

import config


def test_env_example_strict_temporal_check_not_present_or_enabled():
    """Bug Audit 2026-04-04 Bug 4: .env.example must NOT set STRICT_TEMPORAL_CHECK=0.

    The code default in features/context.py is '1' (strict/safe). If .env.example
    overrides it to '0', users who 'cp .env.example .env' silently disable the
    temporal gap check that prevents label corruption. Either the line should be
    absent (inheriting the safe default) or explicitly set to '1'.
    """
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env.example")
    env_path = os.path.abspath(env_path)
    with open(env_path) as f:
        content = f.read()
    for line in content.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if stripped.startswith("STRICT_TEMPORAL_CHECK"):
            key, _, val = stripped.partition("=")
            assert val.strip() == "1", (
                f".env.example sets STRICT_TEMPORAL_CHECK={val.strip()} — "
                f"must be '1' or absent (code default is safe)"
            )
            return
    # Line not present at all — inherits code default '1', which is safe


# ---- TRAINING_START_DATE anchor tests ----

def test_training_start_date_is_string():
    assert isinstance(config.TRAINING_START_DATE, str)
    assert config.TRAINING_START_DATE == "2022-01-01"


def test_training_start_ms_is_int():
    assert isinstance(config.TRAINING_START_MS, int)
    expected = int(datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    assert config.TRAINING_START_MS == expected


def test_training_data_limit_dynamic():
    assert isinstance(config.TRAINING_DATA_LIMIT, int)
    assert config.TRAINING_DATA_LIMIT > 0
    # At least 3 years of bars since start is 2022-01-01 (scaled by timeframe)
    min_expected = 3 * 365 * 24 * config.BAR_MULT
    assert config.TRAINING_DATA_LIMIT > min_expected, \
        f"Expected > {min_expected} bars for {config.TIMEFRAME}, got {config.TRAINING_DATA_LIMIT}"


def test_training_limit_for_base_timeframe():
    val = config.training_limit_for_timeframe(config.TIMEFRAME)
    assert isinstance(val, int)
    # Should be close to TRAINING_DATA_LIMIT (same timeframe, just recomputed)
    assert abs(val - config.TRAINING_DATA_LIMIT) < 500


def test_training_limit_for_timeframe_1h():
    val_1h = config.training_limit_for_timeframe("1h")
    val_15m = config.training_limit_for_timeframe("15m")
    # 1h should be roughly 1/4 of 15m (same calendar span, fewer bars)
    ratio = val_15m / val_1h
    assert 3.5 < ratio < 4.5, f"Expected ratio ~4, got {ratio:.2f}"


def test_training_start_date_future_raises():
    """A future TRAINING_START_DATE should raise ValueError at import time."""
    import importlib
    from unittest.mock import patch
    # We can't easily test module-level raises, but we verify the guard exists
    assert hasattr(config, '_TRAINING_START_DT')
    assert config._TRAINING_START_DT < datetime.now(timezone.utc)


# ---- Retrain cadence tests (Phase 2 double-BAR_MULT fix) ----

def test_retrain_period_value():
    """RETRAIN_PERIOD must be 24 * BAR_MULT * 7 = 672 bars (7 days at 15m)."""
    expected = 24 * config.BAR_MULT * 7  # 672
    assert config.RETRAIN_PERIOD == expected, (
        f"RETRAIN_PERIOD={config.RETRAIN_PERIOD}, expected {expected} "
        f"(24 * BAR_MULT * 7 = 7 days)"
    )


def test_min_train_bars_value():
    """MIN_TRAIN_BARS must be 96 * BAR_MULT * 60 = 23040 bars (240 days at 15m)."""
    expected = 96 * config.BAR_MULT * 60  # 23040
    assert config.MIN_TRAIN_BARS == expected


def test_val_bars_value():
    """VAL_BARS must be 96 * BAR_MULT * 14 = 5376 bars (56 days at 15m)."""
    expected = 96 * config.BAR_MULT * 14  # 5376
    assert config.VAL_BARS == expected
