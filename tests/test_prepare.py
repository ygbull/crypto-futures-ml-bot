import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch


def _make_parquet(path, n_rows=120_000, hours_old=1):
    """Create a minimal valid parquet file for validation tests."""
    now = pd.Timestamp.now("UTC")
    max_ts = now - pd.Timedelta(hours=hours_old)
    timestamps = pd.date_range(end=max_ts, periods=n_rows, freq="15min")
    df = pd.DataFrame({"timestamp": timestamps, "close": np.random.randn(n_rows)})
    df.to_parquet(path)


def _make_meta(path, symbol):
    import json
    with open(path, "w") as f:
        json.dump({"symbol": symbol, "feature_cols": ["close"], "n_rows": 120_000}, f)


def test_validate_catches_missing_parquets(tmp_path):
    """Missing parquet file is reported as an error."""
    from prepare import validate_prepared_data

    with patch("prepare.PREPARED_DIR", str(tmp_path)), \
         patch("prepare.config") as mock_config:
        mock_config.SYMBOLS = ["TEST/USDT"]
        mock_config.TRAINING_START_DATE = "2020-01-01"
        errors = validate_prepared_data()

    assert any("parquet missing" in e for e in errors)


def test_validate_catches_missing_meta(tmp_path):
    """Missing meta file is reported as an error."""
    from prepare import validate_prepared_data

    _make_parquet(tmp_path / "TEST_USDT.parquet")
    # No meta file

    with patch("prepare.PREPARED_DIR", str(tmp_path)), \
         patch("prepare.config") as mock_config:
        mock_config.SYMBOLS = ["TEST/USDT"]
        mock_config.TRAINING_START_DATE = "2020-01-01"
        errors = validate_prepared_data()

    assert any("meta missing" in e for e in errors)


def test_validate_catches_stale_data(tmp_path):
    """Data older than 48h is reported as an error."""
    from prepare import validate_prepared_data

    _make_parquet(tmp_path / "TEST_USDT.parquet", hours_old=72)
    _make_meta(tmp_path / "TEST_USDT_meta.json", "TEST/USDT")

    with patch("prepare.PREPARED_DIR", str(tmp_path)), \
         patch("prepare.config") as mock_config:
        mock_config.SYMBOLS = ["TEST/USDT"]
        mock_config.TRAINING_START_DATE = "2020-01-01"
        errors = validate_prepared_data()

    assert any("old" in e for e in errors)


def test_validate_catches_low_row_count(tmp_path):
    """Parquet with < 100K rows is reported as an error."""
    from prepare import validate_prepared_data

    _make_parquet(tmp_path / "TEST_USDT.parquet", n_rows=1000)
    _make_meta(tmp_path / "TEST_USDT_meta.json", "TEST/USDT")

    with patch("prepare.PREPARED_DIR", str(tmp_path)), \
         patch("prepare.config") as mock_config:
        mock_config.SYMBOLS = ["TEST/USDT"]
        mock_config.TRAINING_START_DATE = "2020-01-01"
        errors = validate_prepared_data()

    assert any("rows" in e for e in errors)


def test_validate_includes_btc(tmp_path):
    """BTC/USDT is checked even when not in config.SYMBOLS."""
    from prepare import validate_prepared_data

    # Create valid data for TEST but not BTC
    _make_parquet(tmp_path / "TEST_USDT.parquet")
    _make_meta(tmp_path / "TEST_USDT_meta.json", "TEST/USDT")

    with patch("prepare.PREPARED_DIR", str(tmp_path)), \
         patch("prepare.config") as mock_config:
        mock_config.SYMBOLS = ["TEST/USDT"]  # BTC not listed
        mock_config.TRAINING_START_DATE = "2020-01-01"
        errors = validate_prepared_data()

    assert any("BTC" in e for e in errors)


def test_validate_passes_on_good_data(tmp_path):
    """Fresh, sufficiently large parquets pass validation."""
    from prepare import validate_prepared_data

    for sym in ["TEST_USDT", "BTC_USDT"]:
        _make_parquet(tmp_path / f"{sym}.parquet")
        _make_meta(tmp_path / f"{sym}_meta.json", sym.replace("_", "/"))

    with patch("prepare.PREPARED_DIR", str(tmp_path)), \
         patch("prepare.config") as mock_config:
        mock_config.SYMBOLS = ["TEST/USDT", "BTC/USDT"]
        mock_config.TRAINING_START_DATE = "2020-01-01"
        errors = validate_prepared_data()

    assert errors == []


def test_validate_warns_on_late_start(tmp_path):
    """Data starting >90 days after TRAINING_START_DATE produces a warning, not error."""
    import warnings
    from prepare import validate_prepared_data

    # Parquet starts in 2025 — way after 2022-01-01
    _make_parquet(tmp_path / "TEST_USDT.parquet", n_rows=120_000, hours_old=1)
    _make_meta(tmp_path / "TEST_USDT_meta.json", "TEST/USDT")
    _make_parquet(tmp_path / "BTC_USDT.parquet", n_rows=120_000, hours_old=1)
    _make_meta(tmp_path / "BTC_USDT_meta.json", "BTC/USDT")

    with patch("prepare.PREPARED_DIR", str(tmp_path)), \
         patch("prepare.config") as mock_config:
        mock_config.SYMBOLS = ["TEST/USDT", "BTC/USDT"]
        mock_config.TRAINING_START_DATE = "2022-01-01"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            errors = validate_prepared_data()

    # Should produce warnings (data starts ~3 years after start date) but no errors
    assert errors == [], f"Should not error on late start, got: {errors}"
    late_warnings = [x for x in w if "TRAINING_START_DATE" in str(x.message)]
    assert len(late_warnings) > 0, "Should warn about late data start"