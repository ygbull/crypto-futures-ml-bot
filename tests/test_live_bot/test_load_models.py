"""Tests for load_models() in live/infra.py — model loading, subset calibrators, validation."""
import os
import pytest
from unittest.mock import MagicMock, patch

import config


# ── Helpers ─────────────────────────────────────────────


def _mock_model(n_features=30):
    """Build a mock model with n_features_in_ and predict_proba."""
    m = MagicMock()
    m.n_features_in_ = n_features
    m.predict_proba = MagicMock(return_value=[[0.4, 0.6]])
    return m


_SENTINEL = object()


def _make_saved_dict(feature_cols=None, models=None, calibrator="full_cal",
                     subset_calibrators=None, base_rate=0.42,
                     extra_windows=None, model_key=_SENTINEL):
    """Build a synthetic .joblib dict matching the production schema."""
    if feature_cols is None:
        feature_cols = [f"feat_{i}" for i in range(30)]
    if models is None:
        models = {
            "xgb": _mock_model(len(feature_cols)),
            "lgbm": _mock_model(len(feature_cols)),
            "catboost": _mock_model(len(feature_cols)),
        }
    latest = {
        "cutoff_idx": 200,
        "models": models,
        "calibrator": calibrator,
        "subset_calibrators": subset_calibrators or {},
        "val_cdfs": {"xgb": [0.1, 0.3, 0.5], "lgbm": [0.2, 0.4], "catboost": [0.1, 0.5]},
        "base_rate": base_rate,
    }
    if model_key is _SENTINEL:
        latest["model"] = models.get("xgb")  # default: backward compat
    else:
        latest["model"] = model_key  # explicit None or specific model

    windows = [latest]
    if extra_windows:
        windows = extra_windows + windows

    result = {
        "models_list": windows,
        "feature_cols": feature_cols,
        "config_hash": "abc123",
    }
    return result


# ── Tests ───────────────────────────────────────────────


def test_happy_path_ensemble_3_models():
    """Load 3-model ensemble: returns all model types, calibrator, and feature_cols."""
    saved = _make_saved_dict()
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["xgb", "lgbm", "catboost"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    assert "SOL/USDT" in result
    md = result["SOL/USDT"]
    assert set(md["models"].keys()) == {"xgb", "lgbm", "catboost"}
    assert md["calibrator"] == "full_cal"
    assert len(md["feature_cols"]) == 30
    assert md["base_rate"] == 0.42


def test_predict_models_filters_subset():
    """PREDICT_MODELS=["lgbm"] → only lgbm in models dict."""
    saved = _make_saved_dict()
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["lgbm"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    md = result["SOL/USDT"]
    assert list(md["models"].keys()) == ["lgbm"]


def test_subset_calibrator_single_type():
    """Single-model subset with matching subset calibrator → uses it."""
    subset_cal = MagicMock(name="lgbm_calibrator")
    saved = _make_saved_dict(subset_calibrators={"lgbm": subset_cal})
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["lgbm"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    assert result["SOL/USDT"]["calibrator"] is subset_cal


def test_subset_calibrator_missing_returns_none():
    """Single-model subset without matching calibrator → calibrator=None (invariant 17)."""
    saved = _make_saved_dict(subset_calibrators={})  # no lgbm subset
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["lgbm"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    assert result["SOL/USDT"]["calibrator"] is None


def test_subset_calibrator_multi_type_uncalibrated():
    """2-of-3 models active without specific subset → calibrator=None."""
    saved = _make_saved_dict()
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["xgb", "lgbm"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    assert result["SOL/USDT"]["calibrator"] is None


def test_feature_mismatch_removes_model():
    """Model with n_features_in_ != len(feature_cols) → that model type is pruned."""
    feature_cols = [f"feat_{i}" for i in range(30)]
    models = {
        "xgb": _mock_model(30),    # matches
        "lgbm": _mock_model(50),   # mismatch!
        "catboost": _mock_model(30),  # matches
    }
    saved = _make_saved_dict(feature_cols=feature_cols, models=models)
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["xgb", "lgbm", "catboost"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    md = result["SOL/USDT"]
    assert "lgbm" not in md["models"]
    assert "xgb" in md["models"]
    assert "catboost" in md["models"]


def test_feature_pruning_invalidates_calibrator():
    """3 models loaded with full-ensemble calibrator, pruning removes 2.

    After pruning, only 1 model survives, but calibrator still points to
    the full-ensemble calibrator (selected before pruning). This is a known
    defect — the calibrator should be recomputed after pruning.
    """
    feature_cols = [f"feat_{i}" for i in range(30)]
    good_model = _mock_model(30)
    bad_model = _mock_model(50)  # n_features mismatch → will be pruned
    models = {"xgb": bad_model, "lgbm": bad_model, "catboost": good_model}
    full_cal = MagicMock(name="full_ensemble_calibrator")
    subset_cal = MagicMock(name="catboost_only_calibrator")
    saved = _make_saved_dict(
        feature_cols=feature_cols, models=models,
        calibrator=full_cal,
        subset_calibrators={"catboost": subset_cal},
    )
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["xgb", "lgbm", "catboost"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    md = result["SOL/USDT"]
    # After pruning, only catboost survives. The calibrator should be
    # the catboost subset calibrator, not the full-ensemble one.
    assert md["calibrator"] is not full_cal, \
        "Full-ensemble calibrator used after pruning reduced active models"


def test_calibrator_reselected_after_pruning_to_subset():
    """After pruning leaves only catboost, calibrator IS the catboost subset calibrator."""
    feature_cols = [f"feat_{i}" for i in range(30)]
    good_model = _mock_model(30)
    bad_model = _mock_model(50)
    models = {"xgb": bad_model, "lgbm": bad_model, "catboost": good_model}
    full_cal = MagicMock(name="full_ensemble_calibrator")
    subset_cal = MagicMock(name="catboost_only_calibrator")
    saved = _make_saved_dict(
        feature_cols=feature_cols, models=models,
        calibrator=full_cal,
        subset_calibrators={"catboost": subset_cal},
    )
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["xgb", "lgbm", "catboost"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    md = result["SOL/USDT"]
    assert md["calibrator"] is subset_cal, \
        "After pruning to catboost only, should use catboost subset calibrator"


def test_calibrator_none_when_no_subset_after_pruning():
    """Pruning leaves one model type but no subset calibrator → calibrator = None."""
    feature_cols = [f"feat_{i}" for i in range(30)]
    good_model = _mock_model(30)
    bad_model = _mock_model(50)
    models = {"xgb": bad_model, "lgbm": bad_model, "catboost": good_model}
    full_cal = MagicMock(name="full_ensemble_calibrator")
    saved = _make_saved_dict(
        feature_cols=feature_cols, models=models,
        calibrator=full_cal,
        subset_calibrators={},  # no subset calibrator for catboost
    )
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["xgb", "lgbm", "catboost"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    md = result["SOL/USDT"]
    assert md["calibrator"] is None, \
        "No subset calibrator available after pruning, should be None"


def test_all_models_invalid_with_fallback_model_kept():
    """All 3 models fail validation but fallback 'model' key exists → symbol retained."""
    feature_cols = [f"feat_{i}" for i in range(30)]
    bad_model = _mock_model(50)  # mismatch
    fallback_model = _mock_model(30)
    models = {"xgb": bad_model, "lgbm": bad_model, "catboost": bad_model}
    saved = _make_saved_dict(feature_cols=feature_cols, models=models, model_key=fallback_model)
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["xgb", "lgbm", "catboost"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    # Symbol retained because model_data[symbol].get("model") is not None
    assert "SOL/USDT" in result


def test_all_models_invalid_no_fallback_skips():
    """All models fail validation AND fallback model is None → symbol skipped."""
    feature_cols = [f"feat_{i}" for i in range(30)]
    bad_model = _mock_model(50)
    models = {"xgb": bad_model, "lgbm": bad_model, "catboost": bad_model}
    saved = _make_saved_dict(feature_cols=feature_cols, models=models, model_key=None)
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["xgb", "lgbm", "catboost"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    assert "SOL/USDT" not in result


def test_old_single_model_format():
    """Old format with only 'model' key → wrapped as {"xgb": model}."""
    model = _mock_model(10)
    saved = {
        "model": model,
        "base_rate": 0.38,
        "feature_cols": [f"f{i}" for i in range(10)],
    }
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    md = result["SOL/USDT"]
    assert "xgb" in md["models"]
    assert md["models"]["xgb"] is model
    assert md["base_rate"] == 0.38


def test_missing_joblib_skips_symbol():
    """No .joblib file → symbol skipped, no crash."""
    with patch.object(config, "SYMBOLS", ["SOL/USDT", "BTC/USDT"]), \
         patch("os.path.isfile", return_value=False):
        from live.infra import load_models
        result = load_models()

    assert result == {}


def test_non_dict_format_skips():
    """Joblib returns a list (non-dict) → symbol skipped."""
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch("live.infra.load", return_value=[1, 2, 3]), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    assert "SOL/USDT" not in result


def test_latest_window_by_cutoff_idx():
    """Two windows with cutoff_idx 100 and 200 → max (200) is used."""
    feature_cols = [f"feat_{i}" for i in range(30)]
    old_model = _mock_model(30)
    new_model = _mock_model(30)
    old_window = {
        "cutoff_idx": 100,
        "models": {"xgb": old_model, "lgbm": old_model, "catboost": old_model},
        "model": old_model,
        "calibrator": "old_cal",
        "subset_calibrators": {},
        "val_cdfs": {"xgb": [0.1], "lgbm": [0.2], "catboost": [0.3]},
        "base_rate": 0.35,
    }
    saved = _make_saved_dict(feature_cols=feature_cols,
                             models={"xgb": new_model, "lgbm": new_model, "catboost": new_model},
                             calibrator="new_cal", base_rate=0.45,
                             extra_windows=[old_window])
    with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
         patch.object(config, "PREDICT_MODELS", ["xgb", "lgbm", "catboost"]), \
         patch("live.infra.load", return_value=saved), \
         patch("os.path.isfile", return_value=True):
        from live.infra import load_models
        result = load_models()

    # Latest window (cutoff_idx=200) should be selected
    assert result["SOL/USDT"]["base_rate"] == 0.45
    assert result["SOL/USDT"]["calibrator"] == "new_cal"


@pytest.mark.slow
@pytest.mark.skipif(
    not os.path.isfile("models/SOL_USDT.joblib"),
    reason="Real model file not available"
)
def test_real_joblib_integration():
    """Integration test: load real SOL_USDT.joblib and verify structure.

    Note: test_ensemble.py may inject fake xgboost/lightgbm/catboost modules
    into sys.modules if it runs first in the session (the fakes lack the class
    definitions joblib needs to unpickle real models). We remove any fakes and
    force-import the real packages before loading.
    """
    import sys
    import importlib

    # Ensure real ML packages are loaded (undo test_ensemble.py pollution)
    saved = {}
    for mod_name in ("xgboost", "lightgbm", "catboost"):
        cur = sys.modules.get(mod_name)
        if cur is not None and not hasattr(cur, "__file__"):
            # Fake module (no __file__ attr) — remove and reimport real one
            saved[mod_name] = cur
            del sys.modules[mod_name]
    try:
        for mod_name in saved:
            importlib.import_module(mod_name)

        with patch.object(config, "SYMBOLS", ["SOL/USDT"]), \
             patch.object(config, "PREDICT_MODELS", config.ENSEMBLE_TYPES):
            from live.infra import load_models
            result = load_models()
    finally:
        # Restore fakes so other tests in the session aren't surprised
        for mod_name, fake in saved.items():
            sys.modules[mod_name] = fake

    assert "SOL/USDT" in result, "Should load SOL/USDT model"
    md = result["SOL/USDT"]

    # Models dict is non-empty with real model objects
    assert len(md["models"]) >= 1
    for mtype, model in md["models"].items():
        assert hasattr(model, "predict_proba"), f"{mtype} model lacks predict_proba"
        assert mtype in config.ENSEMBLE_TYPES

    # Feature cols is a list of 30+ strings
    assert isinstance(md["feature_cols"], list)
    assert len(md["feature_cols"]) >= 25
    assert all(isinstance(c, str) for c in md["feature_cols"])

    # Base rate is a reasonable float
    assert isinstance(md["base_rate"], float)
    assert 0.2 < md["base_rate"] < 0.6

    # Calibrator should exist for full ensemble
    assert md["calibrator"] is not None

    # val_cdfs should exist
    assert md.get("val_cdfs") is not None