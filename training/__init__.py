"""training/ package -- split from train.py for maintainability."""

from training.core import (
    purge_and_embargo,
    select_features,
    train_single_model,
    train_symbol_rolling,
    _training_config_hash,
    _check_incremental_compat,
    _try_load_incremental,
    _run_feature_selection,
    remap_incremental_windows,
    IncrementalIncompatibleError,
    ALT_DATA_FEATURES,
)
from training.worker import load_and_train, train_symbol_static, main