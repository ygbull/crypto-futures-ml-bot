"""Phase 3: Load prepared data → Feature selection → Train ensemble models."""
from training import (
    purge_and_embargo, select_features, train_single_model,
    train_symbol_rolling, _training_config_hash, _check_incremental_compat,
    _try_load_incremental, _run_feature_selection,
    IncrementalIncompatibleError, ALT_DATA_FEATURES,
    load_and_train, train_symbol_static, main,
)

if __name__ == "__main__":
    import sys
    sys.exit(main() or 0)