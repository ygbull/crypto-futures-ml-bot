"""Phase 3: Load prepared data → Feature selection → Train ensemble models."""
from training import (
    purge_and_embargo, select_features, train_single_model,
    train_symbol_rolling, _training_config_hash, _check_incremental_compat,
    _try_load_incremental, _run_feature_selection,
    IncrementalIncompatibleError, ALT_DATA_FEATURES,
    load_and_train, train_symbol_static, main,
)

# Re-export names that tests patch at this module level
import gc, hashlib, json, os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from joblib import dump, load
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import config
from ensemble import (
    get_available_model_types, train_single_model as ensemble_train,
    predict_ensemble, fit_calibrator, rank_average_cdf,
)
from utils import ensure_dir, symbol_to_filename, save_json

if __name__ == "__main__":
    import sys
    sys.exit(main() or 0)