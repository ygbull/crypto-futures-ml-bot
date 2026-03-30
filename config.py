import os
from datetime import datetime, timezone
from math import ceil

from dotenv import load_dotenv

load_dotenv()

# ===== Exchange =====
API_KEY = os.getenv("BINANCE_API_KEY", "")
API_SECRET = os.getenv("BINANCE_SECRET", "")

EXCHANGE_ID = "binance"
DEFAULT_MARKET_TYPE = "future"

SYMBOLS = [
    "SOL/USDT", "DOGE/USDT", "ADA/USDT",
    "XRP/USDT", "AVAX/USDT", "BNB/USDT",
    "SNX/USDT", "RUNE/USDT", "LINK/USDT",
    "AXS/USDT",
]

# ===== Timeframe =====
TIMEFRAME = "15m"

_BARS_PER_HOUR = {"1h": 1, "15m": 4, "5m": 12, "30m": 2}
BAR_MULT = _BARS_PER_HOUR[TIMEFRAME]  # multiply all hour-based windows by this
BAR_MINUTES = {"15m": 15, "5m": 5, "1h": 60, "30m": 30}[TIMEFRAME]

# Higher-timeframe context
HTF_TIMEFRAMES = ["1h", "4h"]

# ===== Label / Horizon =====
H = 12 * BAR_MULT        # 12 hours in bars (48 for 15m)
# SL/TP in ATR units — same for labels, backtest, and live
SL_MULT = 2.5
TP_MULT = 3.0

# Trailing stop: removed — near-zero EV with TP_MULT=3.0, do not deploy.
# TRAIL_ACTIVATE = 2.0
# TRAIL_DISTANCE = 1.0

ENABLE_SHORTS = True
POSITION_SIZE_SCALE = 5.0
MAX_POSITION_SCALE = 1.5

# ===== FEE STRUCTURE =====
FEE_MAKER = 0.0002
FEE_TAKER = 0.0005

FEE_ENTRY = FEE_MAKER   # live bot tries limit orders first (~70-80% maker fills)
FEE_EXIT = FEE_TAKER    # all exits use market orders

SLIPPAGE_ALPHA = 0.05

# ===== Training =====
TRAINING_START_DATE = "2022-01-01"
_TRAINING_START_DT = datetime(2022, 1, 1, tzinfo=timezone.utc)
TRAINING_START_MS = int(_TRAINING_START_DT.timestamp() * 1000)

if _TRAINING_START_DT >= datetime.now(timezone.utc):
    raise ValueError(f"TRAINING_START_DATE {TRAINING_START_DATE} is in the future")

_bars_needed = ceil((datetime.now(timezone.utc) - _TRAINING_START_DT).total_seconds() / (BAR_MINUTES * 60))
TRAINING_DATA_LIMIT = _bars_needed + ceil(1440 / BAR_MINUTES) * 4  # +4 day buffer


def training_limit_for_timeframe(tf):
    """Compute bar limit from TRAINING_START_DATE for any timeframe."""
    _TF_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}
    minutes = _TF_MINUTES[tf]
    bars = ceil((datetime.now(timezone.utc) - _TRAINING_START_DT).total_seconds() / (minutes * 60))
    return bars + ceil(1440 / minutes) * 4  # +4 day buffer scaled to timeframe


MIN_TRAIN_ROWS = 2000 * BAR_MULT

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

EMBARGO = H

# ===== Rolling Retraining =====
ROLLING_RETRAIN = True
RETRAIN_PERIOD = 24 * BAR_MULT * 7    # retrain every 7 days (1 window per weekly incremental run)
MIN_TRAIN_BARS = 96 * BAR_MULT * 60   # minimum 240 days of training data
VAL_BARS = 96 * BAR_MULT * 14         # 56 days validation
MAX_TRAIN_BARS = None  # None = expanding window (default). Set to int for sliding window cap.

# ===== XGBoost =====
_XGB_DEFAULTS = dict(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=3,
    subsample=0.5,
    colsample_bytree=0.5,
    min_child_weight=100,
    reg_lambda=3.0,
    reg_alpha=1.5,
    gamma=0.2,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    nthread=min(4, max(1, os.cpu_count() or 2)),
    random_state=42,
)

# Load Optuna-tuned params if available
import json as _json
_optuna_path = os.path.join(os.path.dirname(__file__), "models", "best_params.json")
if os.path.exists(_optuna_path):
    try:
        _opt = _json.load(open(_optuna_path))["params"]
        _XGB_DEFAULTS.update({k: v for k, v in _opt.items() if k in _XGB_DEFAULTS})
        import logging as _logging
        _logging.getLogger("config").info(
            f"Loaded Optuna params (AUC: {_json.load(open(_optuna_path))['auc']:.4f})"
        )
    except Exception:
        pass

XGB_PARAMS = dict(_XGB_DEFAULTS)
EARLY_STOPPING_ROUNDS = 30

# ===== Ensemble =====
ENSEMBLE_TYPES = ["xgb", "lgbm", "catboost"]
_pm = os.getenv("PREDICT_MODELS", "")
PREDICT_MODELS = [m.strip() for m in _pm.split(",") if m.strip()] if _pm else ENSEMBLE_TYPES
CALIBRATE_PROBS = True
MAX_FEATURES_PER_MODEL = 60  # tuned via experiment (30/40/50/55/60/uncapped), optimizes tail stability

_nthread = XGB_PARAMS.get("nthread", 2)

LGBM_PARAMS = dict(
    n_estimators=300, learning_rate=0.03, max_depth=-1,
    num_leaves=31, subsample=0.5, colsample_bytree=0.5,
    min_child_samples=100, reg_lambda=3.0, reg_alpha=1.5,
    objective="binary", n_jobs=_nthread, verbose=-1, random_state=42,
)

CATBOOST_PARAMS = dict(
    iterations=300, learning_rate=0.03, depth=4,
    l2_leaf_reg=3.0, subsample=0.5,
    loss_function="Logloss", thread_count=_nthread,
    verbose=0, random_seed=42,
)

# ===== Trading / Thresholds =====
TAU_EDGE = 0.05
# TAU_IN, TAU_OUT, NO_TRADE_LO, NO_TRADE_HI: superseded by dynamic
# thresholds computed as base_rate +/- offsets in backtest/live code.

# ADX gate disabled (default 0): ablation showed adx14 model feature handles
# regime filtering; low-ADX trades have best win rate (64.5%) and PF (1.92).
# Override via env MIN_ADX=10 to re-enable if live monitoring shows degradation.
MIN_ADX = float(os.getenv("MIN_ADX", "0"))
USE_EMA_FILTER = True

TIME_LIMIT_EARLY = 10 * BAR_MULT
STALE_THRESHOLD = -0.003
STALE_VOL_SENSITIVITY = 0.5  # scale STALE threshold by vol regime: looser in high-vol (wider noise band)

COOLDOWN_BARS = min(H, 4 * BAR_MULT)  # 4 hours (was 8)

USE_ALL_BALANCE = False
TRADE_AMOUNT_USDT = 50.0
EQUITY_RISK_FRACTION = 0.01

# ===== Risk Management =====
# Half-Kelly sizing
KELLY_LOOKBACK = 50          # rolling window of past trades
KELLY_MAX_FRAC = 0.05        # max 5% of equity per trade
KELLY_MIN_FRAC = 0.005       # min 0.5% of equity per trade

# Volatility targeting
TARGET_VOL = 0.15            # 15% annualized target
VOL_LOOKBACK_DAYS = 30       # days of daily returns for vol estimate
VOL_SCALE_MIN = 0.3
VOL_SCALE_MAX = 2.0

# Gradual drawdown scaling (replaces binary circuit breaker)
DD_REDUCE_START = -0.05      # start reducing at -5% DD
DD_REDUCE_FULL = -0.10       # 25% size at -10% DD
DD_HALT = -0.15              # halt trading at -15% DD

# Regime-adaptive SL/TP: not implemented.
# ADAPTIVE_SL_TP = True
# SL_TP_VOL_SENSITIVITY = 0.3

# ===== Portfolio Constraints =====
MAX_CONCURRENT = 5               # max simultaneous positions
MAX_PER_BUCKET = 2               # max positions per correlation bucket

# Dynamic correlation guard
CORR_ENTRY_THRESHOLD = 0.85  # reject entry if avg |corr| with open positions > this
CORR_LOOKBACK_BARS = 24 * BAR_MULT * 30  # 30 days (24h * 4 bars/h * 30 = 2880 bars at 15m)

CORR_BUCKETS = {
    "l1_high_beta": ["SOL/USDT", "AVAX/USDT"],
    "alt_major":    ["BNB/USDT", "XRP/USDT", "ADA/USDT"],
    "defi_oracle":  ["SNX/USDT", "RUNE/USDT", "LINK/USDT"],
    "meme":         ["DOGE/USDT"],
    "gaming_meta":  ["AXS/USDT"],
}


def get_bucket(symbol):
    """Return the correlation bucket for a symbol."""
    for bucket, syms in CORR_BUCKETS.items():
        if symbol in syms:
            return bucket
    return "other"

# ===== Live-only =====
LIVE_SIZING_MODE = os.getenv("SIZING_MODE", "fractional")  # "fractional", "kelly", "compounding", or "fixed"
FRAC_PER_TRADE = float(os.getenv("FRAC_PER_TRADE", "0.02"))  # % of equity per trade (fractional mode)
EQUITY_PER_TRADE = 0.08          # base fraction for compounding mode (8%)
MAX_EQUITY_PER_TRADE = 0.15      # cap for compounding mode (15%)
# Live OHLCV fetch limit: must cover longest non-excluded feature window
# yield_curve_z = rolling(24 * BAR_MULT * 20) = 1920 bars at 15m; 2500 leaves warmup margin
LIVE_OHLCV_LIMIT = 2500

LIVE_CONFIDENCE_SIZING = False   # disabled: creates untested divergence from backtest
AUC_HALT_THRESHOLD = 0.52       # stop new entries when rolling AUC drops below this
AUC_MIN_SAMPLES_GLOBAL = 100   # min predictions for global AUC (was 30)
AUC_MIN_SAMPLES_SYMBOL = 50    # min predictions for per-symbol AUC
AUC_BUFFER_GLOBAL = 500        # max stored global predictions (was 200)
AUC_BUFFER_SYMBOL = 200        # max stored per-symbol predictions (was 100)
STALE_POSITION_BARS = 2 * H     # auto-close positions older than this on startup

# ===== Backtest =====
BASE_BET = 150.0

# ===== Runtime =====
DRY_RUN = os.getenv("DRY_RUN", "true").lower() in ("true", "1", "yes")
POLL_SECONDS = 60
MODEL_DIR = "models"
PREPARED_DIR = "prepared"
LOG_DIR = "logs"

# ===== Database (PostgreSQL) =====
ENABLE_DB = os.getenv("ENABLE_DB", "false").lower() in ("true", "1", "yes")
DB_HOST = os.getenv("DB_HOST", "postgres")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "crypto_bot")
DB_USER = os.getenv("DB_USER", "bot")
DB_PASSWORD = REDACTED"DB_PASSWORD", "bot_password")