import os
from dotenv import load_dotenv

load_dotenv()

# ===== Exchange =====
API_KEY = os.getenv("BINANCE_API_KEY", "")
API_SECRET = os.getenv("BINANCE_SECRET", "")

EXCHANGE_ID = "binance"
DEFAULT_MARKET_TYPE = "future"

SYMBOLS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT",
    "DOGE/USDT", "XRP/USDT", "ADA/USDT", "AVAX/USDT",
    "LINK/USDT", "LTC/USDT",
]

# ===== Timeframe =====
TIMEFRAME = "15m"

_BARS_PER_HOUR = {"1h": 1, "15m": 4, "5m": 12, "30m": 2}
BAR_MULT = _BARS_PER_HOUR[TIMEFRAME]  # multiply all hour-based windows by this

# Cross-exchange (public endpoints, no API keys needed)
CROSS_EXCHANGES = ["okx", "bybit"]

# Higher-timeframe context
HTF_TIMEFRAMES = ["1h", "4h"]

# ===== Label / Horizon =====
H = 12 * BAR_MULT        # 12 hours in bars (48 for 15m)
# SL/TP in ATR units — same for labels, backtest, and live
SL_MULT = 2.5
TP_MULT = 3.0

# Trailing stop: activate after price moves TRAIL_ACTIVATE ATR in profit,
# then trail TRAIL_DISTANCE ATR behind the best price
TRAIL_ACTIVATE = 2.0
TRAIL_DISTANCE = 1.0

ENABLE_SHORTS = True
POSITION_SIZE_SCALE = 5.0
MAX_POSITION_SCALE = 1.5

# ===== FEE STRUCTURE =====
FEE_MAKER = 0.0002
FEE_TAKER = 0.0005

FEE_ENTRY = FEE_TAKER
FEE_EXIT = FEE_TAKER

SLIPPAGE_ALPHA = 0.05

# ===== Training =====
TRAINING_DATA_LIMIT = 35000 * BAR_MULT  # same calendar coverage (~4 years)
MIN_TRAIN_ROWS = 2000 * BAR_MULT

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

EMBARGO = H

# ===== Rolling Retraining =====
ROLLING_RETRAIN = True
RETRAIN_PERIOD = 96 * BAR_MULT * 7    # retrain every ~7 days
MIN_TRAIN_BARS = 96 * BAR_MULT * 60   # minimum 60 days of training data
VAL_BARS = 96 * BAR_MULT * 14         # 14 days validation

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
    nthread=4,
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

# ===== Trading / Thresholds =====
TAU_EDGE = 0.05
TAU_IN = 0.55
TAU_OUT = 0.48
NO_TRADE_LO = 0.46
NO_TRADE_HI = 0.54

MIN_ADX = 18.0
USE_EMA_FILTER = True

TIME_LIMIT_EARLY = 10 * BAR_MULT
STALE_THRESHOLD = -0.003

COOLDOWN_BARS = min(H, 8 * BAR_MULT)

USE_ALL_BALANCE = False
TRADE_AMOUNT_USDT = 50.0
EQUITY_RISK_FRACTION = 0.01

# ===== Backtest =====
BASE_BET = 150.0

# ===== Runtime =====
DRY_RUN = os.getenv("DRY_RUN", "true").lower() in ("true", "1", "yes")
POLL_SECONDS = 60
MODEL_DIR = "models"
PREPARED_DIR = "prepared"
LOG_DIR = "logs"