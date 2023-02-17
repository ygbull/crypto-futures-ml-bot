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

TIMEFRAME = "1h"

# ===== Label / Horizon =====
H = 24
SL_MULT = 2  # (1.5 to 2.5)
TP_MULT = 4  # (2 to 4)

ENABLE_SHORTS = True
POSITION_SIZE_SCALE = 10.0
MAX_POSITION_SCALE = 2.5

# ===== FEE STRUCTURE (Binance Futures Standard) =====
FEE_MAKER = 0.0002  # 0.02% (Entry)
FEE_TAKER = 0.0005  # 0.05% (Exit/Stop Loss)

FEE_ENTRY = FEE_TAKER
FEE_EXIT = FEE_TAKER

# Slippage: Assume near-zero for Maker entry, but keep small buffer
SLIPPAGE_ALPHA = 0.05

# ===== Training =====
TRAINING_DATA_LIMIT = 35000
MIN_TRAIN_ROWS = 5000

# walk-forward splits
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

EMBARGO = H

# ===== XGBoost =====
XGB_PARAMS = dict(
    n_estimators=1000,
    learning_rate=0.01,
    max_depth=3,
    subsample=0.7,
    colsample_bytree=0.7,
    min_child_weight=100,
    reg_lambda=5.0,
    reg_alpha=1.0,
    gamma=0.2,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
)

# ===== Trading / Thresholds =====
TAU_IN = 0.55  # Lowered slightly since 1H signal is stronger
TAU_OUT = 0.50
NO_TRADE_LO = 0.48
NO_TRADE_HI = 0.52

MIN_ADX = 20.0
USE_EMA_FILTER = True

TIME_LIMIT_EARLY = 12  # Half of H (12 hours)
STALE_THRESHOLD = 0.002  # 0.2% (If we aren't up 0.2% by hour 12, get out)

COOLDOWN_BARS = min(H, 12)

USE_ALL_BALANCE = False
TRADE_AMOUNT_USDT = 50.0
EQUITY_RISK_FRACTION = 0.01

# ===== Runtime =====
POLL_SECONDS = 60
MODEL_DIR = "models"
LOG_DIR = "logs"