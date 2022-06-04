import os
from dotenv import load_dotenv

load_dotenv()

# ===== Exchange =====
API_KEY = os.getenv("BINANCE_API_KEY", "")
API_SECRET = os.getenv("BINANCE_SECRET", "")

EXCHANGE_ID = "binance"
DEFAULT_MARKET_TYPE = "spot"  # "spot" or "future" (perps)

SYMBOLS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT",
    "DOGE/USDT", "XRP/USDT", "ADA/USDT", "AVAX/USDT",
    "LINK/USDT", "LTC/USDT", "PEPE/USDT", "SHIB/USDT",
]

TIMEFRAME = "15m"

# ===== Label / Horizon =====
H = 12  # horizon in bars (12 bars on 15m = 3 hours)
# fee per side (fraction). Example 0.001 = 0.1%
FEE_PER_SIDE = 0.001
# slippage model: s_t = alpha * ATR_t / Close_t
SLIPPAGE_ALPHA = 0.30

# ===== Training =====
TRAINING_DATA_LIMIT = 35000
MIN_TRAIN_ROWS = 5000

# walk-forward splits (fractions of usable rows)
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

EMBARGO = H  # >= H recommended

# ===== XGBoost =====
XGB_PARAMS = dict(
    n_estimators=1200,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=20,
    reg_lambda=2.0,
    reg_alpha=0.0,
    gamma=0.0,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
)

# ===== Trading / Thresholds =====
# Hysteresis
TAU_IN = 0.65
TAU_OUT = 0.58
# no-trade zone (optional)
NO_TRADE_LO = 0.48
NO_TRADE_HI = 0.58

# cooldown to reduce flip-flop
COOLDOWN_BARS = min(H, 12)

# Risk sizing (paper / live)
USE_ALL_BALANCE = False
TRADE_AMOUNT_USDT = 50.0
EQUITY_RISK_FRACTION = 0.01  # for ATR sizing if you enable it later

# ===== Runtime =====
POLL_SECONDS = 60
MODEL_DIR = "models"
LOG_DIR = "logs"