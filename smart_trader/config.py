import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv('BINANCE_API_KEY')
API_SECRET = os.getenv('BINANCE_SECRET')

SYMBOLS = [
    'BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT',
    'DOGE/USDT', 'XRP/USDT', 'ADA/USDT', 'AVAX/USDT',
    'LINK/USDT', 'LTC/USDT', 'PEPE/USDT', 'SHIB/USDT'
]

# UPGRADE 1: Switch to 15m for faster, more accurate signals
# (Replaces '1h' to avoid being too slow)
TIMEFRAME = '15m'

# --- MONEY MANAGEMENT ---
# If True: The bot uses 99% of your available USDT for every buy (Compound Growth).
# If False: The bot uses the fixed TRADE_AMOUNT_USDT amount (Safer testing).
USE_ALL_BALANCE = False  # <--- Change to True when you want to go "All In"

TRADE_AMOUNT_USDT = 50.0

# --- ML SETTINGS ---
# UPGRADE 2: Increase memory to 1 Year of 15m data
# Calculation: 4 candles/hour * 24 hours * 365 days = 35,040
TRAINING_DATA_LIMIT = 35000

ML_CONFIDENCE_THRESHOLD = 0.65

# --- LEGACY RISK SETTINGS ---
# (Note: These are mostly replaced by the dynamic ATR Trailing Stop in main.py,
# but kept here for reference or future fallback logic).
STOP_LOSS_PCT = 0.02
TAKE_PROFIT_PCT = 0.04

COMMISSION_RATE = 0.001