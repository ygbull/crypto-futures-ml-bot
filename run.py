import ccxt
# from lib import *
from core import *

exchange_name = 'binance'  # Replace with your exchange of choice
exchange = ccxt.binance({
    'apiKey': 'YOUR_API_KEY',
    'secret': 'YOUR_API_SECRET',
})

# Slippage and Transaction Fee Constants
SLIPPAGE_PERCENT = 0.5  # 0.5% slippage
TRANSACTION_FEE_PERCENT = 0.1  # 0.1% transaction fee

if __name__ == '__main__':
    usdt_pairs = get_all_usdt_trading_pairs(exchange)
    print(usdt_pairs)  # This will display all available trading pairs with USDT as the quote currency

    short_ma_period = 10
    long_ma_period = 30
    trade_amount = 0.1  # The amount of cryptocurrency to buy/sell in each trade

    for pair in usdt_pairs:
        print(f"Running trading bot for {pair}")
        run_trading_bot(exchange, pair, short_ma_period, long_ma_period, trade_amount, SLIPPAGE_PERCENT, TRANSACTION_FEE_PERCENT)