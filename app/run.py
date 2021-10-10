import ccxt


from app.core import *
from app.lib import *
import sys

# print(sys.argv[1:])
api = sys.argv[1:]

exchange_name = 'binance'  # Replace with your exchange of choice
exchange = ccxt.binance({
    'apiKey': api[0],
    'secret': api[1],
})

# Slippage and Transaction Fee Constants
SLIPPAGE_PERCENT = 0.5  # 0.5% slippage
TRANSACTION_FEE_PERCENT = 0.1  # 0.1% transaction fee

if __name__ == '__main__':
    usdt_pairs = get_all_usdt_trading_pairs(exchange)
    usd_pair = ["TUSD/USDT", "USDC/USDT", "BUSD/USDT", "FDUSD/USDT", "USDC/USDT"]

    usdt_pairs = list(set(usdt_pairs) ^ set(usd_pair))
    print(usdt_pairs)  # This will display all available trading pairs with USDT as the quote currency

    short_ma_period = 10
    long_ma_period = 1000
    trade_amount = 0.1  # The amount of cryptocurrency to buy/sell in each trade

    while True:
        for pair in usdt_pairs:
            # print(f"Running trading bot for {pair}")
            run_trading_bot(exchange, pair, short_ma_period, long_ma_period, trade_amount, SLIPPAGE_PERCENT,
                            TRANSACTION_FEE_PERCENT)

        time.sleep(60)