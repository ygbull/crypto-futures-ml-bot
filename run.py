import time
import ccxt

exchange_name = 'binance'  # Replace with your exchange of choice
exchange = ccxt.binance({
    'apiKey': 'YOUR_API_KEY',
    'secret': 'YOUR_API_SECRET',
})

# Slippage and Transaction Fee Constants
SLIPPAGE_PERCENT = 0.5  # 0.5% slippage
TRANSACTION_FEE_PERCENT = 0.1  # 0.1% transaction fee


def get_ticker(symbol):
    ticker = exchange.fetch_ticker(symbol)
    return ticker['ask'], ticker['bid']


def get_order_book(symbol):
    order_book = exchange.fetch_order_book(symbol)
    return order_book


def moving_average_crossover_strategy(symbol, short_ma_period, long_ma_period):
    # Fetch historical prices
    ohlcv = exchange.fetch_ohlcv(symbol, '1d', limit=long_ma_period)
    closes = [candle[4] for candle in ohlcv]

    # Calculate moving averages
    short_move_avg = sum(closes[-short_ma_period:]) / short_ma_period
    long_move_avg = sum(closes) / long_ma_period

    # Buy signal: short-term MA crosses above long-term MA
    if short_move_avg > long_move_avg:
        return 'buy'

    # Sell signal: short-term MA crosses below long-term MA
    if short_move_avg < long_move_avg:
        return 'sell'

    return 'hold'


def execute_order(symbol, side, quantity, price):
    # Apply slippage to the price
    slippage = price * (SLIPPAGE_PERCENT / 100)
    if side == 'buy':
        order_price = price + slippage
        order = exchange.create_limit_buy_order(symbol, quantity, order_price)
    elif side == 'sell':
        order_price = price - slippage
        order = exchange.create_limit_sell_order(symbol, quantity, order_price)
    else:
        return None

    # Apply transaction fees
    transaction_fee = order['cost'] * (TRANSACTION_FEE_PERCENT / 100)
    return order, transaction_fee


def calculate_market_depth(order_book, depth_percent=0.1):
    # Calculate the total sum of buy and sell quantities up to the specified depth percentage
    total_buy_quantity = sum(bid[1] for bid in order_book['bids'][:int(len(order_book['bids']) * depth_percent)])
    total_sell_quantity = sum(ask[1] for ask in order_book['asks'][:int(len(order_book['asks']) * depth_percent)])
    return total_buy_quantity, total_sell_quantity


def run_trading_bot(symbol, short_ma_period, long_ma_period, trade_amount):
    while True:
        # Get current market data
        ask_price, bid_price = get_ticker(symbol)
        order_book = get_order_book(symbol)

        # Implement your trading strategy using the market data and order book
        signal = moving_average_crossover_strategy(symbol, short_ma_period, long_ma_period)

        # Calculate the market depth at a specified percentage (e.g., 10%)
        depth_percent = 0.1  # 10% depth
        total_buy_quantity, total_sell_quantity = calculate_market_depth(order_book, depth_percent)

        # Calculate slippage and transaction fee-adjusted buy and sell prices
        buy_price = ask_price * (1 + (SLIPPAGE_PERCENT + TRANSACTION_FEE_PERCENT) / 100)
        sell_price = bid_price * (1 - (SLIPPAGE_PERCENT + TRANSACTION_FEE_PERCENT) / 100)

        # Execute trades based on the trading strategy and market depth
        if signal == 'buy' and total_buy_quantity > total_sell_quantity:
            # Place a buy order only if the total buy quantity is greater than the total sell quantity
            execute_order(symbol, 'buy', trade_amount, buy_price)
        elif signal == 'sell' and total_sell_quantity > total_buy_quantity:
            # Place a sell order only if the total sell quantity is greater than the total buy quantity
            execute_order(symbol, 'sell', trade_amount, sell_price)

        time.sleep(60)  # Wait for 1 minute before the next iteration


def get_all_usdt_trading_pairs():
    markets = exchange.load_markets()
    usdt_pairs = [symbol for symbol, data in markets.items() if 'USDT' in symbol and data['active']]
    return usdt_pairs


if __name__ == '__main__':
    usdt_pairs = get_all_usdt_trading_pairs()
    print(usdt_pairs)  # This will display all available trading pairs with USDT as the quote currency

    short_ma_period = 10
    long_ma_period = 30
    trade_amount = 0.1  # The amount of cryptocurrency to buy/sell in each trade

    for pair in usdt_pairs:
        print(f"Running trading bot for {pair}")
        run_trading_bot(pair, short_ma_period, long_ma_period, trade_amount)