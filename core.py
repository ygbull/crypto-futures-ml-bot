import time
from lib import *


def moving_average_crossover_strategy(exchange, symbol, short_ma_period, long_ma_period):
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


def execute_order(exchange, symbol, side, quantity, price, SLIPPAGE_PERCENT, TRANSACTION_FEE_PERCENT):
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


def run_trading_bot(exchange, symbol, short_ma_period, long_ma_period, trade_amount, SLIPPAGE_PERCENT,
                    TRANSACTION_FEE_PERCENT):
    # Get current market data
    ask_price, bid_price = get_ticker(exchange, symbol)
    order_book = get_order_book(exchange, symbol)

    if not ask_price or not bid_price:
        return

    # Implement your trading strategy using the market data and order book
    signal = moving_average_crossover_strategy(exchange, symbol, short_ma_period, long_ma_period)

    # Calculate the market depth at a specified percentage (e.g., 10%)
    depth_percent = 0.1  # 10% depth
    total_buy_quantity, total_sell_quantity = calculate_market_depth(order_book, depth_percent)

    # Calculate slippage and transaction fee-adjusted buy and sell prices
    buy_price = ask_price * (1 + (SLIPPAGE_PERCENT + TRANSACTION_FEE_PERCENT) / 100)
    sell_price = bid_price * (1 - (SLIPPAGE_PERCENT + TRANSACTION_FEE_PERCENT) / 100)

    # Execute trades based on the trading strategy and market depth
    if signal == 'buy' and total_buy_quantity > total_sell_quantity:
        # Place a buy order only if the total buy quantity is greater than the total sell quantity
        # execute_order(exchange, symbol, 'buy', trade_amount, buy_price, SLIPPAGE_PERCENT, TRANSACTION_FEE_PERCENT)
        print(f"buy {symbol} with {trade_amount} at {buy_price}")
    elif signal == 'sell' and total_sell_quantity > total_buy_quantity:
        # Place a sell order only if the total sell quantity is greater than the total buy quantity
        # execute_order(exchange, symbol, 'sell', trade_amount, sell_price, SLIPPAGE_PERCENT, TRANSACTION_FEE_PERCENT)
        print(f"sell {symbol} with {trade_amount} at {sell_price}")

    # Wait for 1 minute before the next iteration