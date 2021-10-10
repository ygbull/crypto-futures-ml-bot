def get_ticker(exchange, symbol):
    ticker = exchange.fetch_ticker(symbol)
    return ticker['ask'], ticker['bid']


def get_order_book(exchange, symbol):
    order_book = exchange.fetch_order_book(symbol)
    return order_book


def calculate_market_depth(order_book, depth_percent=0.1):
    # Calculate the total sum of buy and sell quantities up to the specified depth percentage
    total_buy_quantity = sum(bid[1] for bid in order_book['bids'][:int(len(order_book['bids']) * depth_percent)])
    total_sell_quantity = sum(ask[1] for ask in order_book['asks'][:int(len(order_book['asks']) * depth_percent)])
    return total_buy_quantity, total_sell_quantity


def get_all_usdt_trading_pairs(exchange):
    markets = exchange.load_markets()
    usdt_pairs = [symbol for symbol, data in markets.items() if 'USDT' in symbol and data['active']]
    return usdt_pairs