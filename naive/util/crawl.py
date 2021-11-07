def get_price(exchange, symbol):
    ticker = exchange.fetch_ticker(symbol)
    price_usdt = (float(ticker['ask']) + float(ticker['bid'])) / 2
    return price_usdt


# def get_price2(exchange, symbol):


def over_threshold(init_price, cur_price, percent, status):
    percent_change = ((cur_price - init_price) / init_price) * 100

    if status:  # buy
        percent_change *= -1  # reserve

    return percent_change > percent


def cancel_all(exchange, symbol):
    exchange.cancel_all_orders(symbol)
    exchange.cancel_all_orders(symbol=symbol, params={'untriggered': True})