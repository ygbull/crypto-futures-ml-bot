import time


# create_buy(exchange: ccxt object, symbol: "BTC/USDT", amount: 10, price): order id and status etc
def create_buy(exchange, symbol, amount, price):
    try:
        order = exchange.create_limit_buy_order(symbol, amount, price)
        return order
    except Exception as e:
        print("Error creating buy order: ", e)
        return None


# create_sell((exchange: ccxt object, symbol: "BTC/USDT", amount: 10, price): order id and status etc
def create_sell(exchange, symbol, amount, price):
    try:
        order = exchange.create_limit_sell_order(symbol, amount, price)
        return order
    except Exception as e:
        print("Error creating sell order: ", e)
        return None


# cancel_an_order(exchange: ccxt object, symbol: "BTC/USDT", order: ccxt order object)
def cancel_an_order(exchange, symbol, order):
    try:
        order_id = order['id']
        canceled_order = exchange.cancel_order(order_id, symbol)
        return canceled_order
    except Exception as e:
        print('Error cancelling order:', e)


# get_order_status(exchange: ccxt object, symbol: "BTC/USDT", order: ccxt order object)
def get_order_status(exchange, symbol, order):  # status: closed, canceled
    try:
        order_id = order['id']  # get order id
        order_status = exchange.fetch_order(order_id, symbol)

        return order_status['status']

    except Exception as e:
        print('Error checking order status:', e)
        return None


def start_transaction(exchange, symbol, amount, price, option):  # return flag
    if option == "buy":
        order = create_buy(exchange, symbol, amount, price)
    elif option == "sell":
        order = create_sell(exchange, symbol, amount, price)

    else:
        print("Error: option need to be either buy or sell but get:", option)
        return

    if not order:  # order is None
        print(f"Have trouble starting a {option} transaction | amount: {amount} | price: {price}")
        return 3

    start_time = time.time()

    while True:
        status = get_order_status(exchange, symbol, order)

        if status == 'closed':
            print('Order has been successfully completed.')
            return 0
        elif status == 'canceled':
            print('Order has been canceled.')
            return 1
        elif time.time() - start_time > 60:
            print('Cancelling order...')
            cancel = cancel_an_order(exchange, symbol, order)
            print('Order canceled due to timeout.', cancel)
            return 2
        else:
            print('Order status:', status)
            time.sleep(5)  # Wait for a few seconds before checking again