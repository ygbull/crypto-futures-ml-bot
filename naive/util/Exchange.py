import time
import ccxt
from naive.util.Balance import Balance


# get_quantity(amount: amount in config, price: current price): number
def get_quantity(amount, price):
    quantity = amount / price
    return round(quantity, 8)


def over_threshold(init_price, cur_price, percent, status):
    percent_change = ((cur_price - init_price) / init_price) * 100

    if status:  # buy
        percent_change *= -1  # reserve

    return percent_change > percent


class Exchange:

    def __init__(self, api):
        self.api = api
        self.exchange = ccxt.binance({
            'apiKey': self.api[0],
            'secret': self.api[1],
        })

    def get(self):
        return self.exchange

    def reload(self):
        self.exchange = ccxt.binance({
            'apiKey': self.api[0],
            'secret': self.api[1],
        })

    def get_price(self, symbol):
        ticker = self.exchange.fetch_ticker(symbol)
        price_usdt = (float(ticker['ask']) + float(ticker['bid'])) / 2
        return price_usdt

    def cancel_all(self, symbol):
        self.exchange.cancel_all_orders(symbol)
        self.exchange.cancel_all_orders(symbol=symbol, params={'untriggered': True})

    # create_buy(exchange: ccxt object, symbol: "BTC/USDT", amount: 10, price): order id and status etc
    def create_buy(self, symbol, amount, price):
        try:
            order = self.exchange.create_limit_buy_order(symbol, amount, price)
            return order
        except Exception as e:
            print("Error creating buy order: ", e)
            return None

    # create_sell((exchange: ccxt object, symbol: "BTC/USDT", amount: 10, price): order id and status etc
    def create_sell(self, symbol, amount, price):
        try:
            order = self.exchange.create_limit_sell_order(symbol, amount, price)
            return order
        except Exception as e:
            print("Error creating sell order: ", e)
            return None

    # cancel_an_order(exchange: ccxt object, symbol: "BTC/USDT", order: ccxt order object)
    def cancel_an_order(self, symbol, order):
        try:
            order_id = order['id']
            canceled_order = self.exchange.cancel_order(order_id, symbol)
            return canceled_order
        except Exception as e:
            print('Error cancelling order:', e)

    # get_order_status(exchange: ccxt object, symbol: "BTC/USDT", order: ccxt order object)
    def get_order_status(self, symbol, order):  # status: closed, canceled
        try:
            order_id = order['id']  # get order id
            order_status = self.exchange.fetch_order(order_id, symbol)

            return order_status['status']

        except Exception as e:
            print('Error checking order status:', e)
            return None

    def start_transaction(self, symbol, amount, price, option):  # return flag
        if option == "buy":
            order = self.create_buy(symbol, amount, price)
        elif option == "sell":
            order = self.create_sell(symbol, amount, price)

        else:
            print("Error: option need to be either buy or sell but get:", option)
            return

        if not order:  # order is None
            print(f"Have trouble starting a {option} transaction | amount: {amount} | price: {price}")
            return 3

        start_time = time.time()

        while True:
            status = self.get_order_status(symbol, order)

            if status == 'closed':
                print('Order has been successfully completed.')
                return 0
            elif status == 'canceled':
                print('Order has been canceled.')
                return 1
            elif time.time() - start_time > 60:
                print('Cancelling order...')
                cancel = self.cancel_an_order(symbol, order)
                print('Order canceled due to timeout.', cancel)
                return 2
            else:
                print('Order status:', status)
                time.sleep(5)  # Wait for a few seconds before checking again

    def start(self, configuration):
        balance = Balance(self.exchange)
        status_dict = {pair: balance.is_empty(pair) for pair in configuration["pairs"]}
        init_price = {pair: self.get_price(pair) for pair in configuration["pairs"]}

        while True:
            balance.show()
            time.sleep(60)

            for pair in configuration["pairs"]:
                price = self.get_price(pair)
                trade = over_threshold(
                    init_price[pair],
                    price,
                    configuration["percent"],
                    status_dict[pair]
                )

                if trade:

                    option = "buy" if status_dict[pair] else "sell"

                    if option == "buy":
                        coin = pair.replace('/USDT', '')
                        amount = get_quantity(configuration["amount"], price)
                    else:
                        coin = "USDT"
                        amount = balance.get_available(coin)

                    if not balance.is_enough(coin, amount):
                        print(f"Not enough balance for {coin} with {amount}")
                        continue

                    print(
                        f"Pair: {pair}, Option: {option},Init: {init_price[pair]}, price: {price}, quantity: {amount}")

                    transaction_status = self.start_transaction(
                        pair,
                        amount,
                        price,
                        option
                    )

                    if transaction_status != 0:  # not successful
                        continue

                    # successfully trade
                    print(f"{option} {pair} | price: {price} | quantity: {amount} | init: {init_price}")

                    init_price[pair] = self.get_price(pair)  # update initial price
                    status_dict[pair] = not status_dict[pair]