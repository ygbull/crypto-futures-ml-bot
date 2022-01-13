import time
import ccxt


class base_exchange:

    def __init__(self, api):
        self.api = api
        self.exchange = ccxt.binance({
            'apiKey': self.api[0],
            'secret': self.api[1],
        })

    # get(): ccxt exchange object
    def get(self):
        return self.exchange

    # get_price(symbol: "BTC/USDT"): number
    def get_price(self, symbol):    # get the price of a coin
        ticker = self.exchange.fetch_ticker(symbol)
        price_usdt = (float(ticker['ask']) + float(ticker['bid'])) / 2
        return price_usdt

    # cancel_all(symbol: str): void
    def cancel_all(self, symbol):   # cancel all undergoing transaction
        self.exchange.cancel_all_orders(symbol)
        self.exchange.cancel_all_orders(symbol=symbol, params={'untriggered': True})

    # create_buy(exchange: ccxt object, symbol: "BTC/USDT", amount: 10, price): order id and status etc
    def _create_buy(self, symbol, amount, price):
        try:
            order = self.exchange.create_limit_buy_order(symbol, amount, price)
            return order
        except Exception as e:
            print("Error creating buy order: ", e)
            return None

    # create_sell((exchange: ccxt object, symbol: "BTC/USDT", amount: 10, price): order id and status etc
    def _create_sell(self, symbol, amount, price):
        try:
            order = self.exchange.create_limit_sell_order(symbol, amount, price)
            return order
        except Exception as e:
            print("Error creating sell order: ", e)
            return None

    # cancel_an_order(exchange: ccxt object, symbol: "BTC/USDT", order: ccxt order object)
    def _cancel_an_order(self, symbol, order):
        try:
            order_id = order['id']
            canceled_order = self.exchange.cancel_order(order_id, symbol)
            return canceled_order
        except Exception as e:
            print('Error cancelling order:', e)

    # get_order_status(exchange: ccxt object, symbol: "BTC/USDT", order: ccxt order object)
    def _get_order_status(self, symbol, order):  # status: closed, canceled
        try:
            order_id = order['id']  # get order id
            order_status = self.exchange.fetch_order(order_id, symbol)

            return order_status['status']

        except Exception as e:
            print('Error checking order status:', e)
            return None

    # start_transaction(symbol: str, amount: number, price: number, option: str)
    def _start_transaction(self, symbol, amount, price, option):  # return flag
        if option == "buy":
            order = self._create_buy(symbol, amount, price)
        elif option == "sell":
            order = self._create_sell(symbol, amount, price)

        else:
            print("Error: option need to be either buy or sell but get:", option)
            return

        if not order:  # order is None
            print(f"Have trouble starting a {option} transaction | amount: {amount} | price: {price}")
            return 3

        start_time = time.time()

        while True:
            status = self._get_order_status(symbol, order)

            if status == 'closed':
                print('Order has been successfully completed.')
                return 0
            elif status == 'canceled':
                print('Order has been canceled.')
                return 1
            elif time.time() - start_time > 60:
                print('Cancelling order...')
                cancel = self._cancel_an_order(symbol, order)
                print('Order canceled due to timeout.', cancel)
                return 2
            else:
                print('Order status:', status)
                time.sleep(5)  # Wait for a few seconds before checking again