import datetime


def get_price(exchange, symbol):
    ticker = exchange.fetch_ticker(symbol)
    price_usdt = (float(ticker['ask']) + float(ticker['bid'])) / 2
    return price_usdt


# get_quantity(amount: amount in config, price: current price): number
def get_quantity(amount, price):
    quantity = amount / price
    return round(quantity, 8)


# def get_price2(exchange, symbol):


def over_threshold(init_price, cur_price, percent, status):
    percent_change = ((cur_price - init_price) / init_price) * 100

    if status:  # buy
        percent_change *= -1  # reserve

    return percent_change > percent


def cancel_all(exchange, symbol):
    exchange.cancel_all_orders(symbol)
    exchange.cancel_all_orders(symbol=symbol, params={'untriggered': True})


class Balance:

    def __init__(self, exchange):
        self.exchange = exchange
        self.balance = []

    def update_exchange(self, exchange):
        self.exchange = exchange
        self.balance = []

    def __get_balance__(self):
        try:
            cur_balance = self.exchange.fetch_balance()
            return cur_balance

        except Exception as e:
            print('Error fetching balance:', e)
            return []

    # get available / free quantity of a coin
    def get_available(self, coin):
        cur_balance = self.__get_balance__()
        available = cur_balance[coin]["free"]
        return available

    # check if a coin has enough available / free balance
    def is_enough(self, coin, quantity):
        available = self.get_available(coin)
        return available >= quantity

    def is_empty(self, pair):   # return true is its zero
        coin = pair.replace('/USDT', '')
        available = self.get_available(coin)
        return available == 0

    # print balance
    def show(self):
        cur_balance = self.__get_balance__()  # get current balance

        if cur_balance == self.balance:  # balance hasn't change from last update
            return

        current_time = datetime.datetime.now()
        print("Current time:", current_time)
        for coin, details in cur_balance['total'].items():
            if details > 0:  # Exclude zero balances
                print(f'Coin: {coin}, Amount: {details}')

        self.balance = cur_balance