import time
import ccxt
from naive.util.Balance import Balance
from naive.util.transaction import start_transaction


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

                    transaction_status = start_transaction(
                        self.exchange,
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