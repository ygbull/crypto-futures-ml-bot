import time
import ccxt
from naive.util.Balance import Balance
from naive.util.helper import *
from naive.util.base_exchange import base_exchange


class Exchange(base_exchange):

    # reload(): void
    def reload(self):   # refresh the exchange after some error occur
        self.exchange = ccxt.binance({
            'apiKey': self.api[0],
            'secret': self.api[1],
        })

    # start(configuration: dict)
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

                    transaction_status = self._start_transaction(
                        pair,
                        amount,
                        price,
                        option
                    )

                    if transaction_status != 0:  # not successful
                        continue

                    # successfully traded
                    print(f"{option} {pair} | price: {price} | quantity: {amount} | init: {init_price}")

                    init_price[pair] = self.get_price(pair)  # update initial price
                    status_dict[pair] = not status_dict[pair]