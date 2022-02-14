import time
import ccxt
from naive.util.Balance import Balance
from naive.util.helper import *
from naive.util.base_exchange import base_exchange


class Exchange(base_exchange):

    # reload(): void
    def reload(self):  # refresh the exchange after some error occur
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
            balance.show()  # print out balance only there's a update in the balance
            time.sleep(60)  # don't need to run every second

            for pair in configuration["pairs"]:  # check each pairs from the configuration yaml file
                price = self.get_price(pair)  # update the latest price of the coin
                trade = over_threshold(
                    init_price[pair],  # initial price of the coin
                    price,  # current price
                    configuration["percent"],  # percent difference that's specified in configuration yaml file
                    status_dict[pair]  # buy: true, sell: false
                )

                if trade:  # over the trade threshold, start trading

                    option = "buy" if status_dict[pair] else "sell"  # option = buy or sell

                    if option == "buy":  # buy
                        coin = "USDT"  # use usdt to make a purchase
                        amount = configuration["amount"]  # the amount is the same as the one in configuration
                    elif option == "sell":  # sell
                        coin = pair.replace('/USDT', '')  # for example: BTC, ETH
                        amount = balance.get_available(coin)  # sell out all available for the coin

                    else:
                        print("Wrong option: ", option)
                        # Something weird happened, need to restart the whole process
                        return

                    if not balance.is_enough(coin, amount):  # check if there's enough balance for the coin
                        print(f"Not enough balance for {coin} with {amount}")
                        continue

                    print(
                        f"Pair: {pair}, Option: {option},Init: {init_price[pair]}, price: {price}, quantity: {amount}")

                    transaction_status = self._start_transaction(
                        pair,  # for example, "BTC/USDT" "ETH/USDT"
                        amount,  # quantity
                        price,  # price that in the limited order
                        option  # buy or sell
                    )

                    if transaction_status != 0:  # not successful
                        continue

                    # successfully traded
                    print(f"{option} {pair} | price: {price} | quantity: {amount} | init: {init_price}")

                    init_price[pair] = self.get_price(pair)  # update initial price, after a successful transaction
                    status_dict[pair] = not status_dict[pair]  # update buy to sell or sell to buy