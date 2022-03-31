import time
import ccxt
from naive.util.helper import *
from naive.util.BaseExchange import BaseExchange


class Exchange(BaseExchange):

    # reload(): void
    def reload(self):  # refresh the exchange after some error occur
        self._exchange = ccxt.binance({
            'apiKey': self._api[0],
            'secret': self._api[1],
        })

    # execute_trade(pair: "BTC/USDT"): void
    def _execute_trade(self, pair):
        option = "buy" if self._status_dict[pair] else "sell"  # option = buy or sell

        if option == "buy":  # buy
            coin = "USDT"  # use USDT to make a purchase
            amount = self._configuration["amount"]  # amount specified in configuration
        elif option == "sell":  # sell
            coin = pair.replace('/USDT', '')  # for example: BTC, ETH
            amount = self._balance.get_available(coin)  # sell out all available for the coin
        else:
            print("Wrong option: ", option)
            # Something weird happened, need to restart the whole process
            return

        if not self._balance.is_enough(coin, amount):  # check if there's enough balance for the coin
            print(f"{pair}: Not enough balance for {coin} with {amount}")
            return

        price = self.get_price(pair)  # update the latest price of the coin

        if option == "buy":  # change the quantity of buying into the amount of the coin
            amount = get_quantity(amount, price)

        print(
            f"Pair: {pair}, Option: {option}, Init: {self._init_price[pair]}, "
            f"Price: {price}, Quantity: {amount}"
        )

        transaction_status = self._start_transaction(
            pair,  # for example, "BTC/USDT" or "ETH/USDT"
            amount,  # quantity
            price,  # price in the limit order
            option  # buy or sell
        )

        if transaction_status != 0:  # not successful
            return

        # successfully traded
        print(f"{option} {pair} | Price: {price} | Quantity= {amount} | Init: {self._init_price[pair]}")

        self._init_price[pair] = price  # update initial price after a successful transaction
        self._status_dict[pair] = not self._status_dict[pair]  # update buy to sell or sell to buy

    # start(configuration: dict)
    def start(self, configuration):
        self._configuration = configuration
        self._initialize_exchange()

        while True:
            self._balance.show()  # print out balance only there's an update in the balance
            time.sleep(60)  # don't need to run every second

            for pair in configuration["pairs"]:  # check each pair from the configuration yaml file
                price = self.get_price(pair)  # update the latest price of the coin

                trend = False
                if self._trade_dict[pair]:  # should trade from the last time
                    trend = desire_trend(self._prev_price[pair], price, self._status_dict[pair])

                self._prev_price[pair] = price  # update previous price

                trade = over_threshold(
                    self._init_price[pair],  # initial price of the coin
                    price,  # current price
                    configuration["percent"],  # percent difference specified in the configuration yaml file
                    self._status_dict[pair]  # buy: true, sell: false
                )
                self._trade_dict[pair] = trade  # update if the current pair needs to trade

                if self._trade_dict[pair] and trend:  # over the trade threshold and desired trend, start trading
                    self._execute_trade(pair)