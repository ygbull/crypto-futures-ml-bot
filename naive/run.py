import time

import yaml
from util.crawl import *
from util.Exchange import Exchange
from util.transaction import start_transaction
import sys


def start(exchange, configuration):
    balance = Balance(exchange)
    status_dict = {pair: balance.is_empty(pair) for pair in configuration["pairs"]}
    init_price = {pair: get_price(exchange, pair) for pair in configuration["pairs"]}

    while True:
        balance.show()
        time.sleep(60)

        for pair in config["pairs"]:
            price = get_price(exchange, pair)
            trade = over_threshold(
                init_price[pair],
                price,
                config["percent"],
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

                print(f"Pair: {pair}, Option: {option},Init: {init_price[pair]}, price: {price}, quantity: {amount}")

                transaction_status = start_transaction(
                    exchange,
                    pair,
                    amount,
                    price,
                    option
                )

                if transaction_status != 0:  # not successful
                    continue

                # successfully trade
                print(f"{option} {pair} | price: {price} | quantity: {amount} | init: {init_price}")

                init_price[pair] = get_price(exchange, pair)  # update initial price
                status_dict[pair] = not status_dict[pair]


if __name__ == '__main__':
    with open("config.yaml", "r") as stream:
        try:
            config = yaml.safe_load(stream)
            # print(yaml.safe_load(stream))
        except yaml.YAMLError as exc:
            print(exc)

    # print(sys.argv[1:])
    api = sys.argv[1:]

    while True:
        exchange = Exchange(api)
        try:
            start(exchange.get(), config)  # start with ccxt exchange object
        except Exception as e:
            print(f"An error occurred: {e}")
            exchange.reload()  # reload ccxt exchange object