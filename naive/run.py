import time

import ccxt
import yaml
from util.crawl import *
# from app.lib import *
import sys


def start(API):
    exchange_name = 'binance'  # Replace with your exchange of choice
    exchange = ccxt.binance({
        'apiKey': API[0],
        'secret': API[1],
    })

    status_dict = {pair: True for pair in config["pairs"]}
    init_price = {pair: get_price(exchange, pair) for pair in config["pairs"]}

    while True:

        time.sleep(60)

        for pair in config["pairs"]:
            trade = over_threshold(
                init_price[pair],
                get_price(exchange, pair),
                config["percent"],
                status_dict[pair]
            )

            if trade:
                print("buy") if status_dict[pair] else print("sell")
                print(f"Pair: {pair}, Init: {init_price[pair]}, price: {get_price(exchange, pair)}")

                init_price[pair] = get_price(exchange, pair)    # update initial price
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

    try:
        start(api)
    except Exception as e:
        print(f"An error occurred: {e}")