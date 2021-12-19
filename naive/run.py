import time

import yaml
from naive.util.Exchange import Exchange
from util.Balance import Balance
from util.transaction import start_transaction
import sys

if __name__ == '__main__':
    with open("config.yaml", "r") as stream:
        try:
            config = yaml.safe_load(stream)
            # print(yaml.safe_load(stream))
        except yaml.YAMLError as exc:
            print(exc)

    # print(sys.argv[1:])
    api = sys.argv[1:]
    exchange = Exchange(api)

    while True:
        try:
            exchange.start(config)  # start with ccxt exchange object
        except Exception as e:
            print(f"An error occurred: {e}")
            time.sleep(60)  # usually the error is caused by network, an instance reload won't help
            exchange.reload()  # reload ccxt exchange object