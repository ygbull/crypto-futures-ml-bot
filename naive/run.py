import time
import sys
import yaml
from naive.util.Exchange import Exchange

if __name__ == '__main__':

    exchange = None

    try:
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
                time.sleep(10)  # usually the error is caused by network, an instance reload won't help
                exchange.reload()  # reload ccxt exchange object
    except KeyboardInterrupt:
        print(f"{exchange} got cancelled")
        exchange.cancel_all()