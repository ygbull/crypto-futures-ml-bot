import ccxt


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