class Logger:

    def __init__(self):
        self.log = dict()

    def print(self, message):
        count = self.log.get(message, 0)
        if count % 10 == 0:
            print(message)

        self.log[message] = 1 + count