# get_quantity(amount: amount in config, price: current price): number
def get_quantity(amount, price):
    quantity = amount / price

    while True:
        if quantity * price > 10:
            break
        if quantity * price < 9:
            break
        quantity += 0.1**8

    return round(quantity, 8)


def desire_trend(prev_price, cur_price, status):  # status: true -> buy, false -> sell
    return prev_price < cur_price if status else prev_price > cur_price


def over_threshold(init_price, cur_price, percent, status):
    percent_change = ((cur_price - init_price) / init_price) * 100

    if status:  # buy
        percent_change *= -1  # reserve

    return percent_change > percent