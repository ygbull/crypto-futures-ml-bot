# get_quantity(amount: amount in config, price: current price): number
def get_quantity(amount, price):
    quantity = amount / price
    return round(quantity, 8)


def over_threshold(init_price, cur_price, percent, status):
    percent_change = ((cur_price - init_price) / init_price) * 100

    if status:  # buy
        percent_change *= -1  # reserve

    return percent_change > percent