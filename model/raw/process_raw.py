import pandas as pd

data_list = [
    pd.read_csv('BTC-2017min.csv'),
    pd.read_csv('BTC-2018min.csv'),
    pd.read_csv('BTC-2019min.csv'),
    pd.read_csv('BTC-2020min.csv'),
    pd.read_csv('BTC-2021min.csv'),
    pd.read_csv('BTC-Daily.csv'),
    pd.read_csv('BTC-Hourly.csv')
]

data_list = [df.drop(['unix', 'date'], axis=1) for df in data_list]

cat = [df.shift(-i, axis=0) for i in range(len(df)) for df in data_list]

print(data_list)