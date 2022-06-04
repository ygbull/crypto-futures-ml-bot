# crypto trading bot

ML-driven crypto futures bot. XGBoost on engineered features, walk-forward trained.

## pipeline

```bash
python prepare.py    # fetch ohlcv + build features
python train.py      # train per-symbol model
python backtest.py   # walk-forward backtest
python live_bot.py   # live trading (DRY_RUN=true by default)
```

Config lives in `config.py`. Default timeframe is 1h, basket is btc/eth/sol/etc.

Triple-barrier labels (SL/TP/TIME), embargo around validation windows. Still tuning.
