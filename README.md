# crypto-futures-ml-bot

Personal trading system for Binance USDT-margined perp futures. Ensemble of gradient-boosted models on rolling walk-forward windows, live deployment via Docker.

## setup

```bash
conda create -n crypto_trading python=3.12 -y
conda activate crypto_trading
pip install -r requirements.txt
cp .env.example .env
```

## pipeline

```bash
python prepare.py              # fetch + features + labels → parquet
python train.py                # rolling ensemble per symbol
python backtest_portfolio.py   # multi-symbol walk-forward backtest
python live_bot.py             # live trading (DRY_RUN=true default)
```

Three model types per window: XGBoost, LightGBM, CatBoost — combined by rank averaging and isotonic calibration. ~100 features (technicals, volume/order-flow, funding, BTC context, macro).

## risk

Kelly sizing, vol targeting (~15% ann), gradual drawdown scaling between -5% and -15%. Per-bucket and global concurrency caps. AUC auto-halt below 0.52.

## deploy

```bash
docker compose build && docker compose up -d
```

Bot, Postgres, Prometheus, Grafana stack. EC2 cron drives weekly retrain via GitHub Actions.
