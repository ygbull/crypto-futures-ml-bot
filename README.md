# crypto-futures-ml-bot

A personal research and execution system for Binance USDT-margined perpetual
futures. It builds walk-forward machine-learning models for a fixed altcoin
basket, tests them under portfolio constraints, and can run the latest models
against live market data with dry-run mode on by default.

This is not a signal service and not investment advice. The code tries to be
honest about fees, slippage, funding, walk-forward boundaries, and live failure
modes, but no backtest makes future returns inevitable.

## What It Does

The working loop is:

```text
prepare -> train -> backtest -> live
```

At a high level:

- `prepare.py` fetches market and context data, builds features, labels the
  data, and writes symbol-level parquet files.
- `train.py` trains rolling XGBoost, LightGBM, and CatBoost ensembles with
  purge/embargo discipline and optional incremental updates.
- `backtest.py` runs per-symbol walk-forward checks.
- `backtest_portfolio.py` walks all candidate trades chronologically with shared
  equity, sizing, correlation limits, drawdown scaling, and concurrency caps.
- `live_bot.py` loads the latest model window for each symbol and trades through
  the same signal/risk stack, with exchange reconciliation and state recovery.

Default market:

- Exchange: Binance futures through CCXT / CCXT Pro
- Timeframe: `15m`
- Symbols: `SOL`, `DOGE`, `ADA`, `XRP`, `AVAX`, `BNB`, `SNX`, `RUNE`, `LINK`, `AXS`
- Margin policy: isolated margin, 1x leverage enforced before live trading
- Live mode: `DRY_RUN=true` unless explicitly changed

## Project Layout

```text
config.py                 central strategy, risk, model, and runtime settings
prepare.py                data fetch, feature build, label generation
train.py                  training entrypoint
training/                 rolling training, feature selection, incremental reuse
features/                 feature engineering and context joins
labels.py                 trend-aligned trade labels
backtest.py               per-symbol walk-forward backtest
backtesting/              portfolio candidate generation and simulation
live_bot.py               live entrypoint
live/                     exchange config, orders, exits, reconciliation, state
risk.py                   shared Kelly, vol targeting, drawdown, MTM equity logic
monitoring.py             rolling AUC, feature drift, model staleness checks
metrics.py                Prometheus metrics
data/                     Binance/external data fetchers and cache helpers
tests/                    behavioral, parity, monitoring, and regression tests
```

Runtime artifacts are intentionally kept outside version control:

```text
cache/       CSV market-data cache
prepared/    parquet datasets and metadata
models/      trained joblib models and metadata
logs/        live state, trade JSONL, bot logs
```

## Setup

Use a clean Python environment. The repo is developed locally with Python 3.12;
the Docker runtime currently uses `python:3.13-slim`.

```bash
conda create -n crypto_trading python=3.12 -y
conda activate crypto_trading
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` only when you need authenticated exchange access:

```bash
BINANCE_API_KEY=...
BINANCE_SECRET=...
DRY_RUN=true
PREDICT_MODELS=xgb,lgbm,catboost
FRAC_PER_TRADE=0.02
```

For Docker Compose deployment, create `.env.production`; `docker-compose.yml`
uses that file for the bot container.

## Data Preparation

Bootstrap the taker-volume cache once, then build the prepared datasets:

```bash
python scripts/seed_taker_vol_cache.py
python prepare.py
python prepare.py --validate-only
```

`prepare.py` fetches OHLCV, funding, open interest, taker buy volume, Deribit
DVOL where available, liquidations, BTC context, higher-timeframe candles, and
macro/context series. It writes one parquet and one metadata JSON per symbol.

Use cache-only mode when the local cache is already populated and you want an
offline run:

```bash
CACHE_ONLY=1 python prepare.py
```

The preparation step also writes `prepared/correlation_matrix.parquet`, which is
used by portfolio backtests for the dynamic correlation guard.

## Training

Full train:

```bash
python train.py --strict
```

Incremental train for the latest windows:

```bash
python train.py --incremental --max-windows 45 --strict --incremental-strict
```

The rolling trainer uses expanding windows by default. For each symbol it:

- selects features using pre-test data only;
- drops live-unavailable alternative-data features before training;
- trains XGBoost, LightGBM, and CatBoost models per rolling window;
- rank-averages model probabilities against validation CDFs;
- fits isotonic calibration on a held-out slice of the validation window;
- stores timestamp anchors so incremental windows can be remapped safely when
  prepared data shifts.

An incremental compatibility failure exits with code `3` when
`--incremental-strict` is set. That is deliberate: it prevents a quiet fallback
to a full retrain in automation.

## Backtesting

Per-symbol walk-forward report:

```bash
python backtest.py
```

Portfolio report:

```bash
python backtest_portfolio.py
RECENT_DAYS=60 python backtest_portfolio.py
```

The portfolio backtest precomputes all signal candidates, then walks them in
timestamp order with shared equity. It compares fixed, compounding, fractional,
and half-Kelly sizing, and reports yearly/quarterly breakdowns, regime
breakdowns, stress scenarios, buy-and-hold comparisons, and a recent-window
trade log for live-vs-backtest checks.

Backtest and live code share the same core assumptions where possible:

- next-bar entry;
- ATR-based stop and target;
- time and stale-position exits;
- maker/taker fee model;
- slippage model;
- funding cost adjustment;
- ADX and no-trade-zone filters;
- portfolio caps, correlation guard, volatility targeting, and drawdown scaling.

## Live Trading

Run locally:

```bash
python live_bot.py
```

The bot starts in dry-run mode unless `DRY_RUN=false` is set. In live mode it:

- enforces isolated margin and 1x leverage at startup;
- reconciles exchange positions against local state;
- closes stale positions after crash recovery rules are applied;
- watches open positions over WebSocket while the polling loop searches for new
  entries;
- tries post-only limit entries first, then falls back to market when needed;
- exits with reduce-only market orders;
- writes state atomically to `logs/bot_state.json`;
- records trades to append-only JSONL, with optional PostgreSQL telemetry.

Entry gating includes global and per-symbol AUC checks, feature drift checks,
model staleness warnings, cooldowns, bucket limits, dynamic correlation checks,
volatility targeting, and drawdown scaling.

## Risk Controls

The main risk knobs live in `config.py`.

| Control | Default |
| --- | --- |
| Max concurrent positions | `5` |
| Max positions per correlation bucket | `2` |
| Correlation entry threshold | `0.85` |
| Fractional live size | `2%` of MTM equity |
| Vol target | `15%` annualized |
| Drawdown reduction starts | `-5%` |
| Drawdown full reduction | `-10%` |
| Drawdown halt | `-15%` |
| Rolling AUC halt threshold | `0.52` |
| Stop / target | `2.5 ATR` / `3.0 ATR` |

Available sizing modes:

```bash
SIZING_MODE=fractional   # default
SIZING_MODE=kelly
SIZING_MODE=compounding
SIZING_MODE=fixed
```

Start with `DRY_RUN=true`, compare live fills and skips against
`RECENT_DAYS=... python backtest_portfolio.py`, and only then consider changing
capital or sizing.

## Monitoring And Deployment

Local production-like stack:

```bash
docker compose build
docker compose up -d
docker logs crypto-bot --tail 50 -f
```

Compose services:

- `trading-bot`: live bot container
- `postgres`: optional telemetry database
- `liq-collector`: liquidation cache collector
- `prometheus`: metric scraper
- `grafana`: pre-provisioned dashboard

Metrics are exposed by the bot on port `9090` inside the container. The compose
file maps Prometheus to host port `9091` and Grafana to host port `3000`.

Deployment helpers:

```bash
./deploy.sh        # sync code to EC2, rebuild, restart
./sync_models.sh   # sync trained model artifacts
```

Weekly operation is split intentionally:

- `scripts/weekly_prepare.sh` runs on the server, refreshes prepared data, and
  dispatches GitHub Actions.
- `.github/workflows/train.yml` downloads prepared data, trains incrementally,
  syncs models back to the server, and restarts the bot.

## Tests

```bash
NUMBA_DISABLE_JIT=1 python -m pytest tests/ -v
NUMBA_DISABLE_JIT=1 python -m pytest tests/ -v -m "not slow"
NUMBA_DISABLE_JIT=1 python -m pytest tests/test_live_bot/ -v
```

The suite covers core feature behavior, labels, training, backtests, monitoring,
live order/exit behavior, state IO, exchange reconciliation, concurrency, and
train/live parity checks.

## Operating Notes

- Treat `config.py` as the source of truth. If a README statement and config
  disagree, inspect the code before trading.
- Re-run `prepare.py --validate-only` before training from copied or old data.
- Keep `models/`, `prepared/`, `cache/`, and `logs/` backed up separately from
  code.
- If the model set, feature set, labels, timeframe, or training start date
  changes, prefer a full retrain.
- A clean walk-forward result is a filter, not a promise. Watch live AUC,
  slippage, skipped-entry reasons, and drawdown before touching real capital.
