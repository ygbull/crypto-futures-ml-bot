"""Phase 1+2: Fetch data → Feature engineering → Labeling → Save prepared DataFrames."""

import argparse
import asyncio
import os
import sys

import pandas as pd

import config
from data import AsyncExecutor
from features import add_features
from labels import add_trend_aligned_labels
from utils import ensure_dir, symbol_to_filename, save_json

PREPARED_DIR = config.PREPARED_DIR


FETCH_TIMEOUT_OHLCV = 300  # OHLCV needs more time (140K bars)
FETCH_TIMEOUT = 60         # supplementary data (funding, OI, etc.)


async def _safe_fetch(coro, label, fallback=None, timeout=None):
    """Run a fetch with timeout. Returns fallback on failure."""
    t = timeout or FETCH_TIMEOUT
    try:
        return await asyncio.wait_for(coro, timeout=t)
    except asyncio.TimeoutError:
        print(f"    ⚠️ {label}: timed out after {t}s, using fallback", flush=True)
        return fallback if fallback is not None else pd.DataFrame()
    except Exception as e:
        print(f"    ⚠️ {label}: {e}, using fallback")
        return fallback if fallback is not None else pd.DataFrame()


async def fetch_symbol_data(exec_, symbol, btc_df):
    """Fetch all data for one symbol with timeouts."""
    print(f"  Fetching {symbol}...", flush=True)

    if symbol == "BTC/USDT":
        ohlcv = btc_df
    else:
        ohlcv = await _safe_fetch(
            exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
                                   since_ms=config.TRAINING_START_MS),
            f"{symbol} OHLCV", timeout=FETCH_TIMEOUT_OHLCV,
        )

    funding, oi, taker_vol, dvol, liq = await asyncio.gather(
        _safe_fetch(exec_.fetch_funding_rates(symbol, limit=5000), f"{symbol} funding"),
        _safe_fetch(exec_.fetch_open_interest(symbol, timeframe="1h", limit=5000), f"{symbol} OI"),
        _safe_fetch(
            exec_.fetch_taker_volume(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
                                     since_ms=config.TRAINING_START_MS),
            f"{symbol} taker_vol",
        ),
        _safe_fetch(exec_.fetch_dvol(currency=symbol.split("/")[0], limit=5000), f"{symbol} dvol"),
        _safe_fetch(exec_.fetch_liquidation_bars(symbol), f"{symbol} liquidations"),
    )

    htf_dfs = {}
    for tf in config.HTF_TIMEFRAMES:
        htf_dfs[tf] = await _safe_fetch(
            exec_.fetch_ohlcv_full(symbol, tf, limit=config.training_limit_for_timeframe(tf),
                                   since_ms=config.TRAINING_START_MS),
            f"{symbol} HTF {tf}",
            timeout=FETCH_TIMEOUT_OHLCV,
        )

    print(f"  ✅ {symbol} data ready", flush=True)
    return {
        "ohlcv": ohlcv, "funding": funding, "oi": oi,
        "taker_vol": taker_vol, "dvol": dvol, "htf": htf_dfs,
        "liq": liq,
    }


async def fetch_macro(exec_):
    """Fetch macro data once (shared across all symbols)."""
    print("  Fetching macro data (VIX, DXY, yields)...", flush=True)
    try:
        macro = await asyncio.wait_for(exec_.fetch_macro_data(), timeout=60)
        print(f"  ✅ Macro data: {len(macro)} rows", flush=True)
        return macro
    except Exception as e:
        print(f"  ⚠️ Macro fetch failed: {e}", flush=True)
        return pd.DataFrame()


async def fetch_alt_data(exec_):
    """Fetch alternative data sources (shared across symbols)."""
    print("  Fetching alt data (Fear&Greed, DeFi TVL, on-chain)...", flush=True)
    fear_greed, defi_tvl, hash_rate, addresses = await asyncio.gather(
        _safe_fetch(exec_.fetch_fear_greed(), "Fear&Greed"),
        _safe_fetch(exec_.fetch_defi_tvl(), "DeFi TVL"),
        _safe_fetch(exec_.fetch_blockchain_info("hash-rate"), "Hash Rate"),
        _safe_fetch(exec_.fetch_blockchain_info("n-unique-addresses"), "Active Addresses"),
    )
    blockchain_df = {}
    if hash_rate is not None and not hash_rate.empty:
        blockchain_df["hash_rate"] = hash_rate
    if addresses is not None and not addresses.empty:
        blockchain_df["n_unique_addresses"] = addresses
    print(f"  ✅ Alt data ready", flush=True)
    return fear_greed, defi_tvl, blockchain_df


def prepare_symbol(symbol, data, btc_df, macro_df,
                    fear_greed_df=None, defi_tvl_df=None, blockchain_df=None,
                    btc_dvol_df=None):
    """Feature engineering + labeling for one symbol. Save to parquet."""
    print(f"  Preparing {symbol}...", flush=True)

    df_feat, feature_cols = add_features(
        data["ohlcv"],
        btc_df=btc_df if symbol != "BTC/USDT" else None,
        funding_df=data["funding"],
        oi_df=data["oi"],
        taker_vol_df=data["taker_vol"],
        htf_dfs=data["htf"],
        dvol_df=data["dvol"],
        macro_df=macro_df,
        liq_df=data["liq"],
        fear_greed_df=fear_greed_df,
        defi_tvl_df=defi_tvl_df,
        blockchain_df=blockchain_df,
        btc_dvol_df=btc_dvol_df,
    )

    ds = add_trend_aligned_labels(
        df_feat, config.H,
        config.FEE_ENTRY, config.FEE_EXIT,
        config.SLIPPAGE_ALPHA, config.SL_MULT, config.TP_MULT,
        config.TIME_LIMIT_EARLY, config.STALE_THRESHOLD,
        config.STALE_VOL_SENSITIVITY,
        enable_shorts=config.ENABLE_SHORTS,
        use_ema_filter=config.USE_EMA_FILTER,
    )

    if len(ds) < config.MIN_TRAIN_ROWS:
        print(f"  ⚠️ {symbol}: not enough rows ({len(ds)})")
        return None

    fname = symbol_to_filename(symbol)
    ds.to_parquet(f"{PREPARED_DIR}/{fname}.parquet")
    save_json(f"{PREPARED_DIR}/{fname}_meta.json", {
        "symbol": symbol,
        "feature_cols": feature_cols,
        "n_rows": len(ds),
        "base_rate": float(ds["y"].mean()),
    })

    print(
        f"  ✅ {symbol}: {len(ds)} rows, {len(feature_cols)} features, "
        f"base rate {ds['y'].mean():.2%}"
    )
    return fname


def compute_correlation_matrix():
    """Compute rolling pairwise return correlations from prepared data.
    Saved to prepared/correlation_matrix.parquet for backtest use."""
    from utils import symbol_to_filename

    all_symbols = list(config.SYMBOLS)
    if "BTC/USDT" not in all_symbols:
        all_symbols.append("BTC/USDT")

    returns = {}
    for symbol in all_symbols:
        fname = symbol_to_filename(symbol)
        pq_path = f"{PREPARED_DIR}/{fname}.parquet"
        if os.path.exists(pq_path):
            ds = pd.read_parquet(pq_path, columns=["timestamp", "r1"])
            returns[symbol] = ds.set_index("timestamp")["r1"]

    if len(returns) < 2:
        print("  ⚠️ Not enough symbols for correlation matrix")
        return

    ret_df = pd.DataFrame(returns)
    window = config.CORR_LOOKBACK_BARS
    step = 24 * config.BAR_MULT  # 1 day of bars
    records = []
    for i in range(window, len(ret_df), step):
        corr_mat = ret_df.iloc[i-window:i].corr()
        ts = ret_df.index[i]
        for s1 in corr_mat.columns:
            for s2 in corr_mat.columns:
                if s1 < s2:
                    records.append({
                        "timestamp": ts,
                        "symbol_a": s1,
                        "symbol_b": s2,
                        "correlation": corr_mat.loc[s1, s2],
                    })

    if records:
        corr_df = pd.DataFrame(records)
        corr_df.to_parquet(f"{PREPARED_DIR}/correlation_matrix.parquet")
        print(f"  ✅ Correlation matrix: {len(corr_df)} rows, {len(all_symbols)} symbols")
    else:
        print("  ⚠️ No correlation data computed (insufficient history)")


def validate_prepared_data():
    """Check all expected parquets exist, are fresh, and have enough rows."""
    errors = []
    now = pd.Timestamp.now("UTC")
    expected = list(config.SYMBOLS)
    if "BTC/USDT" not in expected:
        expected.append("BTC/USDT")

    for symbol in expected:
        fname = symbol_to_filename(symbol)
        pq_path = f"{PREPARED_DIR}/{fname}.parquet"
        meta_path = f"{PREPARED_DIR}/{fname}_meta.json"
        if not os.path.exists(pq_path):
            errors.append(f"{symbol}: parquet missing")
            continue
        if not os.path.exists(meta_path):
            errors.append(f"{symbol}: meta missing")
            continue
        ds = pd.read_parquet(pq_path, columns=["timestamp"])
        if len(ds) < 100_000:
            errors.append(f"{symbol}: only {len(ds)} rows (need >= 100,000)")
        max_ts = pd.to_datetime(ds["timestamp"].max(), utc=True)
        age_hours = (now - max_ts).total_seconds() / 3600
        if age_hours > 48:
            errors.append(f"{symbol}: data is {age_hours:.0f}h old (max 48h)")
        min_ts = pd.to_datetime(ds["timestamp"].min(), utc=True)
        expected_start = pd.Timestamp(config.TRAINING_START_DATE, tz="UTC")
        days_late = (min_ts - expected_start).days
        if days_late > 90:
            import warnings
            warnings.warn(f"{symbol}: data starts {days_late}d after TRAINING_START_DATE "
                          f"({min_ts.date()} vs {config.TRAINING_START_DATE})")

    return errors


async def main():
    ensure_dir(PREPARED_DIR)
    exec_ = AsyncExecutor(
        config.EXCHANGE_ID, config.API_KEY, config.API_SECRET,
        config.DEFAULT_MARKET_TYPE,
    )

    try:
        print("=" * 60, flush=True)
        print("PHASE 1: FETCHING DATA", flush=True)
        print("=" * 60, flush=True)
        btc_df = await _safe_fetch(
            exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
                                   since_ms=config.TRAINING_START_MS),
            "BTC OHLCV", timeout=FETCH_TIMEOUT_OHLCV,
        )
        macro_df = await fetch_macro(exec_)
        fear_greed_df, defi_tvl_df, blockchain_df = await fetch_alt_data(exec_)
        btc_dvol_df = await _safe_fetch(
            exec_.fetch_dvol(currency="BTC", limit=38000), "BTC DVOL", timeout=120
        )

        sem = asyncio.Semaphore(3)

        async def bounded_fetch(s):
            async with sem:
                return s, await fetch_symbol_data(exec_, s, btc_df)

        fetch_symbols = list(config.SYMBOLS)
        if "BTC/USDT" not in fetch_symbols:
            fetch_symbols.append("BTC/USDT")
        tasks = [bounded_fetch(s) for s in fetch_symbols]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        symbol_data = {}
        for r in results:
            if isinstance(r, Exception):
                print(f"  ⚠️ Fetch failed: {r}")
                continue
            sym, data = r
            symbol_data[sym] = data
    finally:
        await exec_.close()

    print(f"\n✅ Data fetched for {len(symbol_data)} symbols", flush=True)

    print(f"\n{'=' * 60}", flush=True)
    print("PHASE 2: FEATURE ENGINEERING + LABELING", flush=True)
    print(f"{'=' * 60}", flush=True)

    for symbol in config.SYMBOLS:
        if symbol not in symbol_data:
            continue
        if symbol_data[symbol]["ohlcv"].empty:
            print(f"  ⚠️ {symbol}: empty OHLCV, skipping")
            continue
        prepare_symbol(symbol, symbol_data[symbol], btc_df, macro_df,
                       btc_dvol_df=btc_dvol_df)

    # Always prepare BTC for regime classification even if not traded
    if "BTC/USDT" not in config.SYMBOLS:
        if "BTC/USDT" in symbol_data and not symbol_data["BTC/USDT"]["ohlcv"].empty:
            print("  Preparing BTC/USDT (regime reference, not traded)...", flush=True)
            prepare_symbol("BTC/USDT", symbol_data["BTC/USDT"], btc_df, macro_df,
                           btc_dvol_df=btc_dvol_df)
        else:
            print("  ⚠️ BTC/USDT: could not prepare regime reference data", flush=True)

    # Compute pairwise correlation matrix for dynamic correlation guard
    compute_correlation_matrix()

    print("\n✅ All preparation complete.", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true",
                        help="Only validate existing prepared data "
                             "(48h freshness may fail on copied/old data)")
    _args = parser.parse_args()
    if _args.validate_only:
        errs = validate_prepared_data()
        if errs:
            for e in errs:
                print(f"  FAIL: {e}")
            sys.exit(1)
        else:
            print("All prepared data valid.")
            sys.exit(0)
    else:
        sys.exit(asyncio.run(main()) or 0)