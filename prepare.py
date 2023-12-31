"""Phase 1+2: Fetch data → Feature engineering → Labeling → Save prepared DataFrames."""

import asyncio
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
            exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT),
            f"{symbol} OHLCV", timeout=FETCH_TIMEOUT_OHLCV,
        )

    funding, oi, cross, taker_vol, ls_ratio, dvol, liq = await asyncio.gather(
        _safe_fetch(exec_.fetch_funding_rates(symbol, limit=5000), f"{symbol} funding"),
        _safe_fetch(exec_.fetch_open_interest(symbol, timeframe="1h", limit=5000), f"{symbol} OI"),
        _safe_fetch(
            exec_.fetch_cross_exchange_ohlcv(
                symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT,
                exchanges=config.CROSS_EXCHANGES,
            ),
            f"{symbol} cross", fallback={},
        ),
        _safe_fetch(
            exec_.fetch_taker_volume(symbol, config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT),
            f"{symbol} taker_vol",
        ),
        _safe_fetch(exec_.fetch_long_short_ratio(symbol, limit=5000), f"{symbol} ls_ratio", fallback=pd.DataFrame()),
        _safe_fetch(exec_.fetch_dvol(currency=symbol.split("/")[0], limit=5000), f"{symbol} dvol"),
        _safe_fetch(exec_.fetch_liquidation_bars(symbol), f"{symbol} liquidations"),
    )

    htf_dfs = {}
    for tf in config.HTF_TIMEFRAMES:
        htf_dfs[tf] = await _safe_fetch(
            exec_.fetch_ohlcv_full(symbol, tf, limit=35000), f"{symbol} HTF {tf}",
            timeout=FETCH_TIMEOUT_OHLCV,
        )

    print(f"  ✅ {symbol} data ready", flush=True)
    return {
        "ohlcv": ohlcv, "funding": funding, "oi": oi, "cross": cross,
        "taker_vol": taker_vol, "ls_ratio": ls_ratio, "dvol": dvol, "htf": htf_dfs,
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
                    fear_greed_df=None, defi_tvl_df=None, blockchain_df=None):
    """Feature engineering + labeling for one symbol. Save to parquet."""
    print(f"  Preparing {symbol}...", flush=True)

    # Fill any isolated missing 15m bars (Binance historical gaps) before feature engineering.
    # A single ffilled bar has TR≈0 but ATR14 (rolling avg) stays non-zero, so .replace(0,np.nan)
    # won't create mid-series NaN rows — preventing temporal gap errors in add_features.
    ohlcv = data["ohlcv"].copy()
    if not ohlcv.empty and "timestamp" in ohlcv.columns:
        ohlcv = ohlcv.set_index("timestamp")
        full_idx = pd.date_range(ohlcv.index.min(), ohlcv.index.max(),
                                 freq=f"{config.BAR_MINUTES}min",
                                 tz=ohlcv.index.tz)
        n_gaps = len(full_idx) - len(ohlcv)
        if n_gaps > 0:
            print(f"  ℹ️ {symbol}: filling {n_gaps} missing 15m bar(s) before feature engineering", flush=True)
            ohlcv = ohlcv.reindex(full_idx).ffill()
        ohlcv = ohlcv.reset_index().rename(columns={"index": "timestamp"})
    else:
        ohlcv = data["ohlcv"]

    df_feat, feature_cols = add_features(
        ohlcv,
        btc_df=btc_df if symbol != "BTC/USDT" else None,
        funding_df=data["funding"],
        oi_df=data["oi"],
        cross_dfs=data["cross"],
        taker_vol_df=data["taker_vol"],
        ls_ratio_df=data["ls_ratio"],
        htf_dfs=data["htf"],
        dvol_df=data["dvol"],
        macro_df=macro_df,
        liq_df=data["liq"],
        fear_greed_df=fear_greed_df,
        defi_tvl_df=defi_tvl_df,
        blockchain_df=blockchain_df,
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
            exec_.fetch_ohlcv_full("BTC/USDT", config.TIMEFRAME, limit=config.TRAINING_DATA_LIMIT),
            "BTC OHLCV", timeout=FETCH_TIMEOUT_OHLCV,
        )
        macro_df = await fetch_macro(exec_)
        fear_greed_df, defi_tvl_df, blockchain_df = await fetch_alt_data(exec_)

        sem = asyncio.Semaphore(3)

        async def bounded_fetch(s):
            async with sem:
                return s, await fetch_symbol_data(exec_, s, btc_df)

        tasks = [bounded_fetch(s) for s in config.SYMBOLS]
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
        try:
            prepare_symbol(symbol, symbol_data[symbol], btc_df, macro_df)
        except Exception as e:
            print(f"  ❌ {symbol}: preparation failed — {e}", flush=True)

    print("\n✅ All preparation complete.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
