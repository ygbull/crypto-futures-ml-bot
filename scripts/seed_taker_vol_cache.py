#!/usr/bin/env python3
"""
Seed taker volume cache from data.binance.vision historical klines.

Downloads monthly kline archives for all configured symbols, extracts
taker_buy_vol (col 9) and total_vol (col 5), and saves to the cache
directory in the format expected by fetch_taker_volume().

Usage:
    conda run -n crypto_trading python scripts/seed_taker_vol_cache.py
"""
import io
import os
import sys
import zipfile
from datetime import datetime, timezone

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from data.cache import CACHE_DIR, _cache_path

# Symbols to seed (all trading symbols + BTC)
SYMBOLS = list(config.SYMBOLS) + (["BTC/USDT"] if "BTC/USDT" not in config.SYMBOLS else [])
TIMEFRAME = config.TIMEFRAME  # "15m"

# data.binance.vision base URL for USDT-M futures klines
BASE_URL = "https://data.binance.vision/data/futures/um/monthly/klines"

# Kline CSV columns (no header in archive files)
KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "count",
    "taker_buy_base_volume", "taker_buy_quote_volume", "ignore",
]


def symbol_to_binance(symbol: str) -> str:
    """Convert 'BTC/USDT' to 'BTCUSDT'."""
    return symbol.replace("/", "").replace(":USDT", "")


def get_available_months() -> list:
    """Generate month list from 2020-01 to current month."""
    months = []
    start_year, start_month = 2020, 1
    now = datetime.now(timezone.utc)
    year, month = start_year, start_month
    while (year, month) <= (now.year, now.month):
        months.append(f"{year}-{month:02d}")
        month += 1
        if month > 12:
            month = 1
            year += 1
    return months


def download_month(binance_symbol: str, timeframe: str, month: str) -> pd.DataFrame:
    """Download one monthly kline archive. Returns empty DataFrame on failure."""
    url = f"{BASE_URL}/{binance_symbol}/{timeframe}/{binance_symbol}-{timeframe}-{month}.zip"
    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code != 200:
            return pd.DataFrame()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as f:
                df = pd.read_csv(f, header=None, names=KLINE_COLS)
                # Some archives include a header row — drop it
                df = df[df["open_time"] != "open_time"]
                df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
                df = df.dropna(subset=["open_time"])
        return df
    except Exception as e:
        print(f"  Warning: {month} failed: {e}")
        return pd.DataFrame()


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)

    for symbol in SYMBOLS:
        bsym = symbol_to_binance(symbol)
        cache_file = _cache_path(symbol, f"taker_vol_{TIMEFRAME}")
        print(f"\n{'='*60}")
        print(f"Seeding {symbol} ({bsym}) -> {cache_file}")

        # Load existing cache
        existing = pd.DataFrame()
        if os.path.exists(cache_file):
            existing = pd.read_csv(cache_file)
            if "timestamp" in existing.columns:
                existing["timestamp"] = pd.to_datetime(existing["timestamp"], utc=True)
            print(f"  Existing cache: {len(existing)} rows")

        months = get_available_months()
        all_dfs = []
        downloaded = 0

        for month in months:
            df = download_month(bsym, TIMEFRAME, month)
            if df.empty:
                continue
            downloaded += 1
            # Extract: timestamp (col 0), taker_buy_vol (col 9), total_vol (col 5)
            chunk = pd.DataFrame({
                "timestamp": pd.to_datetime(df["open_time"], unit="ms", utc=True),
                "taker_buy_vol": df["taker_buy_base_volume"].astype(float),
                "total_vol": df["volume"].astype(float),
            })
            all_dfs.append(chunk)
            sys.stdout.write(f"\r  Downloaded {downloaded} months...")
            sys.stdout.flush()

        print()
        if not all_dfs:
            print(f"  No data downloaded for {symbol}")
            continue

        new_df = pd.concat(all_dfs, ignore_index=True)
        # Merge with existing cache
        if not existing.empty:
            new_df = pd.concat([existing, new_df], ignore_index=True)
        new_df = new_df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)

        # Save
        new_df.to_csv(cache_file, index=False)
        print(f"  Saved {len(new_df)} rows to {cache_file}")

        # Sanity check
        ratio = new_df["taker_buy_vol"] / new_df["total_vol"].replace(0, float("nan"))
        last_ts = new_df["timestamp"].max()
        print(f"  taker_buy_ratio range: {ratio.min():.3f} - {ratio.max():.3f} (mean: {ratio.mean():.3f})")
        print(f"  Last timestamp: {last_ts}")

    print(f"\nDone! All cache files in {CACHE_DIR}/")
    print("NOTE: Monthly archives may not cover the current partial month.")
    print("The fixed fetch_taker_volume() in prepare.py will fill the gap")
    print("when it fetches incrementally from the last cached timestamp.")


if __name__ == "__main__":
    main()