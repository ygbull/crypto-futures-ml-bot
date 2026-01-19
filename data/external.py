import logging
import pandas as pd
import asyncio
import os
from typing import Optional, List, Dict

import ccxt.pro as ccxtpro

from data.cache import _cache_path, _load_cache_async, _save_cache_async, CACHE_ONLY, CACHE_DIR

logger = logging.getLogger("data")


async def fetch_cross_exchange_ohlcv(
        self, symbol: str, timeframe: str, limit: int,
        exchanges: List[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Fetch OHLCV from other exchanges for spread features. Public endpoints only."""
    if exchanges is None:
        exchanges = ["okx", "bybit"]

    if self._cache_only:
        results = {}
        for exch_id in exchanges:
            cache_file = _cache_path(symbol, f"{timeframe}_{exch_id}")
            results[exch_id] = await _load_cache_async(cache_file)
        return results

    results = {}
    for exch_id in exchanges:
        cache_file = _cache_path(symbol, f"{timeframe}_{exch_id}")
        cached_df = await _load_cache_async(cache_file)

        # Determine symbol format for each exchange
        if exch_id == "okx":
            exch_symbol = symbol  # OKX uses BTC/USDT for spot
        elif exch_id == "bybit":
            exch_symbol = symbol
        else:
            exch_symbol = symbol

        tf_seconds = self.exchange.parse_timeframe(timeframe)
        since_ms = self.exchange.milliseconds() - (limit * tf_seconds * 1000)
        fetch_since = since_ms

        if not cached_df.empty:
            since_dt = pd.to_datetime(since_ms, unit="ms", utc=True)
            cached_df = cached_df[cached_df["timestamp"] >= since_dt]
            if not cached_df.empty:
                last_ts = int(cached_df["timestamp"].max().timestamp() * 1000)
                fetch_since = last_ts + 1

        # Use persistent cross-exchange instance if available
        exch = self._cross_exchanges.get(exch_id) if hasattr(self, '_cross_exchanges') else None
        _owned_exch = False
        try:
            if exch is None:
                exch_cls = getattr(ccxtpro, exch_id)
                exch = exch_cls({"enableRateLimit": True})
                _owned_exch = True

            all_rows = []
            cur_since = fetch_since
            remaining = max(0, limit - len(cached_df))

            while len(all_rows) < remaining:
                batch = min(1000, remaining - len(all_rows))
                rows = await exch.fetch_ohlcv(exch_symbol, timeframe, since=cur_since, limit=batch)
                if not rows:
                    break
                if all_rows:
                    last_ts = all_rows[-1][0]
                    rows = [r for r in rows if r[0] > last_ts]
                    if not rows:
                        break
                all_rows.extend(rows)
                cur_since = all_rows[-1][0] + 1
                if len(all_rows) < remaining:
                    await asyncio.sleep(0.2)

            if all_rows:
                new_df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
                new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
                logger.debug("%s: fetched %d candles for %s", exch_id, len(new_df), symbol)
            else:
                new_df = pd.DataFrame()

            df = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty or not new_df.empty else pd.DataFrame()
            if not df.empty:
                df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
                if all_rows:
                    await _save_cache_async(df, cache_file)
                if len(df) > limit:
                    df = df.tail(limit).reset_index(drop=True)
            results[exch_id] = df

        except Exception as e:
            logger.warning("%s fetch failed for %s: %s", exch_id, symbol, e)
            results[exch_id] = pd.DataFrame()
        finally:
            if _owned_exch and exch is not None:
                try:
                    await exch.close()
                except Exception:
                    pass

    return results


async def _fetch_dvol_range(currency, resolution, start_ms, end_ms, sleep_s):
    """Fetch DVOL in 30-day chunks from start_ms to end_ms. Returns list of [ts_ms, dvol]."""
    import aiohttp
    rows = []
    cur = start_ms
    base_url = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
    async with aiohttp.ClientSession() as session:
        while cur < end_ms:
            chunk_end = min(cur + 30 * 24 * 3600 * 1000, end_ms)
            params = {
                "currency": currency,
                "resolution": str(resolution),
                "start_timestamp": str(cur),
                "end_timestamp": str(chunk_end),
            }
            try:
                async with session.get(base_url, params=params, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    data = await resp.json()
                    candles = data.get("result", {}).get("data", [])
            except Exception as e:
                logger.warning("DVOL fetch failed: %s", e)
                break
            if not candles:
                cur = chunk_end + 1
                continue
            for c in candles:
                ts = int(c[0])
                dvol_close = float(c[4])
                if rows and ts <= rows[-1][0]:
                    continue
                rows.append([ts, dvol_close])
            cur = chunk_end + 1
            if cur < end_ms:
                await asyncio.sleep(sleep_s)
    return rows


async def fetch_dvol(
        self, currency: str = "BTC", resolution: int = 3600,
        limit: int = 5000, sleep_s: float = 0.3,
) -> pd.DataFrame:
    """Fetch DVOL (crypto VIX) from Deribit public API. No auth needed.

    Supports backfill: if cache starts later than the target window, older
    data is fetched first. Cache on disk stores the full history; returned
    DataFrame is trimmed to the most recent ``limit`` rows.
    """
    cache_file = os.path.join(CACHE_DIR, f"dvol_{currency.lower()}.csv")
    if self._cache_only:
        cached = await _load_cache_async(cache_file)
        if cached.empty:
            return pd.DataFrame(columns=["timestamp", "dvol"])
        return cached.sort_values("timestamp").tail(limit).reset_index(drop=True)

    cached_df = await _load_cache_async(cache_file)

    now_ms = int(pd.Timestamp.utcnow().timestamp() * 1000)
    target_start = now_ms - (limit * resolution * 1000)

    all_rows = []

    if not cached_df.empty:
        last_ts = int(cached_df["timestamp"].max().timestamp() * 1000)
        cache_start_ms = int(cached_df["timestamp"].min().timestamp() * 1000)
        logger.debug("Cache: %d DVOL records", len(cached_df))

        # Backfill: fetch older data if cache doesn't cover target_start
        if cache_start_ms > target_start:
            logger.info("DVOL %s backfill: cache starts %s, target %s",
                        currency, cached_df["timestamp"].min(),
                        pd.Timestamp(target_start, unit="ms", tz="UTC"))
            backfill = await _fetch_dvol_range(
                currency, resolution, target_start, cache_start_ms, sleep_s)
            all_rows.extend(backfill)

        # Forward fetch from last cached timestamp
        forward = await _fetch_dvol_range(
            currency, resolution, last_ts + 1, now_ms, sleep_s)
        all_rows.extend(forward)
    else:
        # No cache — fetch full range
        full = await _fetch_dvol_range(
            currency, resolution, target_start, now_ms, sleep_s)
        all_rows.extend(full)

    # Build new DataFrame
    if all_rows:
        new_df = pd.DataFrame(all_rows, columns=["timestamp", "dvol"])
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
        logger.debug("Fetched %d new DVOL records", len(new_df))
    else:
        new_df = pd.DataFrame()

    # Merge with cache, deduplicate, save FULL cache to disk
    df = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty or not new_df.empty else pd.DataFrame(columns=["timestamp", "dvol"])
    if not df.empty:
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if all_rows:
            await _save_cache_async(df, cache_file)

    # Return trimmed to limit rows (cache on disk stays complete)
    if not df.empty:
        df = df.tail(limit).reset_index(drop=True)

    return df


async def fetch_macro_data(self, lookback_days: int = 365 * 4) -> pd.DataFrame:
    """Fetch daily macro indicators: VIX, DXY, 10Y yield, yield curve spread.
    Uses yfinance (no auth). Daily resolution, forward-fill to sub-daily bars."""
    cache_file = os.path.join(CACHE_DIR, "macro_daily.csv")
    cached_df = await _load_cache_async(cache_file)
    if self._cache_only:
        return cached_df if not cached_df.empty else pd.DataFrame(columns=["timestamp"])
    import yfinance as yf
    from concurrent.futures import ThreadPoolExecutor

    # Only fetch new data past last cached date
    start_date = (pd.Timestamp.utcnow() - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    if not cached_df.empty:
        last_date = cached_df["timestamp"].max()
        # Re-fetch last 7 days to fill any gaps
        start_date = (last_date - pd.Timedelta(days=7)).strftime("%Y-%m-%d")

    tickers = {"^VIX": "vix", "DX-Y.NYB": "dxy", "^TNX": "yield_10y", "^IRX": "yield_3m"}

    loop = asyncio.get_event_loop()

    def _download():
        results = {}
        for ticker, col in tickers.items():
            try:
                d = yf.download(ticker, start=start_date, interval="1d", progress=False)
                if not d.empty:
                    s = d["Close"].squeeze()
                    if hasattr(s, "to_frame"):
                        results[col] = s
                    else:
                        results[col] = pd.Series(dtype=float)
            except Exception as e:
                logger.warning("yfinance %s failed: %s", ticker, e)
        return results

    with ThreadPoolExecutor(max_workers=1) as pool:
        results = await loop.run_in_executor(pool, _download)

    if not results:
        logger.warning("No macro data fetched")
        return cached_df if not cached_df.empty else pd.DataFrame(columns=["timestamp", "vix", "dxy", "yield_10y", "yield_3m"])

    # Combine into single DataFrame
    macro = pd.DataFrame(results)
    macro.index = pd.to_datetime(macro.index, utc=True)
    macro = macro.reset_index().rename(columns={"Date": "timestamp", "index": "timestamp"})
    if "timestamp" not in macro.columns:
        macro = macro.rename(columns={macro.columns[0]: "timestamp"})

    # Yield curve: 10Y - 3M spread
    if "yield_10y" in macro.columns and "yield_3m" in macro.columns:
        macro["yield_curve"] = macro["yield_10y"] - macro["yield_3m"]

    # Merge with cache
    if not cached_df.empty:
        macro = pd.concat([cached_df, macro], ignore_index=True)
    if not macro.empty:
        macro = macro.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        await _save_cache_async(macro, cache_file)

    return macro


async def fetch_fear_greed(self, limit: int = 2000) -> pd.DataFrame:
    """Fetch Crypto Fear & Greed Index (alternative.me, free, daily)."""
    cache_file = os.path.join(CACHE_DIR, "fear_greed.csv")
    cached = await _load_cache_async(cache_file)
    if self._cache_only:
        return cached if not cached.empty else pd.DataFrame(columns=["timestamp", "fear_greed"])
    import aiohttp

    try:
        url = f"https://api.alternative.me/fng/?limit={limit}&format=json"
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                data = await resp.json(content_type=None)

        rows = []
        for entry in data.get("data", []):
            ts = pd.Timestamp(int(entry["timestamp"]), unit="s", tz="UTC")
            rows.append({"timestamp": ts, "fear_greed_raw": int(entry["value"])})

        df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

        if not cached.empty:
            df = pd.concat([cached, df]).drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        await _save_cache_async(df, cache_file)
        logger.info("Fear & Greed: %d rows", len(df))
        return df
    except Exception as e:
        logger.warning("Fear & Greed fetch failed: %s", e)
        return cached if not cached.empty else pd.DataFrame(columns=["timestamp", "fear_greed_raw"])


async def fetch_defi_tvl(self) -> pd.DataFrame:
    """Fetch total DeFi TVL history (DeFi Llama, free, no auth)."""
    cache_file = os.path.join(CACHE_DIR, "defi_tvl.csv")
    cached = await _load_cache_async(cache_file)
    if self._cache_only:
        return cached if not cached.empty else pd.DataFrame(columns=["timestamp", "tvl"])
    import aiohttp

    try:
        url = "https://api.llama.fi/v2/historicalChainTvl"
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                data = await resp.json(content_type=None)

        rows = []
        for entry in data:
            ts = pd.Timestamp(int(entry["date"]), unit="s", tz="UTC")
            rows.append({"timestamp": ts, "defi_tvl": float(entry["tvl"])})

        df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

        if not cached.empty:
            df = pd.concat([cached, df]).drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        await _save_cache_async(df, cache_file)
        logger.info("DeFi TVL: %d rows", len(df))
        return df
    except Exception as e:
        logger.warning("DeFi TVL fetch failed: %s", e)
        return cached if not cached.empty else pd.DataFrame(columns=["timestamp", "defi_tvl"])


async def fetch_blockchain_info(self, metric: str = "hash-rate") -> pd.DataFrame:
    """Fetch BTC on-chain data (blockchain.info, free, no auth)."""
    cache_file = os.path.join(CACHE_DIR, f"btc_{metric.replace('-', '_')}.csv")
    cached = await _load_cache_async(cache_file)
    if self._cache_only:
        return cached if not cached.empty else pd.DataFrame(columns=["timestamp", metric.replace("-", "_")])
    import aiohttp

    try:
        url = f"https://blockchain.info/charts/{metric}?timespan=all&format=json"
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                data = await resp.json(content_type=None)

        rows = []
        for entry in data.get("values", []):
            ts = pd.Timestamp(int(entry["x"]), unit="s", tz="UTC")
            rows.append({"timestamp": ts, metric.replace("-", "_"): float(entry["y"])})

        df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

        if not cached.empty:
            df = pd.concat([cached, df]).drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        await _save_cache_async(df, cache_file)
        logger.info("Blockchain %s: %d rows", metric, len(df))
        return df
    except Exception as e:
        logger.warning("Blockchain %s fetch failed: %s", metric, e)
        col = metric.replace("-", "_")
        return cached if not cached.empty else pd.DataFrame(columns=["timestamp", col])