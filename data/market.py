import logging
import pandas as pd
import asyncio
import os
from typing import Optional, List

from data.cache import _cache_path, _load_cache_async, _save_cache_async, CACHE_ONLY, CACHE_DIR

logger = logging.getLogger("data")


async def fetch_ohlcv_full(
        self, symbol: str, timeframe: str, limit: int,
        since_ms: Optional[int] = None,
        max_batch: int = 1000, sleep_s: float = 0.12,
) -> pd.DataFrame:
    if limit <= 0:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    _TF_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800,
                   "1h": 3600, "4h": 14400, "1d": 86400}
    tf_seconds = (_TF_SECONDS.get(timeframe)
                  if self.exchange is None
                  else self.exchange.parse_timeframe(timeframe))
    if since_ms is None:
        now_ms = int(pd.Timestamp.now("UTC").timestamp() * 1000) if self.exchange is None else self.exchange.milliseconds()
        since_ms = now_ms - (limit * tf_seconds * 1000)

    cache_file = _cache_path(symbol, timeframe)
    cached_df = await _load_cache_async(cache_file)
    fetch_since = since_ms

    if not cached_df.empty:
        since_dt = pd.to_datetime(since_ms, unit="ms", utc=True)
        cached_df = cached_df[cached_df["timestamp"] >= since_dt]
        if not cached_df.empty:
            last_cached_ts = int(cached_df["timestamp"].max().timestamp() * 1000)
            first_cached_ts = int(cached_df["timestamp"].min().timestamp() * 1000)
            # Backfill gap: if cache starts well after since_ms, fetch old data first
            gap_bars = (first_cached_ts - since_ms) // (tf_seconds * 1000)
            if gap_bars > 2:
                logger.debug("Cache gap: %d bars before cache start for %s, backfilling", gap_bars, symbol)
                fetch_since = since_ms  # backfill from the beginning
            else:
                fetch_since = last_cached_ts + 1
            logger.debug("Cache: %d candles for %s", len(cached_df), symbol)

    all_rows: List[list] = []
    remaining_needed = max(0, limit - len(cached_df))

    if remaining_needed > 0 and not CACHE_ONLY:
        cur_since = fetch_since
        while len(all_rows) < remaining_needed:
            batch = min(max_batch, remaining_needed - len(all_rows))
            try:
                rows = await asyncio.wait_for(
                    self.exchange.fetch_ohlcv(symbol, timeframe, since=cur_since, limit=batch),
                    timeout=30,
                )
            except asyncio.TimeoutError:
                logger.warning("fetch_ohlcv timeout for %s — retrying once", symbol)
                try:
                    rows = await asyncio.wait_for(
                        self.exchange.fetch_ohlcv(symbol, timeframe, since=cur_since, limit=batch),
                        timeout=30,
                    )
                except asyncio.TimeoutError:
                    logger.error("fetch_ohlcv double timeout for %s — using cached data", symbol)
                    break
            if not rows:
                break
            if all_rows:
                last_ts = all_rows[-1][0]
                rows = [r for r in rows if r[0] > last_ts]
                if not rows:
                    break
            all_rows.extend(rows)
            cur_since = all_rows[-1][0] + 1
            if len(all_rows) < remaining_needed:
                await asyncio.sleep(sleep_s)

    if all_rows:
        new_df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
        logger.debug("Fetched %d new candles for %s", len(new_df), symbol)
    else:
        new_df = pd.DataFrame()

    df = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty or not new_df.empty else pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if all_rows:
        await _save_cache_async(df, cache_file)

    if len(df) > limit:
        df = df.tail(limit).reset_index(drop=True)
    return df


async def fetch_funding_rates(
        self, symbol: str, limit: int = 5000,
        since_ms: Optional[int] = None, sleep_s: float = 0.15,
) -> pd.DataFrame:
    """Fetch historical funding rates (8h intervals). Free on Binance Futures."""
    cache_file = _cache_path(symbol, "funding")
    cached_df = await _load_cache_async(cache_file)
    if self._cache_only:
        return cached_df if not cached_df.empty else pd.DataFrame(columns=["timestamp", "funding_rate"])
    fetch_since = since_ms

    if not cached_df.empty:
        if since_ms:
            since_dt = pd.to_datetime(since_ms, unit="ms", utc=True)
            cached_df = cached_df[cached_df["timestamp"] >= since_dt]
        if not cached_df.empty:
            last_ts = int(cached_df["timestamp"].max().timestamp() * 1000)
            fetch_since = last_ts + 1
            logger.debug("Cache: %d funding rates for %s", len(cached_df), symbol)

    if fetch_since is None:
        fetch_since = self.exchange.milliseconds() - (limit * 8 * 3600 * 1000)

    all_rows = []
    cur_since = fetch_since
    max_per_page = 1000

    while len(all_rows) < limit:
            try:
                rates = await self.exchange.fetch_funding_rate_history(
                    symbol, since=cur_since, limit=min(max_per_page, limit - len(all_rows))
                )
            except Exception as e:
                logger.warning("Funding rate fetch failed for %s: %s", symbol, e)
                break

            if not rates:
                break
            for r in rates:
                ts = r.get("timestamp", 0)
                fr = r.get("fundingRate", 0.0)
                if all_rows and ts <= all_rows[-1][0]:
                    continue
                all_rows.append([ts, fr])
            cur_since = all_rows[-1][0] + 1
            await asyncio.sleep(sleep_s)

    if all_rows:
        new_df = pd.DataFrame(all_rows, columns=["timestamp", "funding_rate"])
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
        logger.debug("Fetched %d new funding rates for %s", len(new_df), symbol)
    else:
        new_df = pd.DataFrame()

    df = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty or not new_df.empty else pd.DataFrame(columns=["timestamp", "funding_rate"])
    if not df.empty:
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if all_rows:
            await _save_cache_async(df, cache_file)
    return df


async def fetch_open_interest(
        self, symbol: str, timeframe: str = "1h", limit: int = 5000,
        since_ms: Optional[int] = None, sleep_s: float = 0.2,
) -> pd.DataFrame:
    """Fetch historical open interest using CCXT unified method."""
    cache_file = _cache_path(symbol, f"oi_{timeframe}")
    cached_df = await _load_cache_async(cache_file)
    if self._cache_only:
        return cached_df if not cached_df.empty else pd.DataFrame(columns=["timestamp", "open_interest", "oi_value"])
    fetch_since = since_ms

    if not cached_df.empty:
        if since_ms:
            since_dt = pd.to_datetime(since_ms, unit="ms", utc=True)
            cached_df = cached_df[cached_df["timestamp"] >= since_dt]
        if not cached_df.empty:
            last_ts = int(cached_df["timestamp"].max().timestamp() * 1000)
            fetch_since = last_ts + 1
            logger.debug("Cache: %d OI records for %s", len(cached_df), symbol)

    if fetch_since is None:
        tf_seconds = self.exchange.parse_timeframe(timeframe)
        fetch_since = self.exchange.milliseconds() - (limit * tf_seconds * 1000)

    # Binance limits OI history to ~21 days; cap to avoid API errors
    max_lookback = 20 * 24 * 3600 * 1000  # 20 days in ms
    earliest_allowed = self.exchange.milliseconds() - max_lookback
    if fetch_since < earliest_allowed:
        fetch_since = earliest_allowed

    # Futures symbol format: BTC/USDT -> BTC/USDT:USDT
    futures_symbol = symbol if ":" in symbol else f"{symbol}:USDT"

    all_rows = []
    cur_since = int(fetch_since)

    while len(all_rows) < limit:
        try:
            records = await self.exchange.fetch_open_interest_history(
                futures_symbol, timeframe=timeframe, since=int(cur_since),
                limit=min(500, limit - len(all_rows)),
            )
        except Exception as e:
            logger.warning("OI fetch failed for %s: %s", symbol, e)
            break

        if not records:
            break

        for r in records:
            ts = r.get("timestamp", 0)
            oi_val = float(r.get("openInterestValue", 0) or 0)
            oi_amt = float(r.get("openInterestAmount", 0) or 0)
            if all_rows and ts <= all_rows[-1][0]:
                continue
            all_rows.append([ts, oi_amt, oi_val])

        cur_since = all_rows[-1][0] + 1
        await asyncio.sleep(sleep_s)

    if all_rows:
        new_df = pd.DataFrame(all_rows, columns=["timestamp", "open_interest", "oi_value"])
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
        logger.debug("Fetched %d new OI records for %s", len(new_df), symbol)
    else:
        new_df = pd.DataFrame()

    df = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty or not new_df.empty else pd.DataFrame(columns=["timestamp", "open_interest", "oi_value"])
    if not df.empty:
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if all_rows:
            await _save_cache_async(df, cache_file)
    return df


async def fetch_taker_volume(
        self, symbol: str, timeframe: str, limit: int = 5000,
        since_ms: Optional[int] = None, sleep_s: float = 0.12,
) -> pd.DataFrame:
    """Fetch taker buy volume from Binance futures klines (index 9)."""
    cache_file = _cache_path(symbol, f"taker_vol_{timeframe}")
    cached_df = await _load_cache_async(cache_file)
    if self._cache_only:
        return cached_df if not cached_df.empty else pd.DataFrame(columns=["timestamp", "taker_buy_vol", "total_vol"])
    fetch_since = since_ms

    if not cached_df.empty:
        if since_ms:
            since_dt = pd.to_datetime(since_ms, unit="ms", utc=True)
            cached_df = cached_df[cached_df["timestamp"] >= since_dt]
        if not cached_df.empty:
            last_ts = int(cached_df["timestamp"].max().timestamp() * 1000)
            fetch_since = last_ts + 1
            logger.debug("Cache: %d taker vol records for %s", len(cached_df), symbol)

    if fetch_since is None:
        tf_seconds = self.exchange.parse_timeframe(timeframe)
        fetch_since = self.exchange.milliseconds() - (limit * tf_seconds * 1000)

    # Binance raw API needs "BTCUSDT" format
    raw_symbol = symbol.replace("/", "").replace(":USDT", "")
    tf_map = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m",
              "1h": "1h", "4h": "4h", "1d": "1d"}
    interval = tf_map.get(timeframe, timeframe)

    all_rows = []
    cur_since = int(fetch_since)
    max_per_page = 1500  # Binance klines max

    remaining = max(0, limit - len(cached_df))
    while len(all_rows) < remaining:
        try:
            klines = await self.exchange.fapiPublicGetKlines({
                "symbol": raw_symbol,
                "interval": interval,
                "startTime": cur_since,
                "limit": min(max_per_page, remaining - len(all_rows)),
            })
        except Exception as e:
            logger.warning("Taker volume fetch failed for %s: %s", symbol, e)
            break

        if not klines:
            break

        for k in klines:
            ts = int(k[0])
            total_vol = float(k[5])
            taker_buy_vol = float(k[9])
            if all_rows and ts <= all_rows[-1][0]:
                continue
            all_rows.append([ts, taker_buy_vol, total_vol])

        cur_since = all_rows[-1][0] + 1
        if len(all_rows) < remaining:
            await asyncio.sleep(sleep_s)

    if all_rows:
        new_df = pd.DataFrame(all_rows, columns=["timestamp", "taker_buy_vol", "total_vol"])
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
        logger.debug("Fetched %d new taker vol records for %s", len(new_df), symbol)
    else:
        new_df = pd.DataFrame()

    df = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty or not new_df.empty else pd.DataFrame(columns=["timestamp", "taker_buy_vol", "total_vol"])
    if not df.empty:
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if all_rows:
            await _save_cache_async(df, cache_file)
    return df


async def fetch_long_short_ratio(
        self, symbol: str, timeframe: str = "15m", limit: int = 5000,
        since_ms: Optional[int] = None, sleep_s: float = 0.3,
) -> pd.DataFrame:
    """Fetch global long/short account ratio from Binance Futures."""
    cache_file = _cache_path(symbol, "ls_ratio")
    cached_df = await _load_cache_async(cache_file)
    if self._cache_only:
        return cached_df if not cached_df.empty else pd.DataFrame(columns=["timestamp", "long_short_ratio"])
    fetch_since = since_ms

    if not cached_df.empty:
        if since_ms:
            since_dt = pd.to_datetime(since_ms, unit="ms", utc=True)
            cached_df = cached_df[cached_df["timestamp"] >= since_dt]
        if not cached_df.empty:
            last_ts = int(cached_df["timestamp"].max().timestamp() * 1000)
            fetch_since = last_ts + 1
            logger.debug("Cache: %d L/S ratio records for %s", len(cached_df), symbol)

    if fetch_since is None:
        tf_seconds = self.exchange.parse_timeframe(timeframe)
        fetch_since = self.exchange.milliseconds() - (limit * tf_seconds * 1000)

    # Binance limits L/S ratio history to ~30 days
    max_lookback = 29 * 24 * 3600 * 1000
    earliest_allowed = self.exchange.milliseconds() - max_lookback
    if fetch_since < earliest_allowed:
        fetch_since = earliest_allowed

    futures_symbol = symbol if ":" in symbol else f"{symbol}:USDT"

    all_rows = []
    cur_since = int(fetch_since)
    max_per_page = 500

    remaining = max(0, limit - len(cached_df))
    while len(all_rows) < remaining:
        try:
            records = await self.exchange.fetch_long_short_ratio_history(
                futures_symbol, timeframe, since=cur_since,
                limit=min(max_per_page, remaining - len(all_rows)),
            )
        except Exception as e:
            logger.warning("L/S ratio fetch failed for %s: %s", symbol, e)
            break

        if not records:
            break

        for r in records:
            ts = r.get("timestamp", 0)
            ratio = float(r.get("longShortRatio", 1.0))
            if all_rows and ts <= all_rows[-1][0]:
                continue
            all_rows.append([ts, ratio])

        cur_since = all_rows[-1][0] + 1
        if len(all_rows) < remaining:
            await asyncio.sleep(sleep_s)

    if all_rows:
        new_df = pd.DataFrame(all_rows, columns=["timestamp", "long_short_ratio"])
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
        logger.debug("Fetched %d new L/S ratio records for %s", len(new_df), symbol)
    else:
        new_df = pd.DataFrame()

    df = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty or not new_df.empty else pd.DataFrame(columns=["timestamp", "long_short_ratio"])
    if not df.empty:
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if all_rows:
            await _save_cache_async(df, cache_file)
    return df


async def fetch_liquidation_bars(self, symbol: str) -> pd.DataFrame:
    """Read pre-aggregated liquidation bars from cache (written by liq_collector.py)."""
    cache_file = _cache_path(symbol, "liq")
    return await _load_cache_async(cache_file)