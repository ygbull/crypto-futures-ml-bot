import logging
import pandas as pd
import asyncio
import os
from typing import Optional, List

from data.cache import _cache_path, _load_cache_async, _save_cache_async, CACHE_ONLY, CACHE_DIR

logger = logging.getLogger("data")


async def _fetch_ohlcv_rows(exchange, symbol, timeframe, cur_since, max_rows,
                             max_batch=1000, sleep_s=0.12):
    """Fetch up to max_rows OHLCV rows from the exchange, handling retries and dedup."""
    all_rows = []
    while len(all_rows) < max_rows:
        batch = min(max_batch, max_rows - len(all_rows))
        try:
            rows = await asyncio.wait_for(
                exchange.fetch_ohlcv(symbol, timeframe, since=cur_since, limit=batch),
                timeout=30,
            )
        except asyncio.TimeoutError:
            logger.warning("fetch_ohlcv timeout for %s — retrying once", symbol)
            try:
                rows = await asyncio.wait_for(
                    exchange.fetch_ohlcv(symbol, timeframe, since=cur_since, limit=batch),
                    timeout=30,
                )
            except asyncio.TimeoutError:
                logger.error("fetch_ohlcv double timeout for %s — using cached data", symbol)
                break
        if not rows:
            break
        if all_rows:
            rows = [r for r in rows if r[0] > all_rows[-1][0]]
        else:
            rows = [r for r in rows if r[0] >= cur_since]
        if not rows:
            break
        all_rows.extend(rows)
        cur_since = all_rows[-1][0] + 1
        if len(all_rows) < max_rows:
            await asyncio.sleep(sleep_s)
    return all_rows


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
    full_cache = cached_df          # preserve full cache for merge/save

    if not cached_df.empty:
        since_dt = pd.to_datetime(since_ms, unit="ms", utc=True)
        cached_df = cached_df[cached_df["timestamp"] >= since_dt]

    all_rows: List[list] = []
    if not CACHE_ONLY:
        if cached_df.empty:
            # No usable cache: single pass from since_ms
            all_rows = await _fetch_ohlcv_rows(
                self.exchange, symbol, timeframe, since_ms, limit,
                max_batch, sleep_s)
        else:
            budget = max(0, limit - len(cached_df))
            first_cached_ts = int(cached_df["timestamp"].min().timestamp() * 1000)
            last_cached_ts = int(cached_df["timestamp"].max().timestamp() * 1000)
            gap_bars = (first_cached_ts - since_ms) // (tf_seconds * 1000)

            # Pass 1: gap fill (anchor to cache start)
            # NOT capped by budget — must bridge the full gap to avoid mid-series holes
            if gap_bars > 2:
                gap_target = gap_bars + 10
                logger.debug("Cache gap: %d bars before cache start for %s, backfilling", gap_bars, symbol)
                gap_rows = await _fetch_ohlcv_rows(
                    self.exchange, symbol, timeframe, since_ms, gap_target,
                    max_batch, sleep_s)
                # Keep all gap rows (overlap rows needed for keep="last" corrections).
                # Only count pre-cache rows toward budget to preserve tail budget.
                pre_cache_count = sum(1 for r in gap_rows if r[0] < first_cached_ts)
                all_rows.extend(gap_rows)
                budget -= pre_cache_count

            # Pass 2: tail fill (cache end to now)
            if budget > 0:
                tail_rows = await _fetch_ohlcv_rows(
                    self.exchange, symbol, timeframe, last_cached_ts + 1, budget,
                    max_batch, sleep_s)
                all_rows.extend(tail_rows)

            logger.debug("Cache: %d candles for %s", len(cached_df), symbol)

    if all_rows:
        new_df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
        logger.debug("Fetched %d new candles for %s", len(new_df), symbol)
    else:
        new_df = pd.DataFrame()

    df = pd.concat([full_cache, new_df], ignore_index=True) if not full_cache.empty or not new_df.empty else pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    # Detect and warn about mid-series gaps
    if len(df) > 1:
        _expected_delta = pd.Timedelta(seconds=tf_seconds)
        _gaps = df["timestamp"].diff().dropna()
        _n_gaps = int((_gaps > _expected_delta * 1.5).sum())
        if _n_gaps > 0:
            logger.warning("OHLCV cache for %s/%s has %d mid-series gap(s) after merge", symbol, timeframe, _n_gaps)
    if all_rows:
        await _save_cache_async(df, cache_file)

    # Filter to >= since_ms before tail(limit) — prevents pre-anchor cache rows drifting into result
    since_dt = pd.to_datetime(since_ms, unit="ms", utc=True)
    df = df[df["timestamp"] >= since_dt]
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
        df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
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
        df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
        if all_rows:
            await _save_cache_async(df, cache_file)
    return df


async def _fetch_taker_rows(exchange, symbol, timeframe, cur_since, max_rows,
                             sleep_s=0.12):
    """Fetch up to max_rows taker volume rows via fapiPublicGetKlines / aiohttp fallback.
    Returns list of [ts_ms, taker_buy_vol, total_vol] rows."""
    raw_symbol = symbol.replace("/", "").replace(":USDT", "")
    interval = timeframe
    max_per_page = 1500  # Binance klines max

    all_rows = []
    while len(all_rows) < max_rows:
        try:
            batch_limit = min(max_per_page, max_rows - len(all_rows))
            try:
                klines = await exchange.fapiPublicGetKlines({
                    "symbol": raw_symbol,
                    "interval": interval,
                    "startTime": cur_since,
                    "limit": batch_limit,
                })
            except Exception:
                import aiohttp
                url = "https://fapi.binance.com/fapi/v1/klines"
                params = {
                    "symbol": raw_symbol.upper(),
                    "interval": interval,
                    "startTime": str(cur_since),
                    "limit": str(batch_limit),
                }
                async with aiohttp.ClientSession() as session:
                    async with session.get(url, params=params,
                                           timeout=aiohttp.ClientTimeout(total=30)) as resp:
                        resp.raise_for_status()
                        klines = await resp.json()
                        if not isinstance(klines, list):
                            logger.warning("Taker volume: unexpected response type for %s: %s",
                                           symbol, type(klines))
                            break
                        if klines and len(klines[0]) < 10:
                            logger.warning("Taker volume: kline has %d cols (need 10) for %s",
                                           len(klines[0]), symbol)
                            break
        except Exception as e:
            logger.warning("Taker volume fetch failed for %s: %s", symbol, e)
            break

        if not klines:
            break

        before_len = len(all_rows)
        for k in klines:
            ts = int(k[0])
            if ts < cur_since:
                continue
            total_vol = float(k[5])
            taker_buy_vol = float(k[9])
            if all_rows and ts <= all_rows[-1][0]:
                continue
            all_rows.append([ts, taker_buy_vol, total_vol])

        if len(all_rows) == before_len:
            break  # no new rows — avoid infinite loop

        cur_since = all_rows[-1][0] + 1
        if len(all_rows) < max_rows:
            await asyncio.sleep(sleep_s)
    return all_rows


async def fetch_taker_volume(
        self, symbol: str, timeframe: str, limit: int = 5000,
        since_ms: Optional[int] = None, sleep_s: float = 0.12,
) -> pd.DataFrame:
    """Fetch taker buy volume from Binance futures klines (index 9)."""
    # Compute since_ms BEFORE CACHE_ONLY check (needed for filtering)
    _TF_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800,
                   "1h": 3600, "4h": 14400, "1d": 86400}
    exchange = getattr(self, "exchange", None)
    tf_seconds = (_TF_SECONDS.get(timeframe)
                  if exchange is None
                  else exchange.parse_timeframe(timeframe))
    if since_ms is None:
        now_ms = (int(pd.Timestamp.now("UTC").timestamp() * 1000)
                  if exchange is None else exchange.milliseconds())
        since_ms = now_ms - (limit * tf_seconds * 1000)

    cache_file = _cache_path(symbol, f"taker_vol_{timeframe}")
    cached_df = await _load_cache_async(cache_file)

    if self._cache_only:
        if not cached_df.empty:
            since_dt = pd.to_datetime(since_ms, unit="ms", utc=True)
            cached_df = cached_df[cached_df["timestamp"] >= since_dt]
        if len(cached_df) > limit:
            cached_df = cached_df.tail(limit).reset_index(drop=True)
        return cached_df if not cached_df.empty else pd.DataFrame(columns=["timestamp", "taker_buy_vol", "total_vol"])

    full_cache = cached_df          # preserve full cache for merge/save

    if not cached_df.empty:
        since_dt = pd.to_datetime(since_ms, unit="ms", utc=True)
        cached_df = cached_df[cached_df["timestamp"] >= since_dt]

    all_rows = []
    if not cached_df.empty:
        last_ts = int(cached_df["timestamp"].max().timestamp() * 1000)
        first_cached_ts = int(cached_df["timestamp"].min().timestamp() * 1000)
        gap_bars = (first_cached_ts - since_ms) // (tf_seconds * 1000)
        budget = max(0, limit - len(cached_df))

        # Pass 1: gap fill (anchor to cache start)
        # NOT capped by budget — must bridge the full gap
        if gap_bars > 2:
            gap_target = gap_bars + 10
            logger.debug("Taker vol cache gap: %d bars before cache start for %s, backfilling",
                         gap_bars, symbol)
            gap_rows = await _fetch_taker_rows(
                self.exchange, symbol, timeframe, since_ms, gap_target, sleep_s)
            # Keep all gap rows (overlap rows needed for keep="last" corrections).
            # Only count pre-cache rows toward budget to preserve tail budget.
            pre_cache_count = sum(1 for r in gap_rows if r[0] < first_cached_ts)
            all_rows.extend(gap_rows)
            budget -= pre_cache_count

        # Pass 2: tail fill (cache end to now)
        if budget > 0:
            tail_rows = await _fetch_taker_rows(
                self.exchange, symbol, timeframe, last_ts + 1, budget, sleep_s)
            all_rows.extend(tail_rows)

        logger.debug("Cache: %d taker vol records for %s (full cache: %d)",
                     len(cached_df), symbol, len(full_cache))
    else:
        # No cache: single pass from since_ms
        all_rows = await _fetch_taker_rows(
            self.exchange, symbol, timeframe, since_ms, limit, sleep_s)

    if all_rows:
        new_df = pd.DataFrame(all_rows, columns=["timestamp", "taker_buy_vol", "total_vol"])
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
        logger.debug("Fetched %d new taker vol records for %s", len(new_df), symbol)
    else:
        new_df = pd.DataFrame()

    df = pd.concat([full_cache, new_df], ignore_index=True) if not full_cache.empty or not new_df.empty else pd.DataFrame(columns=["timestamp", "taker_buy_vol", "total_vol"])
    if not df.empty:
        df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
        if all_rows:
            await _save_cache_async(df, cache_file)
    # Filter to >= since_ms before tail(limit) — prevents pre-anchor cache rows drifting into result
    if not df.empty:
        since_dt = pd.to_datetime(since_ms, unit="ms", utc=True)
        df = df[df["timestamp"] >= since_dt]
    if len(df) > limit:
        df = df.tail(limit).reset_index(drop=True)
    return df


async def fetch_liquidation_bars(self, symbol: str) -> pd.DataFrame:
    """Read pre-aggregated liquidation bars from cache (written by liq_collector.py)."""
    cache_file = _cache_path(symbol, "liq")
    return await _load_cache_async(cache_file)