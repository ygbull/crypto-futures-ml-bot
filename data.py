import ccxt.pro as ccxtpro
import ccxt.async_support as ccxt_async
import logging
import pandas as pd
import asyncio
import os
from typing import Optional, List, Dict

logger = logging.getLogger("data")

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
CACHE_ONLY = os.environ.get("CACHE_ONLY", "").lower() in ("1", "true", "yes")


def _cache_path(symbol: str, data_type: str) -> str:
    fname = symbol.replace("/", "_").replace(":", "_")
    return os.path.join(CACHE_DIR, f"{fname}_{data_type}.csv")


def _load_cache(path: str) -> pd.DataFrame:
    """Load a cached CSV with UTC-aware timestamps."""
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, parse_dates=["timestamp"])
        if not df.empty and df["timestamp"].dt.tz is None:
            df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
        return df
    except Exception:
        return pd.DataFrame()


def _save_cache(df: pd.DataFrame, path: str):
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp_path = path + ".tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


async def _load_cache_async(path: str) -> pd.DataFrame:
    """Non-blocking wrapper: runs _load_cache in a thread pool."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _load_cache, path)


async def _save_cache_async(df: pd.DataFrame, path: str):
    """Non-blocking wrapper: runs _save_cache in a thread pool."""
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _save_cache, df, path)


class AsyncExecutor:
    """
    CCXT Pro executor with caching.
    Supports: OHLCV, funding rates, open interest, taker volume,
    long/short ratio, cross-exchange prices.
    """

    def __init__(self, exchange_id: str, api_key: str = "", secret: str = "",
                 market_type: str = "spot", use_pro: bool = True):
        self._cache_only = CACHE_ONLY
        if CACHE_ONLY:
            self.exchange = None
            return
        if use_pro:
            exchange_cls = getattr(ccxtpro, exchange_id)
        else:
            exchange_cls = getattr(ccxt_async, exchange_id)
        self.exchange = exchange_cls({
            "apiKey": api_key,
            "secret": secret,
            "enableRateLimit": True,
            "timeout": 30000,  # 30s request timeout (ms)
            "options": {"defaultType": market_type},
        })

        # Persistent cross-exchange instances (avoid per-call create/destroy)
        self._cross_exchanges = {}
        try:
            import config as _cfg
            for exch_id in getattr(_cfg, "CROSS_EXCHANGES", []):
                try:
                    cls = getattr(ccxtpro, exch_id)
                    self._cross_exchanges[exch_id] = cls({"enableRateLimit": True})
                except Exception:
                    pass
        except ImportError:
            pass

    # ──────────────────────────────────────────────────────
    # OHLCV
    # ──────────────────────────────────────────────────────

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

    # ──────────────────────────────────────────────────────
    # FUNDING RATES
    # ──────────────────────────────────────────────────────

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

    # ──────────────────────────────────────────────────────
    # OPEN INTEREST
    # ──────────────────────────────────────────────────────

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

    # ──────────────────────────────────────────────────────
    # TAKER BUY VOLUME (from Binance raw klines)
    # ──────────────────────────────────────────────────────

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

    # ──────────────────────────────────────────────────────
    # LONG/SHORT RATIO
    # ──────────────────────────────────────────────────────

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

    # ──────────────────────────────────────────────────────
    # LIQUIDATION BARS (read from liq_collector.py cache)
    # ──────────────────────────────────────────────────────

    async def fetch_liquidation_bars(self, symbol: str) -> pd.DataFrame:
        """Read pre-aggregated liquidation bars from cache (written by liq_collector.py)."""
        cache_file = _cache_path(symbol, "liq")
        return await _load_cache_async(cache_file)

    # ──────────────────────────────────────────────────────
    # CROSS-EXCHANGE OHLCV
    # ──────────────────────────────────────────────────────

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

    # ──────────────────────────────────────────────────────
    # DERIBIT DVOL (crypto volatility index)
    # ──────────────────────────────────────────────────────

    async def fetch_dvol(
            self, currency: str = "BTC", resolution: int = 3600,
            limit: int = 5000, sleep_s: float = 0.3,
    ) -> pd.DataFrame:
        """Fetch DVOL (crypto VIX) from Deribit public API. No auth needed."""
        cache_file = os.path.join(CACHE_DIR, f"dvol_{currency.lower()}.csv")
        if self._cache_only:
            cached = await _load_cache_async(cache_file)
            return cached if not cached.empty else pd.DataFrame(columns=["timestamp", "dvol"])
        import aiohttp
        cached_df = await _load_cache_async(cache_file)

        now_ms = int(pd.Timestamp.utcnow().timestamp() * 1000)
        fetch_since = now_ms - (limit * resolution * 1000)

        if not cached_df.empty:
            last_ts = int(cached_df["timestamp"].max().timestamp() * 1000)
            fetch_since = last_ts + 1
            logger.debug("Cache: %d DVOL records", len(cached_df))

        all_rows = []
        cur_since = fetch_since
        base_url = "https://www.deribit.com/api/v2/public/get_volatility_index_data"

        async with aiohttp.ClientSession() as session:
            while cur_since < now_ms:
                chunk_end = min(cur_since + 30 * 24 * 3600 * 1000, now_ms)
                params = {
                    "currency": currency,
                    "resolution": str(resolution),
                    "start_timestamp": str(cur_since),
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
                    cur_since = chunk_end + 1
                    continue

                for c in candles:
                    ts = int(c[0])
                    dvol_close = float(c[4])
                    if all_rows and ts <= all_rows[-1][0]:
                        continue
                    all_rows.append([ts, dvol_close])

                cur_since = chunk_end + 1
                if cur_since < now_ms:
                    await asyncio.sleep(sleep_s)

        if all_rows:
            new_df = pd.DataFrame(all_rows, columns=["timestamp", "dvol"])
            new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
            logger.debug("Fetched %d new DVOL records", len(new_df))
        else:
            new_df = pd.DataFrame()

        df = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty or not new_df.empty else pd.DataFrame(columns=["timestamp", "dvol"])
        if not df.empty:
            df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            if all_rows:
                await _save_cache_async(df, cache_file)
        return df

    # ──────────────────────────────────────────────────────
    # MACRO DATA (VIX, DXY, yields via yfinance)
    # ──────────────────────────────────────────────────────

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

    # ──────────────────────────────────────────────────────
    # FREE ALTERNATIVE DATA SOURCES
    # ──────────────────────────────────────────────────────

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

    # ──────────────────────────────────────────────────────
    # UTILITY
    # ──────────────────────────────────────────────────────

    async def fetch_last_price(self, symbol: str) -> float:
        t = await self.exchange.fetch_ticker(symbol)
        return float(t["last"])

    async def fetch_balance_free(self, currency: str = "USDT") -> float:
        bal = await self.exchange.fetch_balance()
        return float(bal[currency]["free"])

    async def close(self):
        # Close persistent cross-exchange instances
        if hasattr(self, '_cross_exchanges'):
            for exch in self._cross_exchanges.values():
                try:
                    await exch.close()
                except Exception:
                    pass
            self._cross_exchanges.clear()
        if self.exchange:
            await self.exchange.close()