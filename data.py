import ccxt.pro as ccxtpro
import logging
import pandas as pd
import asyncio
import os
from typing import Optional, List, Dict

logger = logging.getLogger("data")

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")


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
    df.to_csv(path, index=False)


class AsyncExecutor:
    """
    CCXT Pro executor with caching.
    Supports: OHLCV, funding rates, open interest, cross-exchange prices.
    """

    def __init__(self, exchange_id: str, api_key: str = "", secret: str = "",
                 market_type: str = "spot"):
        exchange_cls = getattr(ccxtpro, exchange_id)
        self.exchange = exchange_cls({
            "apiKey": api_key,
            "secret": secret,
            "enableRateLimit": True,
            "options": {"defaultType": market_type},
        })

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

        tf_seconds = self.exchange.parse_timeframe(timeframe)
        if since_ms is None:
            since_ms = self.exchange.milliseconds() - (limit * tf_seconds * 1000)

        cache_file = _cache_path(symbol, timeframe)
        cached_df = _load_cache(cache_file)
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

        if remaining_needed > 0:
            cur_since = fetch_since
            while len(all_rows) < remaining_needed:
                batch = min(max_batch, remaining_needed - len(all_rows))
                rows = await self.exchange.fetch_ohlcv(symbol, timeframe, since=cur_since, limit=batch)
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
        _save_cache(df, cache_file)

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
        cached_df = _load_cache(cache_file)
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
            _save_cache(df, cache_file)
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
        cached_df = _load_cache(cache_file)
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
            _save_cache(df, cache_file)
        return df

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

        results = {}
        for exch_id in exchanges:
            cache_file = _cache_path(symbol, f"{timeframe}_{exch_id}")
            cached_df = _load_cache(cache_file)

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

            try:
                exch_cls = getattr(ccxtpro, exch_id)
                exch = exch_cls({"enableRateLimit": True})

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

                await exch.close()

                if all_rows:
                    new_df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
                    new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms", utc=True)
                    logger.debug("%s: fetched %d candles for %s", exch_id, len(new_df), symbol)
                else:
                    new_df = pd.DataFrame()

                df = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty or not new_df.empty else pd.DataFrame()
                if not df.empty:
                    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
                    _save_cache(df, cache_file)
                    if len(df) > limit:
                        df = df.tail(limit).reset_index(drop=True)
                results[exch_id] = df

            except Exception as e:
                logger.warning("%s fetch failed for %s: %s", exch_id, symbol, e)
                results[exch_id] = pd.DataFrame()

        return results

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
        await self.exchange.close()