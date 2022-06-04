import ccxt.pro as ccxtpro
import pandas as pd
import asyncio
from typing import Optional, List


class AsyncExecutor:
    """
    CCXT Pro executor (async). Training/backtest can also use this to pull data.
    """

    def __init__(self, exchange_id: str, api_key: str = "", secret: str = "", market_type: str = "spot"):
        exchange_cls = getattr(ccxtpro, exchange_id)
        self.exchange = exchange_cls({
            "apiKey": api_key,
            "secret": secret,
            "enableRateLimit": True,
            "options": {"defaultType": market_type},
        })

    async def fetch_ohlcv_full(
            self,
            symbol: str,
            timeframe: str,
            limit: int,
            since_ms: Optional[int] = None,
            max_batch: int = 1000,
            sleep_s: float = 0.12,
    ) -> pd.DataFrame:
        """
        Fetch up to `limit` candles using forward pagination from `since_ms`.
        - No timing: returns only what exchange provides up to now.
        """
        if limit <= 0:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        if since_ms is None:
            tf_seconds = self.exchange.parse_timeframe(timeframe)
            since_ms = self.exchange.milliseconds() - (limit * tf_seconds * 1000)

        all_rows: List[list] = []
        cur_since = since_ms

        while len(all_rows) < limit:
            remaining = limit - len(all_rows)
            batch = min(max_batch, remaining)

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

            if len(all_rows) < limit:
                await asyncio.sleep(sleep_s)

        df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        if df.empty:
            return df

        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.reset_index(drop=True)
        return df

    async def fetch_last_price(self, symbol: str) -> float:
        t = await self.exchange.fetch_ticker(symbol)
        return float(t["last"])

    async def fetch_balance_free(self, currency: str = "USDT") -> float:
        bal = await self.exchange.fetch_balance()
        return float(bal[currency]["free"])

    async def close(self):
        await self.exchange.close()