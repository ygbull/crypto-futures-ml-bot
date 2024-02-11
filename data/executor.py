import ccxt.pro as ccxtpro
import ccxt.async_support as ccxt_async
import logging

from data import market
from data import external
from data.cache import CACHE_ONLY

logger = logging.getLogger("data")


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

    # Attach market data methods
    fetch_ohlcv_full = market.fetch_ohlcv_full
    fetch_funding_rates = market.fetch_funding_rates
    fetch_open_interest = market.fetch_open_interest
    fetch_taker_volume = market.fetch_taker_volume
    fetch_long_short_ratio = market.fetch_long_short_ratio
    fetch_liquidation_bars = market.fetch_liquidation_bars

    # Attach external data methods
    fetch_cross_exchange_ohlcv = external.fetch_cross_exchange_ohlcv
    fetch_dvol = external.fetch_dvol
    fetch_macro_data = external.fetch_macro_data
    fetch_fear_greed = external.fetch_fear_greed
    fetch_defi_tvl = external.fetch_defi_tvl
    fetch_blockchain_info = external.fetch_blockchain_info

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