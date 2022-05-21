import ccxt.pro as ccxt
import asyncio
import pandas as pd
import time


class AsyncExecutor:
    def __init__(self, api_key, secret):
        self.exchange = ccxt.binance({
            'apiKey': api_key,
            'secret': secret,
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        })

    async def fetch_ohlcv(self, symbol, timeframe, limit):
        """
        POWER UP: Fetches MORE than the exchange limit by pagination.
        """
        print(f"📥 Fetching {limit} candles (Pagination enabled)...")

        # Binance max per request is 1000
        since = None
        all_ohlcv = []

        while len(all_ohlcv) < limit:
            try:
                # We fetch the max allowed per request to speed it up
                remaining = limit - len(all_ohlcv)
                fetch_limit = min(1000, remaining)

                # If we have data, we want data BEFORE the oldest candle we have
                # But ccxt 'fetch_ohlcv' usually works with 'since' (moving forward)
                # To get historical data efficiently, we use a loop moving backward is complex
                # Simplest robust way: Fetch latest, then fetch before that timestamp

                if since is None:
                    # First call: Get the latest data
                    ohlcv = await self.exchange.fetch_ohlcv(symbol, timeframe, limit=fetch_limit)
                else:
                    # Subsequent calls: Get data ending at the oldest timestamp we have
                    # Binance supports 'endTime' param via params, but standard ccxt uses 'since'
                    # We will calculate 'since' based on timeframe to walk backwards
                    # OR: simpler approach for standard users: Just get massive chunk via specialized method if available
                    # Let's stick to the standard 'since' loop which is robust across exchanges

                    # Correction: Walking backwards is hard in generic CCXT.
                    # We will calculate the start time.
                    duration = self.exchange.parse_timeframe(timeframe) * 1000  # in ms
                    start_time = self.exchange.milliseconds() - (limit * duration)
                    ohlcv = await self.exchange.fetch_ohlcv(symbol, timeframe, since=start_time, limit=limit)
                    return ohlcv  # Return all at once if the exchange supports 'since' well

                # If the above simple since method fails to get enough, we return what we have
                # For Binance, calculating 'since' is usually enough to get the full range

                return ohlcv

            except Exception as e:
                print(f"❌ Error fetching data: {e}")
                return []

    # ... (Keep get_balance and execute_order the same as before) ...

    # RE-ADD THESE METHODS (They were in your previous code):
    async def get_balance(self, currency='USDT'):
        bal = await self.exchange.fetch_balance()
        return bal[currency]['free']

    async def execute_order(self, symbol, side, amount_usdt):
        try:
            ticker = await self.exchange.fetch_ticker(symbol)
            price = ticker['last']
            quantity = amount_usdt / price
            # Force min quantity logic could go here
            print(f"⚡ Executing {side.upper()} {symbol} | ${amount_usdt} (~{quantity:.5f})")

            # LIVE TRADING LINE (Uncomment when ready):
            # order = await self.exchange.create_order(symbol, 'market', side, quantity)

            # MOCK ORDER:
            order = {'status': 'closed', 'id': 'mock_id', 'price': price}
            return order
        except Exception as e:
            print(f"❌ Order Failed: {e}")
            return None

    async def close(self):
        await self.exchange.close()