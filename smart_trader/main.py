import asyncio
import pandas as pd
import numpy as np
import config
from execution import AsyncExecutor
from strategy import MLStrategy
import csv
import os
from datetime import datetime, timedelta

# --- LOGGING SETUP ---
LOG_FILE = "trading_log.csv"


def log_to_csv(data):
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(
                ['Timestamp', 'Symbol', 'Price', 'Signal', 'Confidence', 'Reason', 'ATR', 'Stop_Loss', 'Paper_Balance'])
        writer.writerow(data)


# --- GLOBAL STATE ---
positions = {}
paper_wallet = {
    'USDT': 1000.0,
    **{sym.split('/')[0]: 0.0 for sym in config.SYMBOLS}
}

strategies = {}
brain_timestamps = {}
RETRAIN_HOURS = 24

executor = None


async def process_coin(symbol):
    # 1. Initialize State (Fixed: added 'atr' default)
    if symbol not in positions:
        positions[symbol] = {
            'active': False,
            'entry_price': 0.0,
            'highest_price': 0.0,
            'stop_loss': 0.0,
            'atr': 0.0
        }

    if symbol not in strategies:
        strategies[symbol] = MLStrategy()
        brain_timestamps[symbol] = None

    pos = positions[symbol]
    strategy = strategies[symbol]

    # 2. Retrain Logic
    should_retrain = False
    if brain_timestamps[symbol] is None:
        should_retrain = True
    elif not pos['active']:
        brain_age = datetime.now() - brain_timestamps[symbol]
        if brain_age > timedelta(hours=RETRAIN_HOURS):
            print(f"🧠 {symbol} Brain is {brain_age.total_seconds() / 3600:.1f}h old. Refreshing...")
            should_retrain = True

    if should_retrain:
        strategy.is_trained = False

    # 3. Data Fetching
    target_limit = config.TRAINING_DATA_LIMIT if not strategy.is_trained else 1000

    try:
        tf_seconds = executor.exchange.parse_timeframe(config.TIMEFRAME)
        timeframe_ms = tf_seconds * 1000

        start_time = executor.exchange.milliseconds() - (target_limit * timeframe_ms)

        all_candles = []
        current_since = start_time

        while len(all_candles) < target_limit:
            remaining = target_limit - len(all_candles)
            fetch_batch = min(1000, remaining)

            new_batch = await executor.exchange.fetch_ohlcv(symbol, config.TIMEFRAME, since=current_since,
                                                            limit=fetch_batch)
            if not new_batch: break

            if all_candles:
                last_ts = all_candles[-1][0]
                new_batch = [c for c in new_batch if c[0] > last_ts]
                if not new_batch: break

            all_candles += new_batch
            current_since = all_candles[-1][0] + 1
            if len(all_candles) < target_limit: await asyncio.sleep(0.1)

    except Exception as e:
        print(f"⚠️ Network Error on {symbol}: {e}")
        return

    # 4. DataFrame Safety
    df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    if df.empty:
        print(f"⚠️ {symbol}: DataFrame is empty. Skipping.")
        return

    df.drop_duplicates(subset=['timestamp'], inplace=True)
    df.sort_values('timestamp', inplace=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

    if len(df) < 250:
        print(f"⚠️ {symbol}: Not enough data ({len(df)}). Skipping.")
        return

    # 5. Analysis
    decision = strategy.get_signal(df, config.ML_CONFIDENCE_THRESHOLD)

    if should_retrain and strategy.is_trained:
        brain_timestamps[symbol] = datetime.now()

    current_price = df.iloc[-1]['close']
    atr = decision['atr']
    prob = decision.get('prob', 0.0)

    # 6. Logging
    current_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if pos['active']:
        print(f"🟢 {symbol}: {current_price:.8f} | {decision['signal']} ({prob:.2f}) | {decision['reason']}")
    elif decision['signal'] == 'BUY':
        print(f"🚀 {symbol}: {current_price:.8f} | {decision['signal']} ({prob:.2f}) | {decision['reason']}")

    log_to_csv([
        current_time_str, symbol, f"{current_price:.8f}", decision['signal'],
        f"{prob:.2f}", decision['reason'], f"{atr:.8f}",
        f"{pos['stop_loss']:.8f}", f"{paper_wallet['USDT']:.2f}"
    ])

    # 7. EXECUTION
    coin_name = symbol.split('/')[0]

    # BUY
    if not pos['active']:
        if decision['signal'] == 'BUY':
            # Check ATR validity
            if not pd.notna(atr) or not np.isfinite(atr) or atr <= 0:
                print(f"⚠️ {symbol} Buy Signal Ignored: Invalid ATR ({atr})")
                return

            trade_amount = paper_wallet['USDT'] * 0.20

            if trade_amount > 10.0:
                effective_usdt = trade_amount * (1 - config.COMMISSION_RATE)
                paper_wallet[coin_name] = effective_usdt / current_price
                paper_wallet['USDT'] -= trade_amount

                pos['active'] = True
                pos['entry_price'] = current_price
                pos['highest_price'] = current_price

                # STORE ATR for consistency
                pos['atr'] = atr
                pos['stop_loss'] = current_price - (2.0 * atr)

                print(f"✅ {symbol} BUY! Price: {current_price:.8f} | Stop: {pos['stop_loss']:.8f}")

    # MANAGE
    else:
        # Robust ATR Retrieval
        # 1. Try to get the stored ATR from entry
        trade_atr = pos.get('atr', 0.0)

        # 2. If stored ATR is broken/missing, try to use the live ATR from this candle
        if (not trade_atr or trade_atr <= 0) and (pd.notna(atr) and np.isfinite(atr) and atr > 0):
            trade_atr = atr

        # 3. Only update Stop Loss if we have a valid ATR (Hard Gate)
        if trade_atr > 0:
            if current_price > pos['highest_price']:
                pos['highest_price'] = current_price
                new_stop = current_price - (2.0 * trade_atr)
                if new_stop > pos['stop_loss']:
                    pos['stop_loss'] = new_stop
                    print(f"   📈 {symbol} Stop Moved UP: {new_stop:.8f}")
        else:
            # This handles the rare "Double Failure" where both Entry ATR and Live ATR are bad.
            # We do nothing (keep old stop), which is the safest action.
            pass

        # Stop Loss Execute
        if current_price < pos['stop_loss']:
            print(f"🛑 {symbol} Stop Hit at {current_price:.8f}")
            # Subtract fee from the revenue
            gross_revenue = paper_wallet[coin_name] * current_price
            net_revenue = gross_revenue * (1 - config.COMMISSION_RATE)
            paper_wallet['USDT'] += net_revenue
            paper_wallet[coin_name] = 0.0

            pos['active'] = False
            pos['highest_price'] = 0.0
            pos['atr'] = 0.0
            print(f"   💰 Balance: ${paper_wallet['USDT']:.2f}")


async def run_bot():
    print(f"🚀 Starting Multi-Coin Bot... Scanning: {config.SYMBOLS}")
    print(f"🛡️  Mode: Production Ready (Final Polish)")

    global executor
    executor = AsyncExecutor(config.API_KEY, config.API_SECRET)

    try:
        while True:
            print(f"--- ⏳ Scanning {len(config.SYMBOLS)} Coins ({datetime.now().strftime('%H:%M:%S')}) ---")
            for sym in config.SYMBOLS:
                await process_coin(sym)
                await asyncio.sleep(0.5)

            await asyncio.sleep(60)

    except KeyboardInterrupt:
        print("\n🛑 Stopping...")
    finally:
        await executor.close()


if __name__ == "__main__":
    asyncio.run(run_bot())