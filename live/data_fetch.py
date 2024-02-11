"""Live data fetching: safe wrappers and per-symbol data collection."""
import asyncio
import logging
import pandas as pd
from datetime import datetime, timezone

import config
from features import add_features

logger = logging.getLogger("bot.data")


async def _live_safe_fetch(coro, label, fallback=None, timeout=30):
    """Fetch with timeout and fallback. Matches prepare.py:_safe_fetch pattern."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except (asyncio.TimeoutError, Exception) as e:
        logger.warning("%s: %s, using fallback", label, e)
        return fallback if fallback is not None else pd.DataFrame()


async def fetch_symbol_data(symbol: str, exec_, btc_df: pd.DataFrame, macro_df: pd.DataFrame = None, btc_enriched: pd.DataFrame = None):
    """Fetch all data needed for feature computation (same as training)."""
    df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=config.LIVE_OHLCV_LIMIT)
    if df.empty or len(df) < config.LIVE_OHLCV_LIMIT // 2:
        return None

    # Data freshness circuit breaker
    last_ts = pd.Timestamp(df.iloc[-1]["timestamp"])
    staleness_s = (datetime.now(timezone.utc) - last_ts.to_pydatetime().replace(tzinfo=timezone.utc)).total_seconds()
    if staleness_s > config.BAR_MINUTES * 60 * 3:
        logger.warning("%s: OHLCV data is %.0f min stale, skipping", symbol, staleness_s / 60)
        return None

    # Concurrent data fetches with per-fetch timeout/fallback
    funding, oi, cross, taker_vol, ls_ratio, dvol, liq = await asyncio.gather(
        _live_safe_fetch(exec_.fetch_funding_rates(symbol, limit=200), f"{symbol} funding"),
        _live_safe_fetch(exec_.fetch_open_interest(symbol, timeframe="1h", limit=200), f"{symbol} OI"),
        _live_safe_fetch(exec_.fetch_cross_exchange_ohlcv(
            symbol, config.TIMEFRAME, limit=config.LIVE_OHLCV_LIMIT,
            exchanges=config.CROSS_EXCHANGES
        ), f"{symbol} cross", fallback={}),
        _live_safe_fetch(exec_.fetch_taker_volume(
            symbol, config.TIMEFRAME, limit=config.LIVE_OHLCV_LIMIT
        ), f"{symbol} taker_vol"),
        _live_safe_fetch(exec_.fetch_long_short_ratio(symbol, limit=200), f"{symbol} ls_ratio"),
        _live_safe_fetch(exec_.fetch_dvol(currency=symbol.split("/")[0], limit=500), f"{symbol} dvol"),
        _live_safe_fetch(exec_.fetch_liquidation_bars(symbol), f"{symbol} liq"),
    )

    htf_results = await asyncio.gather(*[
        _live_safe_fetch(
            exec_.fetch_ohlcv_full(symbol, tf, limit=config.LIVE_OHLCV_LIMIT),
            f"{symbol} HTF {tf}"
        )
        for tf in config.HTF_TIMEFRAMES
    ])
    # Filter out empty HTF results so features.py takes the else branch for missing TFs
    htf_dfs = {tf: df_htf for tf, df_htf in zip(config.HTF_TIMEFRAMES, htf_results)
               if df_htf is not None and not df_htf.empty}

    btc_input = btc_df if symbol != "BTC/USDT" else None
    btc_enr_input = btc_enriched if symbol != "BTC/USDT" else None
    df_feat, feature_cols = add_features(
        df, btc_df=btc_input, btc_enriched=btc_enr_input,
        funding_df=funding, oi_df=oi, cross_dfs=cross,
        taker_vol_df=taker_vol, ls_ratio_df=ls_ratio, htf_dfs=htf_dfs,
        dvol_df=dvol, macro_df=macro_df, liq_df=liq,
    )
    if df_feat.empty:
        return None

    return df_feat, feature_cols