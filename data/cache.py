import logging
import pandas as pd
import asyncio
import os

logger = logging.getLogger("data")

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cache")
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