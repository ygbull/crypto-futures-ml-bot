import os
import json
import inspect
import tempfile
import pytest
import pandas as pd

from utils import ensure_dir, symbol_to_filename, save_json, now_str
from data import AsyncExecutor


def test_symbol_to_filename_standard():
    assert symbol_to_filename("BTC/USDT") == "BTC_USDT"


def test_symbol_to_filename_futures():
    assert symbol_to_filename("BTC/USDT:USDT") == "BTC_USDT_USDT"


def test_ensure_dir_creates_nested(tmp_path):
    p = str(tmp_path / "a" / "b" / "c")
    ensure_dir(p)
    assert os.path.isdir(p)


def test_ensure_dir_idempotent(tmp_path):
    p = str(tmp_path / "x")
    ensure_dir(p)
    ensure_dir(p)  # should not raise
    assert os.path.isdir(p)


def test_save_json_roundtrip(tmp_path):
    path = str(tmp_path / "test.json")
    data = {"key": "value", "num": 42, "nested": [1, 2, 3]}
    save_json(path, data)
    with open(path) as f:
        loaded = json.load(f)
    assert loaded == data


def test_now_str_format():
    s = now_str()
    # Should match YYYY-MM-DD HH:MM:SS
    assert len(s) == 19
    assert s[4] == "-" and s[7] == "-" and s[10] == " "


# ── H5: Atomic cache writes ──

def test_save_cache_uses_atomic_write():
    """_save_cache must use tmp+rename pattern, not direct write."""
    import inspect
    from data import _save_cache
    source = inspect.getsource(_save_cache)
    assert "os.replace" in source or "os.rename" in source, \
        "_save_cache must use atomic write (tmp + os.replace)"


# ── BUG-004: Non-blocking cache I/O ──


@pytest.mark.asyncio
async def test_async_cache_wrappers_exist():
    """BUG-004a: Async wrappers must exist and be coroutine functions."""
    import asyncio
    from data import _load_cache_async, _save_cache_async

    assert asyncio.iscoroutinefunction(_load_cache_async), \
        "_load_cache_async must be a coroutine function"
    assert asyncio.iscoroutinefunction(_save_cache_async), \
        "_save_cache_async must be a coroutine function"

    # Behavioral: loading nonexistent path returns empty DataFrame
    import pandas as pd
    result = await _load_cache_async("/nonexistent/path.csv")
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 0


@pytest.mark.asyncio
async def test_async_cache_wrappers_roundtrip(tmp_path):
    """BUG-004b: Async wrappers produce identical results to sync versions."""
    import pandas as pd
    from data import _load_cache, _save_cache, _load_cache_async, _save_cache_async

    # Create test data via sync save
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=100, freq="15min", tz="UTC"),
        "close": range(100),
    })
    path = str(tmp_path / "test_cache.csv")
    _save_cache(df, path)

    # Async load must match sync load
    sync_df = _load_cache(path)
    async_df = await _load_cache_async(path)
    assert len(async_df) == len(sync_df)
    assert list(async_df.columns) == list(sync_df.columns)

    # Async save then sync load must roundtrip
    df2 = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=50, freq="1h", tz="UTC"),
        "close": range(50),
    })
    path2 = str(tmp_path / "test_cache2.csv")
    await _save_cache_async(df2, path2)
    loaded = _load_cache(path2)
    assert len(loaded) == 50


def test_all_async_methods_no_sync_cache_calls():
    """BUG-004c: All AsyncExecutor fetch methods must use async cache wrappers."""
    import inspect
    from data import AsyncExecutor

    # All methods that use caching
    cached_methods = [
        "fetch_ohlcv_full", "fetch_funding_rates", "fetch_open_interest",
        "fetch_taker_volume", "fetch_long_short_ratio", "fetch_liquidation_bars",
        "fetch_cross_exchange_ohlcv", "fetch_dvol", "fetch_macro_data",
        "fetch_fear_greed", "fetch_defi_tvl", "fetch_blockchain_info",
    ]

    for method_name in cached_methods:
        method = getattr(AsyncExecutor, method_name)
        src = inspect.getsource(method)
        # Must NOT contain raw sync calls (but allow in comments/strings)
        # Check for actual function call pattern: _load_cache( or _save_cache(
        # Exclude _load_cache_async( and _save_cache_async( matches
        import re
        sync_load = re.findall(r'(?<!_async)\(_load_cache\(', src) or \
                    [m for m in re.findall(r'_load_cache\(', src)
                     if '_load_cache_async(' not in src[max(0, src.index(m)-6):src.index(m)+len(m)]]
        # Simpler: just check that bare _load_cache( without async prefix doesn't exist
        assert "_load_cache(" not in src.replace("_load_cache_async(", ""), \
            f"{method_name} still uses sync _load_cache()"
        assert "_save_cache(" not in src.replace("_save_cache_async(", ""), \
            f"{method_name} still uses sync _save_cache()"


# ── Audit 2026-03-29: CACHE_ONLY fallback column name fix ──

@pytest.mark.asyncio
async def test_fetch_taker_volume_cache_only_empty_fallback_columns():
    """CACHE_ONLY empty-cache fallback must return columns matching pipeline."""
    from unittest.mock import patch, AsyncMock

    exec_ = AsyncExecutor.__new__(AsyncExecutor)
    exec_._cache_only = True

    with patch("data.market._load_cache_async", new_callable=AsyncMock,
               return_value=pd.DataFrame()):
        result = await exec_.fetch_taker_volume("TEST/USDT", "15m")

    assert list(result.columns) == ["timestamp", "taker_buy_vol", "total_vol"]


def test_fetch_taker_volume_no_wrong_column_name():
    """fetch_taker_volume must never reference the wrong column name 'taker_buy_volume'."""
    src = inspect.getsource(AsyncExecutor.fetch_taker_volume)
    assert "taker_buy_volume" not in src, \
        "Found 'taker_buy_volume' in fetch_taker_volume — should be 'taker_buy_vol'"