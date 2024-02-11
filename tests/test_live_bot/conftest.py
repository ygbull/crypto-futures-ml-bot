"""Shared mock setup and fixtures for test_live_bot/ package."""
import sys
import types

# Mock only deps not installed locally (ccxt, pandas_ta, numba, aiohttp, asyncpg)
# joblib/sklearn are available locally -- don't mock them
for mod_name in ["ccxt", "ccxt.pro", "ccxt.async_support", "asyncpg"]:
    sys.modules.setdefault(mod_name, types.ModuleType(mod_name))

# aiohttp needs a proper mock with ClientSession and ClientTimeout
if "aiohttp" not in sys.modules:
    _aiohttp = types.ModuleType("aiohttp")
    _aiohttp.ClientSession = type("ClientSession", (), {"closed": True})
    _aiohttp.ClientTimeout = lambda **kw: None
    sys.modules["aiohttp"] = _aiohttp