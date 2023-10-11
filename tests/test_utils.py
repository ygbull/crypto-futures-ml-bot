import os
import json
import tempfile
import pytest

from utils import ensure_dir, symbol_to_filename, save_json, now_str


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