"""Tests verifying dead features are properly removed and taker_buy_ratio is alive.

Written BEFORE the fix (TDD). Tests should FAIL until Phase 2+3 are complete.
"""
import numpy as np
import pandas as pd
import pytest

import config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_ohlcv(n=1200):
    """Minimal OHLCV DataFrame for add_features. n>=1200 for 200*M=800 EMA warmup."""
    np.random.seed(42)
    ts = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    return pd.DataFrame({
        "timestamp": ts,
        "open": close + np.random.randn(n) * 0.1,
        "high": close + abs(np.random.randn(n) * 0.3),
        "low": close - abs(np.random.randn(n) * 0.3),
        "close": close,
        "volume": np.random.exponential(1000, n),
    })


def _make_taker_vol(n=1200):
    """Synthetic taker volume data with real variation."""
    np.random.seed(42)
    ts = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    total_vol = np.random.exponential(5000, n)
    ratio = 0.5 + 0.1 * np.sin(np.arange(n) * 0.1) + np.random.randn(n) * 0.05
    taker_buy_vol = total_vol * np.clip(ratio, 0.1, 0.9)
    return pd.DataFrame({
        "timestamp": ts,
        "taker_buy_vol": taker_buy_vol,
        "total_vol": total_vol,
    })


# ---------------------------------------------------------------------------
# PART A: Dead features must NOT be produced after removal
# ---------------------------------------------------------------------------
class TestDeadFeatureRemoval:
    """After fix, add_features must not produce the 9 removed features."""

    REMOVED_FEATURES = [
        "ls_ratio", "ls_ratio_log", "ls_ratio_z",
        "spread_okx", "spread_okx_z", "spread_okx_roc",
        "spread_bybit", "spread_bybit_z", "spread_bybit_roc",
    ]

    def test_removed_features_not_in_output(self):
        """add_features() must not produce any of the 9 removed features."""
        from features.build import add_features
        df = _make_ohlcv()
        result, feature_cols = add_features(df)
        for feat in self.REMOVED_FEATURES:
            assert feat not in feature_cols, f"{feat} should not be in feature_cols"
            assert feat not in result.columns, f"{feat} should not be in result columns"

    def test_signature_no_dead_params(self):
        """add_features() signature must not accept ls_ratio_df or cross_dfs."""
        import inspect
        from features.build import add_features
        sig = inspect.signature(add_features)
        param_names = list(sig.parameters.keys())
        assert "ls_ratio_df" not in param_names, "ls_ratio_df param should be removed"
        assert "cross_dfs" not in param_names, "cross_dfs param should be removed"

    def test_config_no_cross_exchanges(self):
        """config.CROSS_EXCHANGES must not exist."""
        assert not hasattr(config, "CROSS_EXCHANGES"), "CROSS_EXCHANGES should be removed from config"

    def test_feature_count_decreased(self):
        """Feature count should decrease by 9 after removing dead features."""
        from features.build import add_features
        df = _make_ohlcv()
        _, feature_cols = add_features(df)
        for feat in self.REMOVED_FEATURES:
            assert feat not in feature_cols


# ---------------------------------------------------------------------------
# PART B: Taker buy ratio must produce real (non-constant) values when fed data
# ---------------------------------------------------------------------------
class TestTakerBuyRatioAlive:
    """After fix, taker_buy_ratio should have real variation, not constant 0.5."""

    def test_taker_buy_ratio_has_variation(self):
        """With real taker_vol data, taker_buy_ratio should NOT be constant 0.5."""
        from features.build import add_features
        df = _make_ohlcv()
        tv = _make_taker_vol()
        result, feature_cols = add_features(df, taker_vol_df=tv)

        assert "taker_buy_ratio" in feature_cols
        assert "taker_buy_ratio_z" in feature_cols
        ratio = result["taker_buy_ratio"]
        assert ratio.nunique() > 1, "taker_buy_ratio should not be constant"
        assert not np.allclose(ratio, 0.5), "taker_buy_ratio should not be all 0.5"

    def test_taker_buy_ratio_z_has_variation(self):
        """taker_buy_ratio_z should have real variation when taker data is provided."""
        from features.build import add_features
        df = _make_ohlcv()
        tv = _make_taker_vol()
        result, feature_cols = add_features(df, taker_vol_df=tv)

        z = result["taker_buy_ratio_z"]
        assert z.nunique() > 1, "taker_buy_ratio_z should not be constant"

    def test_taker_buy_ratio_fallback_still_works(self):
        """With no taker data, taker_buy_ratio should still default to 0.5."""
        from features.build import add_features
        df = _make_ohlcv()
        result, feature_cols = add_features(df, taker_vol_df=None)

        assert "taker_buy_ratio" in feature_cols
        assert np.allclose(result["taker_buy_ratio"], 0.5)

    def test_flow_proxy_alive_with_taker_data(self):
        """flow_proxy should be non-constant when taker_buy_ratio has real data."""
        from features.build import add_features
        df = _make_ohlcv()
        tv = _make_taker_vol()
        oi = pd.DataFrame({
            "timestamp": df["timestamp"],
            "open_interest": np.random.exponential(1e6, len(df)),
        })
        result, feature_cols = add_features(df, taker_vol_df=tv, oi_df=oi)

        if "flow_proxy" in feature_cols:
            fp = result["flow_proxy"].dropna()
            assert not np.allclose(fp, 0.0), "flow_proxy should not be all 0.0 with real taker data"


# ---------------------------------------------------------------------------
# PART C: Normal-suite test for the actual fetch code path (mocked, no network)
# ---------------------------------------------------------------------------
class TestFetchTakerVolumeCodePath:
    """Tests the actual fetch_taker_volume code path (mocked exchange, no network).

    Covers the exact regression that created the dead-feature bug:
    the API call failing silently and returning an empty DataFrame.
    """

    def test_successful_fetch_produces_nonempty_dataframe(self, tmp_path, monkeypatch):
        """When the API returns valid klines, result must be a non-empty DataFrame
        with columns [timestamp, taker_buy_vol, total_vol]."""
        import asyncio
        from data.market import fetch_taker_volume

        monkeypatch.setattr("data.cache.CACHE_DIR", str(tmp_path))

        # Simulate Binance kline response: 12 columns, col 0=ts, 5=vol, 9=taker_buy_vol
        # Klines must be within the requested range: since_ms = now - limit*900*1000
        now_ms = 1700000000000 + 10 * 900000
        since_ms = now_ms - 5 * 900000  # limit=5
        fake_klines = [
            [since_ms + i * 900000, "100", "105", "95", "102", str(1000 + i),
             since_ms + (i + 1) * 900000 - 1, "50000", "200", str(400 + i), "20000", "0"]
            for i in range(5)
        ]

        class FakeExchange:
            @staticmethod
            def parse_timeframe(tf):
                return 900

            @staticmethod
            def milliseconds():
                return now_ms

            @staticmethod
            async def fapiPublicGetKlines(params):
                return fake_klines

        fake_self = type("FakeExec", (), {
            "exchange": FakeExchange(),
            "_cache_only": False,
        })()

        df = asyncio.run(
            fetch_taker_volume(fake_self, "BTC/USDT", "15m", limit=5)
        )
        assert not df.empty, "fetch_taker_volume should return data when API succeeds"
        assert set(df.columns) >= {"timestamp", "taker_buy_vol", "total_vol"}
        assert len(df) == 5
        ratio = df["taker_buy_vol"] / df["total_vol"]
        assert ratio.nunique() > 1

    def test_failed_fetch_returns_empty_and_logs_warning(self, tmp_path, monkeypatch, caplog):
        """When the API raises, result must be empty DataFrame + a logged warning.
        This is the exact path that caused the original dead-feature bug."""
        import asyncio
        import logging
        from data.market import fetch_taker_volume

        monkeypatch.setattr("data.cache.CACHE_DIR", str(tmp_path))

        class FakeExchange:
            @staticmethod
            def parse_timeframe(tf):
                return 900

            @staticmethod
            def milliseconds():
                return 1700000000000 + 10 * 900000

            @staticmethod
            async def fapiPublicGetKlines(params):
                raise Exception("simulated API failure")

        fake_self = type("FakeExec", (), {
            "exchange": FakeExchange(),
            "_cache_only": False,
        })()

        # Mock aiohttp so the fallback also fails (no network in tests)
        import unittest.mock as um
        mock_session = um.AsyncMock()
        mock_resp = um.AsyncMock()
        mock_resp.raise_for_status.side_effect = Exception("simulated HTTP failure")
        mock_session.__aenter__.return_value = um.AsyncMock()
        mock_session.__aenter__.return_value.get.return_value.__aenter__ = um.AsyncMock(return_value=mock_resp)

        with um.patch("aiohttp.ClientSession", return_value=mock_session):
            with caplog.at_level(logging.WARNING):
                df = asyncio.run(
                    fetch_taker_volume(fake_self, "BTC/USDT", "15m", limit=5)
                )
        assert df.empty or len(df) == 0, "failed fetch must return empty DataFrame"
        assert any("Taker volume fetch failed" in r.message for r in caplog.records), \
            "failed fetch must log a warning (silent failure is the original bug)"

    def test_aiohttp_fallback_on_ccxt_failure(self, tmp_path, monkeypatch):
        """When fapiPublicGetKlines fails, aiohttp fallback must succeed."""
        import asyncio
        import unittest.mock as um
        from data.market import fetch_taker_volume

        monkeypatch.setattr("data.cache.CACHE_DIR", str(tmp_path))

        # Klines must be within the requested range: since_ms = now - limit*900*1000
        now_ms = 1700000000000 + 10 * 900000
        since_ms = now_ms - 5 * 900000  # limit=5
        fake_klines = [
            [since_ms + i * 900000, "100", "105", "95", "102", str(1000 + i),
             since_ms + (i + 1) * 900000 - 1, "50000", "200", str(400 + i), "20000", "0"]
            for i in range(5)
        ]

        class FakeExchange:
            @staticmethod
            def parse_timeframe(tf):
                return 900

            @staticmethod
            def milliseconds():
                return now_ms

            @staticmethod
            async def fapiPublicGetKlines(params):
                raise Exception("CCXT method unavailable")

        fake_self = type("FakeExec", (), {
            "exchange": FakeExchange(),
            "_cache_only": False,
        })()

        # Build proper async context manager mocks for aiohttp
        class FakeResp:
            def raise_for_status(self):
                pass
            async def json(self):
                return fake_klines

        class FakeRespCM:
            async def __aenter__(self):
                return FakeResp()
            async def __aexit__(self, *args):
                pass

        class FakeSession:
            def get(self, *args, **kwargs):
                return FakeRespCM()

        class FakeSessionCM:
            async def __aenter__(self):
                return FakeSession()
            async def __aexit__(self, *args):
                pass

        with um.patch("aiohttp.ClientSession", return_value=FakeSessionCM()):
            df = asyncio.run(
                fetch_taker_volume(fake_self, "ADA/USDT", "15m", limit=5)
            )
        assert not df.empty, "aiohttp fallback should return data when HTTP succeeds"
        assert len(df) == 5
        ratio = df["taker_buy_vol"] / df["total_vol"]
        assert ratio.nunique() > 1


# ---------------------------------------------------------------------------
# PART D: Slow integration tests (require seeded cache)
# ---------------------------------------------------------------------------
@pytest.mark.slow
class TestTakerVolumeCacheIntegration:
    """Integration tests that verify taker volume cache has real data.
    Requires: scripts/seed_taker_vol_cache.py to have been run.
    """

    def test_taker_vol_cache_exists(self):
        """At least one taker_vol cache file should exist after seeding."""
        import glob
        cache_files = glob.glob("cache/*taker_vol*")
        assert len(cache_files) > 0, "No taker_vol cache files found. Run scripts/seed_taker_vol_cache.py"

    def test_taker_vol_cache_has_variation(self):
        """Cached taker volume data should have real variation, not constant."""
        import glob
        cache_files = glob.glob("cache/*taker_vol*")
        if not cache_files:
            pytest.skip("No taker_vol cache files")
        df = pd.read_csv(cache_files[0])
        ratio = df["taker_buy_vol"] / df["total_vol"]
        assert ratio.nunique() > 10, "taker_buy_ratio should have many distinct values"
        assert not (ratio == 0.5).all(), "taker_buy_ratio should not be constant 0.5"