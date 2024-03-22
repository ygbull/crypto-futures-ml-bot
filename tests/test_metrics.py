"""Tests for metrics.py — Prometheus metrics exposition."""
import threading
from unittest.mock import patch

import pytest
from prometheus_client import CollectorRegistry, generate_latest

import metrics


@pytest.fixture(autouse=True)
def clean_metrics():
    """Reset metrics module globals before/after each test for isolation."""
    metrics._reset_metrics()
    yield
    metrics._reset_metrics()


def _fresh_init():
    """Helper: create a fresh registry and init metrics on it."""
    reg = CollectorRegistry()
    metrics.init_metrics(registry=reg)
    return reg


# ── Graceful degradation ──────────────────────────────────────────

def test_no_op_without_init():
    """All helpers are silent no-ops when init_metrics has not been called."""
    metrics.update_equity(1000)
    metrics.update_drawdown(5.0)
    metrics.update_rolling_auc("global", "", 0.55)
    metrics.update_open_positions(3)
    metrics.record_trade("BTC/USDT", "L", "SL")
    metrics.record_entry_skip("auc_halt")
    metrics.record_exit_failure()
    metrics.observe_cycle_duration(10.0)
    metrics.observe_entry_latency(0.5)


def test_graceful_when_prom_missing():
    """init_metrics is a no-op when _HAS_PROM is False."""
    with patch.object(metrics, "_HAS_PROM", False):
        metrics.init_metrics()
        assert metrics.EQUITY is None


# ── Metric definitions ────────────────────────────────────────────

def test_metric_types():
    """All metrics have correct types after init."""
    from prometheus_client import Gauge, Counter, Histogram
    reg = _fresh_init()
    assert isinstance(metrics.EQUITY, Gauge)
    assert isinstance(metrics.DRAWDOWN, Gauge)
    assert isinstance(metrics.ROLLING_AUC, Gauge)
    assert isinstance(metrics.OPEN_POSITIONS, Gauge)
    assert isinstance(metrics.TRADES, Counter)
    assert isinstance(metrics.ENTRY_SKIPS, Counter)
    assert isinstance(metrics.EXIT_FAILURES, Counter)
    assert isinstance(metrics.CYCLE_DURATION, Histogram)
    assert isinstance(metrics.ENTRY_LATENCY, Histogram)


def test_gauge_labels():
    """ROLLING_AUC has correct label names."""
    reg = _fresh_init()
    # Setting a labelled gauge should work without error
    metrics.update_rolling_auc("global", "", 0.6)
    metrics.update_rolling_auc("per_symbol", "BTC/USDT", 0.55)
    val = reg.get_sample_value("bot_rolling_auc",
                               {"scope": "global", "symbol": ""})
    assert val == 0.6


def test_counter_labels():
    """TRADES and ENTRY_SKIPS have correct label names."""
    reg = _fresh_init()
    metrics.record_trade("ETH/USDT", "S", "TP")
    val = reg.get_sample_value("bot_trades_total",
                               {"symbol": "ETH/USDT", "direction": "S",
                                "exit_type": "TP"})
    assert val == 1.0

    metrics.record_entry_skip("max_concurrent")
    val = reg.get_sample_value("bot_entry_skips_total",
                               {"reason": "max_concurrent"})
    assert val == 1.0


# ── Helper functions ──────────────────────────────────────────────

def test_update_equity():
    reg = _fresh_init()
    metrics.update_equity(5000.0)
    assert reg.get_sample_value("bot_equity") == 5000.0
    metrics.update_equity(4800.0)
    assert reg.get_sample_value("bot_equity") == 4800.0


def test_update_drawdown():
    reg = _fresh_init()
    metrics.update_drawdown(3.5)
    assert reg.get_sample_value("bot_drawdown_pct") == 3.5


def test_update_open_positions():
    reg = _fresh_init()
    metrics.update_open_positions(2)
    assert reg.get_sample_value("bot_open_positions") == 2.0


def test_record_trade_increments():
    reg = _fresh_init()
    metrics.record_trade("BTC/USDT", "L", "SL")
    metrics.record_trade("BTC/USDT", "L", "SL")
    val = reg.get_sample_value("bot_trades_total",
                               {"symbol": "BTC/USDT", "direction": "L",
                                "exit_type": "SL"})
    assert val == 2.0


def test_record_entry_skip_increments():
    reg = _fresh_init()
    metrics.record_entry_skip("auc_halt")
    metrics.record_entry_skip("auc_halt")
    metrics.record_entry_skip("prob")
    assert reg.get_sample_value("bot_entry_skips_total",
                                {"reason": "auc_halt"}) == 2.0
    assert reg.get_sample_value("bot_entry_skips_total",
                                {"reason": "prob"}) == 1.0


def test_record_exit_failure_increments():
    reg = _fresh_init()
    metrics.record_exit_failure()
    metrics.record_exit_failure()
    assert reg.get_sample_value("bot_exit_failures_total") == 2.0


def test_observe_cycle_duration():
    reg = _fresh_init()
    metrics.observe_cycle_duration(15.0)
    # Histogram count should be 1
    assert reg.get_sample_value("bot_cycle_duration_seconds_count") == 1.0
    assert reg.get_sample_value("bot_cycle_duration_seconds_sum") == 15.0


def test_observe_entry_latency():
    reg = _fresh_init()
    metrics.observe_entry_latency(0.3)
    assert reg.get_sample_value("bot_entry_latency_seconds_count") == 1.0
    assert reg.get_sample_value("bot_entry_latency_seconds_sum") == 0.3


def test_rolling_auc_none_value():
    """update_rolling_auc with None value should be a no-op."""
    reg = _fresh_init()
    metrics.update_rolling_auc("global", "", None)
    # Not set → default 0.0 from Gauge, but labelled gauges start unset
    val = reg.get_sample_value("bot_rolling_auc",
                               {"scope": "global", "symbol": ""})
    assert val is None  # label combination not yet created


# ── Idempotency ───────────────────────────────────────────────────

def test_init_idempotent():
    """Calling init_metrics twice on same registry is a no-op."""
    reg = CollectorRegistry()
    metrics.init_metrics(registry=reg)
    eq1 = metrics.EQUITY
    metrics.init_metrics(registry=reg)  # should not raise or re-create
    assert metrics.EQUITY is eq1  # same object


# ── HTTP endpoint ─────────────────────────────────────────────────

@patch("metrics.init_metrics")
@patch("metrics.start_http_server")
def test_start_metrics_server(mock_http, mock_init):
    """start_metrics_server calls init_metrics + start_http_server."""
    metrics.start_metrics_server(port=9999)
    mock_init.assert_called_once()
    mock_http.assert_called_once_with(9999)


@patch("metrics.start_http_server", side_effect=OSError("port in use"))
@patch("metrics.init_metrics")
def test_start_metrics_server_failure(mock_init, mock_http):
    """start_metrics_server swallows exceptions."""
    metrics.start_metrics_server(port=9999)  # should not raise


def test_start_metrics_server_no_prom():
    """start_metrics_server is a no-op when _HAS_PROM is False."""
    with patch.object(metrics, "_HAS_PROM", False):
        metrics.start_metrics_server()  # should not raise


# ── Smoke test: exposition format ─────────────────────────────────

def test_generate_exposition_format():
    """Metrics serialise to valid Prometheus exposition text."""
    reg = _fresh_init()
    metrics.update_equity(1234.56)
    metrics.record_trade("BTC/USDT", "L", "TP")
    metrics.observe_cycle_duration(42.0)

    output = generate_latest(reg).decode("utf-8")
    assert "bot_equity 1234.56" in output
    assert "bot_trades_total" in output
    assert "bot_cycle_duration_seconds" in output


# ── Thread safety ─────────────────────────────────────────────────

def test_concurrent_updates():
    """Concurrent metric updates don't corrupt values."""
    reg = _fresh_init()

    def updater(n):
        for _ in range(100):
            metrics.update_equity(n)
            metrics.record_entry_skip("test")
            metrics.record_exit_failure()

    threads = [threading.Thread(target=updater, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Counter should have 400 total increments (4 threads × 100)
    assert reg.get_sample_value("bot_entry_skips_total",
                                {"reason": "test"}) == 400.0
    assert reg.get_sample_value("bot_exit_failures_total") == 400.0


# ── Import safety ─────────────────────────────────────────────────

def test_import_does_not_break_other_modules():
    """Importing metrics doesn't interfere with config or other modules."""
    import importlib
    importlib.reload(metrics)
    import config  # noqa: F401
    assert True


# ── _reset_metrics ────────────────────────────────────────────────

def test_reset_clears_globals():
    """_reset_metrics sets all globals to None."""
    reg = _fresh_init()
    assert metrics.EQUITY is not None
    metrics._reset_metrics()
    assert metrics.EQUITY is None
    assert metrics.TRADES is None
    assert metrics.CYCLE_DURATION is None
    # Helpers become no-ops again
    metrics.update_equity(999)  # should not raise