"""Prometheus metrics exposition for the trading bot.

Safe to import even without prometheus_client installed — all helpers become no-ops.
No auto-init on import; call init_metrics() or start_metrics_server() explicitly.
"""
import logging
import weakref

logger = logging.getLogger("bot.metrics")

try:
    from prometheus_client import (
        Gauge, Counter, Histogram, start_http_server, REGISTRY,
    )
    _HAS_PROM = True
except ImportError:
    _HAS_PROM = False

# Module-level metric references (set by init_metrics)
EQUITY = DRAWDOWN = ROLLING_AUC = OPEN_POSITIONS = None
TRADES = ENTRY_SKIPS = EXIT_FAILURES = None
CYCLE_DURATION = ENTRY_LATENCY = None

_initialized_registries = weakref.WeakSet()


def init_metrics(registry=None):
    """Create all metrics on the given registry. Idempotent per registry."""
    global EQUITY, DRAWDOWN, ROLLING_AUC, OPEN_POSITIONS
    global TRADES, ENTRY_SKIPS, EXIT_FAILURES, CYCLE_DURATION, ENTRY_LATENCY
    if not _HAS_PROM:
        return
    reg = registry or REGISTRY
    if reg in _initialized_registries:
        return
    _initialized_registries.add(reg)
    # Gauges
    EQUITY = Gauge("bot_equity", "Current equity USD", registry=reg)
    DRAWDOWN = Gauge("bot_drawdown_pct", "Current drawdown pct", registry=reg)
    ROLLING_AUC = Gauge("bot_rolling_auc", "Rolling AUC",
                        ["scope", "symbol"], registry=reg)
    OPEN_POSITIONS = Gauge("bot_open_positions", "Open positions count",
                           registry=reg)
    # Counters
    TRADES = Counter("bot_trades_total", "Total completed trades",
                     ["symbol", "direction", "exit_type"], registry=reg)
    ENTRY_SKIPS = Counter("bot_entry_skips_total", "Entry skip count",
                          ["reason"], registry=reg)
    EXIT_FAILURES = Counter("bot_exit_failures_total", "Exit failure count",
                            registry=reg)
    # Histograms
    CYCLE_DURATION = Histogram(
        "bot_cycle_duration_seconds", "Polling cycle duration",
        buckets=[1, 5, 10, 30, 60, 120, 300], registry=reg,
    )
    ENTRY_LATENCY = Histogram(
        "bot_entry_latency_seconds", "Entry order latency",
        buckets=[0.1, 0.5, 1, 2, 5, 10, 30], registry=reg,
    )


# ── Thin helpers (no-ops when not initialised) ──────────────────────

def update_equity(value):
    if EQUITY is not None:
        EQUITY.set(value)


def update_drawdown(value):
    if DRAWDOWN is not None:
        DRAWDOWN.set(value)


def update_rolling_auc(scope, symbol, value):
    if ROLLING_AUC is not None and value is not None:
        ROLLING_AUC.labels(scope=scope, symbol=symbol).set(value)


def update_open_positions(value):
    if OPEN_POSITIONS is not None:
        OPEN_POSITIONS.set(value)


def record_trade(symbol, direction, exit_type):
    if TRADES is not None:
        TRADES.labels(symbol=symbol, direction=direction,
                      exit_type=exit_type).inc()


def record_entry_skip(reason):
    if ENTRY_SKIPS is not None:
        ENTRY_SKIPS.labels(reason=reason).inc()


def record_exit_failure():
    if EXIT_FAILURES is not None:
        EXIT_FAILURES.inc()


def observe_cycle_duration(seconds):
    if CYCLE_DURATION is not None:
        CYCLE_DURATION.observe(seconds)


def observe_entry_latency(seconds):
    if ENTRY_LATENCY is not None:
        ENTRY_LATENCY.observe(seconds)


def start_metrics_server(port=9090):
    """Start Prometheus HTTP endpoint. Idempotent init + non-fatal on failure."""
    if not _HAS_PROM:
        logger.warning("prometheus_client not installed, metrics server disabled")
        return
    try:
        init_metrics()  # idempotent — no-op if already called
        start_http_server(port)
        logger.info("Prometheus metrics server started on port %d", port)
    except Exception as e:
        logger.warning("Failed to start metrics server: %s", e)


def _reset_metrics():
    """Test-only: clear module globals so next init_metrics() can re-bind.

    Does NOT clear _initialized_registries — Prometheus registries still own
    their collectors, and re-registering raises ValueError. Tests must always
    use fresh CollectorRegistry() instances.
    """
    global EQUITY, DRAWDOWN, ROLLING_AUC, OPEN_POSITIONS
    global TRADES, ENTRY_SKIPS, EXIT_FAILURES, CYCLE_DURATION, ENTRY_LATENCY
    EQUITY = DRAWDOWN = ROLLING_AUC = OPEN_POSITIONS = None
    TRADES = ENTRY_SKIPS = EXIT_FAILURES = None
    CYCLE_DURATION = ENTRY_LATENCY = None