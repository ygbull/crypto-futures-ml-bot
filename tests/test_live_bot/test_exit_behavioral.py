"""Behavioral tests for execute_exit() — DRY_RUN path and edge cases (live/orders.py)."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

import config
import live_bot


# ── DRY_RUN path ────────────────────────────────────────


@pytest.mark.asyncio
async def test_dry_run_returns_ticker_last():
    """DRY_RUN=True → returns {"price": ticker["last"]}, no "filled" key."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_ticker = AsyncMock(return_value={"last": 50500.0})
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig = config.DRY_RUN
    config.DRY_RUN = True
    try:
        result = await live_bot.execute_exit("BTC/USDT", 1, 0.01, mock_exec)
    finally:
        config.DRY_RUN = orig

    assert result is not None
    assert result["price"] == 50500.0
    assert "filled" not in result, "DRY_RUN exit should not include 'filled' key"


@pytest.mark.asyncio
async def test_dry_run_no_create_order():
    """DRY_RUN=True → create_order is never called."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_ticker = AsyncMock(return_value={"last": 50000.0})
    mock_exchange.create_order = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig = config.DRY_RUN
    config.DRY_RUN = True
    try:
        await live_bot.execute_exit("BTC/USDT", 1, 0.01, mock_exec)
    finally:
        config.DRY_RUN = orig

    mock_exchange.create_order.assert_not_called()


# ── Error handling ──────────────────────────────────────


@pytest.mark.asyncio
async def test_market_order_exception_returns_none():
    """create_order raises Exception → returns None, notify called with error."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(side_effect=Exception("exchange down"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.orders.notify", new_callable=AsyncMock) as mock_notify:
            result = await live_bot.execute_exit("BTC/USDT", 1, 0.01, mock_exec)
    finally:
        config.DRY_RUN = orig

    assert result is None
    mock_notify.assert_called_once()
    assert "ERROR" in str(mock_notify.call_args) or "Exit failed" in str(mock_notify.call_args)


@pytest.mark.asyncio
async def test_zero_fill_price_returns_none_when_recovery_fails():
    """Fill price of 0 with all recovery paths failing -> returns None."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={
        "id": "order123", "average": 0, "price": 0, "filled": 0.01,
    })
    mock_exchange.fetch_order = AsyncMock(side_effect=Exception("unavailable"))
    mock_exchange.fetch_ticker = AsyncMock(side_effect=Exception("unavailable"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.orders.notify", new_callable=AsyncMock):
            result = await live_bot.execute_exit("BTC/USDT", 1, 0.01, mock_exec)
    finally:
        config.DRY_RUN = orig

    assert result is None, "Zero fill price with failed recovery should return None"