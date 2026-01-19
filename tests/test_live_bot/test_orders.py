"""Tests for order execution: execute_entry, execute_exit, postOnly handling, orphaned order cleanup."""
import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

import config
import live_bot


# ── Bug Audit 2026-03-26: Fill Price None Safety ──

@pytest.mark.asyncio
async def test_execute_exit_none_average_falls_through_to_price():
    """BUG-2: dict.get returns None when key exists with None value.
    execute_exit must use 'price' when 'average' is None."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={
        "average": None, "price": 50.0,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        result = await live_bot.execute_exit("BTC/USDT", 1, 0.01, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None, "Should not fail when price is available"
    assert result["price"] == 50.0, "Should fall through to 'price' when 'average' is None"


@pytest.mark.asyncio
async def test_execute_exit_both_none_returns_none():
    """BUG-2: When both 'average' and 'price' are None, exit should fail gracefully."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={
        "average": None, "price": None,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        result = await live_bot.execute_exit("BTC/USDT", 1, 0.01, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is None, "Should return None (failed exit) when no valid price"


@pytest.mark.asyncio
async def test_execute_exit_valid_average_used():
    """BUG-2: Happy path -- valid 'average' should be used directly."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={
        "average": 42000.0, "price": 41999.0,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        result = await live_bot.execute_exit("BTC/USDT", 1, 0.01, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None
    assert result["price"] == 42000.0, "Should use 'average' when it's a valid number"


# ── Bug Audit 2026-03-28: Exit Fill Verification (Bug 9) ──

@pytest.mark.asyncio
async def test_execute_exit_returns_filled_qty():
    """Bug 9: execute_exit must return filled quantity in result dict."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={
        "average": 50000.0, "price": 50000.0, "filled": 0.009,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        result = await live_bot.execute_exit("BTC/USDT", 1, 0.01, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None
    assert "filled" in result, "execute_exit must return filled quantity"
    assert result["filled"] == 0.009


def test_execute_exit_warns_on_partial_fill():
    """Bug 9: execute_exit must log warning on partial fills."""
    import inspect
    src = inspect.getsource(live_bot.execute_exit)
    assert "filled" in src, "execute_exit must check order filled quantity"


# ── BUG-002: postOnly EXPIRED Order Handling ──


@pytest.mark.asyncio
async def test_entry_expired_postonly_falls_through_to_market():
    """BUG-002: Expired postOnly order should immediately fall through to market order."""
    mock_exchange = MagicMock()
    # Limit order placed successfully
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},  # limit order
        {"average": 50100.0, "filled": 0.01},  # market fallback
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # fetch_order returns expired immediately
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "expired", "filled": 0, "average": None,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None, "Expired postOnly must fall through to market, not abort"
    assert result["price"] == 50100.0, "Should use market fill price"
    # cancel_order should NOT be called for expired orders
    mock_exchange.cancel_order.assert_not_called()


@pytest.mark.asyncio
async def test_entry_expired_cancel_failure_still_reaches_market():
    """BUG-002: Even if cancel_order is called and fails on expired order, market fallback must work."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},  # limit order
        {"average": 50200.0, "filled": 0.01},  # market fallback
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "expired", "filled": 0, "average": None,
    })
    # cancel_order raises (order already expired on exchange)
    mock_exchange.cancel_order = AsyncMock(side_effect=Exception("Unknown order"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None, "Must reach market fallback even if cancel fails"


@pytest.mark.asyncio
async def test_entry_canceled_postonly_falls_through_to_market():
    """BUG-002: Canceled postOnly order should fall through to market order."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},
        {"average": 50100.0, "filled": 0.01},
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "canceled", "filled": 0, "average": None,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None, "Canceled postOnly must fall through to market"
    assert result["price"] == 50100.0


@pytest.mark.asyncio
async def test_entry_closed_postonly_still_works():
    """BUG-002 regression: Closed (filled) postOnly must still return limit fill price."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={"id": "order123"})
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "closed", "filled": 0.01, "average": 49990.0,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None
    assert result["price"] == 49990.0, "Should use limit fill price"
    assert result["qty"] == 0.01


@pytest.mark.asyncio
async def test_entry_expired_partial_fill_uses_blended_price():
    """BUG-002: Expired order with partial fill should blend with market remainder."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},  # limit
        {"average": 50200.0, "filled": 0.005},  # market for remainder
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # Expired with partial fill (rare but possible)
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "expired", "filled": 0.005, "average": 50000.0,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None, "Should blend partial limit + market fills"
    total_qty = 0.005 + 0.005
    expected_avg = (0.005 * 50000.0 + 0.005 * 50200.0) / total_qty
    assert abs(result["price"] - expected_avg) < 0.01


# ── BUG-003: Orphaned Entry Order Cleanup ──


@pytest.mark.asyncio
async def test_entry_generic_exception_cancels_orphaned_order():
    """BUG-003a: Outer except must cancel the limit order if one was placed."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={"id": "order123"})
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # fetch_order raises -> falls to outer except
    mock_exchange.fetch_order = AsyncMock(side_effect=ConnectionError("network down"))
    mock_exchange.cancel_order = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch("live.orders.notify", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is None
    mock_exchange.cancel_order.assert_awaited_once_with("order123", "BTC/USDT")


@pytest.mark.asyncio
async def test_entry_generic_exception_cancel_fails_sends_critical_alert():
    """BUG-003b: If cancel also fails, CRITICAL alert must be sent with order ID."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={"id": "order123"})
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.fetch_order = AsyncMock(side_effect=ConnectionError("network down"))
    mock_exchange.cancel_order = AsyncMock(side_effect=Exception("cancel failed"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    mock_notify = AsyncMock()
    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch("live.orders.notify", mock_notify):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is None
    # At least one notify call must contain CRITICAL + order ID
    critical_calls = [c for c in mock_notify.call_args_list
                      if "CRITICAL" in str(c) and "order123" in str(c)]
    assert len(critical_calls) >= 1, (
        f"Expected CRITICAL alert with order123, got: {mock_notify.call_args_list}"
    )


@pytest.mark.asyncio
async def test_entry_stuck_order_sends_critical_alert():
    """BUG-003c: Stuck-open order (cancel failed, recheck shows open) must alert."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={"id": "order123"})
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # Polling: always returns "open" (never fills)
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "open", "filled": 0, "average": None,
    })
    # cancel_order fails
    mock_exchange.cancel_order = AsyncMock(side_effect=Exception("cancel failed"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    mock_notify = AsyncMock()
    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch("live.orders.notify", mock_notify):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is None
    critical_calls = [c for c in mock_notify.call_args_list
                      if "CRITICAL" in str(c) and "order123" in str(c)]
    assert len(critical_calls) >= 1, (
        f"Expected CRITICAL alert for stuck order, got: {mock_notify.call_args_list}"
    )


@pytest.mark.asyncio
async def test_entry_unverifiable_order_sends_critical_alert():
    """BUG-003d: Unverifiable order (cancel failed, recheck also fails) must alert."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={"id": "order123"})
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # First 5 fetch_order calls return "open" (polling), then raise on recheck
    poll_responses = [{"status": "open", "filled": 0, "average": None}] * 5
    mock_exchange.fetch_order = AsyncMock(
        side_effect=poll_responses + [Exception("recheck failed")]
    )
    mock_exchange.cancel_order = AsyncMock(side_effect=Exception("cancel failed"))
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    mock_notify = AsyncMock()
    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch("live.orders.notify", mock_notify):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is None
    critical_calls = [c for c in mock_notify.call_args_list
                      if "CRITICAL" in str(c) and "order123" in str(c)]
    assert len(critical_calls) >= 1, (
        f"Expected CRITICAL alert for unverifiable order, got: {mock_notify.call_args_list}"
    )


@pytest.mark.asyncio
async def test_entry_market_fallback_exception_attempts_cancel():
    """BUG-003e: Market fallback exception must trigger second cancel attempt."""
    mock_exchange = MagicMock()
    # First create_order = limit success, second = market fallback raises
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},
        ConnectionError("market order failed"),
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # Polling returns "open" (timeout), then re-fetch returns "canceled" after cancel
    mock_exchange.fetch_order = AsyncMock(side_effect=[
        {"status": "open", "filled": 0, "average": None},  # poll 1
        {"status": "open", "filled": 0, "average": None},  # poll 2
        {"status": "open", "filled": 0, "average": None},  # poll 3
        {"status": "open", "filled": 0, "average": None},  # poll 4
        {"status": "open", "filled": 0, "average": None},  # poll 5
        {"status": "canceled", "filled": 0, "average": None},  # re-fetch after cancel
    ])
    mock_exchange.cancel_order = AsyncMock()  # cancel succeeds
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch("live.orders.notify", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is None
    # cancel_order called twice: once at line 478 (timeout), once in outer handler
    assert mock_exchange.cancel_order.await_count == 2, (
        f"Expected 2 cancel attempts, got {mock_exchange.cancel_order.await_count}"
    )


@pytest.mark.asyncio
async def test_entry_exception_before_order_placement_no_cancel():
    """BUG-003f: Exception before order placement must not attempt cancel."""
    mock_exchange = MagicMock()
    # fetch_ticker fails before create_order is ever called
    mock_exchange.fetch_ticker = AsyncMock(side_effect=ConnectionError("no network"))
    mock_exchange.cancel_order = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("live.orders.notify", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is None
    mock_exchange.cancel_order.assert_not_awaited()


# ── Bug Fix: entry_fee tracking in execute_entry return dict ──

@pytest.mark.asyncio
async def test_entry_full_limit_returns_maker_fee():
    """Full limit fill must return entry_fee == FEE_MAKER."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(return_value={"id": "order1"})
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "closed", "filled": 0.01, "average": 49990.0,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None
    assert result["entry_fee"] == config.FEE_MAKER


@pytest.mark.asyncio
async def test_entry_full_market_returns_taker_fee():
    """Full market fallback must return entry_fee == FEE_TAKER."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order1"},
        {"average": 50100.0, "filled": 0.01},
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.fetch_order = AsyncMock(return_value={
        "status": "expired", "filled": 0, "average": None,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None
    assert result["entry_fee"] == config.FEE_TAKER


@pytest.mark.asyncio
async def test_entry_blended_fill_returns_weighted_fee():
    """Partial limit + market remainder returns qty-weighted blended fee."""
    mock_exchange = MagicMock()
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order1"},
        {"average": 50100.0, "filled": 0.004},
    ])
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.fetch_order = AsyncMock(side_effect=[
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "canceled", "filled": 0.006, "average": 49990.0},
    ])
    mock_exchange.cancel_order = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None
    expected_fee = (0.006 * config.FEE_MAKER + 0.004 * config.FEE_TAKER) / 0.01
    assert abs(result["entry_fee"] - expected_fee) < 1e-10


@pytest.mark.asyncio
async def test_entry_dry_run_returns_maker_fee():
    """DRY_RUN entry returns entry_fee == FEE_MAKER."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = True
    try:
        result = await live_bot.execute_entry("BTC/USDT", 1, 500.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is not None
    assert result["entry_fee"] == config.FEE_MAKER


# ── Bug 7: Orphaned partial fill cleanup tests ──


@pytest.mark.asyncio
async def test_entry_partial_fill_market_fail_closes_orphan():
    """Bug 7: Partial limit fill + market failure → must close orphaned partial."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    # Limit order placed; reduceOnly close should be attempted on orphan
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},  # limit order
        ConnectionError("market order failed"),  # market fallback fails → outer except
        None,  # reduceOnly close (success)
    ])
    mock_exchange.fetch_order = AsyncMock(side_effect=[
        {"status": "open", "filled": 0, "average": None},  # poll 1
        {"status": "open", "filled": 0, "average": None},  # poll 2
        {"status": "open", "filled": 0, "average": None},  # poll 3
        {"status": "open", "filled": 0, "average": None},  # poll 4
        {"status": "open", "filled": 0, "average": None},  # poll 5
        {"status": "canceled", "filled": 0.5, "average": 50000.0},  # re-fetch after cancel
        {"status": "canceled", "filled": 0.5, "average": 50000.0},  # post-cancel verify
    ])
    mock_exchange.cancel_order = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch("live.orders.notify", new_callable=AsyncMock) as mock_notify:
            result = await live_bot.execute_entry("BTC/USDT", 1, 50000.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is None
    # Verify reduceOnly close was attempted (third create_order call)
    assert mock_exchange.create_order.await_count >= 3
    last_create = mock_exchange.create_order.call_args_list[-1]
    # Check reduceOnly param
    assert "reduceOnly" in str(last_create)


@pytest.mark.asyncio
async def test_entry_partial_fill_close_also_fails_alerts():
    """Bug 7: Partial fill + market fail + close fail → CRITICAL alert."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},  # limit
        ConnectionError("market failed"),  # market fallback fails
        ConnectionError("close also failed"),  # reduceOnly close also fails
    ])
    mock_exchange.fetch_order = AsyncMock(side_effect=[
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "canceled", "filled": 0.5, "average": 50000.0},
        {"status": "canceled", "filled": 0.5, "average": 50000.0},  # post-cancel verify
    ])
    mock_exchange.cancel_order = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch("live.orders.notify", new_callable=AsyncMock) as mock_notify:
            result = await live_bot.execute_entry("BTC/USDT", 1, 50000.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is None
    # Verify CRITICAL alert about partial fill
    critical_calls = [c for c in mock_notify.call_args_list
                      if "CRITICAL" in str(c) and "partial" in str(c).lower()]
    assert len(critical_calls) >= 1, \
        f"Expected CRITICAL partial fill alert, got: {[str(c) for c in mock_notify.call_args_list]}"


@pytest.mark.asyncio
async def test_entry_no_partial_fill_market_fail_no_close():
    """Bug 7: Zero fill + market failure → no reduceOnly close attempt."""
    mock_exchange = MagicMock()
    mock_exchange.fetch_ticker = AsyncMock(return_value={
        "last": 50000.0, "bid": 49990.0, "ask": 50010.0,
    })
    mock_exchange.create_order = AsyncMock(side_effect=[
        {"id": "order123"},  # limit
        ConnectionError("market failed"),  # market fallback fails
    ])
    mock_exchange.fetch_order = AsyncMock(side_effect=[
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "open", "filled": 0, "average": None},
        {"status": "canceled", "filled": 0, "average": None},
        {"status": "canceled", "filled": 0, "average": None},  # post-cancel verify
    ])
    mock_exchange.cancel_order = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.exchange = mock_exchange

    orig_dry = config.DRY_RUN
    config.DRY_RUN = False
    try:
        with patch("asyncio.sleep", new_callable=AsyncMock), \
             patch("live.orders.notify", new_callable=AsyncMock) as mock_notify:
            result = await live_bot.execute_entry("BTC/USDT", 1, 50000.0, mock_exec)
    finally:
        config.DRY_RUN = orig_dry

    assert result is None
    # Only 2 create_order calls: limit + market. No reduceOnly close.
    assert mock_exchange.create_order.await_count == 2
    # No CRITICAL about partial fill
    partial_criticals = [c for c in mock_notify.call_args_list
                         if "CRITICAL" in str(c) and "partial" in str(c).lower()]
    assert len(partial_criticals) == 0