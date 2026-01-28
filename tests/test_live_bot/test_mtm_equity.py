"""Tests for mark-to-market equity computation, DD scaling, peak tracking, and sizing."""
import pytest
import numpy as np

import config
from risk import compute_dd_scale, compute_mtm_equity


# ── A1-A6: compute_mtm_equity unit tests ──


def test_compute_mtm_equity_no_positions():
    """A1: MTM = realized when no positions open."""
    state = {"equity": 10000.0, "positions": {}}
    assert compute_mtm_equity(state) == 10000.0


def test_compute_mtm_equity_single_long_loss():
    """A2: Unrealized loss on long reduces MTM."""
    state = {
        "equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 95.0,
                "direction": 1, "bet_amt": 500.0,
            }
        },
    }
    # raw_r = -0.05, net_r = -0.05 - 0.0007 = -0.0507, 500 * -0.0507 = -25.35
    assert compute_mtm_equity(state) == pytest.approx(9974.65)


def test_compute_mtm_equity_single_short_loss():
    """A3: Unrealized loss on short reduces MTM."""
    state = {
        "equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 105.0,
                "direction": -1, "bet_amt": 500.0,
            }
        },
    }
    # raw_r = -0.05, net_r = -0.05 - 0.0007 = -0.0507, 500 * -0.0507 = -25.35
    assert compute_mtm_equity(state) == pytest.approx(9974.65)


def test_compute_mtm_equity_multiple_positions():
    """A4: Net unrealized from multiple positions."""
    state = {
        "equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 103.0,
                "direction": 1, "bet_amt": 1000.0,
            },
            "DOGE/USDT": {
                "entry_price": 0.10, "last_price": 0.095,
                "direction": 1, "bet_amt": 500.0,
            },
        },
    }
    # SOL: 1000 * (0.03 - 0.0007) = 29.3
    # DOGE: 500 * (-0.05 - 0.0007) = -25.35
    assert compute_mtm_equity(state) == pytest.approx(10003.95)


def test_compute_mtm_equity_missing_last_price():
    """A5: Missing last_price falls back to entry_price → unrealized = 0."""
    state = {
        "equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "direction": 1, "bet_amt": 500.0,
                # no "last_price" key
            }
        },
    }
    # raw_r=0, net_r=-0.0007, 500 * -0.0007 = -0.35
    assert compute_mtm_equity(state) == pytest.approx(9999.65)


def test_compute_mtm_equity_zero_entry_price_guard():
    """A6: entry_price=0 is skipped (no division by zero)."""
    state = {
        "equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 0.0, "last_price": 100.0,
                "direction": 1, "bet_amt": 500.0,
            }
        },
    }
    # Should not crash, unrealized contribution skipped
    assert compute_mtm_equity(state) == 10000.0


# ── A7-A9: DD scaling with MTM equity ──


def test_mtm_equity_subtracts_fees():
    """Bug 1: compute_mtm_equity must subtract entry+exit fees from unrealized return."""
    state = {
        "equity": 10000.0,
        "positions": {
            "BTC/USDT": {
                "entry_price": 50000.0,
                "last_price": 51000.0,   # 2% gain
                "direction": 1,
                "bet_amt": 500.0,
                "entry_fee": 0.0002,     # maker fee
            }
        }
    }
    mtm = compute_mtm_equity(state)
    expected = 10000.0 + 500.0 * (0.02 - 0.0002 - config.FEE_EXIT)
    assert abs(mtm - expected) < 0.01, f"Expected {expected}, got {mtm}"


def test_mtm_equity_fee_uses_position_entry_fee():
    """Bug 1: compute_mtm_equity should use per-position entry_fee."""
    state = {
        "equity": 10000.0,
        "positions": {
            "BTC/USDT": {
                "entry_price": 50000.0,
                "last_price": 50000.0,  # flat
                "direction": 1,
                "bet_amt": 500.0,
                "entry_fee": 0.0005,     # taker fee (higher)
            }
        }
    }
    mtm = compute_mtm_equity(state)
    expected = 10000.0 - 500.0 * (0.0005 + config.FEE_EXIT)
    assert abs(mtm - expected) < 0.01


def test_mtm_equity_fee_fallback_no_entry_fee():
    """Bug 1: When position lacks entry_fee, fall back to config.FEE_ENTRY."""
    state = {
        "equity": 10000.0,
        "positions": {
            "BTC/USDT": {
                "entry_price": 50000.0,
                "last_price": 50000.0,
                "direction": 1,
                "bet_amt": 500.0,
                # no entry_fee key -- should fall back
            }
        }
    }
    mtm = compute_mtm_equity(state)
    expected = 10000.0 - 500.0 * (config.FEE_ENTRY + config.FEE_EXIT)
    assert abs(mtm - expected) < 0.01


def test_dd_halt_triggered_by_unrealized_loss():
    """A7: Core bug scenario — unrealized loss should trigger DD halt."""
    state = {
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 83.0,
                "direction": 1, "bet_amt": 10000.0,
            }
        },
    }
    mtm = compute_mtm_equity(state)
    # 10000 * (-0.17 - 0.0007) = -1707 → MTM = 8293 → DD = -17.07%
    assert mtm == pytest.approx(8293.0)
    assert compute_dd_scale(mtm, 10000.0) == 0.0  # halted

    # Verify the old (buggy) behavior would NOT halt
    assert compute_dd_scale(state["equity"], 10000.0) == 1.0


def test_dd_halt_triggered_by_mtm_peak_drawdown():
    """A8: Unrealized-peak scenario — DD from MTM peak should trigger reduction.

    Position runs equity 10000→11000 (unrealized), then drops to 10000.
    With realized-only peak (10000), no DD detected. With MTM peak (11000),
    DD = (10000-11000)/11000 = -9.1% → in reduction zone.
    """
    # Phase 1: position gains → MTM peak at 11000
    state = {
        "equity": 10000.0,
        "peak_equity": 11000.0,  # set as if cycle-end updated it from MTM
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 100.0,
                "direction": 1, "bet_amt": 5000.0,
            }
        },
    }
    # Now position is flat → raw_r=0, net_r=-0.0007, 5000 * -0.0007 = -3.5 → MTM = 9996.5
    mtm = compute_mtm_equity(state)
    assert mtm == pytest.approx(9996.5)

    # DD = (10000-11000)/11000 = -9.09% → in reduction zone
    dd_scale = compute_dd_scale(mtm, state["peak_equity"])
    assert 0.0 < dd_scale < 1.0  # reduced, not halted

    # With old realized-only peak (10000), dd_scale would be 1.0
    assert compute_dd_scale(mtm, 10000.0) == 1.0


def test_reduced_sizing_under_mtm_drawdown():
    """A9: Sizing should be proportionally reduced under MTM drawdown."""
    state = {
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 92.5,
                "direction": 1, "bet_amt": 10000.0,
            }
        },
    }
    mtm = compute_mtm_equity(state)
    # 10000 * (-0.075 - 0.0007) = -757 → MTM = 9243
    assert mtm == pytest.approx(9243.0)

    dd_scale = compute_dd_scale(mtm, 10000.0)
    # -7.57% is between DD_REDUCE_START (-5%) and DD_REDUCE_FULL (-10%)
    assert 0.25 < dd_scale < 1.0

    # Fractional sizing with MTM: 9243 * 0.02 = 184.86
    bet_mtm = mtm * config.FRAC_PER_TRADE
    # Without fix: 10000 * 0.02 = 200
    bet_realized = state["equity"] * config.FRAC_PER_TRADE
    assert bet_mtm < bet_realized
    assert bet_mtm == pytest.approx(184.86)


# ── A10-A12: Peak equity tracking ──


def test_realized_pnl_accounting_unchanged():
    """A10: state['equity'] must be updated by realized P&L only (not MTM)."""
    from unittest.mock import patch
    from live.exit import _handle_exit_result

    state = {
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 105.0,
                "direction": 1, "bet_amt": 1000.0, "qty": 10.0,
                "entry_fee": 0.0002,
                "trade_id": "test123",
                "entry_time": "2026-01-01T00:00:00+00:00",
                "entry_prob": 0.55,
                "sl_price": 95.0, "tp_price": 110.0,
                "funding_rates": [],
            },
        },
        "recent_trade_returns": [],
        "cooldowns": {},
    }

    result = {"price": 105.0, "filled": 10.0}
    with patch("live.exit.log_trade"), \
         patch("monitoring.record_prediction"), \
         patch("live.exit.save_state"):
        pos = state["positions"]["SOL/USDT"]
        status = _handle_exit_result(result, "SOL/USDT", pos, state, "TP", 10, "TEST")

    assert status == "closed"
    # Realized equity should be updated by P&L
    assert state["equity"] != 10000.0  # changed
    # Peak should be updated via compute_mtm_equity (after position deletion)
    # Since position is deleted, MTM = realized equity
    assert state["peak_equity"] >= state["equity"]


def test_peak_equity_updated_from_mtm_on_exit():
    """A11: After exit, peak should reflect MTM of remaining positions."""
    from unittest.mock import patch
    from live.exit import _handle_exit_result

    # Two positions: exiting SOL, keeping DOGE with +$700 unrealized
    state = {
        "equity": 9000.0,
        "peak_equity": 9500.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 101.0,
                "direction": 1, "bet_amt": 1000.0, "qty": 10.0,
                "entry_fee": 0.0002,
                "trade_id": "sol123",
                "entry_time": "2026-01-01T00:00:00+00:00",
                "entry_prob": 0.55,
                "sl_price": 95.0, "tp_price": 110.0,
                "funding_rates": [],
            },
            "DOGE/USDT": {
                "entry_price": 0.10, "last_price": 0.114,
                "direction": 1, "bet_amt": 5000.0, "qty": 50000.0,
                "entry_fee": 0.0002,
            },
        },
        "recent_trade_returns": [],
        "cooldowns": {},
    }

    # Exit SOL at 101 → gross_r ≈ 1% → net_r ≈ 1% - fees
    result = {"price": 101.0, "filled": 10.0}
    with patch("live.exit.log_trade"), \
         patch("monitoring.record_prediction"), \
         patch("live.exit.save_state"):
        pos = state["positions"]["SOL/USDT"]
        _handle_exit_result(result, "SOL/USDT", pos, state, "TP", 5, "TEST")

    # SOL should be deleted
    assert "SOL/USDT" not in state["positions"]
    # DOGE still open: 5000 * (0.14 - 0.0007) = 5000 * 0.1393 = 696.5
    # MTM = realized_equity + 696.5
    expected_mtm = state["equity"] + 696.5
    # Peak should capture this MTM if it exceeds old peak (9500)
    assert state["peak_equity"] >= min(expected_mtm, state["peak_equity"])
    # The MTM (realized + ~696) should be > 9500 since realized ≈ 9000 + ~10
    assert state["peak_equity"] == pytest.approx(expected_mtm, abs=5.0)


def test_peak_equity_updated_from_mtm_each_cycle():
    """A12: Cycle-end peak update should use MTM equity."""
    state = {
        "equity": 9800.0,
        "peak_equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 106.0,
                "direction": 1, "bet_amt": 5000.0,
            }
        },
    }
    mtm = compute_mtm_equity(state)
    # 5000 * (0.06 - 0.0007) = 296.5 → MTM = 10096.5
    assert mtm == pytest.approx(10096.5)

    # Simulate cycle-end peak update
    state["peak_equity"] = max(state["peak_equity"], mtm)
    assert state["peak_equity"] == pytest.approx(10096.5)


# ── A13-A14: Migration and persistence ──


def test_mtm_equity_after_startup_migration():
    """A13: Old state without last_price → MTM = realized (safe degradation)."""
    state = {
        "equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "direction": 1, "bet_amt": 500.0,
                # no "last_price"
            }
        },
    }
    # Should default to entry_price → raw_r=0, net_r=-0.0007 → 500 * -0.0007 = -0.35
    assert compute_mtm_equity(state) == pytest.approx(9999.65)

    # After first cycle updates last_price
    state["positions"]["SOL/USDT"]["last_price"] = 95.0
    assert compute_mtm_equity(state) == pytest.approx(9974.65)


def test_last_price_persisted_via_cycle_end_save():
    """A14: last_price set in-memory should survive save/load cycle."""
    import json
    import tempfile
    import os

    state = {
        "equity": 10000.0,
        "peak_equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 105.0,
                "direction": 1, "bet_amt": 500.0,
            }
        },
    }

    # Simulate save_state (write to temp file)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(state, f, default=str)
        tmp_path = f.name

    try:
        # Load and verify
        with open(tmp_path) as f:
            loaded = json.load(f)
        assert loaded["positions"]["SOL/USDT"]["last_price"] == 105.0
        # 500 * (0.05 - 0.0007) = 24.65 → MTM = 10024.65
        assert compute_mtm_equity(loaded) == pytest.approx(10024.65)
    finally:
        os.unlink(tmp_path)


# ── A15-A16: Behavioral tests ──


def test_process_symbol_uses_mtm_for_dd_check():
    """A15: process_symbol entry path must call compute_dd_scale with MTM equity."""
    import inspect
    from live.process import process_symbol

    source = inspect.getsource(process_symbol)
    # Should use compute_mtm_equity for DD check, not raw state["equity"]
    assert "compute_mtm_equity" in source, \
        "process_symbol should call compute_mtm_equity for DD check"
    # The dd_scale call should use mtm_eq, not state["equity"]
    assert 'compute_dd_scale(mtm_eq' in source or 'compute_dd_scale(mtm_eq,' in source, \
        "compute_dd_scale should be called with mtm_eq"


def test_process_symbol_uses_mtm_for_sizing():
    """A16: Sizing formulas should use MTM equity, not state['equity']."""
    import inspect
    from live.process import process_symbol

    source = inspect.getsource(process_symbol)

    # In the sizing section, should see mtm_eq * kelly_frac, not state["equity"] * kelly_frac
    # Check that fractional sizing uses mtm_eq
    assert 'mtm_eq * config.FRAC_PER_TRADE' in source or \
           'mtm_eq * kelly_frac' in source, \
        "Sizing should use mtm_eq, not state['equity']"


def test_vol_targeting_day_return_uses_mtm():
    """Bug 3: _record_daily_return should use MTM equity for daily returns."""
    from unittest.mock import patch
    from live.bot import _record_daily_return

    state = {
        "equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 110.0,
                "direction": 1, "bet_amt": 5000.0,
            }
        },
        "last_equity_date": "2026-04-03",
        "prev_day_equity": 10000.0,
    }

    # MTM = 10000 + 5000 * (0.10 - 0.0007) = 10000 + 496.5 = 10496.5
    mtm_eq = 10496.5

    # Mock datetime.now to return 2026-04-04 (next day)
    from datetime import datetime, timezone
    mock_now = datetime(2026, 4, 4, 12, 0, 0, tzinfo=timezone.utc)
    with patch("live.bot.datetime") as mock_dt:
        mock_dt.now.return_value = mock_now
        mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)
        _record_daily_return(state, mtm_eq)

    # Day return should use MTM: (10496.5 - 10000) / 10000 = 0.04965
    assert len(state.get("daily_returns", [])) == 1
    assert abs(state["daily_returns"][0] - 0.04965) < 1e-10, \
        f"Expected 0.04965, got {state['daily_returns'][0]}"
    # prev_day_equity should be set to MTM, not realized
    assert state["prev_day_equity"] == 10496.5
    assert state["last_equity_date"] == "2026-04-04"


# ── Bug 5 (audit): MTM equity must include funding costs ──


def test_mtm_equity_includes_funding_long():
    """Bug 5: Funding costs subtracted from long MTM."""
    # bars_held = enough for exactly 3 funding settlements (8h each = 480 min)
    bars_for_3_settlements = int(3 * 480 / config.BAR_MINUTES)
    state = {
        "equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 102.0,
                "direction": 1, "bet_amt": 1000.0,
                "entry_fee": config.FEE_ENTRY,
                "funding_rates": [0.0001, 0.0001, 0.0001],
                "bars_held": bars_for_3_settlements,
            }
        }
    }
    mtm = compute_mtm_equity(state)
    # raw_r=0.02, fees=0.0007, funding: 3 settlements * 0.0001 = 0.0003
    expected = 10000.0 + 1000.0 * (0.02 - 0.0007 - 0.0003)
    assert mtm == pytest.approx(expected, abs=0.01)


def test_mtm_equity_includes_funding_short():
    """Bug 5: Shorts receive funding (added to MTM)."""
    bars_for_3_settlements = int(3 * 480 / config.BAR_MINUTES)
    state = {
        "equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 98.0,
                "direction": -1, "bet_amt": 1000.0,
                "entry_fee": config.FEE_ENTRY,
                "funding_rates": [0.0001, 0.0001, 0.0001],
                "bars_held": bars_for_3_settlements,
            }
        }
    }
    mtm = compute_mtm_equity(state)
    # raw_r=0.02, fees=0.0007, funding added for short: +3*0.0001=0.0003
    expected = 10000.0 + 1000.0 * (0.02 - 0.0007 + 0.0003)
    assert mtm == pytest.approx(expected, abs=0.01)


def test_mtm_equity_no_funding_rates_unchanged():
    """Bug 5: Missing funding_rates key -> no funding applied (backward compat)."""
    state = {
        "equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 102.0,
                "direction": 1, "bet_amt": 1000.0,
            }
        }
    }
    mtm = compute_mtm_equity(state)
    expected = 10000.0 + 1000.0 * (0.02 - config.FEE_ENTRY - config.FEE_EXIT)
    assert mtm == pytest.approx(expected, abs=0.01)


def test_mtm_equity_nan_funding_rates_safe():
    """Bug 5: All-NaN funding_rates -> zero funding cost."""
    state = {
        "equity": 10000.0,
        "positions": {
            "SOL/USDT": {
                "entry_price": 100.0, "last_price": 102.0,
                "direction": 1, "bet_amt": 1000.0,
                "funding_rates": [float("nan"), float("nan")],
                "bars_held": 96,
            }
        }
    }
    mtm = compute_mtm_equity(state)
    expected = 10000.0 + 1000.0 * (0.02 - config.FEE_ENTRY - config.FEE_EXIT)
    assert mtm == pytest.approx(expected, abs=0.01)
