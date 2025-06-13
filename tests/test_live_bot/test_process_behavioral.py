"""Behavioral tests for process_symbol() entry flow (live/process.py).

Tests here exercise the full function with mocks and verify return values
and state mutations. Shallow skip tests for max_concurrent, cooldown, and
entry_halted already exist in test_logging.py:254-327 — not duplicated here.
"""
import asyncio
import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import config


# ── Helpers ─────────────────────────────────────────────


SYMBOL = "SOL/USDT"
FEATURE_COLS = ["feat_a", "feat_b"]


def _make_model_data(symbol=SYMBOL, base_rate=0.40, feature_cols=None):
    """Build model_data dict for one symbol."""
    cols = feature_cols or FEATURE_COLS
    return {symbol: {
        "models": {"xgb": MagicMock()},
        "model": MagicMock(),
        "calibrator": None,
        "val_cdfs": {"xgb": [0.1, 0.3, 0.5]},
        "base_rate": base_rate,
        "feature_cols": cols,
    }}


def _make_feature_df(feature_cols=None, adx=25.0, close=50000.0,
                     ema200=49000.0, atr=500.0, vol_regime=0.5, funding=0.0001):
    """Build a DataFrame that passes all process_symbol feature checks."""
    cols = feature_cols or FEATURE_COLS
    data = {c: [1.0] for c in cols}
    data.update({
        "adx14": [adx], "close": [close], "ema200": [ema200],
        "atr14": [atr], "vol_regime_pct": [vol_regime],
        "funding_rate": [funding],
    })
    return pd.DataFrame(data)


def _make_state(positions=None, equity=10000.0, entry_halted=False):
    return {
        "positions": positions or {},
        "equity": equity,
        "peak_equity": equity,
        "recent_trade_returns": [],
        "cooldowns": {},
        "daily_returns": [],
        "entry_halted": entry_halted,
    }


def _entry_patches(predict_prob=0.60, fetch_ok=True, entry_ok=True,
                   dd_scale=1.0, vol_scale=1.0, feature_cols=None,
                   adx=25.0, close=50000.0, atr=500.0, ema200=49000.0):
    """Return a dict of patches for the common process_symbol dependencies.

    Call as: with _apply_patches(...) as mocks:
    """
    cols = feature_cols or FEATURE_COLS
    df_feat = _make_feature_df(cols, adx=adx, close=close, atr=atr, ema200=ema200)
    all_feature_cols = list(df_feat.columns)

    patches = {
        "live.process.fetch_symbol_data": AsyncMock(
            return_value=(df_feat, all_feature_cols) if fetch_ok else None
        ),
        "live.process.execute_entry": AsyncMock(
            return_value={"price": close, "qty": 0.004, "entry_fee": config.FEE_MAKER}
            if entry_ok else None
        ),
        "live.process.save_state": MagicMock(),
        "live.process.notify": AsyncMock(),
        "live.process.compute_dd_scale": MagicMock(return_value=dd_scale),
        "live.process.compute_vol_scale": MagicMock(return_value=vol_scale),
        "live.process.compute_kelly_fraction": MagicMock(return_value=0.02),
        "live.process.record_entry_skip": MagicMock(),
        "live.process.observe_entry_latency": MagicMock(),
        "live.process.update_open_positions": MagicMock(),
        "live.process.record_exit_failure": MagicMock(),
        "ensemble.predict_ensemble_single": MagicMock(return_value=predict_prob),
        "ensemble.apply_calibrator": MagicMock(
            side_effect=lambda cal, arr: arr
        ),
        "monitoring.check_symbol_auc": MagicMock(return_value={}),
        "monitoring.check_model_staleness": MagicMock(return_value=(False, 5)),
        "monitoring.check_feature_drift": MagicMock(return_value=[]),
    }
    return patches


class _apply_patches:
    """Context manager that applies all patches from _entry_patches."""

    def __init__(self, **kwargs):
        self._patches_dict = _entry_patches(**kwargs)
        self._patchers = []
        self.mocks = {}

    def __enter__(self):
        for target, mock_val in self._patches_dict.items():
            p = patch(target, mock_val)
            self.mocks[target.split(".")[-1]] = p.start()
            self._patchers.append(p)
        return self

    def __exit__(self, *args):
        for p in self._patchers:
            p.stop()


# ── Tests: Entry Happy Path ─────────────────────────────


@pytest.mark.asyncio
async def test_entry_happy_path():
    """Full entry: prediction above threshold → entry executed, state saved correctly."""
    from live.process import process_symbol

    state = _make_state()
    model_data = _make_model_data(base_rate=0.40)
    btc_df = MagicMock()
    exec_ = MagicMock()
    lock = asyncio.Lock()

    # p=0.60 > tau_in=0.45, adx=25 > 18, atr=500 (valid)
    with _apply_patches(predict_prob=0.60) as ctx:
        result = await process_symbol(SYMBOL, exec_, state, model_data, btc_df,
                                       exit_lock=lock)

    assert result["action"] == "entry"
    assert result["symbol"] == SYMBOL
    assert "trade_id" in result

    # Position saved with correct schema
    pos = state["positions"][SYMBOL]
    assert "sl_price" in pos
    assert "tp_price" in pos
    assert "trade_id" in pos
    assert "entry_fee" in pos
    assert "entry_vol_regime" in pos
    assert "current_vol_regime" in pos
    assert pos["direction"] in (1, -1)
    assert pos["qty"] > 0

    # save_state called twice (first save + second save)
    assert ctx.mocks["save_state"].call_count == 2


@pytest.mark.asyncio
async def test_entry_sl_tp_long_direction():
    """Long entry: SL = entry - atr*SL_MULT, TP = entry + atr*TP_MULT."""
    from live.process import process_symbol

    entry_price = 50000.0
    atr = 500.0
    state = _make_state()
    model_data = _make_model_data(base_rate=0.40)
    lock = asyncio.Lock()

    with _apply_patches(predict_prob=0.60, close=entry_price, atr=atr):
        result = await process_symbol(SYMBOL, MagicMock(), state, model_data,
                                       MagicMock(), exit_lock=lock)

    assert result["action"] == "entry"
    pos = state["positions"][SYMBOL]
    assert pos["direction"] == 1  # default is long
    expected_sl = entry_price - atr * config.SL_MULT
    expected_tp = entry_price + atr * config.TP_MULT
    assert abs(pos["sl_price"] - expected_sl) < 0.01
    assert abs(pos["tp_price"] - expected_tp) < 0.01


@pytest.mark.asyncio
async def test_entry_sl_tp_short_direction():
    """Short entry: inverted SL/TP when close < ema200 with shorts enabled."""
    from live.process import process_symbol

    entry_price = 48000.0
    atr = 500.0
    state = _make_state()
    model_data = _make_model_data(base_rate=0.40)
    lock = asyncio.Lock()

    orig_shorts = config.ENABLE_SHORTS
    orig_ema = config.USE_EMA_FILTER
    config.ENABLE_SHORTS = True
    config.USE_EMA_FILTER = True
    try:
        # close=48000 < ema200=49000 → direction = -1
        with _apply_patches(predict_prob=0.60, close=entry_price, ema200=49000.0, atr=atr):
            result = await process_symbol(SYMBOL, MagicMock(), state, model_data,
                                           MagicMock(), exit_lock=lock)
    finally:
        config.ENABLE_SHORTS = orig_shorts
        config.USE_EMA_FILTER = orig_ema

    assert result["action"] == "entry"
    pos = state["positions"][SYMBOL]
    assert pos["direction"] == -1
    expected_sl = entry_price + atr * config.SL_MULT
    expected_tp = entry_price - atr * config.TP_MULT
    assert abs(pos["sl_price"] - expected_sl) < 0.01
    assert abs(pos["tp_price"] - expected_tp) < 0.01


# ── Tests: Signal Filter Skips ───────────────────────────


@pytest.mark.asyncio
async def test_skip_no_trade_zone():
    """Prediction in no-trade zone → skip with reason='no_trade_zone'."""
    from live.process import process_symbol

    base_rate = 0.40
    # no_trade_lo=0.38, no_trade_hi=0.41. p=0.395 is inside.
    state = _make_state()
    model_data = _make_model_data(base_rate=base_rate)
    lock = asyncio.Lock()

    with _apply_patches(predict_prob=0.395):
        result = await process_symbol(SYMBOL, MagicMock(), state, model_data,
                                       MagicMock(), exit_lock=lock)

    assert result["action"] == "skip"
    assert result["reason"] == "no_trade_zone"


@pytest.mark.asyncio
async def test_skip_adx_below_min():
    """ADX < MIN_ADX → skip with reason='ADX'."""
    from live.process import process_symbol

    state = _make_state()
    model_data = _make_model_data(base_rate=0.40)
    lock = asyncio.Lock()

    # p=0.60 passes other filters, but adx=10 < 18
    with _apply_patches(predict_prob=0.60, adx=10.0):
        result = await process_symbol(SYMBOL, MagicMock(), state, model_data,
                                       MagicMock(), exit_lock=lock)

    assert result["action"] == "skip"
    assert result["reason"] == "ADX"


@pytest.mark.asyncio
async def test_skip_prob_below_tau():
    """Prediction above no-trade but below tau_in → skip with reason='prob'."""
    from live.process import process_symbol

    base_rate = 0.40
    # tau_in = 0.40 + 0.05 = 0.45, no_trade_hi = 0.41
    # p = 0.42 is above no_trade_hi but below tau_in
    state = _make_state()
    model_data = _make_model_data(base_rate=base_rate)
    lock = asyncio.Lock()

    with _apply_patches(predict_prob=0.42):
        result = await process_symbol(SYMBOL, MagicMock(), state, model_data,
                                       MagicMock(), exit_lock=lock)

    assert result["action"] == "skip"
    assert result["reason"] == "prob"


@pytest.mark.asyncio
async def test_skip_bucket_full():
    """2 positions in same bucket → skip with reason containing 'bucket'."""
    from live.process import process_symbol

    # SOL/USDT is in l1_high_beta bucket with AVAX/USDT
    # Fill 2 slots in l1_high_beta
    positions = {
        "SOL/USDT": {"direction": 1, "entry_time": datetime.now(timezone.utc).isoformat()},
        "AVAX/USDT": {"direction": 1, "entry_time": datetime.now(timezone.utc).isoformat()},
    }
    state = _make_state(positions=positions)
    # Test a different symbol in same bucket — but SOL/USDT already has a position
    # so it would go to exit logic, not entry. Use a fresh symbol not in positions.
    # Actually, SOL and AVAX are both in l1_high_beta. To test bucket full,
    # we need a third symbol in the same bucket — but there are only 2.
    # Instead: test alt_major bucket (BNB, XRP, ADA) — fill 2, try 3rd
    positions = {
        "BNB/USDT": {"direction": 1, "entry_time": datetime.now(timezone.utc).isoformat()},
        "XRP/USDT": {"direction": 1, "entry_time": datetime.now(timezone.utc).isoformat()},
    }
    state = _make_state(positions=positions)
    target = "ADA/USDT"
    model_data = _make_model_data(symbol=target, base_rate=0.40)
    lock = asyncio.Lock()

    with _apply_patches(predict_prob=0.60):
        result = await process_symbol(target, MagicMock(), state, model_data,
                                       MagicMock(), exit_lock=lock)

    assert result["action"] == "skip"
    assert "bucket" in result["reason"]


@pytest.mark.asyncio
async def test_skip_auc_low_per_symbol():
    """Per-symbol AUC below threshold → skip with reason='auc_low'."""
    from live.process import process_symbol

    state = _make_state()
    model_data = _make_model_data(base_rate=0.40)
    lock = asyncio.Lock()

    with _apply_patches(predict_prob=0.60) as ctx:
        # Override check_symbol_auc to return low AUC for our symbol
        with patch("monitoring.check_symbol_auc",
                   return_value={SYMBOL: {"auc": 0.50, "n": 60}}):
            result = await process_symbol(SYMBOL, MagicMock(), state, model_data,
                                           MagicMock(), exit_lock=lock)

    assert result["action"] == "skip"
    assert result["reason"] == "auc_low"


@pytest.mark.asyncio
async def test_skip_nan_prediction():
    """All models fail (NaN prediction) → skip with reason='nan_prediction'."""
    from live.process import process_symbol

    state = _make_state()
    model_data = _make_model_data(base_rate=0.40)
    lock = asyncio.Lock()

    with _apply_patches(predict_prob=np.nan):
        result = await process_symbol(SYMBOL, MagicMock(), state, model_data,
                                       MagicMock(), exit_lock=lock)

    assert result["action"] == "skip"
    assert result["reason"] == "nan_prediction"


@pytest.mark.asyncio
async def test_skip_invalid_atr():
    """NaN ATR in features → skip with reason='invalid_atr'."""
    from live.process import process_symbol

    state = _make_state()
    model_data = _make_model_data(base_rate=0.40)
    lock = asyncio.Lock()

    with _apply_patches(predict_prob=0.60, atr=float("nan")):
        result = await process_symbol(SYMBOL, MagicMock(), state, model_data,
                                       MagicMock(), exit_lock=lock)

    assert result["action"] == "skip"
    assert result["reason"] == "invalid_atr"


@pytest.mark.asyncio
async def test_skip_entry_failed():
    """execute_entry returns None → skip with reason='entry_failed'."""
    from live.process import process_symbol

    state = _make_state()
    model_data = _make_model_data(base_rate=0.40)
    lock = asyncio.Lock()

    with _apply_patches(predict_prob=0.60, entry_ok=False):
        result = await process_symbol(SYMBOL, MagicMock(), state, model_data,
                                       MagicMock(), exit_lock=lock)

    assert result["action"] == "skip"
    assert result["reason"] == "entry_failed"


@pytest.mark.asyncio
async def test_skip_equity_depleted():
    """Equity = 0 → skip with reason='equity_depleted'."""
    from live.process import process_symbol

    state = _make_state(equity=0.0)
    model_data = _make_model_data(base_rate=0.40)
    lock = asyncio.Lock()

    with _apply_patches(predict_prob=0.60):
        result = await process_symbol(SYMBOL, MagicMock(), state, model_data,
                                       MagicMock(), exit_lock=lock)

    assert result["action"] == "skip"
    assert result["reason"] == "equity_depleted"


# ── Tests: Exit Polling Path ────────────────────────────


@pytest.mark.asyncio
async def test_exit_polling_triggers():
    """Position exists, check_exit triggers → exit executed via polling path."""
    from live.process import process_symbol

    pos = {
        "entry_price": 50000.0, "direction": 1, "qty": 0.01,
        "sl_price": 48750.0, "tp_price": 51500.0,
        "entry_atr": 500.0, "bet_amt": 500.0,
        "trade_id": "abc123def456",
        "entry_time": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
        "entry_prob": 0.6, "entry_funding_rate": 0.0001,
        "funding_rates": [0.0001],
        "entry_vol_regime": 0.5, "current_vol_regime": 0.5,
        "bars_held": 8, "entry_fee": config.FEE_MAKER,
    }
    state = _make_state(positions={SYMBOL: pos})
    model_data = _make_model_data(base_rate=0.40)
    lock = asyncio.Lock()

    # Build mock OHLCV DataFrame
    ohlcv_data = {
        "timestamp": pd.date_range("2026-01-01", periods=1200, freq="15min"),
        "open": [50000.0] * 1200,
        "high": [51500.0] * 1200,  # TP hit
        "low": [49500.0] * 1200,
        "close": [50500.0] * 1200,
        "volume": [100.0] * 1200,
    }
    mock_df = pd.DataFrame(ohlcv_data)
    mock_exec = MagicMock()
    mock_exec.fetch_ohlcv_full = AsyncMock(return_value=mock_df)
    mock_exec.exchange = MagicMock()
    mock_exec.exchange.fetch_funding_rate = AsyncMock(return_value={"fundingRate": 0.0001})

    with patch("live.process.check_exit", return_value=(True, 51500.0, "TP")), \
         patch("live.process.execute_exit", new_callable=AsyncMock,
               return_value={"price": 51500.0, "filled": 0.01}) as mock_exit, \
         patch("live.process._handle_exit_result", return_value="closed") as mock_handle, \
         patch("live.process.save_state"), \
         patch("live.process.notify", new_callable=AsyncMock), \
         patch("live.process.record_exit_failure"):
        result = await process_symbol(SYMBOL, mock_exec, state, model_data,
                                       MagicMock(), exit_lock=lock)

    assert result["action"] == "exit"
    assert result["reason"] == "TP"
    mock_exit.assert_called_once()
    mock_handle.assert_called_once()
    # Verify caller is "POLL"
    assert mock_handle.call_args[0][6] == "POLL"