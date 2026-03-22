"""Per-symbol processing: exit checking, entry logic."""
import asyncio
import logging
import os
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import config
from live.infra import notify, save_state, _compute_bars_held, shutdown_event
from live.exit import check_exit, _handle_exit_result, _check_adl_ghost, compute_exit_slippage, _update_auc_halt
from live.orders import execute_entry, execute_exit
from live.data_fetch import fetch_symbol_data
from risk import compute_kelly_fraction, compute_vol_scale, compute_dd_scale, compute_mtm_equity
from utils import symbol_to_filename
from metrics import record_entry_skip, observe_entry_latency, update_open_positions, record_exit_failure

logger = logging.getLogger("bot.process")


async def _compute_live_corr_matrix(exec_, symbols):
    """Compute pairwise 30-day return correlations from recent OHLCV.
    Uses log returns, drops incomplete bar, and aligns on timestamp
    (matching backtest/prepare.py path — not position-aligned)."""
    from live.data_fetch import _drop_incomplete_bar
    returns = {}
    for sym in symbols:
        try:
            df = await exec_.fetch_ohlcv_full(sym, config.TIMEFRAME,
                                               limit=config.CORR_LOOKBACK_BARS + 5)
            if df is not None and not df.empty:
                df = _drop_incomplete_bar(df, config.TIMEFRAME)
                r1 = np.log(df["close"] / df["close"].shift(1))
                returns[sym] = pd.Series(r1.values, index=df["timestamp"].values, name=sym)
        except Exception:
            pass
    if len(returns) < 2:
        return None
    # Time-aligned join (not position-aligned) — matches prepare.py path
    ret_df = pd.DataFrame(returns)
    return ret_df.corr()


def _result(action, symbol, **kwargs):
    """Build cycle result dict for structured summary."""
    return {"action": action, "symbol": symbol, **kwargs}


def _entry_skip(symbol, reason):
    """Build skip result + record entry skip metric."""
    record_entry_skip(reason)
    return _result("skip", symbol, reason=reason)


async def process_symbol(symbol: str, exec_, state: dict,
                         model_data: dict, btc_df: pd.DataFrame, macro_df: pd.DataFrame = None,
                         exit_lock: asyncio.Lock = None, btc_enriched: pd.DataFrame = None,
                         corr_matrix=None, btc_dvol_df: pd.DataFrame = None):
    """Process one symbol: check exits, then check for new entry."""
    md = model_data.get(symbol)
    if md is None:
        return _result("skip", symbol, reason="no_model")

    positions = state["positions"]
    cooldowns = state.setdefault("cooldowns", {})

    # ── Runtime max-hold failsafe (no exchange data needed) ──
    if symbol in positions:
        _mh_pos = positions[symbol]
        _mh_entry_str = _mh_pos.get("entry_time")
        if _mh_entry_str:
            _mh_entry_dt = datetime.fromisoformat(_mh_entry_str)
            if _mh_entry_dt.tzinfo is None:
                _mh_entry_dt = _mh_entry_dt.replace(tzinfo=timezone.utc)
            _mh_hold_s = (datetime.now(timezone.utc) - _mh_entry_dt).total_seconds()
            _mh_limit_s = config.STALE_POSITION_BARS * config.BAR_MINUTES * 60
            if _mh_hold_s > _mh_limit_s:
                logger.critical(
                    "MAX_HOLD %s: held %.1fh (limit %.1fh), force closing",
                    symbol, _mh_hold_s / 3600, _mh_limit_s / 3600,
                )
                _pending_notify = None
                _mh_return = None
                async with exit_lock:
                    if symbol not in positions:
                        return _result("exit", symbol, reason="max_hold_ws_closed")  # WS closed it
                    pos = positions[symbol]
                    bars_held = _compute_bars_held(pos)
                    if not config.DRY_RUN:
                        try:
                            result = await execute_exit(symbol, pos["direction"], pos["qty"], exec_)
                        except asyncio.CancelledError:
                            logger.warning("CancelledError during MAX_HOLD exit for %s, will reconcile on restart", symbol)
                            record_exit_failure()
                            _pending_notify = f"MAX_HOLD CANCELLED: {symbol}"
                            _mh_return = _result("retry_exit", symbol, reason="max_hold_cancelled")
                        except Exception as e:
                            logger.error("Max-hold close failed %s: %s", symbol, e)
                            record_exit_failure()
                            _pending_notify = f"MAX_HOLD FAILED: {symbol}: {e}"
                            _mh_return = _result("retry_exit", symbol, reason="max_hold_failed")
                        if _mh_return is None and result is None:
                            record_exit_failure()
                            pos["_exit_failures"] = pos.get("_exit_failures", 0) + 1
                            if pos["_exit_failures"] >= 3:
                                _ghost, _gmsg = await _check_adl_ghost(symbol, pos, state, exec_, "MAX_HOLD")
                                if _ghost:
                                    _pending_notify = _gmsg
                                    _mh_return = _result("exit", symbol, reason="max_hold_ghost")
                            if _mh_return is None:
                                logger.error("Max-hold exit returned None for %s", symbol)
                                _mh_return = _result("retry_exit", symbol, reason="max_hold_null")
                    else:
                        # DRY_RUN: synthetic result (no "filled" key -> treated as full fill)
                        result = {"price": pos["entry_price"]}

                    if _mh_return is None:
                        status = _handle_exit_result(result, symbol, pos, state, "MAX_HOLD", bars_held, "MAX_HOLD")

                        # Ghost detection for zero_fill
                        if status == "zero_fill" and pos.get("_exit_failures", 0) >= 3:
                            _ghost, _gmsg = await _check_adl_ghost(symbol, pos, state, exec_, "MAX_HOLD")
                            if _ghost:
                                _pending_notify = _gmsg
                                _mh_return = _result("exit", symbol, reason="max_hold_ghost")

                # Outside lock: best-effort notification
                if _pending_notify:
                    try:
                        await notify(_pending_notify)
                    except asyncio.CancelledError:
                        pass
                if _mh_return is not None:
                    return _mh_return
                await notify(f"MAX_HOLD: force closed {symbol} (held {_mh_hold_s/3600:.1f}h) status={status}")
                if status == "closed":
                    return _result("exit", symbol, reason="MAX_HOLD")
                elif status == "partial":
                    return _result("partial", symbol, reason="MAX_HOLD")
                return _result("retry_exit", symbol, reason="max_hold_zero_fill")

    # ── Check existing position for exit ──
    if symbol in positions:
        pos = positions[symbol]

        # Fetch enough bars for vol regime computation (matches features.py formula)
        vol_regime_limit = 288 * config.BAR_MULT + 5  # ~1157 bars for 15m
        df = await exec_.fetch_ohlcv_full(symbol, config.TIMEFRAME, limit=vol_regime_limit)
        if df.empty:
            return _result("skip", symbol, reason="no_data")

        # Re-check position after await (WS may have closed it)
        if symbol not in positions:
            return _result("skip", symbol, reason="ws_closed")

        latest = df.iloc[-1]
        pos["last_price"] = float(latest["close"])
        bars_held = _compute_bars_held(pos)
        pos["bars_held"] = bars_held

        # Funding rate tracking moved AFTER exit decision (see below)

        # Compute current vol_regime_pct from OHLCV (matches features.py exactly)
        # features.py: r1_vol_96 = log_return.rolling(96 * M).std(ddof=0)
        # features.py: vol_regime_pct = rolling_pct_rank(r1_vol_96, 192 * M)
        M = config.BAR_MULT
        vol_window = 96 * M   # 384 bars for 15m
        rank_window = 192 * M  # 768 bars for 15m
        if len(df) >= vol_window + rank_window:
            log_r = np.log(df["close"] / df["close"].shift(1))
            vol_series = log_r.rolling(vol_window).std(ddof=0)
            current_val = vol_series.iloc[-1]
            if current_val == current_val:  # not NaN
                window_vals = vol_series.iloc[-rank_window:].dropna().values
                if len(window_vals) > 0:
                    vol_pct = float(np.sum(window_vals <= current_val) / len(window_vals))
                else:
                    vol_pct = pos.get("entry_vol_regime", 0.5)
            else:
                vol_pct = pos.get("entry_vol_regime", 0.5)
        else:
            vol_pct = pos.get("entry_vol_regime", 0.5)
        if np.isnan(vol_pct):
            vol_pct = 0.5
        pos["current_vol_regime"] = vol_pct

        should_exit, exit_price, reason = check_exit(
            pos,
            current_high=float(latest["high"]),
            current_low=float(latest["low"]),
            current_close=float(latest["close"]),
            bars_held=bars_held,
            current_open=float(latest["open"]),
            vol_regime_pct=vol_pct,
        )

        if should_exit:
            _pending_notify = None
            _poll_return = None
            async with exit_lock:
                # Re-check under lock — WS may have exited between check and lock
                if symbol not in positions:
                    return _result("skip", symbol, reason="ws_closed")
                pos = positions[symbol]  # re-read under lock

                try:
                    result = await execute_exit(symbol, pos["direction"], pos["qty"], exec_)
                except asyncio.CancelledError:
                    logger.warning("CancelledError during polling exit for %s, will reconcile on restart", symbol)
                    result = None
                    _poll_return = _result("retry_exit", symbol, reason="exit_cancelled")
                if _poll_return is not None:
                    pass  # CancelledError already handled above
                elif result is None:
                    record_exit_failure()
                    pos["_exit_failures"] = pos.get("_exit_failures", 0) + 1
                    if pos["_exit_failures"] >= 3:
                        _ghost, _gmsg = await _check_adl_ghost(symbol, pos, state, exec_, "POLL")
                        if _ghost:
                            _pending_notify = _gmsg
                            _poll_return = _result("exit", symbol, reason="poll_ghost")
                    if _poll_return is None:
                        logger.error("Exit failed for %s, retaining position", symbol)
                        _pending_notify = f"ERROR: Exit failed for {symbol}, will retry"
                        _poll_return = _result("retry_exit", symbol, reason="exit_failed")
                else:
                    status = _handle_exit_result(result, symbol, pos, state, reason, bars_held, "POLL")

                    # Ghost detection for zero_fill (counter incremented inside helper)
                    if status == "zero_fill" and pos.get("_exit_failures", 0) >= 3:
                        _ghost, _gmsg = await _check_adl_ghost(symbol, pos, state, exec_, "POLL")
                        if _ghost:
                            _pending_notify = _gmsg
                            _poll_return = _result("exit", symbol, reason="poll_ghost")

                    if _poll_return is None:
                        _pending_notify = (f"EXIT {symbol} ({reason}) status={status} "
                                           f"eq=${state['equity']:.2f}")
                        if status == "closed":
                            _poll_return = _result("exit", symbol, reason=reason)
                        elif status == "partial":
                            _poll_return = _result("partial", symbol, reason=reason)
                        else:
                            _poll_return = _result("retry_exit", symbol, reason="zero_fill")

            # Outside lock: best-effort notification
            if _pending_notify:
                try:
                    await notify(_pending_notify)
                except asyncio.CancelledError:
                    pass  # state already saved
            return _poll_return

        # Track funding rate over hold period (best-effort, after exit decision)
        try:
            fr_data = await asyncio.wait_for(
                exec_.exchange.fetch_funding_rate(symbol), timeout=5
            )
            fr_val = fr_data.get("fundingRate") if fr_data else None
            if fr_val is not None and not np.isnan(float(fr_val)):
                fr_list = pos.setdefault("funding_rates", [])
                fr_list.append(float(fr_val))
                if len(fr_list) > 2 * config.H:
                    pos["funding_rates"] = fr_list[-config.H:]
        except Exception as e:
            logger.debug("Funding rate fetch failed for %s: %s", symbol, e)

        return _result("hold", symbol)  # position still open, skip entry check

    # ── Auto-halt check (AUC degradation) ──
    if state.get("entry_halted"):
        return _entry_skip(symbol, "auc_halt")

    # ── Portfolio constraints (same as backtest_portfolio.py) ──
    if len(positions) >= config.MAX_CONCURRENT:
        return _entry_skip(symbol, "max_concurrent")
    bucket = config.get_bucket(symbol)
    bucket_count = sum(1 for s in positions if config.get_bucket(s) == bucket)
    if bucket_count >= config.MAX_PER_BUCKET:
        return _entry_skip(symbol, f"bucket_{bucket}")

    # Dynamic correlation guard
    if corr_matrix is not None and positions:
        active_syms = list(positions.keys())
        corrs = [abs(float(corr_matrix.loc[symbol, s]))
                 for s in active_syms
                 if symbol in corr_matrix.index and s in corr_matrix.columns]
        corrs = [c for c in corrs if np.isfinite(c)]
        if corrs and np.mean(corrs) > config.CORR_ENTRY_THRESHOLD:
            return _entry_skip(symbol, "corr_guard")

    # ── Cooldown check (time-based, matches bar-based cooldown in backtest) ──
    cd_expiry = cooldowns.get(symbol)
    if cd_expiry:
        if not isinstance(cd_expiry, str):
            # Legacy int cooldown from old state — convert to expired
            del cooldowns[symbol]
        elif datetime.now(timezone.utc) < datetime.fromisoformat(cd_expiry):
            return _entry_skip(symbol, "cooldown")
        else:
            del cooldowns[symbol]

    # ── Per-symbol AUC auto-disable ──
    from monitoring import check_symbol_auc
    sym_aucs = check_symbol_auc(state, min_samples=config.AUC_MIN_SAMPLES_SYMBOL)
    sym_auc_info = sym_aucs.get(symbol)
    if sym_auc_info and sym_auc_info.get("auc") is not None and sym_auc_info["auc"] < config.AUC_HALT_THRESHOLD:
        logger.info("%s: AUC=%.3f < %.2f over %d trades, skipping entry",
                    symbol, sym_auc_info["auc"], config.AUC_HALT_THRESHOLD, sym_auc_info["n"])
        return _entry_skip(symbol, "auc_low")

    # ── Model staleness guard ──
    from monitoring import check_model_staleness
    meta_path = os.path.join(config.MODEL_DIR, f"{symbol_to_filename(symbol)}.meta.json")
    if os.path.isfile(meta_path):
        is_stale, age_days = check_model_staleness(meta_path, max_age_days=30)
        if is_stale:
            logger.warning("%s: model is %d days old -- consider retraining", symbol, age_days)

    # ── Fetch full data for signal generation ──
    data = await fetch_symbol_data(symbol, exec_, btc_df, macro_df, btc_enriched=btc_enriched,
                                    btc_dvol_df=btc_dvol_df)
    if data is None:
        return _entry_skip(symbol, "fetch_failed")
    df_feat, all_feature_cols = data

    # Use saved feature cols from training
    feature_cols = md["feature_cols"] if md["feature_cols"] else all_feature_cols
    last = df_feat.iloc[-1]

    # Ensure all required features exist
    missing = [c for c in feature_cols if c not in df_feat.columns]
    if missing:
        logger.warning("%s: %d missing features, skipping", symbol, len(missing))
        del df_feat
        return _entry_skip(symbol, "missing_features")

    X_last = df_feat.iloc[[-1]][feature_cols].astype(float)
    # Free large DataFrame — only last row and X_last needed from here
    del df_feat

    # Feature drift check
    from monitoring import check_feature_drift
    drift_alerts = check_feature_drift(X_last, feature_cols)
    if drift_alerts:
        logger.warning("%s: feature drift detected: %s", symbol, ", ".join(drift_alerts[:5]))
        if any("NaN" in a or "MISSING" in a or "Inf" in a for a in drift_alerts):
            return _entry_skip(symbol, "drift")  # skip trade on bad data

    base_rate = md["base_rate"]
    models_dict = md.get("models", {})
    if models_dict:
        from ensemble import predict_ensemble_single, apply_calibrator
        val_cdfs = md.get("val_cdfs")
        p = predict_ensemble_single(models_dict, X_last, val_cdfs=val_cdfs)
        calibrator = md.get("calibrator")
        if calibrator is not None and config.CALIBRATE_PROBS:
            p = float(apply_calibrator(calibrator, np.array([p]))[0])
    elif md.get("model") is not None:
        p = float(md["model"].predict_proba(X_last)[0][1])
    else:
        return _entry_skip(symbol, "no_model")

    # Guard: NaN prediction means all models failed or produced invalid output
    if np.isnan(p):
        logger.warning("%s: all models failed (NaN prediction), skipping", symbol)
        return _entry_skip(symbol, "nan_prediction")

    # ── Signal filters (same as backtest) ──
    tau_in = base_rate + config.TAU_EDGE
    no_trade_lo = base_rate - 0.02
    no_trade_hi = base_rate + 0.01

    adx_val = last.get("adx14")
    adx_f = float(adx_val) if adx_val is not None and not np.isnan(float(adx_val)) else 0.0
    logger.debug("%s: p=%.4f base=%.3f tau_in=%.3f adx=%.1f", symbol, p, base_rate, tau_in, adx_f)

    if no_trade_lo < p < no_trade_hi:
        logger.debug("%s: SKIP no-trade zone (%.3f < %.4f < %.3f)", symbol, no_trade_lo, p, no_trade_hi)
        return _entry_skip(symbol, "no_trade_zone")
    if adx_val is None or np.isnan(float(adx_val)) or float(adx_val) < config.MIN_ADX:
        logger.debug("%s: SKIP ADX too low (%.1f < %.1f)", symbol, adx_f, config.MIN_ADX)
        return _entry_skip(symbol, "ADX")
    if p < tau_in:
        logger.debug("%s: SKIP prob below threshold (%.4f < %.3f)", symbol, p, tau_in)
        return _entry_skip(symbol, "prob")

    # ── Direction (EMA200 filter) ──
    curr_close = float(last["close"])
    ema_val = last.get("ema200")
    curr_ema = float(ema_val) if ema_val is not None else np.nan
    direction = 1
    if config.ENABLE_SHORTS and config.USE_EMA_FILTER:
        if not np.isnan(curr_ema) and curr_close < curr_ema:
            direction = -1

    # ── Equity & drawdown check (mark-to-market) ──
    mtm_eq = compute_mtm_equity(state)
    if mtm_eq <= 0:
        logger.error("MTM equity depleted ($%.2f), no new trades", mtm_eq)
        return _entry_skip(symbol, "equity_depleted")

    peak_eq = state.get("peak_equity", state["equity"])
    dd_scale = compute_dd_scale(mtm_eq, peak_eq)
    if dd_scale <= 0:
        logger.info("%s: trading halted (DD scale=0, MTM=$%.0f peak=$%.0f)",
                    symbol, mtm_eq, peak_eq)
        return _entry_skip(symbol, "dd_halt")

    # ── Position sizing (uses MTM equity) ──
    edge = (p - base_rate) / (1.0 - base_rate)

    sizing_mode = config.LIVE_SIZING_MODE
    if sizing_mode == "kelly":
        recent_rets = state.get("recent_trade_returns", [])
        kelly_frac = compute_kelly_fraction(recent_rets)
        bet_amt = mtm_eq * kelly_frac
    elif sizing_mode == "compounding":
        raw_frac = config.EQUITY_PER_TRADE * edge * config.POSITION_SIZE_SCALE
        frac = max(0.01, min(raw_frac, config.MAX_EQUITY_PER_TRADE))
        bet_amt = mtm_eq * frac
    elif sizing_mode == "fractional":
        bet_amt = mtm_eq * config.FRAC_PER_TRADE
    else:  # "fixed"
        scale = max(0.1, min(edge * config.POSITION_SIZE_SCALE,
                             config.MAX_POSITION_SCALE))
        bet_amt = min(config.BASE_BET * scale, mtm_eq)

    # Apply vol targeting and DD scaling
    vol_scale = compute_vol_scale(state.get("daily_returns", []))
    bet_amt *= vol_scale * dd_scale

    # Confidence-weighted sizing (live only — not in backtest)
    if config.LIVE_CONFIDENCE_SIZING:
        confidence_scale = min(edge / 0.15, 1.5)
        bet_amt *= max(0.5, confidence_scale)

    if bet_amt < 10.0:
        return _entry_skip(symbol, "bet_small")

    # ── Entry ──
    entry_atr = float(last["atr14"])
    if np.isnan(entry_atr) or entry_atr <= 0:
        logger.warning("%s: invalid ATR (%.4f), skipping entry", symbol, entry_atr)
        return _entry_skip(symbol, "invalid_atr")
    ticker_price = float(last["close"])  # reference price before order
    _t_entry = time.monotonic()
    result = await execute_entry(symbol, direction, bet_amt, exec_)
    observe_entry_latency(time.monotonic() - _t_entry)
    if result is None:
        return _entry_skip(symbol, "entry_failed")

    entry_price = result["price"]
    qty = result["qty"]
    entry_fee = result.get("entry_fee", config.FEE_ENTRY)

    # SL/TP levels (computed early for schema-complete first save)
    if direction == 1:
        sl_price = entry_price - (entry_atr * config.SL_MULT)
        tp_price = entry_price + (entry_atr * config.TP_MULT)
    else:
        sl_price = entry_price + (entry_atr * config.SL_MULT)
        tp_price = entry_price - (entry_atr * config.TP_MULT)

    # Compute real vol_regime for first save (avoid hardcoded 0.5 on SIGKILL)
    _entry_vol_regime = float(last.get("vol_regime_pct", 0.5)) if "vol_regime_pct" in last.index else 0.5

    # Generate trade ID for log correlation
    trade_id = uuid4().hex[:12]

    # First save: schema-complete record survives SIGKILL/OOM
    positions[symbol] = {
        "trade_id": trade_id,
        "entry_price": entry_price, "direction": direction, "qty": qty,
        "entry_atr": entry_atr, "sl_price": sl_price, "tp_price": tp_price,
        "bet_amt": qty * entry_price,
        "bars_held": 0, "entry_time": datetime.now(timezone.utc).isoformat(),
        "entry_prob": p, "entry_funding_rate": 0.0,
        "funding_rates": [], "entry_vol_regime": _entry_vol_regime,
        "current_vol_regime": _entry_vol_regime,
        "entry_fee": entry_fee,
        "last_price": entry_price,
    }
    save_state(state)
    update_open_positions(len(state["positions"]))

    # Slippage tracking
    expected_slip = config.SLIPPAGE_ALPHA * (entry_atr / entry_price)
    actual_slip = abs(entry_price - ticker_price) / ticker_price
    slip_log = state.setdefault("slippage_log", [])
    slip_log.append({"symbol": symbol, "expected": expected_slip,
                     "actual": actual_slip,
                     "ts": datetime.now(timezone.utc).isoformat()})
    if len(slip_log) > 500:
        state["slippage_log"] = slip_log[-200:]

    # Store funding rate at entry for PnL calculation (same as backtest)
    funding_val = last.get("funding_rate")
    entry_funding = float(funding_val) if funding_val is not None and not np.isnan(float(funding_val)) else 0.0

    actual_notional = qty * entry_price

    # Second save: update with actual funding, vol_regime, notional
    positions[symbol].update({
        "bet_amt": actual_notional,
        "entry_funding_rate": entry_funding,
        "funding_rates": [entry_funding],
        "entry_vol_regime": _entry_vol_regime,
    })
    save_state(state)

    dir_str = "LONG" if direction == 1 else "SHORT"
    logger.info("[%s] %s ENTRY %s @ %.2f SL=%.2f TP=%.2f p=%.3f edge=%.3f amt=$%.0f",
                trade_id, symbol, dir_str, entry_price, sl_price, tp_price, p, edge, bet_amt)
    await notify(f"[{trade_id}] ENTRY {dir_str} {symbol} @ {entry_price:.2f} "
                 f"SL={sl_price:.2f} TP={tp_price:.2f} amt=${bet_amt:.0f}")
    return _result("entry", symbol, direction=dir_str.lower(), trade_id=trade_id)