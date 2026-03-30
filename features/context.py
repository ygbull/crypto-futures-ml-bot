import os
import numpy as np
import pandas as pd
import pandas_ta as ta
from typing import Tuple, List, Optional, Dict

import config

from features.helpers import _safe_logret, _zscore, _rolling_pct_rank, _HAS_NUMBA, M


def add_context_features(
        d: pd.DataFrame,
        feature_cols: List[str],
        htf_dfs: Optional[Dict[str, pd.DataFrame]] = None,
        dvol_df: Optional[pd.DataFrame] = None,
        macro_df: Optional[pd.DataFrame] = None,
        fear_greed_df: Optional[pd.DataFrame] = None,
        defi_tvl_df: Optional[pd.DataFrame] = None,
        blockchain_df: Optional[Dict[str, pd.DataFrame]] = None,
        btc_dvol_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Context features: HTF, interactions, advanced vol, macro, alt data, validation."""

    # ──────────────────────────────────────────────────────
    # HIGHER TIMEFRAME FEATURES (1h, 4h context)
    # ──────────────────────────────────────────────────────
    if htf_dfs:
        for tf_name, htf_df in htf_dfs.items():
            if htf_df is None or htf_df.empty:
                continue
            h = htf_df.copy().sort_values("timestamp")
            pfx = f"htf_{tf_name}_"

            # Compute HTF indicators
            h[pfx + "rsi14"] = ta.rsi(h["close"], length=14)
            htf_ema50 = ta.ema(h["close"], length=50)
            h[pfx + "trend"] = (h["close"] / htf_ema50 - 1.0).fillna(0.0)
            htf_atr = ta.atr(h["high"], h["low"], h["close"], length=14)
            h[pfx + "atr_norm"] = (htf_atr / h["close"]).fillna(0.0)
            h[pfx + "r1"] = _safe_logret(h["close"])
            h[pfx + "r6"] = np.log(h["close"] / h["close"].shift(6))
            # Bollinger %B on higher timeframe
            bb_m = h["close"].rolling(20).mean()
            bb_s = h["close"].rolling(20).std(ddof=0)
            h[pfx + "bb_pctb"] = ((h["close"] - (bb_m - 2.0 * bb_s)) /
                                   (4.0 * bb_s).replace(0, np.nan)).fillna(0.5)
            # Volume surge on HTF
            vmean = h["volume"].rolling(24).mean()
            h[pfx + "vol_ratio"] = (h["volume"] / vmean.replace(0, np.nan)).fillna(1.0)

            # Shift HTF timestamps forward by (htf_period - base_bar_period).
            # A 1h bar stamped 13:00 (closes 13:59) becomes 13:45, so:
            #   - merge_asof at 13:30 finds 12:45 (=12:00 bar) → correct, 13:00 incomplete
            #   - merge_asof at 13:45 finds 13:45 (=13:00 bar) → correct, just completed
            # This aligns training with live, where _drop_incomplete_bar removes
            # in-progress HTF bars and the boundary bar becomes visible at the
            # base bar coinciding with its close.
            _htf_delta = pd.Timedelta(tf_name) - pd.Timedelta(minutes=config.BAR_MINUTES)
            h["timestamp"] = h["timestamp"] + _htf_delta

            # Merge to 15m using merge_asof (HTF shift prevents timing)
            htf_cols = [c for c in h.columns if c.startswith(pfx)]
            d = pd.merge_asof(d, h[["timestamp"] + htf_cols], on="timestamp", direction="backward")
            for c in htf_cols:
                d[c] = d[c].fillna(0.0)
            feature_cols += htf_cols
        # Ensure neutral columns for any missing HTF timeframes
        for tf_name in config.HTF_TIMEFRAMES:
            pfx = f"htf_{tf_name}_"
            if not any(c.startswith(pfx) for c in feature_cols):
                for feat in ["rsi14", "trend", "atr_norm", "r1", "r6", "bb_pctb", "vol_ratio"]:
                    d[pfx + feat] = 0.0
                    feature_cols.append(pfx + feat)
    else:
        htf_cols: dict = {}
        for tf_name in config.HTF_TIMEFRAMES:
            pfx = f"htf_{tf_name}_"
            for feat in ["rsi14", "trend", "atr_norm", "r1", "r6", "bb_pctb", "vol_ratio"]:
                htf_cols[pfx + feat] = 0.0
        d = pd.concat([d, pd.DataFrame(htf_cols, index=d.index)], axis=1)
        feature_cols += list(htf_cols)

    # ──────────────────────────────────────────────────────
    # OI × FUNDING INTERACTION
    # ──────────────────────────────────────────────────────
    # Rising OI + extreme positive funding = crowded long (squeeze risk)
    # RSI-Volume interaction: extreme RSI with volume confirmation
    # Trend-volatility interaction: strong trend in low vol = breakout potential
    interact_cols = {
        "oi_funding_interact": (d["oi_pct_chg"] * d["funding_zscore"]).fillna(0.0),
        "rsi_vol_interact": ((d["rsi14"] / 100.0 - 0.5) * d["vol_z_24"]).fillna(0.0),
        "trend_vol_interact": (d["trendiness"] * (1.0 - d["vol_regime_pct"])).fillna(0.0),
    }
    d = pd.concat([d, pd.DataFrame(interact_cols, index=d.index)], axis=1)
    feature_cols += list(interact_cols)

    # ──────────────────────────────────────────────────────
    # ADVANCED VOLATILITY FEATURES
    # ──────────────────────────────────────────────────────
    # Garman-Klass volatility (uses OHLC, more efficient than close-to-close)
    log_hl = np.log(d["high"] / d["low"])
    log_co = np.log(d["close"] / d["open"])
    gk = 0.5 * log_hl ** 2 - (2.0 * np.log(2.0) - 1.0) * log_co ** 2
    gk_vol_24 = gk.rolling(24 * M).mean().clip(lower=0).pipe(np.sqrt)
    gk_vol_96 = gk.rolling(96 * M).mean().clip(lower=0).pipe(np.sqrt)
    # Volatility ratio (short/long) — detects volatility regime changes
    vol_ratio_24_96 = (d["r1_vol_24"] / d["r1_vol_96"].replace(0, np.nan)).fillna(1.0)
    vol_cols = {"gk_vol_24": gk_vol_24, "gk_vol_96": gk_vol_96, "vol_ratio_24_96": vol_ratio_24_96}
    d = pd.concat([d, pd.DataFrame(vol_cols, index=d.index)], axis=1)
    feature_cols += list(vol_cols)

    # ──────────────────────────────────────────────────────
    # DERIBIT DVOL (crypto VIX)
    # ──────────────────────────────────────────────────────
    if dvol_df is not None and not dvol_df.empty:
        dvol = dvol_df[["timestamp", "dvol"]].copy()
        dvol = dvol.sort_values("timestamp")
        d = pd.merge_asof(d, dvol, on="timestamp", direction="backward")
        d["dvol"] = d["dvol"].ffill().fillna(50.0)  # neutral ~50% IV
        _dvol_roll = d["dvol"].rolling(96 * M, min_periods=1)
        d["dvol_z"] = (d["dvol"] - _dvol_roll.mean()) / _dvol_roll.std().replace(0, 1)
        d["dvol_change"] = d["dvol"].diff(4 * M)  # 1-hour change
        d["dvol_change"] = d["dvol_change"].fillna(0.0)
        d["dvol_z"] = d["dvol_z"].fillna(0.0)
    else:
        dvol_cols = {"dvol": 50.0, "dvol_z": 0.0, "dvol_change": 0.0}
        d = pd.concat([d, pd.DataFrame(dvol_cols, index=d.index)], axis=1)
    feature_cols += ["dvol", "dvol_z", "dvol_change"]

    # Realized vs implied vol ratio (DVOL / annualized GK vol)
    _gk_annual = d["gk_vol_96"] * 100.0 * np.sqrt(365.25 * 24 * M)
    dvol_gk_ratio = (d["dvol"] / _gk_annual.replace(0, np.nan)).fillna(1.0).clip(0.1, 10.0)
    d = pd.concat([d, pd.DataFrame({"dvol_gk_ratio": dvol_gk_ratio}, index=d.index)], axis=1)
    feature_cols.append("dvol_gk_ratio")

    # ──────────────────────────────────────────────────────
    # BTC VARIANCE RISK PREMIUM (global context)
    # ──────────────────────────────────────────────────────
    if btc_dvol_df is not None and not btc_dvol_df.empty:
        bv = btc_dvol_df[["timestamp", "dvol"]].copy().sort_values("timestamp")
        d = pd.merge_asof(d, bv.rename(columns={"dvol": "btc_dvol_raw"}),
                           on="timestamp", direction="backward").copy()
        d["btc_dvol_raw"] = d["btc_dvol_raw"].ffill().fillna(50.0)

        if "btc_rv_30d_annual" in d.columns:
            d["btc_vrp"] = d["btc_dvol_raw"] - d["btc_rv_30d_annual"]
        else:
            d["btc_vrp"] = 0.0
        d["btc_vrp"] = d["btc_vrp"].fillna(0.0)
        d = d.drop(columns=["btc_dvol_raw"])
    else:
        d["btc_vrp"] = 0.0
    feature_cols.append("btc_vrp")

    # ──────────────────────────────────────────────────────
    # MACRO REGIME (VIX, DXY, yield curve — daily, forward-filled)
    # ──────────────────────────────────────────────────────
    if macro_df is not None and not macro_df.empty:
        macro = macro_df[["timestamp"] + [c for c in ["vix", "dxy", "yield_curve"] if c in macro_df.columns]].copy()
        macro = macro.sort_values("timestamp")
        d = pd.merge_asof(d, macro, on="timestamp", direction="backward")

        # VIX
        if "vix" in d.columns:
            d["vix"] = d["vix"].ffill().fillna(20.0)
            vix_z = ((d["vix"] - d["vix"].rolling(24 * M * 5, min_periods=1).mean()) /
                     d["vix"].rolling(24 * M * 5, min_periods=1).std().replace(0, 1)).fillna(0.0)
        else:
            d["vix"] = 20.0
            vix_z = pd.Series(0.0, index=d.index)

        # DXY rate of change (5-day)
        if "dxy" in d.columns:
            d["dxy"] = d["dxy"].ffill().fillna(100.0)
            dxy_roc = d["dxy"].pct_change(24 * M * 5).fillna(0.0)
        else:
            dxy_roc = pd.Series(0.0, index=d.index)

        # Yield curve (10Y - 3M)
        if "yield_curve" in d.columns:
            d["yield_curve"] = d["yield_curve"].ffill().fillna(0.0)
            yield_curve_z = ((d["yield_curve"] - d["yield_curve"].rolling(24 * M * 20, min_periods=1).mean()) /
                              d["yield_curve"].rolling(24 * M * 20, min_periods=1).std().replace(0, 1)).fillna(0.0)
        else:
            d["yield_curve"] = 0.0
            yield_curve_z = pd.Series(0.0, index=d.index)

        derived_cols = {"vix_z": vix_z, "dxy_roc": dxy_roc, "yield_curve_z": yield_curve_z}
        d = pd.concat([d, pd.DataFrame(derived_cols, index=d.index)], axis=1)
    else:
        macro_cols = {"vix": 20.0, "vix_z": 0.0, "dxy_roc": 0.0, "yield_curve": 0.0, "yield_curve_z": 0.0}
        d = pd.concat([d, pd.DataFrame(macro_cols, index=d.index)], axis=1)
    feature_cols += ["vix", "vix_z", "dxy_roc", "yield_curve", "yield_curve_z"]

    # ──────────────────────────────────────────────────────
    # FEAR & GREED INDEX (alternative.me, daily)
    # ──────────────────────────────────────────────────────
    if fear_greed_df is not None and not fear_greed_df.empty:
        fg = fear_greed_df[["timestamp", "fear_greed_raw"]].copy().sort_values("timestamp")
        d = pd.merge_asof(d, fg, on="timestamp", direction="backward")
        d["fear_greed"] = d["fear_greed_raw"].ffill().fillna(50.0) / 100.0
        d["fear_greed_z"] = _zscore(d["fear_greed"], 60 * M)
        d["fear_greed_change"] = d["fear_greed"].diff(5 * 24 * M).fillna(0.0)
    else:
        fg_cols = {"fear_greed": 0.5, "fear_greed_z": 0.0, "fear_greed_change": 0.0}
        d = pd.concat([d, pd.DataFrame(fg_cols, index=d.index)], axis=1)
    feature_cols += ["fear_greed", "fear_greed_z", "fear_greed_change"]

    # ──────────────────────────────────────────────────────
    # DEFI TVL (DeFi Llama, daily)
    # ──────────────────────────────────────────────────────
    if defi_tvl_df is not None and not defi_tvl_df.empty:
        tvl = defi_tvl_df[["timestamp", "defi_tvl"]].copy().sort_values("timestamp")
        d = pd.merge_asof(d, tvl, on="timestamp", direction="backward")
        d["defi_tvl"] = d["defi_tvl"].ffill().fillna(0.0)
        d["defi_tvl_change_7d"] = d["defi_tvl"].pct_change(7 * 24 * M).fillna(0.0)
        d["defi_tvl_z"] = _zscore(d["defi_tvl"], 30 * 24 * M)
    else:
        tvl_cols = {"defi_tvl_change_7d": 0.0, "defi_tvl_z": 0.0}
        d = pd.concat([d, pd.DataFrame(tvl_cols, index=d.index)], axis=1)
    feature_cols += ["defi_tvl_change_7d", "defi_tvl_z"]

    # ──────────────────────────────────────────────────────
    # ON-CHAIN DATA (blockchain.info, daily, BTC-specific)
    # ──────────────────────────────────────────────────────
    if blockchain_df and isinstance(blockchain_df, dict):
        for metric, bc_df in blockchain_df.items():
            if bc_df is not None and not bc_df.empty:
                col = metric.replace("-", "_")
                bc = bc_df[["timestamp", col]].copy().sort_values("timestamp")
                d = pd.merge_asof(d, bc, on="timestamp", direction="backward")
                d[col] = d[col].ffill().fillna(0.0)
                # 30-day rate of change
                roc_col = f"{col}_roc_30d"
                d[roc_col] = d[col].pct_change(30 * 24 * M).fillna(0.0)
                feature_cols.append(roc_col)
    else:
        bc_cols = {f"{metric}_roc_30d": 0.0 for metric in ["hash_rate", "n_unique_addresses"]}
        d = pd.concat([d, pd.DataFrame(bc_cols, index=d.index)], axis=1)
        feature_cols += list(bc_cols)

    # ──────────────────────────────────────────────────────
    # EXCHANGE NET FLOW PROXY (derived from existing data)
    # ──────────────────────────────────────────────────────
    if "oi_pct_chg" in d.columns and "taker_buy_ratio" in d.columns:
        flow_proxy = (d["oi_pct_chg"] * (d["taker_buy_ratio"] - 0.5)).fillna(0.0)
    else:
        flow_proxy = pd.Series(0.0, index=d.index)
    d = pd.concat([d, pd.DataFrame({"flow_proxy": flow_proxy}, index=d.index)], axis=1)
    feature_cols.append("flow_proxy")

    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=feature_cols).reset_index(drop=True)

    # Validate no mid-series temporal gaps (Bug #3 safety net)
    if len(d) > 1 and "timestamp" in d.columns:
        expected_delta = pd.Timedelta(minutes=config.BAR_MINUTES)
        gaps = d["timestamp"].diff().dropna()
        n_gaps = int((gaps > expected_delta * 1.5).sum())
        if n_gaps > 0:
            import logging as _logging
            _msg = (f"features: {n_gaps} temporal gaps detected after dropna — "
                    f"labels would be corrupted. Check for mid-series inf/NaN.")
            if os.getenv("STRICT_TEMPORAL_CHECK", "1") == "1":
                raise ValueError(_msg)
            _logging.getLogger("features").warning(_msg)

    return d, feature_cols