import numpy as np
import pandas as pd
import pandas_ta as ta
from typing import Tuple, List, Optional, Dict

import config

M = config.BAR_MULT  # bars per hour — multiply all hour-based windows


def _safe_logret(a: pd.Series) -> pd.Series:
    return np.log(a / a.shift(1).replace(0, np.nan))


def add_features(
        df: pd.DataFrame,
        btc_df: Optional[pd.DataFrame] = None,
        funding_df: Optional[pd.DataFrame] = None,
        oi_df: Optional[pd.DataFrame] = None,
        cross_dfs: Optional[Dict[str, pd.DataFrame]] = None,
        htf_dfs: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Feature engineering with BAR_MULT-scaled windows.
    All features at time t use only data <= t.
    """
    d = df.copy()
    d = d.sort_values("timestamp").reset_index(drop=True)

    # --- returns / vol ---
    d["r1"] = _safe_logret(d["close"])
    for k in [3, 6, 12, 24]:
        d[f"r{k}"] = np.log(d["close"] / d["close"].shift(k * M))

    for n in [24, 48, 96]:
        d[f"r1_mean_{n}"] = d["r1"].rolling(n * M).mean()
        d[f"r1_vol_{n}"] = d["r1"].rolling(n * M).std(ddof=0)

    d["range_hl"] = (d["high"] - d["low"]) / d["close"]
    d["body_co"] = (d["close"] - d["open"]) / d["open"]

    # --- TA indicators (scaled periods) ---
    d["atr14"] = ta.atr(d["high"], d["low"], d["close"], length=14 * M)
    d["rsi7"] = ta.rsi(d["close"], length=7 * M)
    d["rsi14"] = ta.rsi(d["close"], length=14 * M)

    ema20 = ta.ema(d["close"], length=20 * M)
    ema50 = ta.ema(d["close"], length=50 * M)
    ema200 = ta.ema(d["close"], length=200 * M)

    d["ema20"] = ema20
    d["ema50"] = ema50
    d["ema200"] = ema200

    d["ema20_50"] = ema20 - ema50
    d["ema50_200"] = ema50 - ema200

    d["px_over_ema50"] = d["close"] / ema50 - 1.0
    d["px_over_ema200"] = d["close"] / ema200 - 1.0

    d["ema20_slope5"] = ema20 - ema20.shift(5 * M)

    macd = ta.macd(d["close"], fast=12 * M, slow=26 * M, signal=9 * M)
    if macd is not None and not macd.empty:
        d["macd"] = macd.iloc[:, 0]
        d["macd_sig"] = macd.iloc[:, 1]
        d["macd_hist"] = macd.iloc[:, 2]
    else:
        d["macd"] = d["macd_sig"] = d["macd_hist"] = np.nan

    adx = ta.adx(d["high"], d["low"], d["close"], length=14 * M)
    if adx is not None and not adx.empty:
        d["adx14"] = adx.iloc[:, 0]
    else:
        d["adx14"] = np.nan

    # --- Bollinger Bands ---
    bb_mid = d["close"].rolling(20 * M).mean()
    bb_std = d["close"].rolling(20 * M).std(ddof=0)
    d["bb_pctb"] = (d["close"] - (bb_mid - 2.0 * bb_std)) / (4.0 * bb_std).replace(0, np.nan)
    d["bb_width"] = (4.0 * bb_std) / bb_mid

    # --- Rate of Change ---
    for k in [6, 12]:
        d[f"roc_{k}"] = d["close"].pct_change(k * M)

    # --- Time features ---
    if pd.api.types.is_datetime64_any_dtype(d["timestamp"]):
        d["hour"] = d["timestamp"].dt.hour / 23.0
        d["day_of_week"] = d["timestamp"].dt.dayofweek / 6.0
    else:
        d["hour"] = d["day_of_week"] = 0.0

    # --- Volume ---
    for n in [24, 48]:
        vmean = d["volume"].rolling(n * M).mean()
        vstd = d["volume"].rolling(n * M).std(ddof=0)
        d[f"vol_z_{n}"] = (d["volume"] - vmean) / vstd.replace(0, np.nan)

    obv = ta.obv(d["close"], d["volume"])
    d["obv"] = obv
    d["obv_chg"] = obv.diff()

    # --- Regime ---
    d["trendiness"] = d["ema20_50"].abs() / d["atr14"]

    vol96 = d["r1_vol_96"]
    win = 192 * M
    # Vectorized rolling percentile rank: count how many values in window are <= current
    d["vol_regime_pct"] = vol96.rolling(win).apply(
        lambda x: np.sum(x <= x[-1]) / len(x), raw=True
    )

    d["ema20_50_atr"] = d["ema20_50"] / d["atr14"]
    d["px_ema50_atr"] = (d["close"] - d["ema50"]) / d["atr14"]

    # Base feature list
    feature_cols = [
        "r1", "r3", "r6", "r12", "r24",
        "r1_mean_24", "r1_mean_48", "r1_mean_96",
        "r1_vol_24", "r1_vol_48", "r1_vol_96",
        "range_hl", "body_co",
        "atr14", "rsi7", "rsi14",
        "ema20_50", "ema50_200",
        "px_over_ema50", "px_over_ema200",
        "ema20_slope5",
        "macd", "macd_sig", "macd_hist",
        "adx14",
        "bb_pctb", "bb_width",
        "roc_6", "roc_12",
        "hour", "day_of_week",
        "vol_z_24", "vol_z_48",
        "obv_chg",
        "trendiness", "vol_regime_pct",
        "ema20_50_atr", "px_ema50_atr",
    ]

    # ──────────────────────────────────────────────────────
    # FUNDING RATE FEATURES
    # ──────────────────────────────────────────────────────
    if funding_df is not None and not funding_df.empty:
        fr = funding_df[["timestamp", "funding_rate"]].copy().sort_values("timestamp")
        # Merge: each candle gets the most recent funding rate (no timing)
        d = pd.merge_asof(d, fr, on="timestamp", direction="backward")

        d["funding_rate"] = d["funding_rate"].fillna(0.0)
        # Cumulative funding over ~24h (3 settlements)
        d["funding_cumsum_3"] = d["funding_rate"].rolling(3, min_periods=1).sum()
        # Z-score of funding rate
        fr_mean = d["funding_rate"].rolling(72, min_periods=10).mean()
        fr_std = d["funding_rate"].rolling(72, min_periods=10).std()
        d["funding_zscore"] = (d["funding_rate"] - fr_mean) / fr_std.replace(0, np.nan)
        d["funding_zscore"] = d["funding_zscore"].fillna(0.0)

        feature_cols += ["funding_rate", "funding_cumsum_3", "funding_zscore"]
    else:
        # Fill with neutral values so feature_cols stays consistent
        d["funding_rate"] = d["funding_cumsum_3"] = d["funding_zscore"] = 0.0
        feature_cols += ["funding_rate", "funding_cumsum_3", "funding_zscore"]

    # ──────────────────────────────────────────────────────
    # OPEN INTEREST FEATURES
    # ──────────────────────────────────────────────────────
    if oi_df is not None and not oi_df.empty:
        oi = oi_df[["timestamp", "open_interest"]].copy().sort_values("timestamp")
        d = pd.merge_asof(d, oi, on="timestamp", direction="backward")

        d["open_interest"] = d["open_interest"].ffill()
        d["oi_pct_chg"] = d["open_interest"].pct_change(1).fillna(0.0)
        d["oi_pct_chg_24"] = d["open_interest"].pct_change(24 * M).fillna(0.0)
        oi_mean = d["open_interest"].rolling(96 * M, min_periods=10).mean()
        oi_std = d["open_interest"].rolling(96 * M, min_periods=10).std()
        d["oi_zscore"] = (d["open_interest"] - oi_mean) / oi_std.replace(0, np.nan)
        d["oi_zscore"] = d["oi_zscore"].fillna(0.0)
        # OI-price divergence: price up + OI down = weak rally
        d["oi_price_div"] = np.sign(d["r1"]) * np.sign(d["oi_pct_chg"]) * -1.0
        d["oi_price_div"] = d["oi_price_div"].fillna(0.0)

        feature_cols += ["oi_pct_chg", "oi_pct_chg_24", "oi_zscore", "oi_price_div"]
    else:
        d["oi_pct_chg"] = d["oi_pct_chg_24"] = d["oi_zscore"] = d["oi_price_div"] = 0.0
        feature_cols += ["oi_pct_chg", "oi_pct_chg_24", "oi_zscore", "oi_price_div"]

    # ──────────────────────────────────────────────────────
    # CROSS-EXCHANGE SPREAD FEATURES
    # ──────────────────────────────────────────────────────
    if cross_dfs:
        for exch_id, xdf in cross_dfs.items():
            col_close = f"{exch_id}_close"
            if xdf is not None and not xdf.empty:
                xdf_slim = xdf[["timestamp", "close"]].copy().sort_values("timestamp")
                xdf_slim = xdf_slim.rename(columns={"close": col_close})
                d = pd.merge_asof(d, xdf_slim, on="timestamp", direction="backward")
            else:
                d[col_close] = np.nan

            d[col_close] = d[col_close].fillna(d["close"])  # fallback to Binance price
            d[f"spread_{exch_id}"] = (d["close"] - d[col_close]) / d["close"]

            sp_mean = d[f"spread_{exch_id}"].rolling(96 * M, min_periods=10).mean()
            sp_std = d[f"spread_{exch_id}"].rolling(96 * M, min_periods=10).std()
            d[f"spread_{exch_id}_z"] = (d[f"spread_{exch_id}"] - sp_mean) / sp_std.replace(0, np.nan)
            d[f"spread_{exch_id}_z"] = d[f"spread_{exch_id}_z"].fillna(0.0)

            feature_cols += [f"spread_{exch_id}", f"spread_{exch_id}_z"]
    else:
        # Fill neutral
        for exch_id in config.CROSS_EXCHANGES:
            d[f"spread_{exch_id}"] = d[f"spread_{exch_id}_z"] = 0.0
            feature_cols += [f"spread_{exch_id}", f"spread_{exch_id}_z"]

    # ──────────────────────────────────────────────────────
    # BTC MARKET CONTEXT (for altcoins)
    # ──────────────────────────────────────────────────────
    if btc_df is not None and not btc_df.empty:
        btc = btc_df[["timestamp", "close", "volume"]].copy().sort_values("timestamp")
        btc = btc.rename(columns={"close": "btc_close", "volume": "btc_volume"})
        btc["btc_r1"] = _safe_logret(btc["btc_close"])
        btc["btc_r12"] = np.log(btc["btc_close"] / btc["btc_close"].shift(12 * M))
        btc["btc_vol_96"] = btc["btc_r1"].rolling(96 * M).std(ddof=0)

        d = d.merge(btc[["timestamp", "btc_close", "btc_volume", "btc_r1", "btc_r12", "btc_vol_96"]],
                    on="timestamp", how="left")

        d["rel_r1"] = d["r1"] - d["btc_r1"]
        d["corr_btc_30"] = d["r1"].rolling(30 * M).corr(d["btc_r1"])
        d["beta_btc_30"] = d["r1"].rolling(30 * M).cov(d["btc_r1"]) / d["btc_r1"].rolling(30 * M).var()
        coin_vol_chg = d["volume"] / d["volume"].shift(1).replace(0, np.nan)
        btc_vol_chg = d["btc_volume"] / d["btc_volume"].shift(1).replace(0, np.nan)
        d["vol_divergence"] = coin_vol_chg - btc_vol_chg

        feature_cols += [
            "btc_r1", "btc_r12", "btc_vol_96",
            "rel_r1", "corr_btc_30", "beta_btc_30", "vol_divergence"
        ]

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

            # Merge to 15m using merge_asof (no timing)
            htf_cols = [c for c in h.columns if c.startswith(pfx)]
            d = pd.merge_asof(d, h[["timestamp"] + htf_cols], on="timestamp", direction="backward")
            for c in htf_cols:
                d[c] = d[c].fillna(0.0)
            feature_cols += htf_cols
    else:
        for tf_name in config.HTF_TIMEFRAMES:
            pfx = f"htf_{tf_name}_"
            for feat in ["rsi14", "trend", "atr_norm", "r1", "r6", "bb_pctb", "vol_ratio"]:
                d[pfx + feat] = 0.0
                feature_cols.append(pfx + feat)

    # ──────────────────────────────────────────────────────
    # ADVANCED VOLATILITY FEATURES
    # ──────────────────────────────────────────────────────
    # Garman-Klass volatility (uses OHLC, more efficient than close-to-close)
    log_hl = np.log(d["high"] / d["low"])
    log_co = np.log(d["close"] / d["open"])
    gk = 0.5 * log_hl ** 2 - (2.0 * np.log(2.0) - 1.0) * log_co ** 2
    d["gk_vol_24"] = gk.rolling(24 * M).mean().pipe(np.sqrt)
    d["gk_vol_96"] = gk.rolling(96 * M).mean().pipe(np.sqrt)
    feature_cols += ["gk_vol_24", "gk_vol_96"]

    # Volatility ratio (short/long) — detects volatility regime changes
    d["vol_ratio_24_96"] = d["r1_vol_24"] / d["r1_vol_96"].replace(0, np.nan)
    d["vol_ratio_24_96"] = d["vol_ratio_24_96"].fillna(1.0)
    feature_cols.append("vol_ratio_24_96")

    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=feature_cols).reset_index(drop=True)

    return d, feature_cols