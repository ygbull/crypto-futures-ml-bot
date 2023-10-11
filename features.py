import numpy as np
import pandas as pd
import pandas_ta as ta
from typing import Tuple, List, Optional, Dict

import config

M = config.BAR_MULT  # bars per hour — multiply all hour-based windows

try:
    from numba import njit

    @njit(cache=True)
    def _rolling_pct_rank(arr, win):
        """Numba-compiled rolling percentile rank — ~50x faster than rolling().apply()."""
        n = len(arr)
        out = np.empty(n)
        for i in range(n):
            if i < win - 1:
                out[i] = np.nan
                continue
            val = arr[i]
            if val != val:  # NaN check (numba-compatible)
                out[i] = np.nan
                continue
            cnt = 0
            tot = 0
            for j in range(i - win + 1, i + 1):
                v = arr[j]
                if v == v:  # not NaN
                    tot += 1
                    if v <= val:
                        cnt += 1
            out[i] = cnt / tot if tot > 0 else np.nan
        return out

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


def _safe_logret(a: pd.Series) -> pd.Series:
    return np.log(a / a.shift(1).replace(0, np.nan))


def add_features(
        df: pd.DataFrame,
        btc_df: Optional[pd.DataFrame] = None,
        funding_df: Optional[pd.DataFrame] = None,
        oi_df: Optional[pd.DataFrame] = None,
        cross_dfs: Optional[Dict[str, pd.DataFrame]] = None,
        taker_vol_df: Optional[pd.DataFrame] = None,
        ls_ratio_df: Optional[pd.DataFrame] = None,
        htf_dfs: Optional[Dict[str, pd.DataFrame]] = None,
        dvol_df: Optional[pd.DataFrame] = None,
        macro_df: Optional[pd.DataFrame] = None,
        liq_df: Optional[pd.DataFrame] = None,
        fear_greed_df: Optional[pd.DataFrame] = None,
        defi_tvl_df: Optional[pd.DataFrame] = None,
        blockchain_df: Optional[Dict[str, pd.DataFrame]] = None,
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

    # Rolling VWAP deviation (backward-only) — added to feature_cols below after init
    _cumvol = d["volume"].rolling(96 * M, min_periods=1).sum()
    _cum_pv = (d["close"] * d["volume"]).rolling(96 * M, min_periods=1).sum()
    _vwap = _cum_pv / _cumvol.replace(0, np.nan)
    d["vwap_deviation"] = ((d["close"] - _vwap) / d["atr14"]).fillna(0.0)

    # --- Regime ---
    d["trendiness"] = d["ema20_50"].abs() / d["atr14"]

    vol96 = d["r1_vol_96"]
    win = 192 * M
    # Rolling percentile rank: fraction of window values <= current value
    if _HAS_NUMBA:
        d["vol_regime_pct"] = pd.Series(
            _rolling_pct_rank(vol96.values, win), index=d.index
        )
    else:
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
        "vwap_deviation",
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
        _BPS = 8 * M  # bars per funding settlement (8 hours)
        d["funding_cumsum_3"] = d["funding_rate"].rolling(3 * _BPS, min_periods=1).sum()
        # Z-score of funding rate
        fr_mean = d["funding_rate"].rolling(72 * M, min_periods=10).mean()
        fr_std = d["funding_rate"].rolling(72 * M, min_periods=10).std()
        d["funding_zscore"] = (d["funding_rate"] - fr_mean) / fr_std.replace(0, np.nan)
        d["funding_zscore"] = d["funding_zscore"].fillna(0.0)

        # Funding rate momentum (rate of change)
        d["funding_delta_3"] = d["funding_rate"].diff(3 * _BPS).fillna(0.0)
        d["funding_delta_12"] = d["funding_rate"].diff(12 * _BPS).fillna(0.0)

        feature_cols += ["funding_rate", "funding_cumsum_3", "funding_zscore",
                         "funding_delta_3", "funding_delta_12"]
    else:
        # Fill with neutral values so feature_cols stays consistent
        d["funding_rate"] = d["funding_cumsum_3"] = d["funding_zscore"] = 0.0
        d["funding_delta_3"] = d["funding_delta_12"] = 0.0
        feature_cols += ["funding_rate", "funding_cumsum_3", "funding_zscore",
                         "funding_delta_3", "funding_delta_12"]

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
    # TAKER BUY VOLUME FEATURES
    # ──────────────────────────────────────────────────────
    if taker_vol_df is not None and not taker_vol_df.empty:
        tv = taker_vol_df[["timestamp", "taker_buy_vol", "total_vol"]].copy()
        tv = tv.dropna(subset=["timestamp"]).sort_values("timestamp")
        d = pd.merge_asof(d, tv, on="timestamp", direction="backward")

        d["taker_buy_vol"] = d["taker_buy_vol"].fillna(0.0)
        d["total_vol"] = d["total_vol"].fillna(0.0)
        d["taker_buy_ratio"] = (d["taker_buy_vol"] / d["total_vol"].replace(0, np.nan)).fillna(0.5)
        # Z-score of taker buy ratio
        tbr_mean = d["taker_buy_ratio"].rolling(96 * M, min_periods=10).mean()
        tbr_std = d["taker_buy_ratio"].rolling(96 * M, min_periods=10).std()
        d["taker_buy_ratio_z"] = (d["taker_buy_ratio"] - tbr_mean) / tbr_std.replace(0, np.nan)
        d["taker_buy_ratio_z"] = d["taker_buy_ratio_z"].fillna(0.0)

        feature_cols += ["taker_buy_ratio", "taker_buy_ratio_z"]
    else:
        d["taker_buy_ratio"] = 0.5
        d["taker_buy_ratio_z"] = 0.0
        feature_cols += ["taker_buy_ratio", "taker_buy_ratio_z"]

    # ──────────────────────────────────────────────────────
    # LONG/SHORT RATIO FEATURES
    # ──────────────────────────────────────────────────────
    if ls_ratio_df is not None and not ls_ratio_df.empty:
        ls = ls_ratio_df[["timestamp", "long_short_ratio"]].copy().sort_values("timestamp")
        d = pd.merge_asof(d, ls, on="timestamp", direction="backward")

        d["ls_ratio"] = d["long_short_ratio"].fillna(1.0)
        d["ls_ratio_log"] = np.log(d["ls_ratio"].replace(0, np.nan)).fillna(0.0)
        # Z-score over ~3 days of 15m bars
        ls_mean = d["ls_ratio_log"].rolling(288 * M, min_periods=10).mean()
        ls_std = d["ls_ratio_log"].rolling(288 * M, min_periods=10).std()
        d["ls_ratio_z"] = (d["ls_ratio_log"] - ls_mean) / ls_std.replace(0, np.nan)
        d["ls_ratio_z"] = d["ls_ratio_z"].fillna(0.0)

        feature_cols += ["ls_ratio", "ls_ratio_log", "ls_ratio_z"]
    else:
        d["ls_ratio"] = 1.0
        d["ls_ratio_log"] = d["ls_ratio_z"] = 0.0
        feature_cols += ["ls_ratio", "ls_ratio_log", "ls_ratio_z"]

    # ──────────────────────────────────────────────────────
    # LIQUIDATION FEATURES
    # ──────────────────────────────────────────────────────
    if liq_df is not None and not liq_df.empty:
        liq = liq_df[["timestamp", "total_liq_volume", "long_liq_volume",
                       "short_liq_volume", "liq_count", "large_liq_count"]].copy()
        liq = liq.sort_values("timestamp")
        d = pd.merge_asof(d, liq, on="timestamp", direction="backward")

        d["total_liq_volume"] = d["total_liq_volume"].fillna(0.0)
        d["long_liq_volume"] = d["long_liq_volume"].fillna(0.0)
        d["short_liq_volume"] = d["short_liq_volume"].fillna(0.0)
        d["liq_count"] = d["liq_count"].fillna(0.0)
        d["large_liq_count"] = d["large_liq_count"].fillna(0.0)

        # Imbalance: which side is getting liquidated more
        d["liq_imbalance"] = (d["long_liq_volume"] - d["short_liq_volume"]) / (d["total_liq_volume"] + 1.0)
        # Z-score of total liquidation volume
        lv_mean = d["total_liq_volume"].rolling(96 * M, min_periods=10).mean()
        lv_std = d["total_liq_volume"].rolling(96 * M, min_periods=10).std()
        d["liq_volume_z"] = (d["total_liq_volume"] - lv_mean) / lv_std.replace(0, np.nan)
        d["liq_volume_z"] = d["liq_volume_z"].fillna(0.0)
        # Liquidation intensity: liq count relative to normal volume
        liq_intensity_raw = d["liq_count"] / (d["volume"] + 1.0)
        li_mean = liq_intensity_raw.rolling(96 * M, min_periods=10).mean()
        li_std = liq_intensity_raw.rolling(96 * M, min_periods=10).std()
        d["liq_intensity"] = (liq_intensity_raw - li_mean) / li_std.replace(0, np.nan)
        d["liq_intensity"] = d["liq_intensity"].fillna(0.0)
        # Large liquidation ratio
        d["large_liq_ratio"] = d["large_liq_count"] / (d["liq_count"] + 1.0)
        # Price-liquidation divergence
        d["liq_price_div"] = np.sign(d["r1"]) * np.sign(d["liq_imbalance"]) * -1.0
        d["liq_price_div"] = d["liq_price_div"].fillna(0.0)

        # Liquidation acceleration (momentum of liquidation volume)
        _liq_accel = d["total_liq_volume"].diff().diff().fillna(0.0).abs()
        _la_mean = _liq_accel.rolling(96 * M, min_periods=10).mean()
        _la_std = _liq_accel.rolling(96 * M, min_periods=10).std()
        d["liq_accel_z"] = ((_liq_accel - _la_mean) / _la_std.replace(0, np.nan)).fillna(0.0)

        feature_cols += ["liq_imbalance", "liq_volume_z", "liq_intensity",
                         "large_liq_ratio", "liq_price_div", "liq_accel_z"]
    else:
        d["liq_imbalance"] = d["liq_volume_z"] = d["liq_intensity"] = 0.0
        d["large_liq_ratio"] = d["liq_price_div"] = d["liq_accel_z"] = 0.0
        feature_cols += ["liq_imbalance", "liq_volume_z", "liq_intensity",
                         "large_liq_ratio", "liq_price_div", "liq_accel_z"]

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

            # Spread rate-of-change (1-hour momentum of spread)
            d[f"spread_{exch_id}_roc"] = d[f"spread_{exch_id}"].diff(4 * M).fillna(0.0)

            feature_cols += [f"spread_{exch_id}", f"spread_{exch_id}_z", f"spread_{exch_id}_roc"]
    else:
        # Fill neutral
        for exch_id in config.CROSS_EXCHANGES:
            d[f"spread_{exch_id}"] = d[f"spread_{exch_id}_z"] = d[f"spread_{exch_id}_roc"] = 0.0
            feature_cols += [f"spread_{exch_id}", f"spread_{exch_id}_z", f"spread_{exch_id}_roc"]

    # ──────────────────────────────────────────────────────
    # BTC MARKET CONTEXT (for altcoins)
    # ──────────────────────────────────────────────────────
    if btc_df is not None and not btc_df.empty:
        btc = btc_df[["timestamp", "close", "volume"]].copy().sort_values("timestamp")
        btc = btc.rename(columns={"close": "btc_close", "volume": "btc_volume"})
        btc["btc_r1"] = _safe_logret(btc["btc_close"])
        btc["btc_r12"] = np.log(btc["btc_close"] / btc["btc_close"].shift(12 * M))
        btc["btc_vol_96"] = btc["btc_r1"].rolling(96 * M).std(ddof=0)

        btc_right = btc[["timestamp", "btc_close", "btc_volume", "btc_r1", "btc_r12", "btc_vol_96"]].dropna(subset=["timestamp"]).sort_values("timestamp")
        d = pd.merge_asof(
            d.sort_values("timestamp"),
            btc_right,
            on="timestamp", direction="backward",
        )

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
    # OI × FUNDING INTERACTION
    # ──────────────────────────────────────────────────────
    # Rising OI + extreme positive funding = crowded long (squeeze risk)
    d["oi_funding_interact"] = d["oi_pct_chg"] * d["funding_zscore"]
    d["oi_funding_interact"] = d["oi_funding_interact"].fillna(0.0)
    feature_cols.append("oi_funding_interact")

    # RSI-Volume interaction: extreme RSI with volume confirmation
    d["rsi_vol_interact"] = ((d["rsi14"] / 100.0 - 0.5) * d["vol_z_24"]).fillna(0.0)
    feature_cols.append("rsi_vol_interact")

    # Trend-volatility interaction: strong trend in low vol = breakout potential
    d["trend_vol_interact"] = (d["trendiness"] * (1.0 - d["vol_regime_pct"])).fillna(0.0)
    feature_cols.append("trend_vol_interact")

    # ──────────────────────────────────────────────────────
    # ADVANCED VOLATILITY FEATURES
    # ──────────────────────────────────────────────────────
    # Garman-Klass volatility (uses OHLC, more efficient than close-to-close)
    log_hl = np.log(d["high"] / d["low"])
    log_co = np.log(d["close"] / d["open"])
    gk = 0.5 * log_hl ** 2 - (2.0 * np.log(2.0) - 1.0) * log_co ** 2
    d["gk_vol_24"] = gk.rolling(24 * M).mean().clip(lower=0).pipe(np.sqrt)
    d["gk_vol_96"] = gk.rolling(96 * M).mean().clip(lower=0).pipe(np.sqrt)
    feature_cols += ["gk_vol_24", "gk_vol_96"]

    # Volatility ratio (short/long) — detects volatility regime changes
    d["vol_ratio_24_96"] = d["r1_vol_24"] / d["r1_vol_96"].replace(0, np.nan)
    d["vol_ratio_24_96"] = d["vol_ratio_24_96"].fillna(1.0)
    feature_cols.append("vol_ratio_24_96")

    # ──────────────────────────────────────────────────────
    # DERIBIT DVOL (crypto VIX)
    # ──────────────────────────────────────────────────────
    if dvol_df is not None and not dvol_df.empty:
        dvol = dvol_df[["timestamp", "dvol"]].copy()
        dvol = dvol.sort_values("timestamp")
        d = pd.merge_asof(d, dvol, on="timestamp", direction="backward")
        d["dvol"] = d["dvol"].ffill().fillna(50.0)  # neutral ~50% IV
        d["dvol_z"] = (d["dvol"] - d["dvol"].rolling(96 * M, min_periods=1).mean()) / \
                       d["dvol"].rolling(96 * M, min_periods=1).std().replace(0, 1)
        d["dvol_change"] = d["dvol"].diff(4 * M)  # 1-hour change
        d["dvol_change"] = d["dvol_change"].fillna(0.0)
        d["dvol_z"] = d["dvol_z"].fillna(0.0)
    else:
        d["dvol"] = 50.0
        d["dvol_z"] = 0.0
        d["dvol_change"] = 0.0
    feature_cols += ["dvol", "dvol_z", "dvol_change"]

    # Realized vs implied vol ratio (DVOL / annualized GK vol)
    _gk_annual = d["gk_vol_96"] * 100.0 * np.sqrt(365.25 * 24 * M)
    d["dvol_gk_ratio"] = (d["dvol"] / _gk_annual.replace(0, np.nan)).fillna(1.0).clip(0.1, 10.0)
    feature_cols.append("dvol_gk_ratio")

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
            d["vix_z"] = (d["vix"] - d["vix"].rolling(96 * M * 5, min_periods=1).mean()) / \
                          d["vix"].rolling(96 * M * 5, min_periods=1).std().replace(0, 1)
            d["vix_z"] = d["vix_z"].fillna(0.0)
        else:
            d["vix"] = 20.0
            d["vix_z"] = 0.0

        # DXY rate of change (5-day)
        if "dxy" in d.columns:
            d["dxy"] = d["dxy"].ffill().fillna(100.0)
            d["dxy_roc"] = d["dxy"].pct_change(96 * M * 5)  # 5-day change
            d["dxy_roc"] = d["dxy_roc"].fillna(0.0)
        else:
            d["dxy_roc"] = 0.0

        # Yield curve (10Y - 3M)
        if "yield_curve" in d.columns:
            d["yield_curve"] = d["yield_curve"].ffill().fillna(0.0)
            d["yield_curve_z"] = (d["yield_curve"] - d["yield_curve"].rolling(96 * M * 20, min_periods=1).mean()) / \
                                  d["yield_curve"].rolling(96 * M * 20, min_periods=1).std().replace(0, 1)
            d["yield_curve_z"] = d["yield_curve_z"].fillna(0.0)
        else:
            d["yield_curve"] = 0.0
            d["yield_curve_z"] = 0.0
    else:
        d["vix"] = 20.0
        d["vix_z"] = 0.0
        d["dxy_roc"] = 0.0
        d["yield_curve"] = 0.0
        d["yield_curve_z"] = 0.0
    feature_cols += ["vix", "vix_z", "dxy_roc", "yield_curve", "yield_curve_z"]

    # ──────────────────────────────────────────────────────
    # FEAR & GREED INDEX (alternative.me, daily)
    # ──────────────────────────────────────────────────────
    if fear_greed_df is not None and not fear_greed_df.empty:
        fg = fear_greed_df[["timestamp", "fear_greed_raw"]].copy().sort_values("timestamp")
        d = pd.merge_asof(d, fg, on="timestamp", direction="backward")
        d["fear_greed"] = d["fear_greed_raw"].ffill().fillna(50.0) / 100.0
        fg_mean = d["fear_greed"].rolling(60 * M, min_periods=10).mean()
        fg_std = d["fear_greed"].rolling(60 * M, min_periods=10).std()
        d["fear_greed_z"] = (d["fear_greed"] - fg_mean) / fg_std.replace(0, np.nan)
        d["fear_greed_z"] = d["fear_greed_z"].fillna(0.0)
        d["fear_greed_change"] = d["fear_greed"].diff(5 * 96 * M).fillna(0.0)
    else:
        d["fear_greed"] = 0.5
        d["fear_greed_z"] = 0.0
        d["fear_greed_change"] = 0.0
    feature_cols += ["fear_greed", "fear_greed_z", "fear_greed_change"]

    # ──────────────────────────────────────────────────────
    # DEFI TVL (DeFi Llama, daily)
    # ──────────────────────────────────────────────────────
    if defi_tvl_df is not None and not defi_tvl_df.empty:
        tvl = defi_tvl_df[["timestamp", "defi_tvl"]].copy().sort_values("timestamp")
        d = pd.merge_asof(d, tvl, on="timestamp", direction="backward")
        d["defi_tvl"] = d["defi_tvl"].ffill().fillna(0.0)
        d["defi_tvl_change_7d"] = d["defi_tvl"].pct_change(7 * 96 * M).fillna(0.0)
        tvl_mean = d["defi_tvl"].rolling(30 * 96 * M, min_periods=10).mean()
        tvl_std = d["defi_tvl"].rolling(30 * 96 * M, min_periods=10).std()
        d["defi_tvl_z"] = (d["defi_tvl"] - tvl_mean) / tvl_std.replace(0, np.nan)
        d["defi_tvl_z"] = d["defi_tvl_z"].fillna(0.0)
    else:
        d["defi_tvl_change_7d"] = d["defi_tvl_z"] = 0.0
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
                d[roc_col] = d[col].pct_change(30 * 96 * M).fillna(0.0)
                feature_cols.append(roc_col)
    else:
        for metric in ["hash_rate", "n_unique_addresses"]:
            roc_col = f"{metric}_roc_30d"
            d[roc_col] = 0.0
            feature_cols.append(roc_col)

    # ──────────────────────────────────────────────────────
    # EXCHANGE NET FLOW PROXY (derived from existing data)
    # ──────────────────────────────────────────────────────
    if "oi_pct_chg" in d.columns and "taker_buy_ratio" in d.columns:
        d["flow_proxy"] = d["oi_pct_chg"] * (d["taker_buy_ratio"] - 0.5)
        d["flow_proxy"] = d["flow_proxy"].fillna(0.0)
    else:
        d["flow_proxy"] = 0.0
    feature_cols.append("flow_proxy")

    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=feature_cols).reset_index(drop=True)

    return d, feature_cols