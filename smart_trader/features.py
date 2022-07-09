import numpy as np
import pandas as pd
import pandas_ta as ta
from typing import Tuple, List, Optional


def _safe_logret(a: pd.Series) -> pd.Series:
    # Use fill_value or replace 0 to avoid infs if price doesn't move
    return np.log(a / a.shift(1).replace(0, np.nan))


def add_features(
        df: pd.DataFrame,
        btc_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    parity-safe: all features at time t use only <= t.
    Expects df columns: timestamp, open, high, low, close, volume
    Returns: processed df with features + feature_cols list
    """
    d = df.copy()
    d = d.sort_values("timestamp").reset_index(drop=True)

    # --- returns / vol ---
    d["r1"] = _safe_logret(d["close"])
    for k in [3, 6, 12, 24]:
        d[f"r{k}"] = np.log(d["close"] / d["close"].shift(k))

    for n in [24, 48, 96]:
        d[f"r1_mean_{n}"] = d["r1"].rolling(n).mean()
        d[f"r1_vol_{n}"] = d["r1"].rolling(n).std(ddof=0)

    d["range_hl"] = (d["high"] - d["low"]) / d["close"]
    d["body_co"] = (d["close"] - d["open"]) / d["open"]

    # --- TA indicators ---
    d["atr14"] = ta.atr(d["high"], d["low"], d["close"], length=14)
    d["rsi7"] = ta.rsi(d["close"], length=7)
    d["rsi14"] = ta.rsi(d["close"], length=14)

    ema20 = ta.ema(d["close"], length=20)
    ema50 = ta.ema(d["close"], length=50)
    ema200 = ta.ema(d["close"], length=200)

    d["ema20"] = ema20
    d["ema50"] = ema50
    d["ema200"] = ema200

    d["ema20_50"] = ema20 - ema50
    d["ema50_200"] = ema50 - ema200

    d["px_over_ema50"] = d["close"] / ema50 - 1.0
    d["px_over_ema200"] = d["close"] / ema200 - 1.0

    d["ema20_slope5"] = ema20 - ema20.shift(5)

    macd = ta.macd(d["close"], fast=12, slow=26, signal=9)
    if macd is not None and not macd.empty:
        d["macd"] = macd.iloc[:, 0]
        d["macd_sig"] = macd.iloc[:, 1]
        d["macd_hist"] = macd.iloc[:, 2]
    else:
        d["macd"] = np.nan
        d["macd_sig"] = np.nan
        d["macd_hist"] = np.nan

    adx = ta.adx(d["high"], d["low"], d["close"], length=14)
    if adx is not None and not adx.empty:
        d["adx14"] = adx.iloc[:, 0]
    else:
        d["adx14"] = np.nan

    # --- volume ---
    for n in [24, 48]:
        vmean = d["volume"].rolling(n).mean()
        vstd = d["volume"].rolling(n).std(ddof=0)
        d[f"vol_z_{n}"] = (d["volume"] - vmean) / (vstd.replace(0, np.nan))

    # OBV slope
    obv = ta.obv(d["close"], d["volume"])
    d["obv"] = obv
    d["obv_chg"] = obv.diff()

    # --- regime ---
    d["trendiness"] = (d["ema20_50"].abs()) / d["atr14"]

    # volatility percentile
    vol96 = d["r1_vol_96"]
    d["vol_regime_pct"] = vol96.rolling(384).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1],
        raw=False
    )

    # --- normalize distances ---
    d["ema20_50_atr"] = d["ema20_50"] / d["atr14"]
    d["px_ema50_atr"] = (d["close"] - d["ema50"]) / d["atr14"]

    # MARKET CONTEXT (BTC Merge)

    # We define the list of original features first
    feature_cols = [
        # returns/vol
        "r1", "r3", "r6", "r12", "r24",
        "r1_mean_24", "r1_mean_48", "r1_mean_96",
        "r1_vol_24", "r1_vol_48", "r1_vol_96",
        "range_hl", "body_co",
        # indicators
        "atr14", "rsi7", "rsi14",
        "ema20_50", "ema50_200",
        "px_over_ema50", "px_over_ema200",
        "ema20_slope5",
        "macd", "macd_sig", "macd_hist",
        "adx14",
        # volume
        "vol_z_24", "vol_z_48",
        "obv_chg",
        # regime / normalized
        "trendiness", "vol_regime_pct",
        "ema20_50_atr", "px_ema50_atr",
    ]

    # Merge BTC
    if btc_df is not None and not btc_df.empty:
        # Prepare BTC
        btc = btc_df[["timestamp", "close", "volume"]].copy().sort_values("timestamp")
        btc = btc.rename(columns={"close": "btc_close", "volume": "btc_volume"})

        btc["btc_r1"] = _safe_logret(btc["btc_close"])
        btc["btc_r12"] = np.log(btc["btc_close"] / btc["btc_close"].shift(12))
        btc["btc_vol_96"] = btc["btc_r1"].rolling(96).std(ddof=0)

        # Merge
        d = d.merge(btc[["timestamp", "btc_close", "btc_volume", "btc_r1", "btc_r12", "btc_vol_96"]],
                    on="timestamp", how="left")

        #  CORRELATION & BETA ---

        # 1. Relative Strength (Alpha)
        # Is coin moving UP while BTC is FLAT?
        d["rel_r1"] = d["r1"] - d["btc_r1"]

        # 2. Rolling Correlation (30 bars = 30 hours)
        # 1.0 = Follower, 0.0 = Leader/Decoupled
        d["corr_btc_30"] = d["r1"].rolling(30).corr(d["btc_r1"])

        # 3. Beta (Volatility relative to BTC)
        # Beta > 1.5 means "High Octane" coin
        d["beta_btc_30"] = d["r1"].rolling(30).cov(d["btc_r1"]) / d["btc_r1"].rolling(30).var()

        # 4. Volume Divergence
        # (Coin Vol Change) - (BTC Vol Change)
        coin_vol_chg = d["volume"] / d["volume"].shift(1).replace(0, np.nan)
        btc_vol_chg = d["btc_volume"] / d["btc_volume"].shift(1).replace(0, np.nan)
        d["vol_divergence"] = coin_vol_chg - btc_vol_chg

        # Add Original BTC context features + NEW ones
        feature_cols += [
            "btc_r1", "btc_r12", "btc_vol_96",  # Original context
            "rel_r1", "corr_btc_30", "beta_btc_30", "vol_divergence"  # NEW
        ]

    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=feature_cols).reset_index(drop=True)

    return d, feature_cols