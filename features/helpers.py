import os
import numpy as np
import pandas as pd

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

    def _rolling_pct_rank(arr, win):
        """Pure-Python fallback when numba is not available."""
        n = len(arr)
        out = np.empty(n)
        for i in range(n):
            if i < win - 1:
                out[i] = np.nan
                continue
            val = arr[i]
            if val != val:
                out[i] = np.nan
                continue
            cnt = 0
            tot = 0
            for j in range(i - win + 1, i + 1):
                v = arr[j]
                if v == v:
                    tot += 1
                    if v <= val:
                        cnt += 1
            out[i] = cnt / tot if tot > 0 else np.nan
        return out


def _safe_logret(a: pd.Series) -> pd.Series:
    return np.log(a / a.shift(1).replace(0, np.nan))


def _zscore(series, window, min_periods=10):
    """Z-score normalization using default ddof=1 (sample std). Group B sites only."""
    r = series.rolling(window, min_periods=min_periods)
    return ((series - r.mean()) / r.std().replace(0, np.nan)).fillna(0.0)