import numpy as np
import pandas as pd
from typing import Tuple


def add_entry_aligned_labels_fixed_horizon(
        df_feat: pd.DataFrame,
        H: int,
        fee_per_side: float,
        slippage_alpha: float,
) -> pd.DataFrame:
    """
    Label y_t uses entry at O_{t+1} and exit at O_{t+1+H}:

      R = O_{t+1+H} / O_{t+1} - 1
      b_t = 2*f + alpha*(ATR_t / Close_t)

      y = 1 if R > b_t else 0

    df_feat must contain: open, close, atr14 (and be time-sorted).
    """
    d = df_feat.copy()

    entry = d["open"].shift(-1)
    exitp = d["open"].shift(-(1 + H))

    forward_r = (exitp / entry) - 1.0

    # cost model uses ATR_t and Close_t at time t (known at decision time)
    s_t = slippage_alpha * (d["atr14"] / d["close"])
    b_t = 2.0 * fee_per_side + s_t

    d["forward_r"] = forward_r
    d["b_t"] = b_t
    d["y"] = (forward_r > b_t).astype(int)

    # drop tail rows that don’t have future prices
    d = d.dropna(subset=["forward_r", "b_t", "y"]).reset_index(drop=True)
    return d