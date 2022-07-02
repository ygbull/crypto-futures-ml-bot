import numpy as np
import pandas as pd
from typing import Tuple


def add_entry_aligned_labels_fixed_horizon(
        df_feat: pd.DataFrame,
        H: int,
        fee_entry: float,
        fee_exit: float,
        slippage_alpha: float,
) -> pd.DataFrame:
    """
    Label y_t uses entry at O_{t+1} and exit at O_{t+1+H}.

    Cost Model:
      - Entry Fee (Maker)
      - Exit Fee (Taker) -> conservative assumption for fixed-time exit
      - Slippage (on exit mostly)
    """
    d = df_feat.copy()

    entry = d["open"].shift(-1)
    exitp = d["open"].shift(-(1 + H))

    forward_r = (exitp / entry) - 1.0

    # Cost = Entry Fee + Exit Fee + Slippage
    # Slippage modeled as dynamic based on volatility
    s_t = slippage_alpha * (d["atr14"] / d["close"])

    # Total Hurdle rate
    b_t = fee_entry + fee_exit + s_t

    d["forward_r"] = forward_r
    d["b_t"] = b_t
    d["y"] = (forward_r > b_t).astype(int)

    d = d.dropna(subset=["forward_r", "b_t", "y"]).reset_index(drop=True)
    return d