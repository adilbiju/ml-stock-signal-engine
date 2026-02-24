from __future__ import annotations

import numpy as np
import pandas as pd


def build_labels(
    df: pd.DataFrame,
    horizon_bars: int = 3,
    buy_threshold: float = 0.003,
    sell_threshold: float = -0.003,
) -> pd.Series:
    # Uses forward return after N bars to determine labels:
    future_return = (df["close"].shift(-horizon_bars) / df["close"]) - 1

    # 0 = sell, 1 = hold, 2 = buy
    y = np.where(future_return >= buy_threshold, 2, np.where(future_return <= sell_threshold, 0, 1))
    return pd.Series(y, index=df.index, name="target")
