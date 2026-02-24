from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "ret_1",
    "ret_5",
    "ret_20",
    "volatility_20",
    "sma_10_gap",
    "sma_20_gap",
    "sma_50_gap",
    "rsi_14",
    "volume_z20",
]

# Relative Strength Index
def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = -delta.clip(upper=0).rolling(window=window).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["ret_1"] = out["close"].pct_change(1)
    out["ret_5"] = out["close"].pct_change(5)              # Percent change over 1, 5 and 20 bars
    out["ret_20"] = out["close"].pct_change(20)

    out["volatility_20"] = out["ret_1"].rolling(20).std() * np.sqrt(252)

    out["sma_10"] = out["close"].rolling(10).mean()
    out["sma_20"] = out["close"].rolling(20).mean()
    out["sma_50"] = out["close"].rolling(50).mean()

    out["sma_10_gap"] = (out["close"] / out["sma_10"]) - 1
    out["sma_20_gap"] = (out["close"] / out["sma_20"]) - 1
    out["sma_50_gap"] = (out["close"] / out["sma_50"]) - 1

    out["rsi_14"] = _rsi(out["close"], 14)

    out["volume_ma20"] = out["volume"].rolling(20).mean()
    out["volume_std20"] = out["volume"].rolling(20).std()
    out["volume_z20"] = (out["volume"] - out["volume_ma20"]) / (out["volume_std20"] + 1e-9)

    out = out.drop(columns=["sma_10", "sma_20", "sma_50", "volume_ma20", "volume_std20"], errors="ignore")
    out = out.dropna().copy()

    return out
