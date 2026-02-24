from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

import numpy as np

from data_provider import StockDataProvider
from features import FEATURE_COLUMNS, build_features
from model import load_model

CLASS_TO_ACTION = {0: "SELL", 1: "HOLD", 2: "BUY"}


def latest_signal(symbol: str, model_path: str, period: str = "5d", interval: str = "5m") -> dict:
    pipeline, metadata = load_model(model_path)

    provider = StockDataProvider()
    recent = provider.fetch_recent(symbol=symbol, period=period, interval=interval)
    feat = build_features(recent)

    X_latest = feat[metadata["feature_columns"]].tail(1)

    pred_class = int(pipeline.predict(X_latest)[0])
    probs = pipeline.predict_proba(X_latest)[0]

    confidence = float(np.max(probs))
    action = CLASS_TO_ACTION[pred_class]
    price = float(recent["close"].iloc[-1])
    realtime_quote = provider.fetch_realtime_quote(symbol=symbol)

    return {
        "symbol": symbol,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "bar_close_price": price,
        "realtime_last_price": realtime_quote.get("c"),
        "signal": action,
        "confidence": confidence,
        "model_interval": metadata.get("interval"),
        "model_horizon_bars": metadata.get("horizon_bars", metadata.get("horizon_days")),
        "class_probabilities": {
            "SELL": float(probs[0]),
            "HOLD": float(probs[1]),
            "BUY": float(probs[2]),
        },
    }


def watch(symbol: str, model_path: str, every_seconds: int = 60, period: str = "5d", interval: str = "5m") -> None:
    while True:
        out = latest_signal(symbol=symbol, model_path=model_path, period=period, interval=interval)
        print(out)
        time.sleep(every_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate live buy/sell/hold signal")
    parser.add_argument("--symbol", required=True, help="Ticker symbol, e.g. AAPL")
    parser.add_argument("--model", default="models/model.joblib", help="Trained model path")
    parser.add_argument("--period", default="5d", help="Recent history period for features")
    parser.add_argument("--interval", default="5m", help="Candle interval")
    parser.add_argument("--watch", action="store_true", help="Continuously print signals")
    parser.add_argument("--every", type=int, default=60, help="Polling interval in seconds for --watch")
    args = parser.parse_args()

    symbol = args.symbol.upper()
    if args.watch: # If --watch is mentioned, goto loop, printin every N seconds
        watch(symbol=symbol, model_path=args.model, every_seconds=args.every, period=args.period, interval=args.interval)
        return
    # Else, print one signal
    print(latest_signal(symbol=symbol, model_path=args.model, period=args.period, interval=args.interval))


if __name__ == "__main__":
    main()
