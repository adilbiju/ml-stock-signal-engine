from __future__ import annotations

import argparse
import time

from train import train_for_symbol

# Constantly retrains the model every N hours.
def loop_retrain(symbol: str, model_path: str, retrain_every_hours: int, period: str, interval: str) -> None:
    seconds = retrain_every_hours * 3600
    while True:
        train_for_symbol(symbol=symbol, output_path=model_path, period=period, interval=interval)
        print(f"Sleeping for {retrain_every_hours}h before next retrain...")
        time.sleep(seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuously retrain stock model")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--model", default="models/model.joblib")
    parser.add_argument("--hours", type=int, default=4, help="Retrain interval in hours")
    parser.add_argument("--period", default="60d")
    parser.add_argument("--interval", default="5m")
    args = parser.parse_args()

    loop_retrain(
        symbol=args.symbol.upper(),
        model_path=args.model,
        retrain_every_hours=args.hours,
        period=args.period,
        interval=args.interval,
    )


if __name__ == "__main__":
    main()
