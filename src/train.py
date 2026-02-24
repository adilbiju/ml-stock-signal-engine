from __future__ import annotations

import argparse
from pathlib import Path

from config import DataConfig, ModelConfig
from data_provider import StockDataProvider
from features import FEATURE_COLUMNS, build_features
from labels import build_labels
from model import save_model, train_model


def train_for_symbol(symbol: str, output_path: str, period: str = "60d", interval: str = "5m") -> None:
    model_cfg = ModelConfig()
    data_cfg = DataConfig(interval=interval, history_period=period)

    provider = StockDataProvider()
    raw = provider.fetch_history(symbol=symbol, period=data_cfg.history_period, interval=data_cfg.interval) # raw data

    if len(raw) < data_cfg.min_rows:
        raise ValueError(f"Not enough rows to train for {symbol}. Got {len(raw)} rows.")

    feat_df = build_features(raw)
    y = build_labels(
        feat_df,
        horizon_bars=model_cfg.horizon_bars,
        buy_threshold=model_cfg.buy_threshold,
        sell_threshold=model_cfg.sell_threshold,
    )

    dataset = feat_df.copy()
    dataset["target"] = y
    dataset = dataset.dropna().copy()

    X = dataset[FEATURE_COLUMNS]
    y = dataset["target"].astype(int)

    # Time-safe 80/20 split: train on first 80%, and test on last 20%
    split_idx = int(len(dataset) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    artifacts = train_model(X_train, y_train, X_test, y_test)

    metadata = {
        "symbol": symbol,
        "feature_columns": FEATURE_COLUMNS,
        "horizon_bars": model_cfg.horizon_bars,
        "buy_threshold": model_cfg.buy_threshold,
        "sell_threshold": model_cfg.sell_threshold,
        "period": provider.normalize_period_for_interval(period=period, interval=interval),
        "interval": interval,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    save_model(output_path, artifacts.pipeline, metadata)

    print(f"Model saved to: {output_path}")
    print("\nClassification report:\n")
    print(artifacts.report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train stock buy/sell/hold classifier")
    parser.add_argument("--symbol", required=True, help="Ticker symbol, e.g. AAPL")
    parser.add_argument("--output", default="models/model.joblib", help="Output model path")
    parser.add_argument("--period", default="60d", help="History period for training")
    parser.add_argument("--interval", default="5m", help="Candle interval")
    args = parser.parse_args()

    train_for_symbol(
        symbol=args.symbol.upper(),
        output_path=args.output,
        period=args.period,
        interval=args.interval,
    )


if __name__ == "__main__":
    main()
