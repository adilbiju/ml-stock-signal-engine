# Stock Analyzer (ML Buy/Sell/Hold)

This project trains a machine learning model on historical stock data and produces `BUY`, `SELL`, or `HOLD` signals from updated market data.


## What it does
- Downloads historical OHLCV data from Yahoo Finance
- Builds trend/momentum/volume features
- Labels future outcomes using forward returns after N bars (intraday-friendly)
- Trains a classifier (`RandomForestClassifier`)
- Saves model artifacts
- Generates current signal and confidence
- Can poll continuously for updated signals
- Can retrain on a schedule

## Setup
```bash
python3 -m venv .venv source .venv/bin/activate
pip install -r requirements.txt
```

## Train
```bash
python src/train.py --symbol AAPL --output models/aapl.joblib --period 60d --interval 5m
```

## Single live signal
```bash
python src/live_signal.py --symbol AAPL --model models/aapl.joblib --period 5d --interval 5m
```

## Continuous signal updates
```bash
python src/live_signal.py --symbol AAPL --model models/aapl.joblib --watch --every 60
```

## Continuous retraining
```bash
python src/update_model.py --symbol AAPL --model models/aapl.joblib --hours 4 --period 60d --interval 5m
```

## Intraday API limits
Intraday history depth depends on provider support. `src/data_provider.py` auto-adjusts history windows when needed:
- `1m` -> `7d`
- `2m/5m/15m/30m/90m` -> `60d`
- `60m/1h` -> `730d`

## Optional real-time quote API
`src/data_provider.py` supports Finnhub quote endpoint an API key is provided. If no key is provided, it falls back to `yfinance` quote fields.

## Notes
- This is not financial advice.


