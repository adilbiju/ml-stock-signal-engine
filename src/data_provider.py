from __future__ import annotations

import warnings

import pandas as pd
import requests
import yfinance as yf

# Fetch stock data from yfinance or Finnhub
# If no finnhub_api_key is provided, data will be fetched from yfinance.
class StockDataProvider:

    def __init__(self, finnhub_api_key: str | None = None):
        self.finnhub_api_key = finnhub_api_key

    @staticmethod
    def normalize_period_for_interval(period: str, interval: str) -> str:
        # Yfinance limits on intraday data history
        intraday_limits = {
            "1m": "7d",
            "2m": "60d",
            "5m": "60d",
            "15m": "60d",
            "30m": "60d",
            "60m": "730d",
            "90m": "60d",
            "1h": "730d",
        }
        allowed = intraday_limits.get(interval)
        if not allowed:
            return period
        if period != allowed:
            warnings.warn(
                f"Interval '{interval}' is intraday; overriding period '{period}' -> '{allowed}' for provider limits.",
                stacklevel=2,
            )
        return allowed

    def fetch_history(self, symbol: str, period: str = "60d", interval: str = "5m") -> pd.DataFrame:
        period = self.normalize_period_for_interval(period=period, interval=interval)
        df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
        if df.empty:
            raise ValueError(f"No historical data returned for {symbol}")
        df = self._normalize_ohlcv_columns(df)
        df.index.name = "date"
        return df

    def fetch_recent(self, symbol: str, period: str = "5d", interval: str = "5m") -> pd.DataFrame:
        return self.fetch_history(symbol=symbol, period=period, interval=interval)

    def fetch_realtime_quote(self, symbol: str) -> dict:
        if self.finnhub_api_key:
            url = "https://finnhub.io/api/v1/quote"
            resp = requests.get(url, params={"symbol": symbol, "token": self.finnhub_api_key}, timeout=20)
            resp.raise_for_status()
            return resp.json()

        ticker = yf.Ticker(symbol)
        fast_info = ticker.fast_info
        # Convert to a format similar to finnhub for consistency
        return {
            "c": fast_info.get("last_price"),
            "h": fast_info.get("day_high"),
            "l": fast_info.get("day_low"),
            "o": fast_info.get("open"),
            "pc": fast_info.get("previous_close"),
        }

    # Normalize yfinance output to flat lowercase OHLCV columns
    @staticmethod
    def _normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        if isinstance(out.columns, pd.MultiIndex):
            # yfinance sometimes returns: level 0 = OHLCV, level 1 = ticker
            out.columns = [str(col[0]).lower() for col in out.columns]
        else:
            out.columns = [str(col).lower() for col in out.columns]

        # Keep only first occurrence of duplicate labels
        out = out.loc[:, ~out.columns.duplicated(keep="first")]

        required = {"open", "high", "low", "close", "volume"}
        missing = required - set(out.columns)
        if missing:
            raise ValueError(f"Missing required OHLCV columns: {sorted(missing)}")

        return out
