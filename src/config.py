from dataclasses import dataclass


@dataclass
class ModelConfig:
    # Intraday-first defaults for day trading.
    horizon_bars: int = 3    # Number of bars ahead to predict.
    buy_threshold: float = 0.003   # 0.3%
    sell_threshold: float = -0.003
    random_state: int = 42


@dataclass
class DataConfig:
    interval: str = "5m"
    history_period: str = "60d"
    min_rows: int = 500
