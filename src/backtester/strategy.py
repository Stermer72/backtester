from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    @abstractmethod
    def on_bar(self, timestamp, history: pd.DataFrame) -> int:
        """Return +1 (long), 0 (flat), or -1 (short)."""


class BuyAndHold(Strategy):
    def on_bar(self, timestamp, history: pd.DataFrame) -> int:
        return 1


class MovingAverageCrossover(Strategy):
    def __init__(self, short_window: int, long_window: int):
        self.short_window = short_window
        self.long_window = long_window

    def on_bar(self, timestamp, history: pd.DataFrame) -> int:
        if len(history) < self.long_window:
            return 0
        close = history["Close"]
        short_ma = close.rolling(self.short_window).mean().iloc[-1]
        long_ma = close.rolling(self.long_window).mean().iloc[-1]
        return 1 if short_ma > long_ma else 0


class MeanReversion(Strategy):
    def __init__(self, lookback: int, entry_z: float, exit_z: float):
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z

    def on_bar(self, timestamp, history: pd.DataFrame) -> int:
        if len(history) < self.lookback:
            return 0
        close = history["Close"]
        rolling = close.rolling(self.lookback)
        mean = rolling.mean().iloc[-1]
        std = rolling.std().iloc[-1]
        if std == 0:
            return 0
        z = (close.iloc[-1] - mean) / std
        if z >= self.entry_z:
            return -1   # price abnormally high -> expect drop -> short
        if z <= -self.entry_z:
            return 1    # price abnormally low -> expect rise -> long
        if abs(z) <= self.exit_z:
            return 0    # near mean -> flat
        return 0        # between exit_z and entry_z -> flat
