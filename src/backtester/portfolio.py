import pandas as pd

from backtester.execution import Fill


class Portfolio:
    def __init__(self, initial_cash: float):
        self.cash = initial_cash
        self.position = 0.0
        self._equity_curve: dict = {}

    def update_fill(self, fill: Fill):
        self.cash -= fill.quantity * fill.price + fill.commission
        self.position += fill.quantity

    def record(self, timestamp, price: float):
        self._equity_curve[timestamp] = self.cash + self.position * price

    @property
    def equity_curve(self) -> pd.Series:
        return pd.Series(self._equity_curve)
