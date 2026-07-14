import pandas as pd

from backtester.execution import Order


def all_in_sizer(signal: int, portfolio, bar: pd.Series) -> float:
    """Signal +1 -> buy as many shares as cash allows. 0 -> flat. -1 -> short."""
    close = bar["Close"]
    if signal == 1:
        if portfolio.position > 0:
            return portfolio.position  # already long, stay put
        return portfolio.cash // close
    if signal == -1:
        if portfolio.position < 0:
            return portfolio.position  # already short, stay put
        return -(portfolio.cash // close)
    return 0.0


class Backtest:
    def __init__(self, data_handler, strategy, portfolio, execution, sizer):
        self.data_handler = data_handler
        self.strategy = strategy
        self.portfolio = portfolio
        self.execution = execution
        self.sizer = sizer

    def run(self):
        trade_log = []

        for timestamp, history in self.data_handler:
            bar = history.iloc[-1]
            signal = self.strategy.on_bar(timestamp, history)
            target = self.sizer(signal, self.portfolio, bar)
            delta = target - self.portfolio.position

            if delta != 0:
                order = Order(timestamp=timestamp, quantity=delta)
                fill = self.execution.execute(order, bar)
                self.portfolio.update_fill(fill)
                trade_log.append(fill)

            self.portfolio.record(timestamp, bar["Close"])

        return self.portfolio.equity_curve, trade_log
