import pandas as pd
import pytest
from backtester.data import DataHandler
from backtester.engine import Backtest, all_in_sizer
from backtester.execution import ExecutionHandler
from backtester.portfolio import Portfolio
from backtester.strategy import BuyAndHold, MeanReversion, MovingAverageCrossover, Strategy


def make_df(dates, closes):
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": [1000] * len(closes),
        },
        index=pd.to_datetime(dates),
    )


# --- buy-and-hold end-to-end ---

def test_buyandhold_end_to_end_no_costs():
    # Start GBP 1000, prices [100, 110, 120], no costs
    # Buy 10 shares at 100 -> equity: [1000, 1100, 1200]
    df = make_df(["2020-01-01", "2020-01-02", "2020-01-03"], [100.0, 110.0, 120.0])
    curve, trades = Backtest(
        DataHandler(df),
        BuyAndHold(),
        Portfolio(initial_cash=1000.0),
        ExecutionHandler(commission=0.0, slippage=0.0),
        all_in_sizer,
    ).run()

    assert curve.iloc[0] == pytest.approx(1000.0)
    assert curve.iloc[1] == pytest.approx(1100.0)
    assert curve.iloc[2] == pytest.approx(1200.0)
    assert len(trades) == 1  # bought once, never sold


# --- look-ahead regression test ---

def test_no_look_ahead_bias():
    """The history handed to the strategy at bar t must never contain data from t+1 onward."""

    class RecordingStrategy(Strategy):
        def __init__(self):
            self.observations = []

        def on_bar(self, timestamp, history):
            self.observations.append((timestamp, history.index.max()))
            return 0

    dates = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"]
    df = make_df(dates, [100.0, 101.0, 102.0, 103.0, 104.0])
    strategy = RecordingStrategy()

    Backtest(
        DataHandler(df),
        strategy,
        Portfolio(initial_cash=1000.0),
        ExecutionHandler(commission=0.0, slippage=0.0),
        all_in_sizer,
    ).run()

    for bar_ts, history_max in strategy.observations:
        assert history_max == bar_ts, (
            f"Look-ahead detected: at bar {bar_ts}, strategy saw data up to {history_max}"
        )


# --- costs strictly reduce equity ---

def test_costs_reduce_final_equity():
    # Prices rise throughout so BuyAndHold stays long the whole time.
    # Costs are paid on the initial buy, must leave less equity than zero-cost run.
    dates = [f"2020-01-{i:02d}" for i in range(1, 21)]
    closes = [100.0 + i for i in range(20)]
    df = make_df(dates, closes)

    def run(commission, slippage):
        curve, _ = Backtest(
            DataHandler(df),
            BuyAndHold(),
            Portfolio(initial_cash=1000.0),
            ExecutionHandler(commission=commission, slippage=slippage),
            all_in_sizer,
        ).run()
        return curve.iloc[-1]

    assert run(commission=5.0, slippage=0.0) < run(commission=0.0, slippage=0.0)


# --- MovingAverageCrossover signal on a known series ---

def test_ma_crossover_signal_on_known_series():
    # short_window=2, long_window=4
    # Prices fall then spike: short MA crosses above long MA at bar index 4
    prices = [10.0, 9.0, 8.0, 7.0, 15.0, 15.0, 15.0]
    dates = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04",
             "2020-01-05", "2020-01-06", "2020-01-07"]
    df = make_df(dates, prices)
    strategy = MovingAverageCrossover(short_window=2, long_window=4)

    signals = [strategy.on_bar(ts, h) for ts, h in DataHandler(df)]

    # Bars 0–3: not enough data or short MA below long MA -> flat
    assert signals[:4] == [0, 0, 0, 0]
    # Bar 4 onward: short MA jumps above long MA -> long
    assert signals[4] == 1


# --- MeanReversion plugs into the engine without changes ---

def test_mean_reversion_runs_through_engine():
    # Oscillating prices give the strategy something to react to.
    # Key assertion: the engine produces one equity value per bar, no crashes,
    # no changes to engine code required.
    dates = [f"2020-01-{i:02d}" for i in range(1, 21)]
    closes = [10.0 + (i % 3) for i in range(20)]  # cycles: 10, 11, 12, 10, 11, 12 ...
    df = make_df(dates, closes)

    curve, _ = Backtest(
        DataHandler(df),
        MeanReversion(lookback=5, entry_z=1.0, exit_z=0.3),
        Portfolio(initial_cash=1000.0),
        ExecutionHandler(commission=0.0, slippage=0.0),
        all_in_sizer,
    ).run()

    assert len(curve) == 20


# --- look-ahead bug demonstration ---
#
# BuggyDataHandler is identical to DataHandler except for one character:
#   correct:  self._df.iloc[: i + 1]   # history up to and including bar i
#   buggy:    self._df.iloc[: i + 2]   # accidentally includes bar i+1 (the future)
#
# This simulates the most common look-ahead bug in backtesting code.

class BuggyDataHandler:
    def __init__(self, df: pd.DataFrame):
        self._df = df.sort_index()

    def __iter__(self):
        for i in range(len(self._df)):
            timestamp = self._df.index[i]
            history = self._df.iloc[: i + 2]  # BUG: leaks one future bar
            yield timestamp, history


def test_look_ahead_regression_catches_buggy_handler():
    """The same check used in test_no_look_ahead_bias fires on BuggyDataHandler."""
    dates = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"]
    df = make_df(dates, [100.0, 101.0, 102.0, 103.0, 104.0])

    leakage_detected = False
    for ts, history in BuggyDataHandler(df):
        if history.index.max() != ts:
            leakage_detected = True
            break

    assert leakage_detected


def test_buggy_handler_produces_different_equity_curve():
    """Look-ahead bias distorts the equity curve, results are untrustworthy.

    With steadily rising prices, the buggy engine records tomorrow's (higher)
    price as today's equity, making the curve appear to reach higher values
    earlier than is possible in live trading.
    """
    # Prices rise by 2 each bar: [100, 102, 104, ..., 118]
    dates = [f"2020-01-{i:02d}" for i in range(1, 11)]
    closes = [100.0 + 2 * i for i in range(10)]
    df = make_df(dates, closes)

    strategy_params = dict(short_window=2, long_window=4)

    correct_curve, _ = Backtest(
        DataHandler(df),
        MovingAverageCrossover(**strategy_params),
        Portfolio(initial_cash=1000.0),
        ExecutionHandler(commission=0.0, slippage=0.0),
        all_in_sizer,
    ).run()

    buggy_curve, _ = Backtest(
        BuggyDataHandler(df),
        MovingAverageCrossover(**strategy_params),
        Portfolio(initial_cash=1000.0),
        ExecutionHandler(commission=0.0, slippage=0.0),
        all_in_sizer,
    ).run()

    # The curves must differ, look-ahead changes what the engine records per bar
    assert not correct_curve.equals(buggy_curve)
    # The buggy curve shows higher average equity (it records tomorrow's price today)
    assert buggy_curve.mean() > correct_curve.mean()
