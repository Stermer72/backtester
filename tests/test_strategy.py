import pandas as pd
import pytest
from backtester.data import DataHandler
from backtester.execution import Fill
from backtester.portfolio import Portfolio
from backtester.strategy import BuyAndHold, MeanReversion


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


def test_buyandhold_always_returns_one():
    df = make_df(["2020-01-01", "2020-01-02", "2020-01-03"], [100, 110, 120])
    strategy = BuyAndHold()
    for ts, history in DataHandler(df):
        assert strategy.on_bar(ts, history) == 1


def test_buyandhold_equity_curve_end_to_end():
    # Start: GBP 1000 cash, prices = [100, 110, 120]
    # Bar 0: buy 10 shares at 100 -> cash=0, position=10, equity=1000
    # Bar 1: hold             -> cash=0, position=10, equity=1100
    # Bar 2: hold             -> cash=0, position=10, equity=1200
    dates = ["2020-01-01", "2020-01-02", "2020-01-03"]
    closes = [100.0, 110.0, 120.0]
    df = make_df(dates, closes)

    strategy = BuyAndHold()
    portfolio = Portfolio(initial_cash=1000.0)
    bought = False

    for ts, history in DataHandler(df):
        signal = strategy.on_bar(ts, history)
        price = history["Close"].iloc[-1]

        if signal == 1 and not bought:
            shares = portfolio.cash // price
            portfolio.update_fill(Fill(timestamp=ts, quantity=shares, price=price))
            bought = True

        portfolio.record(ts, price)

    curve = portfolio.equity_curve
    assert curve.iloc[0] == pytest.approx(1000.0)
    assert curve.iloc[1] == pytest.approx(1100.0)
    assert curve.iloc[2] == pytest.approx(1200.0)


# --- MeanReversion ---

def test_mean_reversion_short_when_price_far_above_mean():
    # prices=[10,10,10,10,20]: mean=12, std~4.47, z~1.79 > entry_z=1.0 -> short
    df = make_df(
        ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"],
        [10.0, 10.0, 10.0, 10.0, 20.0],
    )
    strategy = MeanReversion(lookback=5, entry_z=1.0, exit_z=0.3)
    assert strategy.on_bar(None, df) == -1


def test_mean_reversion_long_when_price_far_below_mean():
    # prices=[10,10,10,10,0]: mean=8, std~4.47, z~-1.79 < -entry_z -> long
    df = make_df(
        ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"],
        [10.0, 10.0, 10.0, 10.0, 0.0],
    )
    strategy = MeanReversion(lookback=5, entry_z=1.0, exit_z=0.3)
    assert strategy.on_bar(None, df) == 1


def test_mean_reversion_flat_when_insufficient_data():
    df = make_df(["2020-01-01", "2020-01-02", "2020-01-03"], [10.0, 11.0, 12.0])
    strategy = MeanReversion(lookback=5, entry_z=1.0, exit_z=0.3)
    assert strategy.on_bar(None, df) == 0


def test_mean_reversion_flat_when_std_is_zero():
    # All prices identical -> std=0 -> must not divide by zero
    df = make_df(
        ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"],
        [10.0, 10.0, 10.0, 10.0, 10.0],
    )
    strategy = MeanReversion(lookback=5, entry_z=1.0, exit_z=0.3)
    assert strategy.on_bar(None, df) == 0
