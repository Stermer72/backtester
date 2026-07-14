import pandas as pd
import pytest
from backtester.execution import ExecutionHandler, Fill, Order
from backtester.portfolio import Portfolio


def make_bar(close: float) -> pd.Series:
    return pd.Series({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1000})


# --- fill price ---

def test_buy_fill_price_includes_slippage():
    handler = ExecutionHandler(commission=0.0, slippage=0.01)
    fill = handler.execute(Order("2020-01-01", quantity=10), make_bar(100.0))
    assert fill.price == pytest.approx(101.0)


def test_sell_fill_price_includes_slippage():
    handler = ExecutionHandler(commission=0.0, slippage=0.01)
    fill = handler.execute(Order("2020-01-01", quantity=-10), make_bar(100.0))
    assert fill.price == pytest.approx(99.0)


def test_zero_slippage_fills_at_exact_close():
    handler = ExecutionHandler(commission=0.0, slippage=0.0)
    fill = handler.execute(Order("2020-01-01", quantity=10), make_bar(100.0))
    assert fill.price == pytest.approx(100.0)


# --- commission ---

def test_commission_is_recorded_on_fill():
    handler = ExecutionHandler(commission=5.0, slippage=0.0)
    fill = handler.execute(Order("2020-01-01", quantity=10), make_bar(100.0))
    assert fill.commission == pytest.approx(5.0)


def test_zero_cost_fill_has_no_commission():
    handler = ExecutionHandler(commission=0.0, slippage=0.0)
    fill = handler.execute(Order("2020-01-01", quantity=10), make_bar(100.0))
    assert fill.commission == pytest.approx(0.0)


# --- round trip with costs ---

def test_round_trip_with_costs_loses_money():
    # Buy and sell at the same close price, costs must reduce equity below start
    handler = ExecutionHandler(commission=5.0, slippage=0.01)
    portfolio = Portfolio(initial_cash=1000.0)
    bar = make_bar(100.0)

    buy_fill = handler.execute(Order("2020-01-01", quantity=10), bar)
    portfolio.update_fill(buy_fill)

    sell_fill = handler.execute(Order("2020-01-02", quantity=-10), bar)
    portfolio.update_fill(sell_fill)

    portfolio.record("2020-01-02", price=100.0)
    assert portfolio.equity_curve["2020-01-02"] < 1000.0


def test_round_trip_exact_cost():
    # 10 shares, close=100, slippage=0, commission=5 each way
    # buy  cost: 10 * 100 + 5 = 1005  -> cash = 1000 - 1005 = -5
    # sell proceeds: 10 * 100 - 5 = 995  -> cash = -5 + 995 = 990
    # equity at price=100: 990 + 0 shares = 990  ->  lost exactly GBP 10
    handler = ExecutionHandler(commission=5.0, slippage=0.0)
    portfolio = Portfolio(initial_cash=1000.0)
    bar = make_bar(100.0)

    portfolio.update_fill(handler.execute(Order("2020-01-01", quantity=10), bar))
    portfolio.update_fill(handler.execute(Order("2020-01-02", quantity=-10), bar))
    portfolio.record("2020-01-02", price=100.0)

    assert portfolio.equity_curve["2020-01-02"] == pytest.approx(990.0)
