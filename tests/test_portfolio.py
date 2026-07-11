import pytest
from backtester.execution import Fill
from backtester.portfolio import Portfolio


def test_buy_increases_position_reduces_cash():
    p = Portfolio(initial_cash=1000.0)
    p.update_fill(Fill(timestamp="2020-01-01", quantity=10, price=100.0))
    assert p.position == 10
    assert p.cash == pytest.approx(0.0)


def test_sell_decreases_position_increases_cash():
    p = Portfolio(initial_cash=0.0)
    p.position = 10.0
    p.update_fill(Fill(timestamp="2020-01-01", quantity=-10, price=100.0))
    assert p.position == pytest.approx(0.0)
    assert p.cash == pytest.approx(1000.0)


def test_equity_equals_cash_plus_position_value():
    p = Portfolio(initial_cash=1000.0)
    p.update_fill(Fill(timestamp="2020-01-01", quantity=10, price=100.0))
    p.record("2020-01-01", price=100.0)
    assert p.equity_curve["2020-01-01"] == pytest.approx(1000.0)


def test_equity_rises_as_price_rises():
    p = Portfolio(initial_cash=1000.0)
    p.update_fill(Fill(timestamp="2020-01-01", quantity=10, price=100.0))
    p.record("2020-01-01", price=100.0)
    p.record("2020-01-02", price=110.0)
    assert p.equity_curve["2020-01-02"] == pytest.approx(1100.0)


def test_round_trip_at_same_price_breaks_even():
    p = Portfolio(initial_cash=1000.0)
    p.update_fill(Fill(timestamp="2020-01-01", quantity=10, price=100.0))
    p.update_fill(Fill(timestamp="2020-01-02", quantity=-10, price=100.0))
    p.record("2020-01-02", price=100.0)
    assert p.equity_curve["2020-01-02"] == pytest.approx(1000.0)


def test_commission_reduces_cash():
    p = Portfolio(initial_cash=1000.0)
    p.update_fill(Fill(timestamp="2020-01-01", quantity=10, price=100.0, commission=5.0))
    assert p.cash == pytest.approx(-5.0)
