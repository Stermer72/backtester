import numpy as np
import pandas as pd
import pytest
from backtester.metrics import (
    cagr,
    exposure,
    max_drawdown,
    sharpe,
    sortino,
    total_return,
    win_rate,
)


# --- total_return ---

def test_total_return_gain():
    assert total_return(pd.Series([100.0, 110.0])) == pytest.approx(0.10)


def test_total_return_loss():
    assert total_return(pd.Series([100.0, 90.0])) == pytest.approx(-0.10)


# --- cagr ---

def test_cagr_known_value():
    # 100 -> 121 over 2 periods, 1 period per year -> 2 years
    # CAGR = (121/100)^(1/2) - 1 = 1.10 - 1 = 0.10
    assert cagr(pd.Series([100.0, 121.0]), periods_per_year=1) == pytest.approx(0.10)


# --- max_drawdown ---

def test_max_drawdown_basic():
    # Peak = 120, trough = 90  ->  90/120 - 1 = -0.25  ->  magnitude 0.25
    equity = pd.Series([100.0, 120.0, 90.0, 130.0])
    assert max_drawdown(equity) == pytest.approx(0.25)


def test_max_drawdown_no_drawdown():
    # Equity only ever rises, drawdown must be 0
    assert max_drawdown(pd.Series([100.0, 110.0, 120.0])) == pytest.approx(0.0)


# --- sharpe ---

def test_sharpe_matches_formula():
    # With periods_per_year=1, annualisation factor is sqrt(1)=1, so result is just
    # mean/std, easy to verify by hand.
    # returns = [0.01, 0.02, 0.01, 0.02]: mean=0.015, sample std~0.005774
    returns = pd.Series([0.01, 0.02, 0.01, 0.02])
    expected = (returns.mean() / returns.std()) * np.sqrt(1)
    assert sharpe(returns, periods_per_year=1) == pytest.approx(expected)


def test_sharpe_zero_volatility_no_crash():
    # All returns identical -> std=0 -> must not divide by zero
    result = sharpe(pd.Series([0.01, 0.01, 0.01]), periods_per_year=252)
    assert result == 0.0


# --- sortino ---

def test_sortino_only_penalises_downside():
    # Mix of positive and negative; sortino denominator uses only negative returns
    returns = pd.Series([0.02, -0.01, 0.03, -0.02])
    downside = returns[returns < 0]
    expected = (returns.mean() / downside.std()) * np.sqrt(1)
    assert sortino(returns, periods_per_year=1) == pytest.approx(expected)


def test_sortino_no_downside_no_crash():
    # No losing periods -> downside std undefined -> must not crash
    result = sortino(pd.Series([0.01, 0.02, 0.03]), periods_per_year=252)
    assert result == 0.0


# --- win_rate ---

def test_win_rate_half():
    trades = pd.Series([10.0, -5.0, 20.0, -3.0])
    assert win_rate(trades) == pytest.approx(0.5)


def test_win_rate_empty():
    assert win_rate(pd.Series([], dtype=float)) == 0.0


# --- exposure ---

def test_exposure_basic():
    # 3 out of 5 bars in market
    assert exposure(pd.Series([0, 1, 1, 0, 1])) == pytest.approx(0.6)


def test_exposure_always_flat():
    assert exposure(pd.Series([0, 0, 0])) == pytest.approx(0.0)
