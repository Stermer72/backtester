# Event-Driven Backtesting Engine

![tests](https://github.com/Stermer72/backtester/actions/workflows/tests.yml/badge.svg)

A from-scratch backtesting engine in Python, built to demonstrate research
integrity for quant trading. The central guarantee: **the engine is
structurally unable to look ahead in time.** Results are honest by construction,
not by convention.

![Equity curve with trade markers](outputs/equity_curve.png)

*Output of `scripts/run_backtest.py`: out-of-sample equity curve with buy/sell markers.
This run used the synthetic fallback data (the title says so); with network access the
script downloads real SPY.*

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python scripts/run_backtest.py  # downloads SPY, runs backtest, shows chart
pytest                          # 49 tests, all pass
```

> **Note:** if yfinance fails due to an SSL certificate error (common on Windows), the script
> automatically falls back to synthetic SPY data and still runs correctly. To use real data,
> run `pip install --upgrade certifi pip-system-certs` and retry.

---

## Architecture

The engine is a signal-processing pipeline, advanced one bar at a time:

```
historical bars
      │
      ▼
 DataHandler          streams (timestamp, history) — history never contains future bars
      │
      ▼
  Strategy            on_bar(timestamp, history) → signal (+1 / 0 / -1)
      │
      ▼
   Sizer              signal + portfolio state → target position (shares)
      │
      ▼
ExecutionHandler      order → fill, applying slippage and commission
      │
      ▼
  Portfolio           update cash and position; record equity = cash + position × price
      │
      ▼
 equity curve  →  Metrics  →  report
```

Each module has one job and a clean interface. Strategies are swappable without
touching the engine. Costs are configurable, including zero.

---

## Modules

| File | Responsibility |
|---|---|
| `src/backtester/data.py` | Load OHLCV CSV or DataFrame; stream one bar at a time |
| `src/backtester/strategy.py` | `Strategy` base class; `BuyAndHold`, `MovingAverageCrossover`, `MeanReversion` |
| `src/backtester/portfolio.py` | Track cash, position, and equity curve |
| `src/backtester/execution.py` | Convert orders to fills; apply slippage and commission |
| `src/backtester/engine.py` | Event loop; `all_in_sizer`; orchestrates all modules |
| `src/backtester/metrics.py` | Pure functions: total return, CAGR, Sharpe, Sortino, drawdown, win rate |

---

## How point-in-time correctness is enforced

The core guarantee lives in a single line in `DataHandler.stream()`:

```python
history = self._df.iloc[: i + 1]   # rows 0 … i only
```

At bar `i`, the strategy receives exactly the rows from 0 to `i`. Row `i+1`
(tomorrow) is physically absent from the slice. No strategy can read it because
it is not there.

This is structural enforcement — not a rule or a comment. The engine cannot
look ahead by accident.

A regression test in `tests/test_engine.py` verifies this on every run:

```python
def test_no_look_ahead_bias():
    # At bar t, history.index.max() must equal t — never t+1 or later
    for bar_ts, history_max in strategy.observations:
        assert history_max == bar_ts
```

The same test file demonstrates what a buggy engine looks like (`BuggyDataHandler`
uses `iloc[: i + 2]`) and proves the check catches it.

---

## Biases the design prevents

### Look-ahead bias
Using information that was not yet available at decision time.
**Prevention:** `DataHandler` structurally blocks future rows.
**Verification:** `test_no_look_ahead_bias` and `test_look_ahead_regression_catches_buggy_handler`.

### Execution-price bias
Assuming you trade at the exact quoted close with no cost.
**Prevention:** `ExecutionHandler` applies slippage on both sides and a flat
commission per trade. Zero-cost is an explicit configuration, not the default.

---

## Known limitations (honest accounting)

### Survivorship bias
`yfinance` returns data only for tickers that still exist today. Indices like
S&P 500 that remove failed companies will appear to have performed better than
they actually did during the test period. A production-grade engine would use
point-in-time constituent data from a commercial vendor (e.g. Norgate, CRSP).

### Simplified sizing
The `all_in_sizer` spends all available cash on every buy signal. This is
unrealistically concentrated and would never be used in live trading. A real
sizer would apply position limits, Kelly criterion sizing, or volatility-scaled
quantities.

### End-of-bar execution
Fills are applied at the close of the signal bar. A more conservative model
executes at the *next* bar's open, ensuring the strategy never trades on
information it could not have acted on in real time. The choice is documented
and consistent — what matters is that it is explicit.

### No short selling infrastructure
The engine supports short signals (`-1`) but does not model the real costs of
short selling: borrow fees, margin requirements, or forced buy-ins. Short
positions in this engine are optimistic.

---

## Strategies included

**`MovingAverageCrossover(short_window, long_window)`**
Long when the short-period moving average crosses above the long-period moving
average; flat otherwise. A classic trend-following signal.

**`MeanReversion(lookback, entry_z, exit_z)`**
Computes a rolling z-score of price. Goes long when the z-score is deeply
negative (price far below its mean), short when deeply positive. Flat near zero.

**`BuyAndHold`**
Always returns `+1`. Used as a baseline and for integration testing.

---

## Running the backtest

```bash
python scripts/run_backtest.py
```

Downloads SPY daily data (2018–2023), splits 70/30 into in-sample and
out-of-sample, runs `MovingAverageCrossover(20, 50)` on the out-of-sample
period, prints a terminal report, and displays an equity curve with buy/sell
markers.

Parameters (commission, slippage, windows, ticker) are constants at the top of
the script.

## Running the tests

```bash
pytest
pytest -v          # verbose, shows each test name
pytest tests/test_engine.py   # single module
```

49 tests across 6 files. Every module has unit tests. The integration tests
in `test_engine.py` include the look-ahead regression test and the bias
demonstration.
