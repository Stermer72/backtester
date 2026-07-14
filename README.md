# Event-Driven Backtesting Engine

![tests](https://github.com/Stermer72/backtester/actions/workflows/tests.yml/badge.svg)

A backtesting engine written in Python from first principles. A backtest replays
historical market data through a trading strategy, one bar at a time, and records
the profit or loss the strategy would have produced. The value of any backtest
depends entirely on whether the simulation could have been executed in real time
with the information available at each moment. The central design goal of this
engine is therefore that it is structurally unable to look ahead in time: results
are trustworthy by construction rather than by convention.

![Equity curve with trade markers](outputs/equity_curve.png)

*Output of `scripts/run_backtest.py`: out-of-sample equity curve with buy and sell
markers. This run used the synthetic fallback data; with network access the script
downloads real SPY data.*

## Architecture

The engine is organised as a pipeline that advances one bar at a time. Each stage
has a single responsibility and a small interface, so strategies can be exchanged
without modifying the engine itself.

```
historical bars
      |
      v
 DataHandler        streams (timestamp, history); history never contains future bars
      |
      v
  Strategy          on_bar(timestamp, history) returns a signal (+1 / 0 / -1)
      |
      v
   Sizer            converts signal and portfolio state into a target position
      |
      v
ExecutionHandler    converts orders to fills, applying slippage and commission
      |
      v
  Portfolio         updates cash and position; records equity each bar
      |
      v
 equity curve, from which Metrics produces the final report
```

| File | Responsibility |
|---|---|
| `src/backtester/data.py` | Load OHLCV data from CSV or DataFrame; stream one bar at a time |
| `src/backtester/strategy.py` | `Strategy` base class; `BuyAndHold`, `MovingAverageCrossover`, `MeanReversion` |
| `src/backtester/portfolio.py` | Track cash, position, and the equity curve |
| `src/backtester/execution.py` | Convert orders to fills; apply slippage and commission |
| `src/backtester/engine.py` | Event loop; `all_in_sizer`; orchestrates the modules |
| `src/backtester/metrics.py` | Pure functions: total return, CAGR, Sharpe, Sortino, drawdown, win rate |

## How point-in-time correctness is enforced

Look-ahead bias is the use of information that was not yet available at decision
time. It is the most common way a backtest produces results that cannot be
reproduced in live trading. In this engine the protection lives in a single line
of `DataHandler.stream()`:

```python
history = self._df.iloc[: i + 1]   # rows 0 through i only
```

At bar `i`, the strategy receives exactly the rows from 0 to `i`. Row `i + 1`
(tomorrow) is physically absent from the slice, so no strategy can read it,
regardless of how the strategy is written. The guarantee is structural rather
than a coding convention that each strategy must remember to follow.

A regression test in `tests/test_engine.py` verifies the property on every run:

```python
def test_no_look_ahead_bias():
    # At bar t, history.index.max() must equal t, never t+1 or later
    for bar_ts, history_max in strategy.observations:
        assert history_max == bar_ts
```

The same test file also constructs a deliberately faulty handler
(`BuggyDataHandler`, which slices `iloc[: i + 2]`) and confirms that the check
detects it. This demonstrates that the test is capable of catching the bug it
guards against.

A second bias the design addresses is execution-price bias: the assumption that
trades fill at the exact quoted close with no cost. `ExecutionHandler` applies
slippage on both sides of every trade and a flat commission per trade. Zero cost
is an explicit configuration rather than the default.

## Included strategies

`MovingAverageCrossover(short_window, long_window)` holds a long position while
the short-period moving average is above the long-period moving average and is
flat otherwise. This is a classic trend following signal.

`MeanReversion(lookback, entry_z, exit_z)` computes a rolling z-score of price.
It goes long when the z-score is strongly negative (price far below its recent
mean), short when strongly positive, and exits near zero.

`BuyAndHold` always returns +1. It serves as a baseline and as a simple case for
integration testing.

## Installation and usage

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python scripts/run_backtest.py
```

The script downloads SPY daily data (2018 to 2023), splits it 70/30 into
in-sample and out-of-sample periods, runs `MovingAverageCrossover(20, 50)` on the
out-of-sample period, prints a report to the terminal, and displays the equity
curve with trade markers.

All parameters can be changed from the command line without editing the script.
For example, to backtest Apple with faster moving averages and higher costs:

```bash
python scripts/run_backtest.py --ticker AAPL --short-window 10 --long-window 30 \
    --commission 10 --slippage 0.002
```

Run `python scripts/run_backtest.py --help` for the full list of options
(ticker, dates, cash, costs, windows, train fraction). The `--no-show` flag
saves the chart to `outputs/` without opening a window.

If yfinance fails with an SSL certificate error, which is common on Windows, the
script falls back to synthetic SPY data and still runs correctly. To use real
data, run `pip install --upgrade certifi pip-system-certs` and retry.

## Testing

```bash
pytest                          # full suite
pytest -v                       # verbose, shows each test name
pytest tests/test_engine.py     # single module
```

The suite contains 49 tests across 6 files, with unit tests for every module.
The integration tests in `test_engine.py` include the look-ahead regression test
and the demonstration that the check catches a faulty data handler.

## Limitations

Survivorship bias. yfinance returns data only for tickers that still exist
today. An index such as the S&P 500, which removes failed companies, will appear
to have performed better than it actually did over the test period. A
production grade engine would use point-in-time constituent data from a
commercial vendor such as Norgate or CRSP.

Simplified position sizing. The `all_in_sizer` spends all available cash on
every buy signal. This concentration is unrealistic for live trading, where a
sizer would apply position limits, Kelly-criterion sizing, or volatility scaled
quantities.

End-of-bar execution. Fills are applied at the close of the signal bar. A more
conservative model executes at the next bar's open, which guarantees the
strategy never trades on information it could not have acted on in real time.
The choice made here is documented and applied consistently.

No short selling infrastructure. The engine accepts short signals (-1) but does
not model the real costs of short selling: borrow fees, margin requirements, or
forced buy-ins. Short positions in this engine are therefore optimistic.
