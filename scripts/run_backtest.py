import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

from backtester.data import DataHandler, train_test_split
from backtester.engine import Backtest, all_in_sizer
from backtester.execution import ExecutionHandler
from backtester.metrics import cagr, max_drawdown, sharpe, sortino, total_return
from backtester.portfolio import Portfolio
from backtester.strategy import MovingAverageCrossover

# configuration: defaults reproduce the README chart; override any of them
# from the command line, e.g.
#   python scripts/run_backtest.py --ticker AAPL --short-window 10 --long-window 30
parser = argparse.ArgumentParser(
    description="Run a moving-average crossover backtest and plot the equity curve."
)
parser.add_argument("--ticker", default="SPY", help="ticker to download (default SPY)")
parser.add_argument("--start", default="2018-01-01", help="start date, YYYY-MM-DD")
parser.add_argument("--end", default="2023-12-31", help="end date, YYYY-MM-DD")
parser.add_argument("--cash", type=float, default=10_000.0, help="initial cash")
parser.add_argument("--commission", type=float, default=5.0, help="flat fee per trade")
parser.add_argument("--slippage", type=float, default=0.001,
                    help="slippage as a fraction of the close, applied each side")
parser.add_argument("--short-window", type=int, default=20, help="short moving-average window")
parser.add_argument("--long-window", type=int, default=50, help="long moving-average window")
parser.add_argument("--train-frac", type=float, default=0.70,
                    help="fraction of data reserved as in-sample; the rest is backtested")
parser.add_argument("--no-show", action="store_true",
                    help="save the chart to outputs/ without opening a window")
args = parser.parse_args()

TICKER       = args.ticker
START        = args.start
END          = args.end
INITIAL_CASH = args.cash
COMMISSION   = args.commission
SLIPPAGE     = args.slippage
SHORT_WINDOW = args.short_window
LONG_WINDOW  = args.long_window
TRAIN_FRAC   = args.train_frac

# data
print(f"Downloading {TICKER} {START} to {END} ...")
try:
    raw = yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError("empty DataFrame")
    # yfinance may return MultiIndex columns for a single ticker; flatten if so
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    print(f"  Downloaded {len(raw)} bars from yfinance.")
except Exception as exc:
    print(f"  Warning: could not download {TICKER} ({exc})")
    print("  Falling back to synthetic data for demonstration.\n")
    import numpy as np
    np.random.seed(42)
    dates = pd.date_range(START, END, freq="B")
    closes = 300 * np.cumprod(1 + np.random.normal(0.0003, 0.012, len(dates)))
    raw = pd.DataFrame(
        {
            "Open":   closes * 0.999,
            "High":   closes * 1.005,
            "Low":    closes * 0.995,
            "Close":  closes,
            "Volume": 50_000_000,
        },
        index=dates,
    )
    TICKER = "SYNTHETIC (SPY proxy)"

_, oos = train_test_split(raw, train_frac=TRAIN_FRAC)
print(f"Out-of-sample: {oos.index[0].date()} to {oos.index[-1].date()} ({len(oos)} bars)\n")

# backtest
curve, trades = Backtest(
    DataHandler(oos),
    MovingAverageCrossover(short_window=SHORT_WINDOW, long_window=LONG_WINDOW),
    Portfolio(initial_cash=INITIAL_CASH),
    ExecutionHandler(commission=COMMISSION, slippage=SLIPPAGE),
    all_in_sizer,
).run()

# metrics
returns     = curve.pct_change().dropna()
buys        = [t for t in trades if t.quantity > 0]
sells       = [t for t in trades if t.quantity < 0]
div = "-" * 44

# terminal report
print("=" * 44)
print("{:^44}".format("BACKTEST REPORT"))
print("=" * 44)
print(f"  Ticker     : {TICKER}")
print(f"  Strategy   : MovingAverageCrossover({SHORT_WINDOW}, {LONG_WINDOW})")
print(f"  Period     : {curve.index[0].date()} to {curve.index[-1].date()}")
print(f"  Bars       : {len(curve)}")
print(f"  Commission : ${COMMISSION:.2f} per trade   Slippage: {SLIPPAGE*100:.1f}%")
print(div)
print(f"  Starting $ : {curve.iloc[0]:>10,.2f}")
print(f"  Ending $   : {curve.iloc[-1]:>10,.2f}")
print(div)
print(f"  Total rtn  : {total_return(curve)*100:>9.2f} %")
print(f"  CAGR       : {cagr(curve, 252)*100:>9.2f} %")
print(f"  Sharpe     : {sharpe(returns, 252):>9.3f}")
print(f"  Sortino    : {sortino(returns, 252):>9.3f}")
print(f"  Max DD     : {max_drawdown(curve)*100:>9.2f} %")
print(div)
print(f"  Trades     : {len(trades)}  ({len(buys)} buys, {len(sells)} sells)")
print()

if trades:
    print(f"  {'Date':<12} {'Side':<5} {'Qty':>6}  {'@ Price':>10}   Comm")
    print("  " + div)
    for t in trades:
        side = "BUY " if t.quantity > 0 else "SELL"
        print(f"  {str(t.timestamp.date()):<12} {side}  "
              f"{abs(t.quantity):>6.0f}  @ {t.price:>9.2f}   ${t.commission:.2f}")

# equity curve plot
fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(curve.index, curve.values, color="steelblue", linewidth=1.5, label="Equity")
ax.axhline(INITIAL_CASH, color="grey", linewidth=0.8, linestyle="--", label="Starting capital")

for t in trades:
    if t.timestamp in curve.index:
        y = curve[t.timestamp]
        color  = "green" if t.quantity > 0 else "red"
        marker = "^"     if t.quantity > 0 else "v"
        ax.scatter(t.timestamp, y, color=color, marker=marker, s=70, zorder=5)

# legend proxies for trade markers
from matplotlib.lines import Line2D
handles, labels = ax.get_legend_handles_labels()
handles += [
    Line2D([0], [0], marker="^", color="w", markerfacecolor="green", markersize=9, label="Buy"),
    Line2D([0], [0], marker="v", color="w", markerfacecolor="red",   markersize=9, label="Sell"),
]
ax.legend(handles=handles)

ax.set_title(
    f"{TICKER}, MovingAverageCrossover({SHORT_WINDOW}, {LONG_WINDOW})"
    f"  |  Out-of-sample  |  Sharpe {sharpe(returns, 252):.2f}",
    fontsize=12,
)
ax.set_xlabel("Date")
ax.set_ylabel("Portfolio Value ($)")
ax.grid(alpha=0.3)
plt.tight_layout()

# save alongside showing, so the README chart can be regenerated with this script
out_dir = pathlib.Path(__file__).resolve().parents[1] / "outputs"
out_dir.mkdir(exist_ok=True)
fig.savefig(out_dir / "equity_curve.png", dpi=150)
print(f"\nChart saved to {out_dir / 'equity_curve.png'}")

if not args.no_show:
    plt.show()
