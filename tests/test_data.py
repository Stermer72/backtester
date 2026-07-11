import pandas as pd
import pytest
from backtester.data import DataHandler, train_test_split


def make_df(dates, closes):
    """Build a minimal OHLCV DataFrame for testing."""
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


def test_bars_yielded_in_chronological_order():
    df = make_df(["2020-01-01", "2020-01-02", "2020-01-03"], [100, 101, 102])
    timestamps = [ts for ts, _ in DataHandler(df)]
    assert timestamps == sorted(timestamps)


def test_no_future_leakage():
    df = make_df(["2020-01-01", "2020-01-02", "2020-01-03"], [100, 101, 102])
    for ts, history in DataHandler(df):
        assert history.index.max() == ts


def test_history_grows_by_one_each_bar():
    df = make_df(["2020-01-01", "2020-01-02", "2020-01-03"], [100, 101, 102])
    for i, (_, history) in enumerate(DataHandler(df)):
        assert len(history) == i + 1


def test_out_of_order_input_is_sorted():
    df = make_df(["2020-01-03", "2020-01-01", "2020-01-02"], [102, 100, 101])
    timestamps = [ts for ts, _ in DataHandler(df)]
    assert timestamps == sorted(timestamps)


def test_duplicate_timestamps_raise():
    df = make_df(["2020-01-01", "2020-01-01", "2020-01-02"], [100, 100, 101])
    with pytest.raises(ValueError, match="duplicate"):
        DataHandler(df)


def test_missing_columns_raise():
    df = pd.DataFrame(
        {"Close": [100, 101]},
        index=pd.to_datetime(["2020-01-01", "2020-01-02"]),
    )
    with pytest.raises(ValueError, match="missing"):
        DataHandler(df)


# --- train_test_split ---

def _ten_bar_df():
    dates = [f"2020-01-{i:02d}" for i in range(1, 11)]
    return make_df(dates, list(range(100, 110)))


def test_split_sizes():
    train, test = train_test_split(_ten_bar_df(), train_frac=0.7)
    assert len(train) == 7
    assert len(test) == 3


def test_split_covers_all_bars():
    df = _ten_bar_df()
    train, test = train_test_split(df, train_frac=0.7)
    assert len(train) + len(test) == len(df)


def test_split_no_overlap():
    train, test = train_test_split(_ten_bar_df(), train_frac=0.7)
    assert len(train.index.intersection(test.index)) == 0


def test_split_chronological():
    # All train timestamps must come before all test timestamps
    train, test = train_test_split(_ten_bar_df(), train_frac=0.7)
    assert train.index.max() < test.index.min()
