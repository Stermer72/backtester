import pandas as pd


class DataHandler:

    REQUIRED_COLUMNS = {"Open", "High", "Low", "Close", "Volume"}

    def __init__(self, df: pd.DataFrame):
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing required columns: {missing}")

        df = df.sort_index()

        if df.index.duplicated().any():
            raise ValueError("DataFrame contains duplicate timestamps.")

        self._df = df

    def stream(self):
        for i in range(len(self._df)):
            timestamp = self._df.index[i]
            history = self._df.iloc[: i + 1]
            yield timestamp, history

    def __iter__(self):
        return self.stream()


def train_test_split(df: pd.DataFrame, train_frac: float = 0.7):
    """Split a sorted OHLCV DataFrame into in-sample and out-of-sample portions.

    Returns (train_df, test_df). The split is purely chronological — no shuffling.
    train_frac=0.7 means the first 70% of bars are in-sample.
    """
    split_idx = int(len(df) * train_frac)
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()
