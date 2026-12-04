import pandas as pd
import yfinance as yf


def fetch_ohlcv(ticker: str, start: str, end: str, interval: str) -> pd.DataFrame:
    """Download OHLCV bars for a single ticker, normalized to lowercase columns."""
    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )
    if df.empty:
        return df

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    df.index.name = "time"
    return df.reset_index()
