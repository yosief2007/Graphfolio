
"""Download historical stock prices for Graphfolio."""

import pandas as pd
import yfinance as yf


def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted daily closing prices for selected stocks."""

    if not tickers:
        raise ValueError("The ticker list cannot be empty.")

    raw_data = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        group_by="column",
        multi_level_index=True,
        progress=False,
        threads=False,
    )

    if raw_data is None or raw_data.empty:
        raise RuntimeError("No stock prices were downloaded.")

    prices = raw_data["Close"].copy()

    prices = prices.reindex(columns=tickers)
    prices = prices.sort_index()

    return prices
