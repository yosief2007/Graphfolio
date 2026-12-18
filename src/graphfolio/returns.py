
"""Calculate daily stock returns from adjusted prices."""

import pandas as pd


def calculate_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate simple daily returns for each stock."""

    if prices.empty:
        raise ValueError("The price table is empty.")

    if prices.isna().any().any():
        raise ValueError("The price table contains missing values.")

    if (prices <= 0).any().any():
        raise ValueError("Stock prices must be positive.")

    returns = prices.pct_change(fill_method=None)

    return returns.iloc[1:]




def calculate_returns_with_missing(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily returns while preserving missing observations."""

    if prices.empty:
        raise ValueError("The price table is empty.")

    if (prices <= 0).any().any():
        raise ValueError("All available stock prices must be positive.")

    returns = prices.pct_change(fill_method=None)

    return returns.iloc[1:]
