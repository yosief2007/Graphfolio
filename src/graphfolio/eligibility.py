
"""Select stocks with sufficient historical returns."""

import pandas as pd


def get_eligible_tickers(
    returns: pd.DataFrame,
    as_of: str,
    lookback_days: int = 252,
) -> list[str]:
    """Find stocks with complete returns in the past lookback window."""

    if lookback_days <= 0:
        raise ValueError("Lookback days must be positive.")

    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("Returns must have a DatetimeIndex.")

    if not returns.index.is_monotonic_increasing:
        raise ValueError("Return dates must be sorted.")

    # Only use information available by the decision date.
    history = returns.loc[returns.index <= pd.Timestamp(as_of)]

    # Keep the most recent lookback_days trading days.
    window = history.tail(lookback_days)

    if len(window) < lookback_days:
        raise ValueError("Not enough historical observations.")

    # True only when a stock has no missing returns in the window.
    eligible = window.notna().all(axis=0)

    return window.columns[eligible].tolist()
