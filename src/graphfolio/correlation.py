
"""Calculate correlations between historical stock returns."""

import pandas as pd

from graphfolio.eligibility import get_eligible_tickers


def calculate_correlation_matrix(
    returns: pd.DataFrame,
    as_of: str,
    lookback_days: int = 252,
) -> pd.DataFrame:
    """Calculate correlations using only available historical data."""

    # Select stocks with enough past returns.
    eligible = get_eligible_tickers(
        returns,
        as_of,
        lookback_days,
    )

    if not eligible:
        raise ValueError("No eligible stocks were found.")

    # Restrict the data to the decision date and earlier.
    history = returns.loc[
        returns.index <= pd.Timestamp(as_of),
        eligible,
    ]

    # Use the most recent 252 trading days by default.
    window = history.tail(lookback_days)

    # Calculate Pearson correlations.
    correlation = window.corr(method="pearson")

    if correlation.isna().any().any():
        raise ValueError("Some correlations could not be calculated.")

    return correlation



"""Calculate correlations between historical stock returns."""

import pandas as pd

from graphfolio.eligibility import get_eligible_tickers


def calculate_correlation_matrix(
    returns: pd.DataFrame,
    as_of: str,
    lookback_days: int = 252,
) -> pd.DataFrame:
    """Calculate stock correlations using only historical data."""

    # Identify stocks with enough historical returns.
    eligible = get_eligible_tickers(
        returns,
        as_of,
        lookback_days,
    )

    if len(eligible) < 2:
        raise ValueError("At least two eligible stocks are required.")

    # Exclude all returns after the decision date.
    history = returns.loc[
        returns.index <= pd.Timestamp(as_of),
        eligible,
    ]

    # Use the most recent lookback window.
    window = history.tail(lookback_days)

    # Calculate correlations between every pair of stocks.
    correlation = window.corr(method="pearson")

    if correlation.isna().any().any():
        raise ValueError("Some correlations are undefined.")

    return correlation
