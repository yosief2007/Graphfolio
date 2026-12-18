
"""Portfolio allocation strategies for Graphfolio."""

import numpy as np
import pandas as pd


def equal_weight(tickers: list[str]) -> pd.Series:
    """Assign an equal portfolio weight to each stock."""

    if len(tickers) == 0:
        raise ValueError("At least one stock is required.")

    if len(tickers) != len(set(tickers)):
        raise ValueError("Ticker symbols must be unique.")

    n = len(tickers)

    weights = pd.Series(
        1.0 / n,
        index=tickers,
        name="equal_weight",
        dtype=float,
    )

    return weights


def inverse_strength_weight(
    strength: pd.Series,
) -> pd.Series:
    """Allocate less weight to more strongly connected stocks."""

    if strength.empty:
        raise ValueError("Node strength cannot be empty.")

    if not strength.index.is_unique:
        raise ValueError("Stock tickers must be unique.")

    values = strength.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Node strengths must be finite.")

    if (values < 0).any():
        raise ValueError("Node strengths cannot be negative.")

    # Convert node strength into an inverse-strength score.
    scores = 1.0 / (1.0 + strength)

    # Normalize scores so portfolio weights sum to 1.
    weights = scores / scores.sum()

    weights.name = "inverse_strength_weight"

    return weights

