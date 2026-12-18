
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



def equal_cluster_weight(clusters: pd.Series) -> pd.Series:
    """Allocate capital equally across clusters, then stocks."""

    if clusters.empty:
        raise ValueError("Cluster assignments cannot be empty.")

    if not clusters.index.is_unique:
        raise ValueError("Stock tickers must be unique.")

    if clusters.isna().any():
        raise ValueError("Every stock must have a cluster.")

    if not pd.api.types.is_integer_dtype(clusters.dtype):
        raise ValueError("Cluster labels must be integers.")

    # Count the number of distinct clusters.
    n_clusters = clusters.nunique()

    # Count how many stocks belong to each cluster.
    cluster_sizes = clusters.value_counts()

    # Look up the size of each stock's cluster.
    stock_cluster_sizes = clusters.map(cluster_sizes)

    # Divide capital equally among clusters and their stocks.
    weights = 1.0 / (n_clusters * stock_cluster_sizes)

    return weights.astype(float).rename("equal_cluster_weight")
