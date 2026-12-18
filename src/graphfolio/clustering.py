
"""Spectral clustering of financial correlation networks."""

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import SpectralClustering


def build_affinity_matrix(correlation: pd.DataFrame) -> pd.DataFrame:
    """Convert stock correlations into nonnegative similarities."""

    if correlation.empty:
        raise ValueError("Correlation matrix cannot be empty.")

    if not correlation.index.is_unique:
        raise ValueError("Stock tickers must be unique.")

    if not correlation.index.equals(correlation.columns):
        raise ValueError("Matrix row and column labels must match.")

    values = correlation.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Correlations must be finite.")

    if not np.allclose(values, values.T):
        raise ValueError("Correlation matrix must be symmetric.")

    if (values < -1.000001).any() or (values > 1.000001).any():
        raise ValueError("Invalid correlation coefficient.")

    # Preserve positive correlations and emphasize strong ones.
    affinity_values = np.clip(values, 0.0, 1.0) ** 2

    # A stock should not have an edge to itself.
    np.fill_diagonal(affinity_values, 0.0)

    return pd.DataFrame(
        affinity_values,
        index=correlation.index,
        columns=correlation.columns,
    )


def cluster_stocks(
    correlation: pd.DataFrame,
    n_clusters: int = 8,
) -> pd.Series:
    """Assign every stock to a spectral cluster."""

    if not isinstance(n_clusters, int) or isinstance(n_clusters, bool):
        raise ValueError("Number of clusters must be an integer.")

    affinity = build_affinity_matrix(correlation)

    if not 2 <= n_clusters < len(affinity):
        raise ValueError("Invalid number of clusters.")

    # Diagnose disconnected similarity graphs before clustering.
    components, _ = connected_components(
        affinity.to_numpy(),
        directed=False,
    )

    if components != 1:
        raise ValueError(
            f"Affinity graph has {components} connected components."
        )

    model = SpectralClustering(
        n_clusters=n_clusters,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=42,
        n_init=20,
    )

    labels = model.fit_predict(affinity.to_numpy())

    return pd.Series(
        labels + 1,
        index=correlation.index,
        name="cluster",
        dtype=int,
    )
