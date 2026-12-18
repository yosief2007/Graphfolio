
"""Build weighted financial networks from stock correlations."""

import networkx as nx
import numpy as np
import pandas as pd


def build_correlation_graph(
    correlation: pd.DataFrame,
    threshold: float = 0.5,
) -> nx.Graph:
    """Connect stock pairs with positive correlation above a threshold."""

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    if correlation.empty:
        raise ValueError("Correlation matrix cannot be empty.")

    if not correlation.index.equals(correlation.columns):
        raise ValueError("Correlation matrix labels must match.")

    values = correlation.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Correlations must be finite.")

    if not np.allclose(values, values.T):
        raise ValueError("Correlation matrix must be symmetric.")

    graph = nx.Graph()

    # Add every company as a node.
    graph.add_nodes_from(correlation.index)

    # Examine each unique pair of companies.
    tickers = correlation.columns.tolist()

    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            strength = float(values[i, j])

            if strength >= threshold and strength > 0:
                graph.add_edge(
                    tickers[i],
                    tickers[j],
                    weight=strength,
                )

    return graph

