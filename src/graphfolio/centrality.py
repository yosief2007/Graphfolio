
"""Calculate node strength in financial correlation networks."""

import networkx as nx
import numpy as np
import pandas as pd


def calculate_node_strength(graph: nx.Graph) -> pd.Series:
    """Return each stock's total weighted connection strength."""

    if graph.is_directed():
        raise ValueError("Expected an undirected graph.")

    if graph.number_of_nodes() == 0:
        raise ValueError("Graph cannot be empty.")

    # Check that every edge has a valid correlation weight.
    for _, _, data in graph.edges(data=True):
        weight = data.get("weight")

        if not isinstance(weight, (int, float, np.number)):
            raise ValueError("Every edge must have a numeric weight.")

        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Edge weights must be finite and nonnegative.")

    # Sum the weights of all edges touching each node.
    strength = dict(graph.degree(weight="weight"))

    return pd.Series(
        strength,
        dtype=float,
        name="node_strength",
    )
