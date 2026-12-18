
"""Analyze how correlation thresholds change the financial network."""

import networkx as nx
import pandas as pd

from graphfolio.graph import build_correlation_graph


# Load the historical correlation matrix.
correlation = pd.read_csv(
    "data/processed/correlation_2018_01_31.csv",
    index_col=0,
)

# Compare several possible graph thresholds.
thresholds = [0.2, 0.3, 0.4, 0.5, 0.6]

print("FINANCIAL NETWORK ANALYSIS")
print("-" * 65)

for threshold in thresholds:

    # Build the graph at this threshold.
    graph = build_correlation_graph(
        correlation,
        threshold=threshold,
    )

    # Count stocks and connections.
    nodes = graph.number_of_nodes()
    edges = graph.number_of_edges()

    # Count separate connected groups.
    components = nx.number_connected_components(graph)

    # Count stocks without any edges.
    isolated = len(list(nx.isolates(graph)))

    # Find the largest connected group.
    largest_component = max(
        len(component)
        for component in nx.connected_components(graph)
    )

    print(
        f"Threshold: {threshold:.1f} | "
        f"Nodes: {nodes} | "
        f"Edges: {edges} | "
        f"Components: {components} | "
        f"Isolated: {isolated} | "
        f"Largest group: {largest_component}"
    )
