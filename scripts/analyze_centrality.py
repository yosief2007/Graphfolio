
"""Analyze weighted degree centrality in the stock network."""

from pathlib import Path

import pandas as pd

from graphfolio.centrality import calculate_node_strength
from graphfolio.graph import build_correlation_graph


# Load historical correlations.
correlation = pd.read_csv(
    "data/processed/correlation_2018_01_31.csv",
    index_col=0,
)

# Use our exploratory threshold of 0.30.
graph = build_correlation_graph(
    correlation,
    threshold=0.30,
)

# Calculate the strength of every stock.
strength = calculate_node_strength(graph)

# Rank stocks from strongest to weakest.
ranking = strength.sort_values(ascending=False)

print("\nGRAPHFOLIO: WEIGHTED DEGREE ANALYSIS")
print("-" * 50)

print("Stocks analyzed:", len(ranking))
print("Maximum strength:", round(ranking.max(), 3))
print("Average strength:", round(ranking.mean(), 3))
print("Isolated stocks:", int((ranking == 0).sum()))

print("\nTOP 10 MOST CONNECTED STOCKS")
print(ranking.head(10).round(3).to_string())

print("\nBOTTOM 10 LEAST CONNECTED STOCKS")
print(ranking.tail(10).round(3).to_string())


# Save the complete rankings.
output_path = Path(
    "data/processed/node_strength_2018_01_31.csv"
)

ranking.to_csv(output_path, header=True)

print("\nSaved rankings to:", output_path)
