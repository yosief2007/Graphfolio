
"""Compare equal-weight and network-centrality portfolios."""

import pandas as pd

from graphfolio.graph import build_correlation_graph
from graphfolio.centrality import calculate_node_strength
from graphfolio.strategies import (
    equal_weight,
    inverse_strength_weight,
)


# Load historical stock correlations.
correlation = pd.read_csv(
    "data/processed/correlation_2018_01_31.csv",
    index_col=0,
)

# Construct our historical financial network.
graph = build_correlation_graph(
    correlation,
    threshold=0.30,
)

# Measure each company's connection strength.
strength = calculate_node_strength(graph)

# Strategy A: Equal weighting.
weights_a = equal_weight(list(graph.nodes()))

# Strategy B: Inverse node strength.
weights_b = inverse_strength_weight(strength)

# Combine results into one table.
comparison = pd.DataFrame({
    "Node Strength": strength,
    "Strategy A (%)": weights_a * 100,
    "Strategy B (%)": weights_b * 100,
})

print("\nGRAPHFOLIO: PORTFOLIO STRATEGY COMPARISON")
print("-" * 60)

print("Stocks:", len(comparison))
print("Strategy A total:", round(weights_a.sum(), 6))
print("Strategy B total:", round(weights_b.sum(), 6))

print("\nTOP 10 LARGEST STRATEGY B ALLOCATIONS")
print(
    comparison
    .sort_values("Strategy B (%)", ascending=False)
    .head(10)
    .round(3)
    .to_string()
)

print("\nTOP 10 SMALLEST STRATEGY B ALLOCATIONS")
print(
    comparison
    .sort_values("Strategy B (%)")
    .head(10)
    .round(3)
    .to_string()
)

# Examine portfolio concentration.
isolated = strength == 0

print("\nPORTFOLIO CONCENTRATION")
print("Largest A weight (%):", round(weights_a.max() * 100, 3))
print("Largest B weight (%):", round(weights_b.max() * 100, 3))

print(
    "Strategy B allocation to isolated stocks (%):",
    round(weights_b[isolated].sum() * 100, 3),
)

# Save the allocation comparison.
comparison.to_csv(
    "data/processed/portfolio_weights_2018_01_31.csv"
)

print("\nSaved portfolio allocation comparison.")
