
"""Compare portfolio allocations for all three strategies."""

import pandas as pd

from graphfolio.strategies import equal_cluster_weight


# Load previously calculated Strategies A and B.
comparison = pd.read_csv(
    "data/processed/portfolio_weights_2018_01_31.csv",
    index_col=0,
)

# Load spectral clustering assignments.
clusters = pd.read_csv(
    "data/processed/spectral_clusters_2018_01_31.csv",
    index_col=0,
)["Cluster"]

# Every stock must be represented in both datasets.
if set(comparison.index) != set(clusters.index):
    raise ValueError("Portfolio and cluster stock universes differ.")

clusters = clusters.reindex(comparison.index)

# Compute Strategy C.
weights_c = equal_cluster_weight(clusters)

comparison["Cluster"] = clusters
comparison["Strategy C (%)"] = weights_c * 100

print("\nTHREE-STRATEGY PORTFOLIO COMPARISON")
print("-" * 55)

for column in [
    "Strategy A (%)",
    "Strategy B (%)",
    "Strategy C (%)",
]:
    weights = comparison[column] / 100

    effective = 1.0 / (weights ** 2).sum()

    print(f"\n{column}")
    print("Total allocation (%):", round(weights.sum() * 100, 3))
    print("Effective stocks:", round(effective, 2))
    print("Largest holding (%):", round(weights.max() * 100, 3))
    print("Top 10 holdings (%):", round(
        weights.nlargest(10).sum() * 100, 3
    ))

# Verify that Strategy C allocates equally to each cluster.
print("\nSTRATEGY C ALLOCATION BY CLUSTER (%)")

print(
    comparison.groupby("Cluster")["Strategy C (%)"]
    .sum()
    .round(3)
    .to_string()
)

# Save the complete 211-stock comparison.
comparison.to_csv(
    "data/processed/portfolio_weights_all_2018_01_31.csv"
)

print("\nSaved all 211 stock allocations.")
