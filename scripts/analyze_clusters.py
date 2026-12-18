
"""Analyze spectral clusters for January 2018."""

from pathlib import Path

import pandas as pd

from graphfolio.clustering import cluster_stocks
from graphfolio.universe import STOCKS_BY_SECTOR


correlation = pd.read_csv(
    "data/processed/correlation_2018_01_31.csv",
    index_col=0,
)

# Assign every eligible stock to a cluster.
clusters = cluster_stocks(correlation, n_clusters=8)

print("\nSPECTRAL CLUSTERING RESULTS")
print("-" * 50)
print("Stocks analyzed:", len(clusters))
print("Stocks assigned:", clusters.notna().sum())
print("Clusters discovered:", clusters.nunique())

print("\nSTOCKS PER CLUSTER")
print(clusters.value_counts().sort_index().to_string())


# Add sector labels for interpretation only.
ticker_to_sector = {
    ticker: sector
    for sector, tickers in STOCKS_BY_SECTOR.items()
    for ticker in tickers
}

results = pd.DataFrame({
    "Cluster": clusters,
    "Sector": clusters.index.map(ticker_to_sector),
})

if results["Sector"].isna().any():
    raise ValueError("Missing sector labels.")

# Count sector membership inside each cluster.
sector_counts = pd.crosstab(
    results["Cluster"],
    results["Sector"],
)

print("\nSECTOR COMPOSITION OF CLUSTERS")
print(sector_counts.to_string())

# Save the complete results, not only a preview.
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

results.to_csv(
    output_dir / "spectral_clusters_2018_01_31.csv"
)

sector_counts.to_csv(
    output_dir / "spectral_cluster_sectors_2018_01_31.csv"
)

print("\nSaved all stock cluster assignments.")
