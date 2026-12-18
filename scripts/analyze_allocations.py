
"""Analyze portfolio concentration and sector allocations."""

from pathlib import Path

import pandas as pd

from graphfolio.graph import build_correlation_graph
from graphfolio.centrality import calculate_node_strength
from graphfolio.strategies import equal_weight, inverse_strength_weight
from graphfolio.universe import STOCKS_BY_SECTOR


# 1. Load the historical correlation matrix.
correlation = pd.read_csv(
    "data/processed/correlation_2018_01_31.csv",
    index_col=0,
)

# 2. Build our exploratory financial graph.
graph = build_correlation_graph(
    correlation,
    threshold=0.30,
)

# 3. Calculate both portfolio strategies.
strength = calculate_node_strength(graph)

weights_a = equal_weight(list(graph.nodes()))
weights_b = inverse_strength_weight(strength)


# 4. Define a function that measures concentration.
def effective_number_of_stocks(weights: pd.Series) -> float:
    """Return the inverse of the sum of squared weights."""
    return 1.0 / (weights ** 2).sum()


print("\nGRAPHFOLIO: PORTFOLIO CONCENTRATION")
print("-" * 55)

print(
    "Strategy A effective stocks:",
    round(effective_number_of_stocks(weights_a), 2),
)

print(
    "Strategy B effective stocks:",
    round(effective_number_of_stocks(weights_b), 2),
)

print(
    "Strategy A top 10 allocation (%):",
    round(weights_a.nlargest(10).sum() * 100, 2),
)

print(
    "Strategy B top 10 allocation (%):",
    round(weights_b.nlargest(10).sum() * 100, 2),
)


# 5. Create a dictionary mapping each ticker to its sector.
ticker_to_sector = {
    ticker: sector
    for sector, tickers in STOCKS_BY_SECTOR.items()
    for ticker in tickers
}

# 6. Combine weights and sector labels.
allocations = pd.DataFrame({
    "Strategy A": weights_a,
    "Strategy B": weights_b,
})

allocations["Sector"] = allocations.index.map(ticker_to_sector)

if allocations["Sector"].isna().any():
    raise ValueError("Some stocks do not have sector labels.")


# 7. Add up the weights belonging to each sector.
sector_exposure = (
    allocations
    .groupby("Sector")[["Strategy A", "Strategy B"]]
    .sum()
    .mul(100)
    .sort_values("Strategy B", ascending=False)
)

print("\nSECTOR ALLOCATION COMPARISON (%)")
print("-" * 55)
print(sector_exposure.round(2).to_string())


# 8. Save the results.
output_path = Path(
    "data/processed/sector_exposure_2018_01_31.csv"
)

sector_exposure.to_csv(output_path)

print("\nSaved sector analysis to:", output_path)
