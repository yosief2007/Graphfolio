
"""Calculate and visualize historical stock correlations."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from graphfolio.correlation import calculate_correlation_matrix


# Load our saved daily returns.
data_path = Path(
    "data/processed/daily_returns_220_candidates_2017_2025.csv"
)

returns = pd.read_csv(
    data_path,
    index_col="Date",
    parse_dates=["Date"],
)

# Reconstruct what was knowable at the end of January 2018.
as_of = "2018-01-31"

correlation = calculate_correlation_matrix(returns, as_of)

print("Correlation matrix shape:", correlation.shape)
print("Apple vs Microsoft:", round(correlation.loc["AAPL", "MSFT"], 3))
print("Exxon vs Chevron:", round(correlation.loc["XOM", "CVX"], 3))


# Save the complete correlation matrix.
matrix_path = Path("data/processed/correlation_2018_01_31.csv")
matrix_path.parent.mkdir(parents=True, exist_ok=True)

correlation.to_csv(matrix_path)


# Choose 12 stocks for a readable first visualization.
sample_tickers = [
    "AAPL", "MSFT",
    "JPM", "BAC",
    "XOM", "CVX",
    "JNJ", "MRK",
    "PG", "KO",
    "NEE", "DUK",
]

small_matrix = correlation.loc[
    sample_tickers,
    sample_tickers,
]


# Create the Matplotlib heatmap.
fig, ax = plt.subplots(figsize=(10, 8))

image = ax.imshow(
    small_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
)

ax.set_xticks(range(len(sample_tickers)))
ax.set_yticks(range(len(sample_tickers)))

ax.set_xticklabels(sample_tickers, rotation=45, ha="right")
ax.set_yticklabels(sample_tickers)

ax.set_title("Graphfolio: Stock Correlations as of January 2018")

fig.colorbar(image, ax=ax, label="Pearson correlation")

fig.tight_layout()


# Save the figure to the project.
figure_path = Path("figures/correlation_heatmap_2018.png")
figure_path.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(figure_path, dpi=200, bbox_inches="tight")
plt.close(fig)

print("Saved matrix to:", matrix_path)
print("Saved figure to:", figure_path)
