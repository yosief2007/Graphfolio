
"""Build and save Graphfolio's daily return dataset."""

from pathlib import Path

import pandas as pd

from graphfolio.returns import calculate_daily_returns


# Locate our historical price dataset.
input_path = Path("data/raw/adjusted_close_2017_2025.csv")

# Decide where the calculated returns will be saved.
output_path = Path("data/processed/daily_returns_2017_2025.csv")

# Load stock prices into a Pandas DataFrame.
prices = pd.read_csv(
    input_path,
    index_col="Date",
    parse_dates=["Date"],
)

# Calculate daily returns.
returns = calculate_daily_returns(prices)

# Create the output folder if it does not exist.
output_path.parent.mkdir(parents=True, exist_ok=True)

# Save the calculated returns.
returns.to_csv(output_path, index_label="Date")

# Display information about our results.
print(f"Stocks: {len(returns.columns)}")
print(f"Return days: {len(returns)}")
print(f"Missing values: {returns.isna().sum().sum()}")

print("\nFirst five return rows:")
print(returns[["AAPL", "MSFT"]].head())

print(f"\nSaved returns to: {output_path}")
