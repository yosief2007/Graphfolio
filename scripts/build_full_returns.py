
"""Build daily returns for the full candidate stock universe."""

from pathlib import Path

import pandas as pd

from graphfolio.returns import calculate_returns_with_missing


input_path = Path(
    "data/raw/adjusted_close_220_candidates_2017_2025.csv"
)

output_path = Path(
    "data/processed/daily_returns_220_candidates_2017_2025.csv"
)

prices = pd.read_csv(
    input_path,
    index_col="Date",
    parse_dates=["Date"],
)

returns = calculate_returns_with_missing(prices)

output_path.parent.mkdir(parents=True, exist_ok=True)
returns.to_csv(output_path, index_label="Date")

print("Companies:", len(returns.columns))
print("Return days:", len(returns))

complete = returns.columns[returns.notna().all()].tolist()
print("Complete return histories:", len(complete))

print("\nMissing returns:")
print(returns.isna().sum()[returns.isna().sum() > 0])

print("\nSaved to:", output_path)
