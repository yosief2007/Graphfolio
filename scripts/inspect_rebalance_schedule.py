
"""Inspect monthly portfolio formation dates."""

import pandas as pd


returns = pd.read_csv(
    "data/processed/daily_returns_220_candidates_2017_2025.csv",
    index_col=0,
    parse_dates=True,
)

returns = returns.sort_index()

if not returns.index.is_unique:
    raise ValueError("Duplicate trading dates found.")

# Select the research period.
dates = returns.loc[
    "2018-01-01":"2025-12-31"
].index

if dates.empty:
    raise ValueError("No trading dates found.")

# Find the final available trading day of each month.
month_ends = (
    pd.Series(dates, index=dates)
    .groupby(dates.to_period("M"))
    .max()
)

# The last month has no following month in our dataset.
formation_dates = month_ends.iloc[:-1]

print("\nMONTHLY PORTFOLIO FORMATION SCHEDULE")
print("-" * 50)

print("Formation dates:", len(formation_dates))
print("First formation:", formation_dates.iloc[0].date())
print("Last formation:", formation_dates.iloc[-1].date())

print("\nFIRST FIVE FORMATION DATES")
print(formation_dates.head().to_string())

print("\nLAST FIVE FORMATION DATES")
print(formation_dates.tail().to_string())
