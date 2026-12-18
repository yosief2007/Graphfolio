
"""Analyze calendar-year and research-period portfolio returns."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("data/processed")

# Load daily returns after 10-bps transaction costs.
returns = pd.read_csv(
    DATA_DIR / "backtest_three_strategies_net_10bps_daily.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

if set(returns.columns) != {"A", "B", "C"}:
    raise ValueError("Expected strategies A, B and C.")

if (
    returns.empty
    or not returns.index.is_unique
    or returns.isna().any().any()
    or not np.isfinite(returns.to_numpy()).all()
):
    raise ValueError("Invalid portfolio returns.")


def cumulative_return_percent(data):
    """Calculate compounded returns for each strategy."""
    return ((1.0 + data).prod() - 1.0) * 100


# --------------------------------------------------
# 1. CALENDAR-YEAR RETURNS
# --------------------------------------------------

annual_results = {}

for year, group in returns.groupby(returns.index.year):
    annual_results[year] = cumulative_return_percent(group)

annual = pd.DataFrame.from_dict(
    annual_results,
    orient="index",
)

annual.index.name = "Year"

# Difference in percentage points.
annual["B minus A (pp)"] = annual["B"] - annual["A"]

print("\nANNUAL NET RETURNS (%)")
print("-" * 65)
print(annual.round(2).to_string())


# --------------------------------------------------
# 2. RESEARCH-PERIOD RETURNS
# --------------------------------------------------

periods = {
    "Development (2018-2020)": ("2018-01-01", "2020-12-31"),
    "Validation (2021)": ("2021-01-01", "2021-12-31"),
    "Test period (2022-2025)": ("2022-01-01", "2025-12-31"),
}

period_rows = []

for name, (start, end) in periods.items():

    period_returns = returns.loc[start:end]

    if period_returns.empty:
        raise ValueError(f"No returns for {name}.")

    performance = cumulative_return_percent(period_returns)

    period_rows.append({
        "Period": name,
        "Trading Days": len(period_returns),
        "A (%)": performance["A"],
        "B (%)": performance["B"],
        "C (%)": performance["C"],
        "B minus A (pp)": performance["B"] - performance["A"],
    })

period_results = pd.DataFrame(period_rows).set_index("Period")

print("\nPERFORMANCE BY RESEARCH PERIOD")
print("-" * 85)
print(period_results.round(2).to_string())


# --------------------------------------------------
# 3. SAVE COMPLETE RESULTS
# --------------------------------------------------

annual.to_csv(
    DATA_DIR / "backtest_annual_net_returns.csv"
)

period_results.to_csv(
    DATA_DIR / "backtest_period_net_returns.csv"
)

print("\nSaved annual and period performance tables.")
