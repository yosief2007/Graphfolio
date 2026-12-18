
"""Historical monthly buy-and-hold backtest of equal weighting."""

from pathlib import Path

import numpy as np
import pandas as pd

from graphfolio.eligibility import get_eligible_tickers
from graphfolio.strategies import equal_weight


# Load daily historical stock returns.
returns = pd.read_csv(
    "data/processed/daily_returns_220_candidates_2017_2025.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

if not returns.index.is_unique:
    raise ValueError("Duplicate trading dates found.")

dates = returns.index

# Identify the final trading day of each calendar month.
research_dates = dates[
    (dates >= "2018-01-01") &
    (dates <= "2025-12-31")
]

month_ends = (
    pd.Series(research_dates, index=research_dates)
    .groupby(research_dates.to_period("M"))
    .max()
)

# December 2025 is excluded as a formation date
# because we have no following trading month.
formation_dates = month_ends.iloc[:-1]

daily_results = {}
formation_log = []


for i, formation_date in enumerate(formation_dates):

    # 1. Determine eligibility using past returns only.
    eligible = get_eligible_tickers(
        returns,
        as_of=formation_date.strftime("%Y-%m-%d"),
        lookback_days=252,
    )

    if not eligible:
        raise ValueError(
            f"No eligible stocks on {formation_date.date()}."
        )

    # 2. Form an equally weighted portfolio.
    weights = equal_weight(eligible)

    # 3. Execute at the next trading day's close.
    execution_pos = dates.searchsorted(
        formation_date,
        side="right",
    )

    execution_date = dates[execution_pos]

    # 4. Determine the end of this holding period.
    if i + 1 < len(formation_dates):
        next_formation = formation_dates.iloc[i + 1]

        next_execution_pos = dates.searchsorted(
            next_formation,
            side="right",
        )

        end_date = dates[next_execution_pos]
    else:
        end_date = dates[-1]

    # Returns begin AFTER execution, and run through
    # the next execution close (or the dataset's end).
    period = returns.loc[
        (dates > execution_date) & (dates <= end_date),
        eligible,
    ]

    if period.empty:
        raise ValueError("Empty holding period.")

    if period.isna().any().any():
        raise ValueError(
            f"Missing holding-period returns after "
            f"{formation_date.date()}. "
            "Do not silently replace them with zero."
        )

    # 5. Track investment value in every stock.
    # Start with weights summing to 1.
    holdings = weights.copy()

    for day, day_returns in period.iterrows():

        previous_total = holdings.sum()

        # Each stock's invested value changes by
        # its own daily return.
        holdings = holdings * (1.0 + day_returns)

        new_total = holdings.sum()

        # Calculate the portfolio's daily return.
        portfolio_return = new_total / previous_total - 1.0

        daily_results[day] = portfolio_return

    formation_log.append({
        "formation_date": formation_date,
        "execution_date": execution_date,
        "eligible_stocks": len(eligible),
    })


# Combine daily returns into one time series.
portfolio_returns = pd.Series(
    daily_results,
    name="portfolio_return",
).sort_index()

# Calculate cumulative growth of $1.
portfolio_value = (1 + portfolio_returns).cumprod()

results = pd.DataFrame({
    "portfolio_return": portfolio_returns,
    "portfolio_value": portfolio_value,
})

log = pd.DataFrame(formation_log)

print("\nEQUAL-WEIGHT BACKTEST")
print("-" * 50)

print("Formation dates:", len(formation_dates))
print("Trading days evaluated:", len(results))
print("First return date:", results.index[0].date())
print("Last return date:", results.index[-1].date())

print(
    "Initial eligible stocks:",
    log["eligible_stocks"].iloc[0],
)

print(
    "Final eligible stocks:",
    log["eligible_stocks"].iloc[-1],
)

print(
    "Final value of $1:",
    round(portfolio_value.iloc[-1], 4),
)

print(
    "Cumulative return (%):",
    round((portfolio_value.iloc[-1] - 1) * 100, 2),
)


# Save results for later comparison.
output_dir = Path("data/processed")
output_dir.mkdir(exist_ok=True)

results.to_csv(
    output_dir / "backtest_equal_weight_gross_daily.csv"
)

log.to_csv(
    output_dir / "backtest_equal_weight_formations.csv",
    index=False,
)

print("\nSaved daily returns and formation log.")
