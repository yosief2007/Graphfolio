
"""Analyze sector allocations across all monthly formations."""

from pathlib import Path

import numpy as np
import pandas as pd

from graphfolio.eligibility import get_eligible_tickers
from graphfolio.correlation import calculate_correlation_matrix
from graphfolio.graph import build_correlation_graph
from graphfolio.centrality import calculate_node_strength
from graphfolio.strategies import equal_weight, inverse_strength_weight
from graphfolio.universe import STOCKS_BY_SECTOR


DATA_DIR = Path("data/processed")

returns = pd.read_csv(
    DATA_DIR / "daily_returns_220_candidates_2017_2025.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

# Use the exact dates from our completed backtest.
formations = pd.read_csv(
    DATA_DIR / "backtest_strategy_B_formations.csv",
    parse_dates=["formation_date"],
)

ticker_to_sector = {
    ticker: sector
    for sector, tickers in STOCKS_BY_SECTOR.items()
    for ticker in tickers
}

records = []

for _, formation in formations.iterrows():

    date = formation["formation_date"]
    as_of = date.strftime("%Y-%m-%d")

    eligible = get_eligible_tickers(
        returns,
        as_of=as_of,
        lookback_days=252,
    )

    if len(eligible) != formation["eligible_stocks"]:
        raise ValueError(f"Eligibility mismatch on {as_of}.")

    history = returns.loc[:date, eligible]

    # Strategy A weights.
    weights_a = equal_weight(eligible)

    # Strategy B weights.
    correlation = calculate_correlation_matrix(
        history,
        as_of=as_of,
        lookback_days=252,
    )

    graph = build_correlation_graph(
        correlation,
        threshold=0.30,
    )

    strength = calculate_node_strength(graph)
    weights_b = inverse_strength_weight(strength)

    # Ensure every stock has a known sector.
    sectors = pd.Series({
        ticker: ticker_to_sector.get(ticker)
        for ticker in eligible
    })

    if sectors.isna().any():
        raise ValueError(f"Missing sector label on {as_of}.")

    allocations = pd.DataFrame({
        "Sector": sectors,
        "A": weights_a,
        "B": weights_b,
    })

    sector_weights = (
        allocations.groupby("Sector")[["A", "B"]]
        .sum()
        .mul(100)
    )

    for sector, row in sector_weights.iterrows():
        records.append({
            "Date": date,
            "Sector": sector,
            "A (%)": row["A"],
            "B (%)": row["B"],
            "B minus A (pp)": row["B"] - row["A"],
        })


# Full history: one entry per sector per formation.
exposure = pd.DataFrame(records)

if len(exposure) != len(formations) * len(STOCKS_BY_SECTOR):
    raise ValueError("Unexpected number of sector observations.")

# Average target allocation to each sector across formations.
average_exposure = (
    exposure.groupby("Sector")[
        ["A (%)", "B (%)", "B minus A (pp)"]
    ]
    .mean()
    .sort_values("B minus A (pp)", ascending=False)
)

print("\nHISTORICAL SECTOR EXPOSURE ANALYSIS")
print("-" * 65)
print("Formation dates:", len(formations))
print("Sectors:", len(average_exposure))

print("\nAVERAGE MONTHLY TARGET ALLOCATION (%)")
print(average_exposure.round(2).to_string())

# Measure total sector allocation difference per month.
sector_difference = (
    exposure.groupby("Date")["B minus A (pp)"]
    .apply(lambda values: values.abs().sum() / 2)
)

print("\nAVERAGE SECTOR ALLOCATION DIFFERENCE")
print(
    "Average one-way sector-weight difference (pp):",
    round(sector_difference.mean(), 2),
)

# Save all observations and the summary.
exposure.to_csv(
    DATA_DIR / "historical_sector_exposures.csv",
    index=False,
)

average_exposure.to_csv(
    DATA_DIR / "average_sector_exposures.csv"
)

print("\nSaved complete sector exposure history.")
