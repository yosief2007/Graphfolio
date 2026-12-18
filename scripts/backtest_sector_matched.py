
"""Compare network centrality with a sector-matched control."""

from pathlib import Path

import numpy as np
import pandas as pd

from graphfolio.backtest import run_monthly_backtest
from graphfolio.centrality import calculate_node_strength
from graphfolio.correlation import calculate_correlation_matrix
from graphfolio.graph import build_correlation_graph
from graphfolio.strategies import inverse_strength_weight
from graphfolio.universe import STOCKS_BY_SECTOR


DATA_DIR = Path("data/processed")
COST_BPS = 10

returns = pd.read_csv(
    DATA_DIR / "daily_returns_220_candidates_2017_2025.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

ticker_to_sector = {
    ticker: sector
    for sector, tickers in STOCKS_BY_SECTOR.items()
    for ticker in tickers
}


def sector_matched_strategy(history, formation_date):
    """Match B's sector weights but equal-weight within sectors."""

    correlation = calculate_correlation_matrix(
        history,
        as_of=formation_date.strftime("%Y-%m-%d"),
        lookback_days=252,
    )

    graph = build_correlation_graph(
        correlation,
        threshold=0.30,
    )

    strength = calculate_node_strength(graph)
    network_weights = inverse_strength_weight(strength)

    sectors = pd.Series(
        {
            ticker: ticker_to_sector[ticker]
            for ticker in history.columns
        }
    )

    # Total Strategy B allocation to each sector.
    sector_totals = network_weights.groupby(sectors).sum()

    # Number of eligible stocks in each sector.
    sector_sizes = sectors.value_counts()

    # Give each stock an equal share of its sector's allocation.
    control_weights = (
        sectors.map(sector_totals)
        / sectors.map(sector_sizes)
    ).astype(float)

    control_weights.name = "sector_matched_weight"

    # Verify that both portfolios have identical sector targets.
    control_sector_totals = control_weights.groupby(sectors).sum()

    if not np.allclose(
        control_sector_totals.sort_index(),
        sector_totals.sort_index(),
    ):
        raise AssertionError("Sector allocations do not match.")

    if not np.isclose(control_weights.sum(), 1.0):
        raise AssertionError("Portfolio does not sum to 100%.")

    return control_weights


def apply_costs(gross_returns, log):
    """Apply costs at the same execution dates as existing backtests."""

    factors = pd.Series(1.0, index=gross_returns.index)
    cost_rate = COST_BPS / 10_000

    for i, row in log.iterrows():
        date = pd.Timestamp(row["execution_date"])
        traded = float(row["traded_fraction"])

        if i == 0 and date < gross_returns.index[0]:
            date = gross_returns.index[0]

        if date not in factors.index:
            raise ValueError("Execution date missing from returns.")

        cost = cost_rate * traded

        if not 0 <= cost < 1:
            raise ValueError("Invalid transaction cost.")

        factors.loc[date] *= 1.0 - cost

    return (1.0 + gross_returns) * factors - 1.0


def performance(daily):
    """Calculate comparable return and risk statistics."""

    wealth = (1.0 + daily).cumprod()
    final_value = wealth.iloc[-1]

    daily_std = daily.std(ddof=1)
    peak = wealth.cummax().clip(lower=1.0)

    return {
        "Cumulative Return (%)": (final_value - 1) * 100,
        "Annual Return (%)": (
            final_value ** (252 / len(daily)) - 1
        ) * 100,
        "Volatility (%)": daily_std * np.sqrt(252) * 100,
        "Sharpe (rf=0)": (
            daily.mean() / daily_std * np.sqrt(252)
            if daily_std > 0 else np.nan
        ),
        "Max Drawdown (%)": (
            wealth / peak - 1
        ).min() * 100,
    }


# Run the new sector-matched control.
print("Running sector-matched control...", flush=True)

results, log = run_monthly_backtest(
    returns,
    sector_matched_strategy,
)

gross_control = results["portfolio_return"]
net_control = apply_costs(gross_control, log)

# Load existing Strategy B and SPY results.
existing = pd.read_csv(
    DATA_DIR / "backtest_with_spy_net_10bps_daily.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

if not gross_control.index.equals(existing.index):
    raise AssertionError("Comparison dates do not match.")

comparison = pd.DataFrame({
    "Network": existing["B"],
    "Sector matched": net_control,
    "Equal weight": existing["A"],
    "SPY": existing["SPY"],
})

metrics = pd.DataFrame({
    name: performance(comparison[name])
    for name in comparison.columns
}).T

print("\nSECTOR-MATCHED ROBUSTNESS TEST")
print("-" * 80)
print("Trading days:", len(comparison))
print("Formation dates:", len(log))

print("\nPERFORMANCE AFTER 10-BPS TRADING COSTS")
print(metrics.round(3).to_string())

print(
    "\nSector-matched average monthly one-way turnover (%):",
    round(log["one_way_turnover"].iloc[1:].mean() * 100, 2),
)

# Compare the originally designated evaluation period.
evaluation = comparison.loc["2022-01-01":"2025-12-31"]

evaluation_metrics = pd.DataFrame({
    name: performance(evaluation[name])
    for name in comparison.columns
}).T

print("\n2022–2025 EVALUATION PERIOD")
print("-" * 80)
print(evaluation_metrics.round(3).to_string())


# Save full research results.
comparison.to_csv(
    DATA_DIR / "backtest_sector_matched_net_10bps_daily.csv"
)

results.to_csv(
    DATA_DIR / "backtest_sector_matched_gross_daily.csv"
)

log.to_csv(
    DATA_DIR / "backtest_sector_matched_formations.csv",
    index=False,
)

metrics.to_csv(
    DATA_DIR / "backtest_sector_matched_metrics.csv"
)

evaluation_metrics.to_csv(
    DATA_DIR / "backtest_sector_matched_evaluation.csv"
)

print("\nSaved sector-matched robustness results.")
