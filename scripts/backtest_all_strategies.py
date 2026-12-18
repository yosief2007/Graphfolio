
"""Backtest all three portfolio strategies and report turnover."""

from pathlib import Path

import numpy as np
import pandas as pd

from graphfolio.backtest import run_monthly_backtest
from graphfolio.centrality import calculate_node_strength
from graphfolio.clustering import cluster_stocks
from graphfolio.correlation import calculate_correlation_matrix
from graphfolio.graph import build_correlation_graph
from graphfolio.strategies import (
    equal_weight,
    inverse_strength_weight,
    equal_cluster_weight,
)


# =====================================================
# LOAD HISTORICAL RETURNS
# =====================================================

returns = pd.read_csv(
    "data/processed/daily_returns_220_candidates_2017_2025.csv",
    index_col=0,
    parse_dates=True,
).sort_index()


# =====================================================
# STRATEGY A — EQUAL WEIGHT
# =====================================================

def strategy_a(history, formation_date):
    """Allocate equally across every eligible stock."""

    return equal_weight(history.columns.tolist())


# =====================================================
# STRATEGY B — INVERSE NETWORK STRENGTH
# =====================================================

def strategy_b(history, formation_date):
    """Allocate less capital to more connected stocks."""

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

    return inverse_strength_weight(strength)


# =====================================================
# STRATEGY C — SPECTRAL CLUSTERING
# =====================================================

def strategy_c(history, formation_date):
    """Allocate equally across spectral clusters."""

    correlation = calculate_correlation_matrix(
        history,
        as_of=formation_date.strftime("%Y-%m-%d"),
        lookback_days=252,
    )

    clusters = cluster_stocks(
        correlation,
        n_clusters=8,
    )

    return equal_cluster_weight(clusters)


# =====================================================
# RUN ALL THREE STRATEGIES
# =====================================================

strategies = {
    "A": strategy_a,
    "B": strategy_b,
    "C": strategy_c,
}

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

all_returns = pd.DataFrame()

for name, function in strategies.items():

    print(f"\nRunning Strategy {name}...", flush=True)

    # Run the monthly historical simulation.
    results, log = run_monthly_backtest(
        returns,
        function,
    )

    # Store daily returns for later comparisons.
    all_returns[name] = results["portfolio_return"]

    # Save full daily performance.
    results.to_csv(
        output_dir / f"backtest_strategy_{name}_daily.csv"
    )

    # Save every monthly formation and turnover measurement.
    log.to_csv(
        output_dir / f"backtest_strategy_{name}_formations.csv",
        index=False,
    )

    # -------------------------------------------------
    # BASIC BACKTEST RESULTS
    # -------------------------------------------------

    print("Trading days:", len(results))
    print("Formation dates:", len(log))

    print(
        "Final value of $1:",
        round(results["portfolio_value"].iloc[-1], 4),
    )

    print(
        "Cumulative return (%):",
        round(
            (results["portfolio_value"].iloc[-1] - 1) * 100,
            2,
        ),
    )

    # -------------------------------------------------
    # PORTFOLIO TURNOVER RESULTS
    # -------------------------------------------------

    print(
        "Initial purchase (% of NAV):",
        round(log["traded_fraction"].iloc[0] * 100, 2),
    )

    print(
        "Average monthly one-way turnover (%):",
        round(log["one_way_turnover"].iloc[1:].mean() * 100, 2),
    )

    print(
        "Maximum monthly one-way turnover (%):",
        round(log["one_way_turnover"].iloc[1:].max() * 100, 2),
    )

    print(
        "Total traded notional (% of NAV across dates):",
        round(log["traded_fraction"].sum() * 100, 2),
    )

    # -------------------------------------------------
    # VALIDATE STRATEGY A AGAINST OUR ORIGINAL BACKTEST
    # -------------------------------------------------

    if name == "A":

        original = pd.read_csv(
            output_dir / "backtest_equal_weight_gross_daily.csv",
            index_col=0,
            parse_dates=True,
        )

        if not results.index.equals(original.index):
            raise AssertionError(
                "Strategy A dates differ from original backtest."
            )

        if not np.allclose(
            results["portfolio_return"],
            original["portfolio_return"],
            rtol=1e-10,
            atol=1e-12,
        ):
            raise AssertionError(
                "New engine does not reproduce original Strategy A."
            )

        print("Original Strategy A reproduced successfully.")


# =====================================================
# SAVE COMBINED DAILY RETURNS
# =====================================================

all_returns.to_csv(
    output_dir / "backtest_three_strategies_gross_daily.csv"
)

print("\nAll three gross backtests completed.")
print("Daily returns and turnover logs saved.")
