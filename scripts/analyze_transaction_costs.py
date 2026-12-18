
"""Compare portfolio performance under different trading costs."""

from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = Path("data/processed")

# Load gross portfolio returns for all three strategies.
gross = pd.read_csv(
    OUTPUT_DIR / "backtest_three_strategies_gross_daily.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

if list(gross.columns) != ["A", "B", "C"]:
    raise ValueError("Expected strategies A, B and C.")

if gross.isna().any().any() or not gross.index.is_unique:
    raise ValueError("Invalid gross return data.")


def apply_transaction_costs(
    gross_returns: pd.Series,
    formation_log: pd.DataFrame,
    cost_bps: float,
) -> pd.Series:
    """Apply a proportional cost at every execution date."""

    if cost_bps < 0 or not np.isfinite(cost_bps):
        raise ValueError("Cost must be finite and nonnegative.")

    # Multiplicative adjustment to each day's gross return.
    cost_factors = pd.Series(
        1.0,
        index=gross_returns.index,
    )

    cost_rate = cost_bps / 10_000

    for i, row in formation_log.iterrows():

        execution_date = row["execution_date"]
        traded = float(row["traded_fraction"])

        if not np.isfinite(traded) or traded < 0:
            raise ValueError("Invalid traded fraction.")

        cost_fraction = cost_rate * traded

        if cost_fraction >= 1:
            raise ValueError("Transaction cost exceeds NAV.")

        # The initial purchase happens before the first
        # recorded portfolio return. Charge it against
        # the initial capital, reflected on the first
        # recorded daily return.
        if i == 0 and execution_date < gross_returns.index[0]:
            cost_date = gross_returns.index[0]
        else:
            cost_date = execution_date

        if cost_date not in cost_factors.index:
            raise ValueError(
                f"Execution date {cost_date} is missing."
            )

        # Later costs occur at the execution-day close,
        # after that day's gross investment return.
        cost_factors.loc[cost_date] *= 1.0 - cost_fraction

    return (
        (1.0 + gross_returns) * cost_factors - 1.0
    ).rename("net_return")


# Load the complete trading log for each portfolio.
logs = {}

for name in ["A", "B", "C"]:
    logs[name] = pd.read_csv(
        OUTPUT_DIR / f"backtest_strategy_{name}_formations.csv",
        parse_dates=["formation_date", "execution_date"],
    )

    if len(logs[name]) != 95:
        raise ValueError(
            f"Unexpected formation count for Strategy {name}."
        )


# Evaluate several cost assumptions.
cost_scenarios = [0, 5, 10, 25]

summary_rows = []
baseline_net_returns = pd.DataFrame(index=gross.index)

for cost_bps in cost_scenarios:

    for name in ["A", "B", "C"]:

        net = apply_transaction_costs(
            gross[name],
            logs[name],
            cost_bps,
        )

        if cost_bps == 0:
            if not np.allclose(net, gross[name]):
                raise AssertionError(
                    "Zero-cost scenario differs from gross returns."
                )

        final_value = (1.0 + net).prod()

        summary_rows.append({
            "Cost (bps)": cost_bps,
            "Strategy": name,
            "Final value of $1": final_value,
            "Cumulative return (%)": (final_value - 1) * 100,
        })

        if cost_bps == 10:
            baseline_net_returns[name] = net


summary = pd.DataFrame(summary_rows)

print("\nTRANSACTION COST SENSITIVITY")
print("-" * 70)
print(summary.round(3).to_string(index=False))

# Save cost sensitivity and full daily baseline net returns.
summary.to_csv(
    OUTPUT_DIR / "backtest_transaction_cost_sensitivity.csv",
    index=False,
)

baseline_net_returns.to_csv(
    OUTPUT_DIR / "backtest_three_strategies_net_10bps_daily.csv"
)

print("\nSaved transaction-cost results.")
