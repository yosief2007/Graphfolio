
"""Compare all four portfolios by year and research period."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data/processed")

returns = pd.read_csv(
    DATA_DIR / "backtest_with_spy_net_10bps_daily.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

names = ["A", "B", "C", "SPY"]

if (
    returns.empty
    or set(returns.columns) != set(names)
    or not returns.index.is_unique
    or not np.isfinite(returns.to_numpy()).all()
    or (returns <= -1).any().any()
):
    raise ValueError("Invalid benchmark return data.")

returns = returns[names]

# Calendar-year compounded returns.
annual = (
    (1 + returns)
    .groupby(returns.index.year)
    .prod()
    .sub(1)
    .mul(100)
)

annual.index.name = "Year"
annual["B minus SPY (pp)"] = annual["B"] - annual["SPY"]

print("\nANNUAL RETURNS AFTER COSTS (%)")
print("-" * 70)
print(annual.round(2).to_string())

periods = {
    "2018-2020": ("2018-01-01", "2020-12-31"),
    "2021": ("2021-01-01", "2021-12-31"),
    "2022-2025": ("2022-01-01", "2025-12-31"),
}

rows = []

for name, (start, end) in periods.items():
    data = returns.loc[start:end]

    if len(data) < 2:
        raise ValueError(f"Insufficient data in {name}.")

    compounded = ((1 + data).prod() - 1) * 100

    row = {
        "Period": name,
        **{s: compounded[s] for s in names},
        "B minus SPY (pp)": compounded["B"] - compounded["SPY"],
    }

    # Examine risk differences between B and SPY.
    for strategy in ["B", "SPY"]:
        daily = data[strategy]
        std = daily.std(ddof=1)

        row[f"{strategy} Vol (%)"] = std * np.sqrt(252) * 100
        row[f"{strategy} Sharpe"] = (
            daily.mean() / std * np.sqrt(252)
            if std > 0 else np.nan
        )

        wealth = (1 + daily).cumprod()
        peak = wealth.cummax().clip(lower=1.0)

        row[f"{strategy} Drawdown (%)"] = (
            (wealth / peak - 1).min() * 100
        )

    rows.append(row)

period_results = pd.DataFrame(rows).set_index("Period")

print("\nRESEARCH PERIOD RETURNS AND RISK")
print("-" * 80)
print(period_results.round(2).to_string())

annual.to_csv(DATA_DIR / "benchmark_annual_returns.csv")
period_results.to_csv(
    DATA_DIR / "benchmark_period_comparison.csv"
)

print("\nSaved benchmark period results.")
