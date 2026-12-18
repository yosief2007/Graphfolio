
"""Compare portfolio risk across research periods."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("data/processed")
TRADING_DAYS = 252

returns = pd.read_csv(
    DATA_DIR / "backtest_three_strategies_net_10bps_daily.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

if returns.empty or set(returns.columns) != {"A", "B", "C"}:
    raise ValueError("Expected returns for strategies A, B and C.")

if (
    not returns.index.is_unique
    or not np.isfinite(returns.to_numpy()).all()
    or (returns <= -1).any().any()
):
    raise ValueError("Invalid daily returns.")


periods = {
    "Development (2018-2020)": ("2018-01-01", "2020-12-31"),
    "Validation (2021)": ("2021-01-01", "2021-12-31"),
    "Evaluation (2022-2025)": ("2022-01-01", "2025-12-31"),
}


def calculate_metrics(daily):
    """Calculate return and risk within one period."""

    wealth = (1.0 + daily).cumprod()

    total_return = (wealth.iloc[-1] - 1.0) * 100

    volatility_daily = daily.std(ddof=1)

    volatility = volatility_daily * np.sqrt(TRADING_DAYS) * 100

    sharpe = (
        daily.mean() / volatility_daily * np.sqrt(TRADING_DAYS)
        if volatility_daily > 0
        else np.nan
    )

    # Treat $1 at the start of this period as an initial peak.
    peak = wealth.cummax().clip(lower=1.0)

    max_drawdown = (wealth / peak - 1.0).min() * 100

    return {
        "Return (%)": total_return,
        "Volatility (%)": volatility,
        "Sharpe (rf=0)": sharpe,
        "Max Drawdown (%)": max_drawdown,
    }


rows = []

for period_name, (start, end) in periods.items():

    period_returns = returns.loc[start:end]

    if len(period_returns) < 2:
        raise ValueError(f"Insufficient data for {period_name}.")

    for strategy in ["A", "B", "C"]:

        metrics = calculate_metrics(
            period_returns[strategy]
        )

        rows.append({
            "Period": period_name,
            "Strategy": strategy,
            **metrics,
        })


results = pd.DataFrame(rows)

print("\nRISK AND PERFORMANCE BY RESEARCH PERIOD")
print("-" * 85)
print(results.round(3).to_string(index=False))

results.to_csv(
    DATA_DIR / "backtest_period_risk_net_10bps.csv",
    index=False,
)

print("\nSaved period-specific risk metrics.")
