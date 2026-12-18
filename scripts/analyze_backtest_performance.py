
"""Calculate performance metrics for the three portfolios."""

from pathlib import Path

import numpy as np
import pandas as pd


# Load all daily portfolio returns.
returns = pd.read_csv(
    "data/processed/backtest_three_strategies_gross_daily.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

if returns.empty or set(returns.columns) != {"A", "B", "C"}:
    raise ValueError("Expected daily returns for strategies A, B, C.")

if not returns.index.is_unique or returns.isna().any().any():
    raise ValueError("Missing returns or duplicate trading dates.")

if not np.isfinite(returns.to_numpy()).all():
    raise ValueError("Returns must be finite.")

if (returns <= -1).any().any():
    raise ValueError("Invalid return of -100% or below.")


TRADING_DAYS = 252

# Calculate the daily growth of $1.
portfolio_value = (1.0 + returns).cumprod()

# Compare current value to its highest previous value.
# Include the original $1 investment as an initial peak.
running_peak = portfolio_value.cummax().clip(lower=1.0)

drawdowns = portfolio_value / running_peak - 1.0

metrics = {}

for strategy in ["A", "B", "C"]:
    daily = returns[strategy]
    final_value = portfolio_value[strategy].iloc[-1]

    # Total investment return.
    total_return = (final_value - 1.0) * 100

    # Annualized compounded return.
    annual_return = (
        final_value ** (TRADING_DAYS / len(daily)) - 1.0
    ) * 100

    # Annualized standard deviation of daily returns.
    daily_volatility = daily.std(ddof=1)

    annual_volatility = (
        daily_volatility * np.sqrt(TRADING_DAYS) * 100
    )

    # Annualized Sharpe ratio with zero risk-free rate.
    sharpe = (
        daily.mean() / daily_volatility * np.sqrt(TRADING_DAYS)
        if daily_volatility > 0
        else np.nan
    )

    # Largest decline from a previous portfolio peak.
    maximum_drawdown = drawdowns[strategy].min() * 100

    metrics[strategy] = {
        "Total Return (%)": total_return,
        "Annual Return (%)": annual_return,
        "Volatility (%)": annual_volatility,
        "Sharpe (rf=0)": sharpe,
        "Max Drawdown (%)": maximum_drawdown,
    }


results = pd.DataFrame.from_dict(
    metrics,
    orient="index",
)

print("\nBACKTEST PERFORMANCE COMPARISON")
print("-" * 75)
print("Trading days:", len(returns))
print("Start:", returns.index[0].date())
print("End:", returns.index[-1].date())

print("\nGROSS PERFORMANCE METRICS")
print(results.round(3).to_string())

# Save the complete metrics.
output = Path("data/processed/backtest_metrics_gross.csv")
results.to_csv(output)

print("\nSaved metrics to:", output)
