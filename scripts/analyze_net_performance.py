
"""Calculate portfolio performance after transaction costs."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("data/processed")
TRADING_DAYS = 252

# Load daily returns after 10-bps transaction costs.
returns = pd.read_csv(
    DATA_DIR / "backtest_three_strategies_net_10bps_daily.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

# Validate our data.
if set(returns.columns) != {"A", "B", "C"}:
    raise ValueError("Expected strategies A, B, and C.")

if returns.empty or returns.isna().any().any():
    raise ValueError("Missing portfolio returns.")

if not returns.index.is_unique:
    raise ValueError("Duplicate trading dates.")

if not np.isfinite(returns.to_numpy()).all():
    raise ValueError("Non-finite portfolio returns.")

if (returns <= -1).any().any():
    raise ValueError("Invalid daily portfolio return.")


metrics = {}

for strategy in ["A", "B", "C"]:

    daily = returns[strategy]

    # Calculate the growth of one invested dollar.
    wealth = (1.0 + daily).cumprod()

    final_value = wealth.iloc[-1]

    # Total return over the entire historical period.
    total_return = (final_value - 1.0) * 100

    # Annualized compounded return.
    annual_return = (
        final_value ** (TRADING_DAYS / len(daily)) - 1.0
    ) * 100

    # Annualized volatility.
    daily_std = daily.std(ddof=1)

    volatility = daily_std * np.sqrt(TRADING_DAYS) * 100

    # Annualized Sharpe ratio, assuming rf = 0.
    sharpe = (
        daily.mean() / daily_std * np.sqrt(TRADING_DAYS)
        if daily_std > 0
        else np.nan
    )

    # Maximum drawdown, including initial value of $1.
    running_peak = wealth.cummax().clip(lower=1.0)

    drawdown = wealth / running_peak - 1.0

    max_drawdown = drawdown.min() * 100

    metrics[strategy] = {
        "Cumulative Return (%)": total_return,
        "Annualized Return (%)": annual_return,
        "Volatility (%)": volatility,
        "Sharpe (rf=0)": sharpe,
        "Max Drawdown (%)": max_drawdown,
    }


results = pd.DataFrame.from_dict(
    metrics,
    orient="index",
)

print("\nNET PERFORMANCE COMPARISON — 10 BPS")
print("-" * 75)

print("Trading days:", len(returns))
print("First date:", returns.index[0].date())
print("Last date:", returns.index[-1].date())

print("\nPERFORMANCE METRICS")
print(results.round(3).to_string())

# Save the complete performance table.
output_path = DATA_DIR / "backtest_metrics_net_10bps.csv"

results.to_csv(output_path)

print("\nSaved net performance metrics.")
