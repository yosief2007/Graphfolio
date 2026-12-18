
"""Compare portfolio strategies against SPY buy-and-hold."""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


DATA_DIR = Path("data/processed")
TRADING_DAYS = 252
COST_BPS = 10


# =====================================================
# 1. LOAD OUR EXISTING NET PORTFOLIO RETURNS
# =====================================================

strategies = pd.read_csv(
    DATA_DIR / "backtest_three_strategies_net_10bps_daily.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

if (
    strategies.empty
    or set(strategies.columns) != {"A", "B", "C"}
    or strategies.isna().any().any()
    or not strategies.index.is_unique
):
    raise ValueError("Invalid strategy return data.")


# =====================================================
# 2. DOWNLOAD ADJUSTED SPY PRICES
# =====================================================

print("Downloading SPY historical prices...", flush=True)

spy_data = yf.download(
    "SPY",
    start="2018-01-01",
    end="2026-01-01",
    auto_adjust=True,
    multi_level_index=False,
    progress=False,
)

if spy_data.empty or "Close" not in spy_data.columns:
    raise ValueError("SPY price download failed.")

spy_close = spy_data["Close"].sort_index()

# Align timestamps with our historical stock-return dates.
if spy_close.index.tz is not None:
    spy_close.index = spy_close.index.tz_localize(None)

spy_close.index = spy_close.index.normalize()

if (
    not spy_close.index.is_unique
    or spy_close.isna().any()
    or (spy_close <= 0).any()
):
    raise ValueError("Invalid SPY prices.")


# =====================================================
# 3. CALCULATE SPY BUY-AND-HOLD DAILY RETURNS
# =====================================================

spy_daily = spy_close.pct_change(fill_method=None)

# Use precisely the same return dates as our strategies.
spy_daily = spy_daily.reindex(strategies.index)

if spy_daily.isna().any():
    missing = spy_daily[spy_daily.isna()].index
    raise ValueError(
        f"SPY missing {len(missing)} comparison dates. "
        f"First missing: {missing[0]}"
    )

# Charge 10 bps once for the initial SPY purchase.
# The portfolio is then held without monthly rebalancing.
spy_net = spy_daily.copy()

initial_cost = COST_BPS / 10_000

spy_net.iloc[0] = (
    (1.0 + spy_net.iloc[0]) * (1.0 - initial_cost)
    - 1.0
)


# =====================================================
# 4. COMBINE THE FOUR PORTFOLIOS
# =====================================================

all_returns = strategies.copy()
all_returns["SPY"] = spy_net


# =====================================================
# 5. CALCULATE COMPARABLE PERFORMANCE METRICS
# =====================================================

rows = []

for name in ["A", "B", "C", "SPY"]:

    daily = all_returns[name]

    wealth = (1.0 + daily).cumprod()

    final_value = wealth.iloc[-1]

    cumulative_return = (final_value - 1.0) * 100

    annual_return = (
        final_value ** (TRADING_DAYS / len(daily)) - 1.0
    ) * 100

    daily_vol = daily.std(ddof=1)

    volatility = daily_vol * np.sqrt(TRADING_DAYS) * 100

    sharpe = (
        daily.mean() / daily_vol * np.sqrt(TRADING_DAYS)
        if daily_vol > 0
        else np.nan
    )

    peak = wealth.cummax().clip(lower=1.0)

    max_drawdown = (wealth / peak - 1.0).min() * 100

    rows.append({
        "Portfolio": name,
        "Final Value ($)": final_value,
        "Total Return (%)": cumulative_return,
        "Annual Return (%)": annual_return,
        "Volatility (%)": volatility,
        "Sharpe (rf=0)": sharpe,
        "Max Drawdown (%)": max_drawdown,
    })


summary = pd.DataFrame(rows).set_index("Portfolio")

print("\nPORTFOLIO VS MARKET BENCHMARK")
print("-" * 85)

print("Trading days:", len(all_returns))
print("First return:", all_returns.index[0].date())
print("Last return:", all_returns.index[-1].date())

print("\nNET PERFORMANCE COMPARISON")
print(summary.round(3).to_string())


# =====================================================
# 6. SAVE COMPLETE BENCHMARK RESULTS
# =====================================================

all_returns.to_csv(
    DATA_DIR / "backtest_with_spy_net_10bps_daily.csv"
)

summary.to_csv(
    DATA_DIR / "backtest_spy_comparison_net_10bps.csv"
)

print("\nSaved benchmark comparison and all daily returns.")
