
"""Generate final historical performance figures."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("figures/results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load daily net returns for all four portfolios.
returns = pd.read_csv(
    DATA_DIR / "backtest_with_spy_net_10bps_daily.csv",
    index_col=0,
    parse_dates=True,
).sort_index()

# Load calendar-year returns and sector allocations.
annual = pd.read_csv(
    DATA_DIR / "benchmark_annual_returns.csv",
    index_col=0,
)

exposure = pd.read_csv(
    DATA_DIR / "historical_sector_exposures.csv",
    parse_dates=["Date"],
)

names = ["A", "B", "C", "SPY"]

if (
    set(returns.columns) != set(names)
    or returns.isna().any().any()
    or not np.isfinite(returns.to_numpy()).all()
):
    raise ValueError("Invalid portfolio return data.")

colors = {
    "A": "#4575B4",
    "B": "#D07A32",
    "C": "#52936D",
    "SPY": "#414651",
}

labels = {
    "A": "Equal weight",
    "B": "Network centrality",
    "C": "Spectral clustering",
    "SPY": "SPY",
}


def format_axes(ax):
    """Use a simple consistent scientific chart style."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)


def save_figure(fig, filename):
    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)
    print("Saved:", filename)


# ==================================================
# FIGURE 1 — CUMULATIVE PORTFOLIO GROWTH
# ==================================================

wealth = (1 + returns[names]).cumprod()

fig, ax = plt.subplots(figsize=(11, 6))

for name in names:
    ax.plot(
        wealth.index,
        wealth[name],
        label=labels[name],
        color=colors[name],
        linewidth=2,
    )

ax.set_title("Cumulative portfolio growth")
ax.set_ylabel("Value of $1 invested")
ax.set_xlabel("Date")
ax.legend(frameon=False)
format_axes(ax)

save_figure(fig, "cumulative_growth.png")


# ==================================================
# FIGURE 2 — PORTFOLIO DRAWDOWNS
# ==================================================

peak = wealth.cummax().clip(lower=1.0)
drawdowns = (wealth / peak - 1) * 100

fig, ax = plt.subplots(figsize=(11, 6))

for name in names:
    ax.plot(
        drawdowns.index,
        drawdowns[name],
        label=labels[name],
        color=colors[name],
        linewidth=1.8,
    )

ax.set_title("Portfolio drawdowns")
ax.set_ylabel("Drawdown (%)")
ax.set_xlabel("Date")
ax.legend(frameon=False)
format_axes(ax)

save_figure(fig, "portfolio_drawdowns.png")


# ==================================================
# FIGURE 3 — ANNUAL PORTFOLIO RETURNS
# ==================================================

x = np.arange(len(annual))
width = 0.20

fig, ax = plt.subplots(figsize=(12, 6))

for i, name in enumerate(names):
    ax.bar(
        x + (i - 1.5) * width,
        annual[name],
        width=width,
        color=colors[name],
        label=labels[name],
    )

ax.axhline(0, color="#666666", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(annual.index.astype(str))

ax.set_title("Annual portfolio returns")
ax.set_ylabel("Return (%)")
ax.set_xlabel("Year")
ax.legend(frameon=False, ncol=2)
format_axes(ax)

save_figure(fig, "annual_returns.png")


# ==================================================
# FIGURE 4 — HISTORICAL SECTOR TILTS
# ==================================================

tilts = (
    exposure.groupby("Sector")["B minus A (pp)"]
    .mean()
    .sort_values()
)

fig, ax = plt.subplots(figsize=(10, 6))

bar_colors = [
    colors["B"] if value > 0 else colors["A"]
    for value in tilts
]

ax.barh(
    tilts.index,
    tilts.values,
    color=bar_colors,
    height=0.7,
)

ax.axvline(0, color="#444444", linewidth=1)

ax.set_title("Average sector allocation differences")
ax.set_xlabel(
    "Network centrality minus equal weight (percentage points)"
)

ax.grid(axis="x", alpha=0.18)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

save_figure(fig, "sector_tilts.png")

print("\nAll four research figures generated.")
