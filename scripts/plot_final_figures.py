r"""Regenerate research figures from the January 2018 full-universe results.

Run from the project environment:
    .\.venv\Scripts\python.exe -u scripts/plot_final_figures.py

Output: figures/final/*.png
The figures contain no project branding and do not alter source data.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd

from graphfolio.centrality import calculate_node_strength
from graphfolio.graph import build_correlation_graph
from graphfolio.universe import STOCKS_BY_SECTOR


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUTPUT = ROOT / "figures" / "final"
OUTPUT.mkdir(parents=True, exist_ok=True)

AS_OF = "31 Jan 2018"
THRESHOLD = 0.30
TEXT = "#172536"
MUTED = "#64748b"
BLUE = "#2563eb"
AMBER = "#d97706"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 15,
    "axes.titleweight": "semibold",
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.facecolor": "white",
})


def save(fig, name):
    path = OUTPUT / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path.relative_to(ROOT)}")


def clean_axis(ax, grid_axis="y"):
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.8)


def title_and_detail(ax, title, detail):
    ax.set_title(title, loc="left", pad=28)
    ax.text(0, 1.015, detail, transform=ax.transAxes,
            ha="left", va="bottom", color=MUTED, fontsize=10)


# Read the actual 2018 data saved by the earlier scripts.
correlation = pd.read_csv(DATA / "correlation_2018_01_31.csv", index_col=0)
weights = pd.read_csv(DATA / "portfolio_weights_2018_01_31.csv", index_col=0)
sector_exposure = pd.read_csv(DATA / "sector_exposure_2018_01_31.csv", index_col=0)

# Basic safeguards: don't accidentally publish a partial-universe figure.
if correlation.empty or not correlation.index.equals(correlation.columns):
    raise ValueError("Correlation matrix must be nonempty with matching row/column tickers.")
if not correlation.index.is_unique or not np.isfinite(correlation.to_numpy(dtype=float)).all():
    raise ValueError("Correlation matrix has duplicated tickers or invalid values.")
if not np.allclose(correlation.to_numpy(dtype=float), correlation.to_numpy(dtype=float).T):
    raise ValueError("Correlation matrix must be symmetric.")
if len(weights) != len(correlation) or set(weights.index) != set(correlation.index):
    raise ValueError("Portfolio weights and correlations must use the SAME eligible stocks.")
if not np.isclose(weights["Strategy A (%)"].sum(), 100, atol=1e-6):
    raise ValueError("Strategy A weights do not total 100%.")
if not np.isclose(weights["Strategy B (%)"].sum(), 100, atol=1e-6):
    raise ValueError("Strategy B weights do not total 100%.")
if not np.isclose(sector_exposure["Strategy A"].sum(), 100, atol=1e-6):
    raise ValueError("Strategy A sector allocations do not total 100%.")
if not np.isclose(sector_exposure["Strategy B"].sum(), 100, atol=1e-6):
    raise ValueError("Strategy B sector allocations do not total 100%.")

# All stocks are ordered by their original sector classification.
sector_members = {
    sector: [ticker for ticker in tickers if ticker in correlation.index]
    for sector, tickers in STOCKS_BY_SECTOR.items()
}
sector_members = {k: v for k, v in sector_members.items() if v}
sector_names = list(sector_members)
ordered_tickers = [ticker for members in sector_members.values() for ticker in members]
if len(ordered_tickers) != len(correlation) or len(set(ordered_tickers)) != len(correlation):
    raise ValueError("Sector mapping is incomplete or includes duplicate eligible tickers.")
if set(sector_exposure.index) != set(sector_names):
    raise ValueError("Sector exposure names do not match the universe sector mapping.")

palette = plt.get_cmap("tab20")
sector_colors = {sector: palette(i / max(len(sector_names) - 1, 1))
                 for i, sector in enumerate(sector_names)}


def correlation_heatmap(tickers, groups, filename, detail, show_sectors):
    values = correlation.loc[tickers, tickers].to_numpy(dtype=float)
    side = 12.7 if show_sectors else 11.5
    fig, ax = plt.subplots(figsize=(side + 1.5, side), layout="constrained")
    heatmap = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1,
                        interpolation="nearest", aspect="equal")
    colorbar = fig.colorbar(heatmap, ax=ax, fraction=0.039, pad=0.025,
                            ticks=[-1, -0.5, 0, 0.5, 1])
    colorbar.set_label("Pearson correlation", color=TEXT)
    colorbar.outline.set_visible(False)

    sizes = [len(members) for members in groups.values()]
    bounds = np.cumsum(sizes)
    for boundary in bounds[:-1] - 0.5:
        ax.axhline(boundary, color="white", linewidth=1.4, alpha=0.92)
        ax.axvline(boundary, color="white", linewidth=1.4, alpha=0.92)
    ax.set_xlim(-0.5, len(tickers) - 0.5)
    ax.set_ylim(len(tickers) - 0.5, -0.5)

    if show_sectors:
        centers = np.cumsum(sizes) - np.array(sizes) / 2 - 0.5
        labels = list(groups)
        ax.set_xticks(centers, labels, rotation=52, ha="right", fontsize=8)
        ax.set_yticks(centers, labels, fontsize=8)
        ax.tick_params(length=0, pad=7)
    else:
        ticks = np.arange(len(tickers))
        ax.set_xticks(ticks, tickers, rotation=90, fontsize=7.5)
        ax.set_yticks(ticks, tickers, fontsize=7.5)
        ax.tick_params(length=0, pad=3)

    ax.set_title("Daily return correlations", loc="left", fontsize=15, pad=20)
    ax.set_xlabel(detail, labelpad=12, color=MUTED, fontsize=9)
    save(fig, filename)


# 1. PRIMARY HEATMAP: ALL 211 STOCKS, GROUPED BY SECTOR.
correlation_heatmap(
    ordered_tickers, sector_members, "correlation_all_2018.png",
    f"{AS_OF}  |  {len(ordered_tickers)} stocks  |  arranged by sector",
    show_sectors=True,
)

# 2. READABLE DETAIL: 3 SEEDED, RANDOMLY CHOSEN STOCKS FROM EACH SECTOR.
# This is for interpreting ticker-level cells; it is NOT used by any strategy.
rng = np.random.default_rng(2018)
selected_by_sector = {}
for sector, members in sector_members.items():
    indices = np.sort(rng.choice(len(members), size=min(3, len(members)), replace=False))
    selected_by_sector[sector] = [members[int(i)] for i in indices]
selected = [ticker for members in selected_by_sector.values() for ticker in members]
correlation_heatmap(
    selected, selected_by_sector, "correlation_detail_2018.png",
    f"{AS_OF}  |  {len(selected)} stocks  |  3 randomly sampled per sector (seed 2018)",
    show_sectors=False,
)

# Build the SAME full-universe graph used by Strategy B.
graph = build_correlation_graph(correlation, threshold=THRESHOLD)
strength = calculate_node_strength(graph)
isolates = sorted(nx.isolates(graph))

# 3. NETWORK: ALL STOCKS. Position isolates in a separate, clearly marked column.
core_nodes = [ticker for ticker in graph if graph.degree(ticker) > 0]
core = graph.subgraph(core_nodes).copy()
positions = nx.spring_layout(core, seed=17, iterations=270, weight="weight")
for ticker, y in zip(isolates, np.linspace(0.75, -0.75, len(isolates))):
    positions[ticker] = np.array([1.32, y])

fig, ax = plt.subplots(figsize=(15.5, 10.5))
fig.patch.set_facecolor("#0B1220")
ax.set_facecolor("#0B1220")
fig.subplots_adjust(left=0.035, right=0.97, top=0.90, bottom=0.20)
nx.draw_networkx_edges(
    core, positions, ax=ax, edge_color="#CBD5E1", width=0.55, alpha=0.19,
)
for sector, members in sector_members.items():
    available = [ticker for ticker in members if ticker in graph]
    nx.draw_networkx_nodes(
        graph, positions, nodelist=available, ax=ax,
        node_color=[sector_colors[sector]], node_size=33,
        linewidths=0.35, edgecolors="white", alpha=0.98,
    )
if isolates:
    ax.axvline(1.10, color="#475569", linestyle="--", linewidth=0.8)
    ax.text(1.32, 0.94, f"{len(isolates)} isolates", ha="center",
            va="center", fontsize=10, color="#CBD5E1")
    for ticker in isolates:
        ax.text(1.39, positions[ticker][1], ticker, ha="left", va="center",
                fontsize=8.5, color="#CBD5E1")
ax.set_xlim(-1.12, 1.60)
ax.set_ylim(-1.14, 1.13)
ax.axis("off")
ax.set_title("Correlation network", loc="left", pad=16, color="#F8FAFC")
ax.text(0, 1.01,
        f"{AS_OF}  |  {graph.number_of_nodes()} stocks  |  "
        f"{graph.number_of_edges():,} edges  |  correlation ≥ {THRESHOLD:.2f}",
        transform=ax.transAxes, ha="left", fontsize=10, color="#94A3B8")
handles = [Line2D([0], [0], marker="o", linestyle="none",
                  markerfacecolor=sector_colors[s], markeredgecolor="white",
                  markersize=8, label=s) for s in sector_names]
legend = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.035),
                   ncol=4, frameon=False, fontsize=9, columnspacing=2.5,
                   handlelength=0.8)
for label in legend.get_texts():
    label.set_color("#E2E8F0")
fig.savefig(OUTPUT / "correlation_network_2018.png", dpi=300,
            bbox_inches="tight", facecolor="#0B1220")
plt.close(fig)
print("Saved: figures/final/correlation_network_2018.png")

# 4. WEIGHTED NODE STRENGTH: ALL STOCKS, NOT JUST A TOP-10 SUBSET.
ranked_strength = strength.sort_values(ascending=False)
ranks = np.arange(1, len(ranked_strength) + 1)
fig, ax = plt.subplots(figsize=(12.5, 6.6), layout="constrained")
ax.plot(ranks, ranked_strength.to_numpy(), color=BLUE, linewidth=2.2)
ax.fill_between(ranks, ranked_strength.to_numpy(), color=BLUE, alpha=0.09)
if isolates:
    ax.axvspan(len(ranks) - len(isolates) + 0.5, len(ranks) + 0.5,
               color=AMBER, alpha=0.12)
    ax.text(len(ranks) - len(isolates) / 2, ranked_strength.max() * 0.12,
            f"{len(isolates)}\nisolates", fontsize=9, ha="center", color=AMBER)
ax.set_xlim(1, len(ranks))
ax.set_ylim(0, ranked_strength.max() * 1.06)
ax.set_xlabel("Stock rank (highest to lowest node strength)")
ax.set_ylabel("Weighted node strength")
clean_axis(ax)
title_and_detail(ax, "Weighted node strength",
                 f"{AS_OF}  |  {len(ranks)} stocks  |  correlation threshold {THRESHOLD:.2f}")
save(fig, "node_strength_2018.png")

# 5. SECTOR EXPOSURES: BOTH PORTFOLIOS, ALL ELEVEN SECTORS.
exposures = sector_exposure.sort_values("Strategy B", ascending=True)
y = np.arange(len(exposures))
fig, ax = plt.subplots(figsize=(12.5, 7.3), layout="constrained")
bar_a = ax.barh(y - 0.20, exposures["Strategy A"], height=0.37,
                color=BLUE, label="Equal weight")
bar_b = ax.barh(y + 0.20, exposures["Strategy B"], height=0.37,
                color=AMBER, label="Inverse node strength")
ax.set_yticks(y, exposures.index, fontsize=10)
ax.set_xlim(0, max(exposures.to_numpy().max() * 1.22, 10))
ax.set_xlabel("Portfolio allocation (%)")
ax.tick_params(axis="y", length=0)
clean_axis(ax, grid_axis="x")
ax.bar_label(bar_a, fmt="%.1f", padding=3, fontsize=8.4, color=MUTED)
ax.bar_label(bar_b, fmt="%.1f", padding=3, fontsize=8.4, color=MUTED)
ax.legend(loc="lower right", frameon=False, fontsize=10)
title_and_detail(ax, "Sector allocation",
                 f"{AS_OF}  |  all {len(exposures)} sectors")
save(fig, "sector_allocation_2018.png")

# 6. WEIGHT DISTRIBUTION: SHOW THE ALLOCATION OF EVERY STOCK.
ranked_weights = weights.sort_values("Strategy B (%)", ascending=False)
rank = np.arange(1, len(ranked_weights) + 1)
fig, ax = plt.subplots(figsize=(12.5, 6.6), layout="constrained")
ax.plot(rank, ranked_weights["Strategy B (%)"].to_numpy(),
        color=AMBER, linewidth=2.2, label="Inverse node strength")
ax.plot(rank, ranked_weights["Strategy A (%)"].to_numpy(),
        color=BLUE, linestyle="--", linewidth=1.9, label="Equal weight")
if "Node Strength" in ranked_weights.columns:
    zero_count = int((ranked_weights["Node Strength"] == 0).sum())
    if zero_count:
        ax.axvspan(0.5, zero_count + 0.5, alpha=0.12, color=AMBER)
        ax.annotate(f"{zero_count} isolates", xy=((zero_count + 1) / 2, 2.0),
                    xytext=(27, 1.75), fontsize=9, color=MUTED,
                    arrowprops=dict(arrowstyle="-", color=MUTED))
ax.set_xlim(1, len(rank))
ax.set_ylim(bottom=0)
ax.set_xlabel("Stock rank (highest to lowest inverse-strength weight)")
ax.set_ylabel("Portfolio allocation (%)")
clean_axis(ax)
ax.legend(loc="upper right", frameon=False)
title_and_detail(ax, "Portfolio weight distribution",
                 f"{AS_OF}  |  all {len(rank)} stocks")
save(fig, "portfolio_weights_2018.png")

print(f"\nCompleted 6 figures from {len(correlation)} eligible stocks.")
print("Outputs are in figures/final/. Existing figures were not overwritten.")
