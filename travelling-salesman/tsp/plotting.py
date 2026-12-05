"""Report figures (static PNG)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2.0, "text.color": INK,
})


def plot_tour(inst, tour, length, path):
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    xy = inst.coords
    p = list(tour) + [tour[0]]
    ax.plot(xy[p, 0], xy[p, 1], "-", color=SERIES[0], lw=2, zorder=2)
    ax.scatter(xy[1:, 0], xy[1:, 1], s=110, color="white", edgecolor=INK2, lw=1.2, zorder=3)
    for i in range(1, inst.n):
        ax.annotate(str(i), xy[i], ha="center", va="center", fontsize=7, color=INK, zorder=4)
    ax.scatter(*xy[0], marker="s", s=120, color=INK, zorder=4, label="Start city (0)")
    ax.set_title(f"Optimal tour, {inst.name}: length {length}")
    ax.set_aspect("equal")
    ax.grid(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.06))
    fig.savefig(path)
    plt.close(fig)


def plot_convergence(results: dict, path):
    """results: {label: BBResult}. Upper bound (best tour) and lower bound vs nodes processed."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for k, (label, r) in enumerate(results.items()):
        h = np.array([(a, b, c) for a, b, c, _ in r.history], dtype=float)
        col = SERIES[k]
        ax.step(h[:, 0], h[:, 2], where="post", color=col, lw=2, label=f"{label}: best tour (UB)")
        ax.step(h[:, 0], h[:, 1], where="post", color=col, lw=1.4, ls="--",
                label=f"{label}: lower bound (LB)")
    opt = next(iter(results.values())).cost
    ax.axhline(opt, color=MUTED, lw=0.8)
    ax.text(0.01, opt, f"optimum {opt:g}", color=INK2, va="bottom", ha="left",
            transform=ax.get_yaxis_transform(), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Nodes processed (log scale)")
    ax.set_ylabel("Tour length")
    lo = min(r.root_bound for r in results.values())
    first_ub = max(next(h[2] for h in r.history if np.isfinite(h[2])) for r in results.values())
    ax.set_ylim(lo * 0.97, first_ub * 1.03)
    ax.set_title("Branch and bound: bounds close until LB = UB")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.savefig(path)
    plt.close(fig)


def plot_scaling(summary, path, time_limit):
    """summary rows: dict(n, search, median_nodes, median_time, solved, runs)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    for k, search in enumerate(["best", "depth"]):
        rows = [r for r in summary if r["search"] == search]
        n = [r["n"] for r in rows]
        label = {"best": "Best-first", "depth": "Depth-first"}[search]
        for ax, key in zip(axes, ["median_nodes", "median_time"]):
            ax.plot(n, [r[key] for r in rows], "-o", color=SERIES[k], ms=5, label=label)
    axes[0].set_ylabel("Nodes (median of seeds)")
    axes[1].set_ylabel("Seconds (median of seeds)")
    axes[1].axhline(time_limit, color=MUTED, lw=0.8, ls=":")
    axes[1].text(axes[1].get_xlim()[0], time_limit, " time limit", color=INK2, fontsize=8,
                 va="bottom")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel("Number of cities n")
    axes[0].set_title("Search tree size")
    axes[1].set_title("Solve time")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
