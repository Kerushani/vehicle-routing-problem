"""Report figures (matplotlib, static PNG at 200 dpi)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Validated categorical palette (fixed order, never cycled)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2.0, "text.color": INK,
})


def plot_routes(inst, routes, title, path, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.2, 5.0))
    xy = inst.coords
    for k, r in enumerate(routes):
        col = SERIES[k % len(SERIES)]
        p = [0] + list(r) + [0]
        load = int(inst.demand[r].sum()) if r else 0
        ax.plot(xy[p, 0], xy[p, 1], "-", color=col, lw=2, zorder=2,
                label=f"Route {k + 1}: load {load}/{inst.Q}")
    ax.scatter(xy[1:, 0], xy[1:, 1], s=70, color="white", edgecolor=INK2, lw=1.2, zorder=3)
    for i in range(1, inst.n + 1):
        ax.annotate(str(i), xy[i], ha="center", va="center", fontsize=7, color=INK, zorder=4)
    ax.scatter(*xy[0], marker="s", s=110, color=INK, zorder=4, label="Depot")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8)
    if own:
        fig.savefig(path); plt.close(fig)


def plot_bc_convergence(history, opt, path, title="Branch-and-cut convergence"):
    nodes = [h["nodes"] for h in history]
    lb = [h["lb"] for h in history]
    ub = [h["ub"] for h in history]
    t = [h["time"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for ax, xs, xl in [(axes[0], nodes, "Nodes explored"), (axes[1], t, "CPU time (s)")]:
        ax.step(xs, ub, where="post", color=SERIES[1], label="Upper bound (incumbent)")
        ax.step(xs, lb, where="post", color=SERIES[0], label="Lower bound (best open LP)")
        ax.axhline(opt, color=MUTED, lw=1, ls="--")
        ax.annotate(f"optimum = {opt:g}", (xs[-1], opt), xytext=(-4, 5), textcoords="offset points",
                    ha="right", fontsize=8, color=INK2)
        ax.set_xlabel(xl); ax.set_ylabel("Objective (7)")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(title, fontweight="bold", fontsize=10.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_scaling(rows, path, time_limit=300):
    """rows: dicts with n, config, time, nodes, solved, runs (median over seeds).
    Sizes where not every run was solved to optimality are drawn hollow."""
    configs = list(dict.fromkeys(r["config"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    any_unsolved = False
    for c_i, cfg in enumerate(configs):
        sub = sorted([r for r in rows if r["config"] == cfg], key=lambda r: r["n"])
        col = SERIES[c_i]
        for ax, key in [(axes[0], "time"), (axes[1], "nodes")]:
            xs = [r["n"] for r in sub]; ys = [float(r[key]) for r in sub]
            ax.plot(xs, ys, "-", color=col, label=cfg)
            for r, y in zip(sub, ys):
                solved = int(r["solved"]) == int(r["runs"])
                any_unsolved |= not solved
                ax.plot(r["n"], y, "o", ms=6, color=col, mfc=col if solved else "white", mew=1.6)
    axes[0].axhline(time_limit, color=MUTED, lw=0.9, ls="--")
    axes[0].annotate(f"time limit {time_limit} s", (axes[0].get_xlim()[0], time_limit), xytext=(4, 4),
                     textcoords="offset points", fontsize=8, color=INK2)
    axes[0].set_yscale("log"); axes[1].set_yscale("log")
    axes[0].set_ylabel("Median B&C time (s)"); axes[1].set_ylabel("Median B&B nodes")
    for ax in axes:
        ax.set_xlabel("Customers n")
    axes[0].legend(fontsize=8, loc="lower right")
    if any_unsolved:
        fig.text(0.5, -0.02, "Hollow markers: time limit reached, optimality not proven "
                 "(node counts there are truncated by the limit).", ha="center", fontsize=8, color=INK2)
    fig.suptitle("Computational effort of exact branch-and-cut vs. problem size", fontweight="bold", fontsize=10.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_multimodality(ls_costs, sa_costs, opt, path):
    allc = np.concatenate([ls_costs, sa_costs])
    width = max(1.0, float(np.ceil((allc.max() - allc.min()) / 40)))
    bins = np.arange(allc.min() - 0.5, allc.max() + width + 0.5, width)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True)
    for ax, data, col, lab in [(axes[0], ls_costs, SERIES[0], "Local descent from a random initial solution"),
                               (axes[1], sa_costs, SERIES[1], "Penalty simulated annealing")]:
        ax.hist(data, bins=bins, color=col, edgecolor="white", linewidth=0.8)
        ax.axvline(opt, color=INK, lw=1.2, ls="--")
        hit = int((data == opt).sum())
        ax.set_title(f"{lab}: {hit}/{len(data)} runs reach the global optimum", fontsize=9.5,
                     fontweight="normal", loc="left")
        ax.set_ylabel("Runs")
    axes[0].text(0.99, 0.95, f"dashed line: global optimum {opt:g} (proven by branch-and-cut)",
                 transform=axes[0].transAxes, ha="right", va="top", fontsize=8, color=INK2)
    axes[1].set_xlabel("Final objective value (7)")
    fig.suptitle("Multimodality: the final solution depends on the initial guess", fontweight="bold", fontsize=10.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_penalty(hist, opt, path, title):
    it = np.array([h[0] for h in hist]); r = np.array([h[1] for h in hist])
    cost = np.array([h[4] for h in hist]); viol = np.array([h[5] for h in hist])
    best = np.array([h[6] for h in hist], dtype=float)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
    axes[0].plot(it, cost, color=SERIES[0], lw=1.2, label="Current route cost")
    finite = np.isfinite(best)
    axes[0].step(it[finite], best[finite], where="post", color=SERIES[1], label="Best feasible found")
    axes[0].axhline(opt, color=INK, ls="--", lw=1)
    axes[0].annotate(f"optimum {opt:g}", (it[-1], opt), xytext=(-4, -12), textcoords="offset points",
                     ha="right", fontsize=8, color=INK2)
    axes[0].set_ylabel("Objective (7)"); axes[0].legend(fontsize=8, loc="upper right")
    axes[1].plot(it, viol, color=SERIES[2], lw=1.2)
    axes[1].set_ylabel("Capacity violation\nΣ max(0, load−Q)")
    axes[1].set_xlabel("SA iteration")
    changes = np.nonzero(np.diff(r))[0]
    for ax in axes:
        for c in changes:
            ax.axvline(it[c + 1], color=MUTED, lw=0.8, ls=":")
    for s, e in zip(np.r_[0, changes + 1], np.r_[changes + 1, len(it)]):
        axes[0].text(it[s], 1.01, f" r = {r[s]:g}", transform=axes[0].get_xaxis_transform(),
                     fontsize=7.5, color=INK2, va="bottom")
    fig.suptitle(title, fontweight="bold", fontsize=10.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_lp_gap(rows, path):
    """rows: dicts with label, lp_no_sec, root, opt."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(rows)); w = 0.26
    g1 = [100 * (r["opt"] - r["lp_no_sec"]) / r["opt"] for r in rows]
    g2 = [100 * (r["opt"] - r["root"]) / r["opt"] for r in rows]
    ax.bar(x - w / 2 - 0.01, g1, w, color=SERIES[0], label="LP relaxation without (9)")
    ax.bar(x + w / 2 + 0.01, g2, w, color=SERIES[1], label="Root LP + separated (9) cuts")
    ax.set_xticks(x, [r["label"] + ("*" if r.get("status", "optimal") != "optimal" else "") for r in rows],
                  fontsize=8)
    if any(r.get("status", "optimal") != "optimal" for r in rows):
        fig.text(0.5, -0.03, "* optimum not proven within the time limit: gap measured to the best solution found "
                 "(a lower estimate of the true gap).", ha="center", fontsize=8, color=INK2)
    ax.set_ylabel("Gap to integer optimum (%)")
    ax.set_title("Integrality gap of the convex LP relaxation")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
