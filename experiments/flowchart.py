"""Draws results/figures/flowchart.png (algorithm flowchart for the report)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from vrp.plotting import SERIES, INK, INK2

OUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "flowchart.png"
STYLE = {"proc": ("#eef4fc", SERIES[0]), "dec": ("#fdf0ea", SERIES[1]), "term": ("#e9f7f1", SERIES[2])}

# name: (cx, cy, w, h, text, kind)
C, L, R = 0.5, 0.13, 0.87
B = {
    "start":  (C, 0.955, 0.40, 0.045, "Instance  (V, d, q, Q, m)", "term"),
    "heur":   (C, 0.870, 0.52, 0.060, "Heuristic upper bound UB:\npenalty simulated annealing (SUMT)", "proc"),
    "root":   (C, 0.780, 0.52, 0.060, "Root node = LP relaxation of (7),(8),(8'),(10)-(12)\n(integrality dropped: convex polytope)", "proc"),
    "pick":   (C, 0.695, 0.52, 0.045, "Select open node with smallest bound", "proc"),
    "lp":     (C, 0.615, 0.52, 0.045, "Solve node LP by the simplex method", "proc"),
    "prune":  (C, 0.530, 0.44, 0.050, "LP infeasible or ceil(bound) >= UB ?", "dec"),
    "sep":    (C, 0.440, 0.52, 0.060, "Separate (9): connected components of each\nvehicle's support graph — any violated cut?", "dec"),
    "int":    (C, 0.350, 0.40, 0.050, "LP solution integral?", "dec"),
    "branch": (C, 0.260, 0.52, 0.060, "Branch on most fractional y (then x):\nx_j <= floor(v)   |   x_j >= ceil(v)", "proc"),
    "open":   (C, 0.170, 0.44, 0.050, "Open nodes left and time remains?", "dec"),
    "stop":   (C, 0.070, 0.52, 0.070, "Return incumbent:\nLB = UB  =>  proven global optimum\n(else report optimality gap)", "term"),
    "addcut": (0.115, 0.440, 0.17, 0.060, "Add cuts to\nglobal pool", "proc"),
    "discard":(R, 0.530, 0.18, 0.045, "Prune node", "proc"),
    "inc":    (R, 0.350, 0.18, 0.060, "New incumbent\nUB <- f(z)", "proc"),
}
RAIL_L, RAIL_R = 0.012, 0.988


def edge(name, side):
    cx, cy, w, h, *_ = B[name]
    return {"top": (cx, cy + h / 2), "bottom": (cx, cy - h / 2),
            "left": (cx - w / 2, cy), "right": (cx + w / 2, cy)}[side]


fig, ax = plt.subplots(figsize=(7.4, 9.4))
ax.set_xlim(0, 1); ax.set_ylim(0.02, 0.99); ax.axis("off")
for name, (cx, cy, w, h, text, kind) in B.items():
    fc, ec = STYLE[kind]
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, zorder=3,
                                boxstyle="round,pad=0.003,rounding_size=0.01", fc=fc, ec=ec, lw=1.4))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=8.2, color=INK, zorder=4)


def path(pts, label=None, lpos=None):
    for i, ((x1, y1), (x2, y2)) in enumerate(zip(pts[:-1], pts[1:])):
        last = i == len(pts) - 2
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=2,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25" if last else "-",
                                    color=INK2, lw=1.1, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*lpos, label, fontsize=8, color=INK2, ha="center", va="center", zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.5))


def down(a, b, label=None):
    p, q = edge(a, "bottom"), edge(b, "top")
    path([p, q], label, ((p[0] + 0.03, (p[1] + q[1]) / 2)) if label else None)


down("start", "heur"); down("heur", "root"); down("root", "pick"); down("pick", "lp"); down("lp", "prune")
down("prune", "sep", "no"); down("sep", "int", "no"); down("int", "branch", "no"); down("branch", "open")
down("open", "stop", "no")
# prune -> discard -> right rail -> open
path([edge("prune", "right"), edge("discard", "left")], "yes", (0.745, 0.545))
path([edge("discard", "right"), (RAIL_R, 0.530), (RAIL_R, 0.170), edge("open", "right")])
# integral -> incumbent -> joins right rail
path([edge("int", "right"), edge("inc", "left")], "yes", (0.74, 0.365))
path([edge("inc", "right"), (RAIL_R, 0.350)])
# violated cuts -> add cuts -> back to LP
path([edge("sep", "left"), edge("addcut", "right")], "yes", (0.235, 0.453))
path([edge("addcut", "top"), (0.115, 0.615), edge("lp", "left")])
# open nodes -> back to node selection
path([edge("open", "left"), (RAIL_L, 0.170), (RAIL_L, 0.695), edge("pick", "left")], "yes", (RAIL_L + 0.025, 0.30))
ax.set_title("Branch-and-cut for the three-index CVRP formulation (7)-(15)", fontsize=10.5,
             fontweight="bold", pad=2)
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print(OUT)
