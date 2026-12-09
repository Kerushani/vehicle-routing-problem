"""
Run:  python experiments/plot_feasible_region.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

BLUE, AMBER, INK, MUTED, LIGHT = "#1e6fc8", "#b45f06", "#0f2740", "#51677f", "#d3e3f3"
OUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "feasible_region.png"

c = np.array([2.0, 3.0])
A = np.array([[-1, -1], [-1, 2], [2, -1]], dtype=float)   # A x <= b
b = np.array([-3.5, 5, 6])
LO, HI = 0.0, 4.5


def region(extra_A=None, extra_b=None, lo=(LO, LO), hi=(HI, HI)):
    g = np.linspace(-0.5, 5, 1101)
    X, Y = np.meshgrid(g, g)
    P = np.c_[X.ravel(), Y.ravel()]
    AA, bb = A, b
    if extra_A is not None:
        AA, bb = np.vstack([A, extra_A]), np.r_[b, extra_b]
    ok = np.all(P @ AA.T <= bb + 1e-9, axis=1)
    ok &= (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])
    P = P[ok]
    if len(P) < 3:
        return None
    return P[ConvexHull(P).vertices]


def lp(lo=(LO, LO), hi=(HI, HI)):
    r = linprog(c, A_ub=A, b_ub=b, bounds=list(zip(lo, hi)), method="highs")
    return (r.x, r.fun) if r.status == 0 else (None, None)


ints = np.array([(i, j) for i in range(5) for j in range(5)
                 if np.all(A @ np.array([i, j]) <= b + 1e-9)], dtype=float)
best = ints[np.argmin(ints @ c)]
x_lp, z_lp = lp()


def base(ax, title):
    ax.set_xlim(-0.3, 4.9); ax.set_ylim(-0.3, 4.9); ax.set_aspect("equal")
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.grid(True, color=LIGHT, lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    ax.set_xlabel("$x_1$", color=MUTED, fontsize=12); ax.set_ylabel("$x_2$", color=MUTED, fontsize=12)
    ax.set_title(title, color=INK, fontsize=13, fontweight="bold", loc="left", pad=10)
    gx, gy = np.meshgrid(range(5), range(5))
    ax.scatter(gx, gy, s=18, color="#c4cfdb", zorder=2)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 6.2))

base(a1, "Feasible region and convexity")
V = region()
a1.add_patch(Polygon(V, closed=True, fc=BLUE, alpha=0.13, ec=BLUE, lw=2, zorder=1,
                     label="LP relaxation (convex)"))
H = ints[ConvexHull(ints).vertices]
a1.add_patch(Polygon(H, closed=True, fill=False, ec=INK, lw=1.4, ls="--", zorder=3,
                     label="Convex hull of integer points"))
a1.scatter(*ints.T, s=70, color=INK, zorder=4, label="Integer feasible points")
xs = np.linspace(-0.3, 4.9, 2)
for i, z in enumerate((z_lp, best @ c)):
    a1.plot(xs, (z - c[0] * xs) / c[1], color=MUTED, lw=1, ls=":", zorder=2,
            label="Objective contours $2x_1+3x_2$ = 7.33, 9" if i == 0 else None)
p, q = np.array([2.0, 2.0]), np.array([3.0, 1.0])
mid = (p + q) / 2
a1.plot(*np.c_[p, q], color=AMBER, lw=2, zorder=3)
a1.scatter(*mid, s=70, facecolor="white", edgecolor=AMBER, lw=2, zorder=5)
a1.annotate("midpoint (2.5, 1.5) is not an integer\n→ integer set is NOT convex",
            xy=mid, xytext=(-0.2, 0.9), fontsize=9.5, color=AMBER, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.95), 
            arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2), zorder=7)
a1.scatter(*x_lp, marker="*", s=320, color=BLUE, edgecolor="white", zorder=6,
           label=f"LP optimum ({x_lp[0]:.2f}, {x_lp[1]:.2f}), z = {z_lp:.2f}  → lower bound")
a1.scatter(*best, marker="s", s=150, color=AMBER, edgecolor="white", zorder=6,
           label=f"Integer optimum ({best[0]:.0f}, {best[1]:.0f}), z = {best @ c:.0f}")
a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False, fontsize=9.5)

base(a2, f"Branching on $x_1$ = {x_lp[0]:.2f}")
a2.add_patch(Polygon(V, closed=True, fill=False, ec=MUTED, lw=1, ls=":", zorder=1))
k = int(np.floor(x_lp[0]))
L = region(hi=(k, HI)); R = region(lo=(k + 1, LO))
a2.add_patch(Polygon(L, closed=True, fc=BLUE, alpha=0.18, ec=BLUE, lw=2, zorder=1,
                     label=f"Child 1: $x_1 \\leq {k}$"))
if R is not None:
    a2.add_patch(Polygon(R, closed=True, fc=AMBER, alpha=0.18, ec=AMBER, lw=2, zorder=1,
                         label=f"Child 2: $x_1 \\geq {k + 1}$"))
a2.axvspan(k, k + 1, color="#e9eef4", zorder=0)
a2.text(k + 0.5, 1.6, "removed:\nno integer\npoints\nhere", ha="center", va="center", fontsize=9, color=MUTED, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.95))
a2.scatter(*ints.T, s=70, color=INK, zorder=4)
a2.scatter(*x_lp, marker="*", s=320, facecolor="white", edgecolor=BLUE, lw=1.5, zorder=6,
           label="Old LP optimum (cut off)")
(xl, zl), (xr, zr) = lp(hi=(k, HI)), lp(lo=(k + 1, LO))
a2.scatter(*xl, marker="*", s=260, color=BLUE, edgecolor="white", zorder=6,
           label=f"Child 1 LP: z = {zl:.2f}")
if xr is not None:
    a2.scatter(*xr, marker="*", s=260, color=AMBER, edgecolor="white", zorder=6,
               label=f"Child 2 LP: z = {zr:.2f}")
a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=9.5)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
print(f"LP opt {x_lp} z={z_lp:.3f}; integer opt {best} z={best @ c:.0f}; "
      f"child1 {xl} z={zl:.3f}; child2 {xr} z={zr}")
print("saved", OUT)
