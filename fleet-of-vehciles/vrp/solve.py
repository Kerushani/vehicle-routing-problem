"""Command-line entry point.

    python -m vrp.solve --n 12 --m 3 --seed 0
    python -m vrp.solve --file A-n32-k5.vrp --time-limit 600
"""
from __future__ import annotations

import argparse

from .instance import generate_random, load_cvrplib
from .model import ThreeIndexCVRP
from .branch_and_cut import solve_exact
from .heuristics import clarke_wright, penalty_sa, total_cost


def main():
    ap = argparse.ArgumentParser(description="Exact branch-and-cut for the three-index CVRP (7)-(15)")
    ap.add_argument("--file", help="CVRPLIB .vrp file (EUC_2D)")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=300)
    ap.add_argument("--no-symmetry", action="store_true", help="disable y^k_i = 0 for k > i")
    ap.add_argument("--literal", action="store_true", help="drop the depot-degree constraint (8')")
    ap.add_argument("--plot", help="save a route plot to this PNG path")
    a = ap.parse_args()

    inst = load_cvrplib(a.file) if a.file else generate_random(a.n, a.m, seed=a.seed)
    print(inst.summary())
    M = ThreeIndexCVRP(inst, depot_degree=not a.literal, symmetry_breaking=not a.no_symmetry)
    for k, v in M.size_report().items():
        print(f"  {k:40s} {v}")
    cw = clarke_wright(inst)
    print(f"Clarke-Wright: {total_cost(cw, inst.d) if cw else 'no m-route solution'}")
    sa = penalty_sa(inst, seed=a.seed)
    print(f"Penalty SA:    {sa.cost} ({sa.time:.1f}s)")
    res = solve_exact(M, heuristic_routes=sa.routes, time_limit=a.time_limit, verbose=True)
    print(f"Branch-and-cut: status={res.status} cost={res.obj} LB={res.lb:.2f} gap={100 * res.gap:.2f}% "
          f"nodes={res.nodes} LPs={res.lp_solves} cuts={res.cuts} time={res.time:.1f}s")
    for k, r in enumerate(res.routes or []):
        print(f"  vehicle {k + 1}: 0 -> {' -> '.join(map(str, r))} -> 0   load {inst.demand[r].sum()}/{inst.Q}")
    v = M.verify(res.z)
    print("Constraint check (max violation):", {k: v[k] for k in v if k.startswith("(")}, "feasible =", v["feasible"])
    if a.plot:
        from .plotting import plot_routes
        plot_routes(inst, res.routes, f"{inst.name}: cost {res.obj:g}", a.plot)


if __name__ == "__main__":
    main()
