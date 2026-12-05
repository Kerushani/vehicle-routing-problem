"""Reproduce every result and figure:  python -m experiments.run_all"""
import csv
import json
import statistics
import time
from pathlib import Path

from tsp.branch_and_bound import branch_and_bound
from tsp.instance import generate_random
from tsp.model import MTZModel
from tsp.plotting import plot_convergence, plot_scaling, plot_tour
from tsp.verification import held_karp

OUT = Path(__file__).resolve().parents[1] / "results"
FIG = OUT / "figures"
TIME_LIMIT = 120


def main_instance(n=12, seed=0):
    print(f"[E1] main instance n={n} seed={seed}")
    inst = generate_random(n, seed)
    M = MTZModel(inst.d)
    res = {s: branch_and_bound(M, search=s, time_limit=TIME_LIMIT) for s in ("best", "depth")}
    first = branch_and_bound(M, branching="first", time_limit=TIME_LIMIT)
    t = time.perf_counter(); hk = held_karp(inst.d); t_hk = time.perf_counter() - t
    best = res["best"]
    assert best.cost == hk
    out = {
        "instance": inst.name, "n": n, "optimal_length": best.cost, "tour": best.tour,
        "held_karp_check": hk, "held_karp_time": t_hk,
        "variables": {"x": M.nx, "u": M.nu}, "constraints": {"equality": 2 * n, "MTZ": M.A_ub.shape[0]},
        "root_lp_bound": best.root_bound,
        "root_gap_pct": 100 * (best.cost - best.root_bound) / best.cost,
        "runs": {
            f"{k}-first / most fractional": dict(nodes=r.nodes, time=r.time, status=r.status,
                                                first_tour_at_node=first_tour_node(r))
            for k, r in res.items()
        } | {"best-first / first-index branching": dict(nodes=first.nodes, time=first.time,
                                                        status=first.status)},
    }
    (OUT / "e1_main.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["runs"], indent=1))
    plot_tour(inst, best.tour, best.cost, FIG / "e1_tour.png")
    plot_convergence({"Best-first": res["best"], "Depth-first": res["depth"]},
                     FIG / "e1_convergence.png")


def first_tour_node(r):
    return next((h[0] for h in r.history if h[2] < float("inf")), None)


def root_gap(row, raw):
    """Root LP gap measured against the proven optimum of that instance (from any search)."""
    opt = min(float(r["cost"]) for r in raw if r["n"] == row["n"] and r["seed"] == row["seed"]
              and r["status"] == "optimal")
    return 100 * (opt - float(row["root_bound"])) / opt


def scaling(sizes=range(5, 15), seeds=(0, 1, 2)):
    print("[E2] scaling")
    raw = []
    for n in sizes:
        for seed in seeds:
            inst = generate_random(n, seed)
            M = MTZModel(inst.d)
            for search in ("best", "depth"):
                r = branch_and_bound(M, search=search, time_limit=TIME_LIMIT)
                raw.append(dict(n=n, seed=seed, search=search, status=r.status, cost=r.cost,
                                lower_bound=r.lower_bound, nodes=r.nodes, time=round(r.time, 3),
                                root_bound=round(r.root_bound, 2)))
                print(f"   n={n} seed={seed} {search}: {r.status} {r.cost} nodes={r.nodes} "
                      f"{r.time:.1f}s")
    with open(OUT / "e2_scaling_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=raw[0].keys())
        w.writeheader(); w.writerows(raw)
    summarize(raw, sizes)


def summarize(raw, sizes):
    summary = []
    for n in sizes:
        for search in ("best", "depth"):
            rows = [r for r in raw if r["n"] == n and r["search"] == search]
            summary.append(dict(
                n=n, search=search, runs=len(rows),
                solved=sum(r["status"] == "optimal" for r in rows),
                median_nodes=statistics.median(r["nodes"] for r in rows),
                median_time=round(statistics.median(r["time"] for r in rows), 3),
                median_root_gap_pct=round(statistics.median(root_gap(r, raw) for r in rows), 1)))
    with open(OUT / "e2_scaling_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader(); w.writerows(summary)
    plot_scaling(summary, FIG / "e2_scaling.png", TIME_LIMIT)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    import sys
    if "--summary-only" in sys.argv:      # rebuild summary + figure from the raw CSV
        with open(OUT / "e2_scaling_raw.csv") as f:
            raw = [dict(r, n=int(r["n"]), seed=int(r["seed"]), nodes=int(r["nodes"]),
                        time=float(r["time"])) for r in csv.DictReader(f)]
        summarize(raw, sorted({r["n"] for r in raw}))
    else:
        main_instance()
        scaling()
