"""Run every experiment used in the report and write results/ (JSON, CSV, PNG).

    python -m experiments.run_all            # full run (~30-60 min)
    python -m experiments.run_all --quick    # smaller sweep for testing
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
import time
from pathlib import Path

import numpy as np

from vrp.instance import generate_random
from vrp.model import ThreeIndexCVRP
from vrp.branch_and_cut import solve_exact
from vrp.heuristics import (clarke_wright, penalty_sa, local_search, random_solution,
                            total_cost, is_feasible)
from vrp.verification import brute_force, milp_lazy
from vrp import plotting as P

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = OUT / "figures"


def m_for(n: int) -> int:
    return max(2, math.ceil(n / 4))


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def write_csv(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


# --------------------------------------------------------------------- E1
def exp_main(n=14, m=4, seed=0):
    print(f"[E1] main instance n={n} m={m}", flush=True)
    inst = generate_random(n, m, seed=seed)
    M = ThreeIndexCVRP(inst)
    res = {"instance": inst.summary(), "coords": inst.coords, "demand": inst.demand, "Q": inst.Q,
           "size": M.size_report()}
    cw = clarke_wright(inst)
    res["clarke_wright"] = total_cost(cw, inst.d) if cw else None
    sa = penalty_sa(inst, seed=0)
    res["sa"] = {"cost": sa.cost, "time": sa.time}

    bc = solve_exact(M, heuristic_routes=sa.routes, time_limit=600)
    res["bc"] = {k: getattr(bc, k) for k in ["status", "obj", "lb", "nodes", "lp_solves", "cuts", "time",
                                             "root_lp_no_sec", "root_bound"]}
    res["bc"]["routes"] = bc.routes
    res["verify"] = M.verify(bc.z)
    bc_noub = solve_exact(M, time_limit=600)
    res["bc_no_heuristic_ub"] = {"obj": bc_noub.obj, "nodes": bc_noub.nodes, "time": bc_noub.time}
    M_nosym = ThreeIndexCVRP(inst, symmetry_breaking=False)
    bc_nosym = solve_exact(M_nosym, heuristic_routes=sa.routes, time_limit=600)
    res["bc_no_symmetry"] = {"obj": bc_nosym.obj, "status": bc_nosym.status, "nodes": bc_nosym.nodes,
                             "time": bc_nosym.time}
    # formulation exactly as printed (no depot-degree constraint (8'))
    M_lit = ThreeIndexCVRP(inst, depot_degree=False)
    bc_lit = solve_exact(M_lit, time_limit=600)
    res["bc_literal_7_15"] = {"obj": bc_lit.obj, "status": bc_lit.status, "routes": bc_lit.routes,
                              "time": bc_lit.time, "verify": M_lit.verify(bc_lit.z)}
    mv, ms, mr, mt = milp_lazy(M, time_limit=600)
    res["highs_milp_lazy"] = {"obj": mv, "status": ms, "rounds": mr, "time": mt}
    t = time.perf_counter(); bf = brute_force(inst)
    res["brute_force"] = {"obj": bf, "time": time.perf_counter() - t}
    dump("e1_main.json", res)

    P.plot_routes(inst, bc.routes, f"Optimal routes, n={n}, m={m}  (cost {bc.obj:g})", FIG / "e1_routes.png")
    P.plot_bc_convergence(bc_noub.history, bc.obj, FIG / "e1_convergence.png",
                          "Branch-and-cut convergence (no initial heuristic bound)")
    if bc_lit.routes:
        P.plot_routes(inst, [r for r in bc_lit.routes], f"Literal (7)-(15) without (8'): cost {bc_lit.obj:g}",
                      FIG / "e1_routes_literal.png")
    print("  ", json.dumps({k: res[k] for k in ["bc_no_heuristic_ub", "bc_no_symmetry", "highs_milp_lazy",
                                                 "brute_force"]}, default=str), flush=True)
    return inst, M, bc, sa


# --------------------------------------------------------------------- E2
def exp_nonconvex(inst, M, bc):
    """Feasible region of (7)-(15) is not convex: average two feasible points."""
    print("[E2] non-convexity check", flush=True)
    rng = np.random.default_rng(1)
    alt = None
    for _ in range(200):
        r, _ = local_search(random_solution(inst, rng), inst, r=1e4, rng=rng)
        if is_feasible(r, inst) and total_cost(r, inst.d) != bc.obj:
            alt = r; break
    z1, z2 = bc.z, M.routes_to_vector(alt)
    mid = 0.5 * (z1 + z2)
    out = {"f(z1)": M.objective(z1), "f(z2)": M.objective(z2), "f(mid)": M.objective(mid),
           "verify_z2": M.verify(z2), "verify_mid": M.verify(mid),
           "n_fractional_in_mid": int((np.abs(mid - np.rint(mid)) > 1e-9).sum())}
    dump("e2_nonconvex.json", out)
    return out


# --------------------------------------------------------------------- E3
def exp_multimodal(inst, opt, n_ls=200, n_sa=30, sa_iters=5000):
    print("[E3] multimodality / initial guess", flush=True)
    rng = np.random.default_rng(123)
    ls_costs, ls_iters, ls_feas = [], [], 0
    t = time.perf_counter()
    for _ in range(n_ls):
        r, it = local_search(random_solution(inst, rng), inst, r=1e4, rng=rng)
        if is_feasible(r, inst):
            ls_feas += 1; ls_costs.append(total_cost(r, inst.d)); ls_iters.append(it)
    t_ls = (time.perf_counter() - t) / n_ls
    sa_costs, sa_t = [], []
    for s in range(n_sa):
        res = penalty_sa(inst, seed=1000 + s, iters_per_outer=sa_iters)
        sa_costs.append(res.cost); sa_t.append(res.time)
    ls_costs, sa_costs = np.array(ls_costs), np.array(sa_costs)
    out = {"opt": opt,
           "ls": {"runs": n_ls, "feasible": ls_feas, "distinct_local_optima": int(len(set(ls_costs.tolist()))),
                  "hit_global": int((ls_costs == opt).sum()), "mean": float(ls_costs.mean()),
                  "worst": float(ls_costs.max()), "mean_gap_pct": float(100 * (ls_costs.mean() - opt) / opt),
                  "mean_time_s": t_ls, "mean_improving_moves": float(np.mean(ls_iters))},
           "sa": {"runs": n_sa, "hit_global": int((sa_costs == opt).sum()), "mean": float(sa_costs.mean()),
                  "worst": float(sa_costs.max()), "mean_gap_pct": float(100 * (sa_costs.mean() - opt) / opt),
                  "mean_time_s": float(np.mean(sa_t))}}
    dump("e3_multimodality.json", out)
    P.plot_multimodality(ls_costs, sa_costs, opt, FIG / "e3_multimodality.png")
    return out


# --------------------------------------------------------------------- E4
def exp_penalty(inst, opt, seeds=20, iters=5000):
    print("[E4] exterior-penalty parameter study", flush=True)
    sa = penalty_sa(inst, seed=7, r0=0.1, growth=10, outer=5, iters_per_outer=iters, record_every=50)
    P.plot_penalty(sa.history, opt, FIG / "e4_penalty_sumt.png",
                   "Penalty SA: quadratic exterior penalty, r ← 10·r each outer iteration")
    schedules = {"fixed r = 0.1 (too soft)": dict(r0=0.1, growth=1.0),
                 "fixed r = 1e4 (too hard)": dict(r0=1e4, growth=1.0),
                 "SUMT r0=0.1, x10": dict(r0=0.1, growth=10.0)}
    rows = []
    for name, kw in schedules.items():
        costs, feas, fin_viol = [], 0, []
        for s in range(seeds):
            res = penalty_sa(inst, seed=s, outer=5, iters_per_outer=iters, **kw)
            fin_viol.append(res.history[-1][5])
            if res.routes is not None:
                feas += 1; costs.append(res.cost)
        rows.append({"schedule": name, "runs": seeds, "found_feasible": feas,
                     "hit_optimum": sum(c == opt for c in costs),
                     "mean_best_cost": round(float(np.mean(costs)), 2) if costs else None,
                     "mean_gap_pct": round(float(100 * (np.mean(costs) - opt) / opt), 2) if costs else None,
                     "mean_final_violation": float(np.mean(fin_viol))})
    write_csv("e4_penalty_schedules.csv", rows)
    return rows


# --------------------------------------------------------------------- E5
def exp_scaling(sizes, seeds, tl_main=300, tl_alt=120, alt_max_n=14):
    print("[E5] scaling", flush=True)
    raw, gap_rows = [], []
    for n in sizes:
        m = m_for(n)
        for s in seeds:
            inst = generate_random(n, m, seed=s)
            M = ThreeIndexCVRP(inst)
            sa = penalty_sa(inst, seed=0)
            bc = solve_exact(M, heuristic_routes=sa.routes, time_limit=tl_main)
            rec = dict(n=n, m=m, seed=s)
            raw.append({**rec, "config": "B&C (symmetry + SA bound)", "time": bc.time, "sa_time": sa.time,
                        "nodes": bc.nodes, "status": bc.status, "obj": bc.obj, "lb": bc.lb})
            raw.append({**rec, "config": "Penalty SA only", "time": sa.time, "nodes": 0,
                        "status": "heuristic", "obj": sa.cost, "lb": None})
            if s == seeds[0]:
                gap_rows.append({"label": f"n={n}\nm={m}", "lp_no_sec": bc.root_lp_no_sec,
                                 "root": bc.root_bound, "opt": bc.obj, "status": bc.status})
            if n <= alt_max_n:
                b2 = solve_exact(M, time_limit=tl_alt)
                raw.append({**rec, "config": "B&C (no initial bound)", "time": b2.time, "nodes": b2.nodes,
                            "status": b2.status, "obj": b2.obj, "lb": b2.lb})
                b3 = solve_exact(ThreeIndexCVRP(inst, symmetry_breaking=False),
                                 heuristic_routes=sa.routes, time_limit=tl_alt)
                raw.append({**rec, "config": "B&C (no symmetry breaking)", "time": b3.time,
                            "nodes": b3.nodes, "status": b3.status, "obj": b3.obj, "lb": b3.lb})
                mv, msx, _, mt = milp_lazy(M, time_limit=tl_alt)
                raw.append({**rec, "config": "HiGHS MILP + lazy (9)", "time": mt, "nodes": None,
                            "status": msx, "obj": mv, "lb": None})
            print(f"   n={n} seed={s}: B&C {bc.status} {bc.obj} LB={bc.lb:.1f} {bc.time:.1f}s "
                  f"nodes={bc.nodes}; SA {sa.cost}", flush=True)
            write_csv("e5_scaling_raw.csv", raw)
    # SA gap vs proven optimum
    for r in raw:
        if r["config"] == "Penalty SA only":
            ex = next(x for x in raw if x["config"].startswith("B&C (symmetry") and x["n"] == r["n"]
                      and x["seed"] == r["seed"])
            r["gap_to_best_lb_pct"] = round(100 * (r["obj"] - ex["lb"]) / r["obj"], 3)
            r["exact_status"] = ex["status"]
    write_csv("e5_scaling_raw.csv", raw)
    summ = []
    for cfg in dict.fromkeys(r["config"] for r in raw):
        if cfg == "HiGHS MILP + lazy (9)":
            pass
        for n in sizes:
            sub = [r for r in raw if r["config"] == cfg and r["n"] == n]
            if not sub:
                continue
            summ.append({"config": cfg, "n": n, "m": m_for(n), "time": st.median(r["time"] for r in sub),
                         "nodes": st.median(r["nodes"] or 0 for r in sub) if cfg != "Penalty SA only" else None,
                         "solved": sum(r["status"] == "optimal" for r in sub), "runs": len(sub)})
    write_csv("e5_scaling_summary.csv", summ)
    P.plot_scaling([r for r in summ if r["config"] not in ("Penalty SA only", "HiGHS MILP + lazy (9)")],
                   FIG / "e5_scaling.png")
    P.plot_lp_gap(gap_rows, FIG / "e2_lp_gap.png")
    dump("e2_lp_gap.json", gap_rows)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["scaling"], help="run a single experiment")
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if a.only == "scaling":
        exp_scaling([6, 8, 10, 12, 14, 16, 18, 20, 25, 30], [0, 1, 2])
    elif a.quick:
        inst, M, bc, _ = exp_main(n=10, m=3)
        exp_nonconvex(inst, M, bc)
        exp_multimodal(inst, bc.obj, n_ls=30, n_sa=5, sa_iters=2000)
        exp_penalty(inst, bc.obj, seeds=4, iters=2000)
        exp_scaling([6, 8, 10], [0, 1], tl_main=60, tl_alt=30)
    else:
        inst, M, bc, _ = exp_main()
        exp_nonconvex(inst, M, bc)
        exp_multimodal(inst, bc.obj)
        exp_penalty(inst, bc.obj)
        exp_scaling([6, 8, 10, 12, 14, 16, 18, 20, 25, 30], [0, 1, 2])
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
