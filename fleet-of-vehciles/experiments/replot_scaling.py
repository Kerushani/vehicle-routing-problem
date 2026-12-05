"""Rebuild e5 summary/figure from e5_scaling_raw.csv, reporting branch-and-cut
time only (heuristic time excluded; it is listed separately as 'Penalty SA only')."""
import csv, statistics as st
from pathlib import Path
from vrp import plotting as P

OUT = Path(__file__).resolve().parents[1] / "results"
raw = list(csv.DictReader(open(OUT / "e5_scaling_raw.csv")))
sa_t = {(r["n"], r["seed"]): float(r["time"]) for r in raw if r["config"] == "Penalty SA only"}
for r in raw:
    t = float(r["time"])
    if r["config"] in ("B&C (symmetry + SA bound)", "B&C (no symmetry breaking)") and not r.get("sa_time"):
        t -= sa_t[(r["n"], r["seed"])]          # older runs stored bc.time + sa.time
    r["bc_time"] = max(t, 1e-3)
rows = []
for cfg in dict.fromkeys(r["config"] for r in raw):
    for n in sorted({int(r["n"]) for r in raw}):
        sub = [r for r in raw if r["config"] == cfg and int(r["n"]) == n]
        if sub:
            rows.append({"config": cfg, "n": n, "m": sub[0]["m"],
                         "time": st.median(r["bc_time"] for r in sub),
                         "nodes": st.median(float(r["nodes"] or 0) for r in sub),
                         "solved": sum(r["status"] == "optimal" for r in sub), "runs": len(sub)})
with open(OUT / "e5_scaling_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
P.plot_scaling([r for r in rows if r["config"] in ("B&C (symmetry + SA bound)", "B&C (no initial bound)",
                                                   "B&C (no symmetry breaking)")], OUT / "figures" / "e5_scaling.png")

import json
P.plot_lp_gap(json.load(open(OUT / "e2_lp_gap.json")), OUT / "figures" / "e2_lp_gap.png")
