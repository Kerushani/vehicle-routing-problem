"""Shows why the depot-degree revision (8') is needed: on a loose-capacity
instance the literal model (7)-(15) leaves vehicles idle / uses multi-trip
vehicles, contradicting 'each vehicle performs exactly one route'."""
import json
from pathlib import Path

from vrp.instance import generate_random
from vrp.model import ThreeIndexCVRP
from vrp.branch_and_cut import solve_exact
from vrp import plotting as P

OUT = Path(__file__).resolve().parents[1] / "results"
inst = generate_random(10, 4, seed=0, tightness=0.4)
lit = solve_exact(ThreeIndexCVRP(inst, depot_degree=False))
rev = solve_exact(ThreeIndexCVRP(inst, depot_degree=True))
res = {"instance": inst.summary(),
       "literal_7_15": {"obj": lit.obj, "routes": lit.routes,
                        "idle_vehicles": sum(1 for r in lit.routes if not r)},
       "with_8prime": {"obj": rev.obj, "routes": rev.routes}}
(OUT / "e6_depot_degree.json").write_text(json.dumps(res, indent=2))
P.plot_routes(inst, [r for r in lit.routes if r], f"Literal (7)-(15): cost {lit.obj:g}, "
              f"{res['literal_7_15']['idle_vehicles']} idle vehicle(s)", OUT / "figures" / "e6_literal_idle.png")
print(json.dumps(res, indent=1))
