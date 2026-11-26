"""Exact branch-and-cut for the three-index CVRP model (7)-(15).

Algorithm (see README / report flowchart):

  0. Upper bound UB from a heuristic (Clarke-Wright + penalty SA), if given.
  1. Root node: LP relaxation of (7),(8),(8'),(10)-(12) with 0 <= x,y <= ub,
     i.e. integrality (13)-(15) dropped -> a convex polytope, solved by the
     simplex method (HiGHS dual simplex via scipy.optimize.linprog).
  2. Cutting-plane loop at every node: separate violated subtour constraints (9)
     (connected components + exact max-flow/min-cut), add them to a global cut
     pool, re-solve the LP; repeat until no violated cut is found.
  3. Prune the node if the LP is infeasible or ceil(LP bound) >= UB (costs are
     integer, so any better solution has cost <= UB - 1).
  4. If the LP solution is integral it satisfies ALL of (7)-(15) (separation is
     exact) -> new incumbent, UB updated.
  5. Otherwise branch on a fractional variable (assignment y first, most
     fractional; then x): two children with x <= floor(v) and x >= ceil(v).
  6. Best-bound node selection. The global lower bound LB is the smallest bound
     among open nodes; stop when the list is empty (LB = UB, optimal) or the
     time/node limit is hit (report the optimality gap).
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .model import ThreeIndexCVRP, Cut

INT_TOL = 1e-6


@dataclass
class BCResult:
    status: str                    # "optimal", "time_limit", "node_limit", "infeasible"
    obj: float
    z: np.ndarray | None
    routes: list | None
    lb: float
    nodes: int
    lp_solves: int
    cuts: int
    time: float
    root_lp_no_sec: float          # LP bound of (7),(8),(10)-(12) without any (9)
    root_bound: float              # LP bound at root after the cutting-plane loop
    history: list = field(default_factory=list)  # dicts: time, nodes, lb, ub, lp_solves

    @property
    def gap(self) -> float:
        return 0.0 if self.obj == self.lb else (self.obj - self.lb) / max(1e-9, abs(self.obj))


class BranchAndCut:
    def __init__(self, model: ThreeIndexCVRP, time_limit: float = 600.0, node_limit: int = 10 ** 7,
                 max_cut_rounds: int = 100, verbose: bool = False):
        self.M = model
        self.time_limit = time_limit
        self.node_limit = node_limit
        self.max_cut_rounds = max_cut_rounds
        self.verbose = verbose
        self.cuts: list[Cut] = []
        self._cut_keys: set = set()
        self._A_ub = model.A_ub
        self._b_ub = model.b_ub
        self.lp_solves = 0

    # ------------------------------------------------------------------ LP
    def _add_cuts(self, cuts: list[Cut]) -> int:
        new_rows = []
        for c in cuts:
            key = (c.k, c.S, c.h)
            if key in self._cut_keys:
                continue
            self._cut_keys.add(key)
            self.cuts.append(c)
            row = np.zeros(self.M.N)
            row[c.idx] = c.coef
            new_rows.append(row)
        if new_rows:
            self._A_ub = sp.vstack([self._A_ub, sp.csr_matrix(np.array(new_rows))], format="csr")
            self._b_ub = np.concatenate([self._b_ub, np.zeros(len(new_rows))])
        return len(new_rows)

    def _solve_lp(self, lb, ub):
        self.lp_solves += 1
        res = linprog(self.M.c, A_ub=self._A_ub, b_ub=self._b_ub, A_eq=self.M.A_eq, b_eq=self.M.b_eq,
                      bounds=np.column_stack([lb, ub]), method="highs")
        if res.status == 2:
            return None, math.inf
        if res.status != 0:
            raise RuntimeError(f"LP solver failed: {res.message}")
        return res.x, res.fun

    def _node_lp(self, lb, ub, UB):
        """Cutting-plane loop; returns (z, bound) or (None, inf) if pruned/infeasible."""
        for _ in range(self.max_cut_rounds):
            z, val = self._solve_lp(lb, ub)
            if z is None or math.ceil(val - 1e-6) >= UB:
                return z, val
            cuts = self.M.separate(z)
            if not cuts or self._add_cuts(cuts) == 0:
                return z, val
        return z, val

    # --------------------------------------------------------------- branch
    def _branch_var(self, z):
        frac = np.abs(z - np.rint(z))
        ny = frac[self.M.nx:]
        if ny.max() > INT_TOL:
            # most fractional assignment variable
            score = -np.abs(z[self.M.nx:] - np.floor(z[self.M.nx:]) - 0.5)
            score[ny <= INT_TOL] = -np.inf
            return self.M.nx + int(np.argmax(score))
        if frac.max() > INT_TOL:
            score = -np.abs(z - np.floor(z) - 0.5)
            score[frac <= INT_TOL] = -np.inf
            return int(np.argmax(score))
        return None

    # ----------------------------------------------------------------- main
    def solve(self, ub_init: float = math.inf, z_init: np.ndarray | None = None) -> BCResult:
        t0 = time.perf_counter()
        M = self.M
        UB, best_z = ub_init, z_init
        history = []

        root_no_sec = self._solve_lp(M.lb, M.ub)[1]

        counter = itertools.count()
        z, bound = self._node_lp(M.lb.copy(), M.ub.copy(), UB)
        root_bound = bound
        heap = []  # (bound, tiebreak, lb, ub, z)
        nodes = 1
        status = "optimal"

        def log(cur_lb):
            history.append({"time": time.perf_counter() - t0, "nodes": nodes, "lb": cur_lb,
                            "ub": UB, "lp_solves": self.lp_solves, "cuts": len(self.cuts)})

        def process(z, bound, lb, ub):
            nonlocal UB, best_z
            if z is None or math.ceil(bound - 1e-6) >= UB:
                return
            j = self._branch_var(z)
            if j is None:                      # integral and no violated (9): feasible
                extra = M.separate(np.rint(z), tol=1e-9)
                if extra and self._add_cuts(extra):   # cut-round limit hit: re-queue node
                    heapq.heappush(heap, (bound, next(counter), lb, ub))
                    return
                UB, best_z = round(bound), np.rint(z)
                if self.verbose:
                    print(f"  new incumbent {UB} at node {nodes}")
                return
            v = z[j]
            ub_l = ub.copy(); ub_l[j] = math.floor(v)
            lb_r = lb.copy(); lb_r[j] = math.ceil(v)
            heapq.heappush(heap, (bound, next(counter), lb, ub_l))
            heapq.heappush(heap, (bound, next(counter), lb_r, ub))

        process(z, bound, M.lb.copy(), M.ub.copy())
        log(min([h[0] for h in heap], default=UB) if heap else UB)

        while heap:
            if time.perf_counter() - t0 > self.time_limit:
                status = "time_limit"; break
            if nodes >= self.node_limit:
                status = "node_limit"; break
            pbound, _, lb, ub = heapq.heappop(heap)
            if math.ceil(pbound - 1e-6) >= UB:
                continue
            nodes += 1
            z, bound = self._node_lp(lb, ub, UB)
            process(z, bound, lb, ub)
            if nodes % 10 == 0 or not heap:
                cur_lb = min(UB, min([h[0] for h in heap], default=UB), bound if z is not None else UB)
                log(cur_lb)
                if self.verbose and nodes % 200 == 0:
                    print(f"  nodes={nodes} open={len(heap)} LB={cur_lb:.1f} UB={UB}")

        if heap and status != "optimal":
            LB = min(UB, min(h[0] for h in heap))
        else:
            LB = UB
        if best_z is None and status == "optimal":
            status = "infeasible"
        log(LB)
        routes = M.vector_to_routes(best_z) if best_z is not None else None
        return BCResult(status, UB, best_z, routes, LB, nodes, self.lp_solves, len(self.cuts),
                        time.perf_counter() - t0, root_no_sec, root_bound, history)


def solve_exact(model: ThreeIndexCVRP, heuristic_routes=None, **kw) -> BCResult:
    bc = BranchAndCut(model, **kw)
    if heuristic_routes is not None:
        z0 = model.routes_to_vector(heuristic_routes)
        return bc.solve(ub_init=model.objective(z0), z_init=z0)
    return bc.solve()
