"""Three-index vehicle-flow formulation of the CVRP, eqs. (7)-(15) of
Baldacci, Toth & Vigo (2010), "Exact algorithms for routing problems under
vehicle capacity constraints", Ann. Oper. Res. 175:213-245.

    min   sum_{ {i,j} in E } d_ij sum_k x^k_ij                                   (7)
    s.t.  sum_{ {i,j} in delta({h}) } x^k_ij = 2 y^k_h        h in Vc, k = 1..m    (8)
          sum_{ {i,j} in delta(S) }   x^k_ij >= 2 y^k_h       S in S, h in S, k    (9)
          sum_k y^k_i = 1                                     i in Vc              (10)
          sum_k y^k_0 = m                                                          (11)
          sum_{i in Vc} q_i y^k_i <= Q                        k = 1..m             (12)
          x^k_ij in {0,1}   for customer-customer edges                            (13)
          x^k_0j in {0,1,2} for depot edges                                        (14)
          y^k_i  in {0,1}                                                          (15)

Constraint family (9) has m * sum_{|S|>=2} |S| = m (n 2^(n-1) - n) members, so it
is never written out in full: it is generated on demand by `separate()`.

Separation of (9): connected components only. For each vehicle we build the
support graph of its x-variables and find the connected components; every
component that does not contain the depot is a set S with x^k(delta(S)) = 0,
so if the component also contains a customer h with y^k_h > 0, inequality (9)
is violated and is added to the LP.

Correctness: at an INTEGRAL LP solution, component detection finds every
violated (9) exactly (an integer subtour really is disconnected from the
depot), so a solution accepted as feasible is always genuinely feasible and
the branch-and-cut certificate of optimality remains valid. At FRACTIONAL
LP solutions the check is heuristic: "thin bottleneck" cuts, where S is
connected to the depot but through total flow < 2, are missed. Missing them
cannot produce a wrong answer - it only weakens the LP bound, so more nodes
must be branched before optimality is proven.

Two optional, documented additions (both default on, both can be disabled):
  * depot_degree  (8'): sum_j x^k_0j = 2 y^k_0. Eq. (8) is only stated for
    h in Vc, so the model as printed lets a vehicle sit idle or make several
    trips out of the depot. (8') enforces the paper's own problem statement
    (Sect. 2): "all available vehicles must be used, each performing exactly
    one route".
  * symmetry_breaking: y^k_i = 0 for k > i. Vehicles are identical, so every
    solution has m! equivalent relabelings; ordering routes by their smallest
    customer index removes them without cutting off any distinct solution.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .instance import Instance

TOL = 1e-6


@dataclass
class Cut:
    """Subtour-elimination inequality (9) for vehicle k, set S, vertex h in S,
    stored in '<=' form:  -sum_{e in delta(S)} x^k_e + 2 y^k_h <= 0."""
    k: int
    S: frozenset
    h: int
    idx: np.ndarray
    coef: np.ndarray


class ThreeIndexCVRP:
    def __init__(self, inst: Instance, depot_degree: bool = True, symmetry_breaking: bool = True):
        self.inst = inst
        self.depot_degree = depot_degree
        self.symmetry_breaking = symmetry_breaking
        n, m = inst.n, inst.m
        self.n, self.m = n, m
        self.E = [(i, j) for i in range(n + 1) for j in range(i + 1, n + 1)]
        self.nE = len(self.E)
        self.eidx = {e: t for t, e in enumerate(self.E)}
        self.nx = m * self.nE
        self.ny = m * (n + 1)
        self.N = self.nx + self.ny
        # incident edges of each vertex
        self.inc = [[] for _ in range(n + 1)]
        for t, (i, j) in enumerate(self.E):
            self.inc[i].append(t)
            self.inc[j].append(t)
        self._build()

    # ---- variable indexing -------------------------------------------------
    def xi(self, k: int, e: int) -> int:
        return k * self.nE + e

    def yi(self, k: int, i: int) -> int:
        return self.nx + k * (n + 1) + i

    def edge(self, i: int, j: int) -> int:
        return self.eidx[(i, j) if i < j else (j, i)]

    # ---- model construction ----------------------------------------------
    def _build(self):
        n, m, inst = self.n, self.m, self.inst
        # objective (7)
        c = np.zeros(self.N)
        dE = np.array([inst.d[i, j] for i, j in self.E], dtype=float)
        for k in range(m):
            c[k * self.nE:(k + 1) * self.nE] = dE
        self.c = c

        rows, cols, vals, beq = [], [], [], []
        r = 0
        self.row_groups = {}
        # (8) degree constraints for customers
        start = r
        for k in range(m):
            for h in range(1, n + 1):
                for e in self.inc[h]:
                    rows.append(r); cols.append(self.xi(k, e)); vals.append(1.0)
                rows.append(r); cols.append(self.yi(k, h)); vals.append(-2.0)
                beq.append(0.0); r += 1
        self.row_groups["(8)"] = (start, r)
        # (8') depot degree (revision, optional)
        if self.depot_degree:
            start = r
            for k in range(m):
                for e in self.inc[0]:
                    rows.append(r); cols.append(self.xi(k, e)); vals.append(1.0)
                rows.append(r); cols.append(self.yi(k, 0)); vals.append(-2.0)
                beq.append(0.0); r += 1
            self.row_groups["(8')"] = (start, r)
        # (10) each customer assigned to exactly one vehicle
        start = r
        for i in range(1, n + 1):
            for k in range(m):
                rows.append(r); cols.append(self.yi(k, i)); vals.append(1.0)
            beq.append(1.0); r += 1
        self.row_groups["(10)"] = (start, r)
        # (11) all vehicles used
        start = r
        for k in range(m):
            rows.append(r); cols.append(self.yi(k, 0)); vals.append(1.0)
        beq.append(float(m)); r += 1
        self.row_groups["(11)"] = (start, r)
        self.A_eq = sp.csr_matrix((vals, (rows, cols)), shape=(r, self.N))
        self.b_eq = np.array(beq)

        # (12) capacity
        rows, cols, vals = [], [], []
        for k in range(m):
            for i in range(1, n + 1):
                rows.append(k); cols.append(self.yi(k, i)); vals.append(float(inst.demand[i]))
        self.A_ub = sp.csr_matrix((vals, (rows, cols)), shape=(m, self.N))
        self.b_ub = np.full(m, float(inst.Q))

        # bounds: (13) x in [0,1], (14) depot edges x in [0,2], (15) y in [0,1]
        lb = np.zeros(self.N)
        ub = np.ones(self.N)
        for k in range(m):
            for e in self.inc[0]:
                ub[self.xi(k, e)] = 2.0
        if self.symmetry_breaking:
            for k in range(m):
                for i in range(1, n + 1):
                    if k + 1 > i:          # vehicle label k+1 may only serve customers i >= k+1
                        ub[self.yi(k, i)] = 0.0
        self.lb, self.ub = lb, ub
        self.integrality = np.ones(self.N, dtype=int)

    def size_report(self) -> dict:
        n, m = self.n, self.m
        n_sec = m * (n * 2 ** (n - 1) - n)
        return {
            "variables_total": self.N,
            "x_vars": self.nx,
            "y_vars": self.ny,
            "eq_constraints (8),(8'),(10),(11)": self.A_eq.shape[0],
            "capacity_constraints (12)": self.A_ub.shape[0],
            "subtour_constraints (9) (implicit)": n_sec,
        }

    # ---- separation of (9) -------------------------------------------------
    def _cut(self, k: int, S: frozenset, h: int) -> Cut:
        idx, coef = [], []
        for t, (i, j) in enumerate(self.E):
            if (i in S) != (j in S):
                idx.append(self.xi(k, t)); coef.append(-1.0)
        idx.append(self.yi(k, h)); coef.append(2.0)
        return Cut(k, S, h, np.array(idx), np.array(coef))

    def _vehicle_matrix(self, z: np.ndarray, k: int) -> np.ndarray:
        W = np.zeros((self.n + 1, self.n + 1))
        xk = z[k * self.nE:(k + 1) * self.nE]
        for t in np.nonzero(xk > TOL)[0]:
            i, j = self.E[t]
            W[i, j] = W[j, i] = xk[t]
        return W

    def separate(self, z: np.ndarray, tol: float = 1e-6, max_cuts: int = 200) -> list[Cut]:
        """Find inequalities (9) violated by the (possibly fractional) point z,
        by inspecting the connected components of each vehicle's support graph.

        A component of vehicle k's support graph that does not contain the
        depot is a customer set S with x^k(delta(S)) = 0; if some h in S has
        y^k_h > 0, then x^k(delta(S)) = 0 < 2 y^k_h, so (9) is violated.

        EXACT at integral points (every integer subtour is disconnected from
        the depot), heuristic at fractional points (sets connected through a
        bottleneck of total flow < 2 are not detected). Missing cuts at
        fractional points only weakens the LP bound; it never makes the
        solver accept an infeasible or suboptimal solution as optimal.
        """
        cuts: list[Cut] = []
        seen = set()
        y = z[self.nx:].reshape(self.m, self.n + 1)
        for k in range(self.m):
            W = self._vehicle_matrix(z, k)
            ncomp, lab = connected_components(sp.csr_matrix(W > tol), directed=False)
            if ncomp <= 1:
                continue
            for comp in range(ncomp):
                if comp == lab[0]:          # the component containing the depot
                    continue
                S = frozenset(np.nonzero(lab == comp)[0].tolist())
                if len(S) < 2:
                    continue
                h = max(S, key=lambda v: y[k, v])   # any h in S maximising y^k_h
                if y[k, h] > tol and (k, S) not in seen:
                    seen.add((k, S)); cuts.append(self._cut(k, S, h))
                    if len(cuts) >= max_cuts:
                        return cuts
        return cuts

    # ---- solution helpers -------------------------------------------------
    def routes_to_vector(self, routes: list[list[int]]) -> np.ndarray:
        """Encode m routes (customer sequences, depot implicit) as (x, y).
        Routes are relabelled by smallest customer so symmetry breaking holds."""
        routes = sorted([r for r in routes], key=lambda r: min(r) if r else 10 ** 9)
        z = np.zeros(self.N)
        for k, r in enumerate(routes):
            z[self.yi(k, 0)] = 1
            if not r:
                continue
            path = [0] + list(r) + [0]
            for a, b in zip(path[:-1], path[1:]):
                z[self.xi(k, self.edge(a, b))] += 1
            for i in r:
                z[self.yi(k, i)] = 1
        return z

    def vector_to_routes(self, z: np.ndarray) -> list[list[int]]:
        """Decode an integral (x, y) into customer sequences, one per vehicle
        (a vehicle may, without (8'), contain several cycles through the depot;
        they are concatenated)."""
        routes = []
        for k in range(self.m):
            W = np.rint(self._vehicle_matrix(z, k)).astype(int)
            route = []
            while W[0].sum() > 0:
                prev, cur = 0, int(np.nonzero(W[0])[0][0])
                W[0, cur] -= 1; W[cur, 0] -= 1
                while cur != 0:
                    route.append(cur)
                    nxt = np.nonzero(W[cur])[0]
                    nxt = int(nxt[0])
                    W[cur, nxt] -= 1; W[nxt, cur] -= 1
                    prev, cur = cur, nxt
            routes.append(route)
        return routes

    def objective(self, z: np.ndarray) -> float:
        return float(self.c @ z)

    def verify(self, z: np.ndarray, exhaustive_sec: bool | None = None) -> dict:
        """Check every constraint (7)-(15) explicitly; returns the maximum
        violation per constraint family. (9) is checked by full enumeration of
        all subsets S when n <= 12; for larger n by component separation,
        which is exact at integral points (as verified on the enumerated
        cases), so it is a valid feasibility check for reported solutions."""
        n, m = self.n, self.m
        out = {}
        Az = self.A_eq @ z - self.b_eq
        for g, (a, b) in self.row_groups.items():
            out[g] = float(np.abs(Az[a:b]).max()) if b > a else 0.0
        out["(12)"] = float(max(0.0, (self.A_ub @ z - self.b_ub).max()))
        xmask = np.zeros(self.N, bool); xmask[:self.nx] = True
        depot_x = np.zeros(self.N, bool)
        for k in range(m):
            for e in self.inc[0]:
                depot_x[self.xi(k, e)] = True
        frac = np.abs(z - np.rint(z))
        out["(13)"] = float(max(frac[xmask & ~depot_x].max(),
                                np.clip(z[xmask & ~depot_x] - 1, 0, None).max(),
                                np.clip(-z[xmask], 0, None).max()))
        out["(14)"] = float(max(frac[depot_x].max(), np.clip(z[depot_x] - 2, 0, None).max()))
        yz = z[self.nx:]
        out["(15)"] = float(max(np.abs(yz - np.rint(yz)).max(), np.clip(yz - 1, 0, None).max(),
                                np.clip(-yz, 0, None).max()))
        if exhaustive_sec is None:
            exhaustive_sec = n <= 12
        y = z[self.nx:].reshape(m, n + 1)
        worst = 0.0
        if exhaustive_sec:
            Ws = [self._vehicle_matrix(z, k) for k in range(m)]
            cust = list(range(1, n + 1))
            count = 0
            for size in range(2, n + 1):
                for S in combinations(cust, size):
                    Sset = np.zeros(n + 1, bool); Sset[list(S)] = True
                    for k in range(m):
                        cut = Ws[k][Sset][:, ~Sset].sum()
                        need = 2 * y[k, list(S)].max()
                        worst = max(worst, need - cut)
                        count += 1
            out["(9) checked"] = count
        else:
            worst = 0.0 if not self.separate(z, tol=1e-9) else 1.0
            out["(9) checked"] = "component separation (exact at integral points)"
        out["(9)"] = float(max(0.0, worst))
        out["feasible"] = all(v <= 1e-6 for kk, v in out.items() if kk.startswith("(") and kk != "(9) checked")
        return out
