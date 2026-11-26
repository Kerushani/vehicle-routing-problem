"""Independent checks of the exact solver.

* brute_force     - exhaustive dynamic programming: Held-Karp TSP for every
                    capacity-feasible customer subset, then an optimal partition
                    of Vc into exactly m such subsets. Exponential (n <= ~11).
* milp_lazy       - the same formulation (7)-(15) solved with SciPy's MILP
                    solver (HiGHS branch-and-bound), adding violated (9) only
                    when an integer solution contains a subtour (row generation).
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import LinearConstraint, Bounds, milp
import scipy.sparse as sp

from .instance import Instance
from .model import ThreeIndexCVRP


def brute_force(inst: Instance):
    n, m, d, q, Q = inst.n, inst.m, inst.d, inst.demand, inst.Q
    full = 1 << n
    # demand of each subset
    dem = np.zeros(full, dtype=int)
    for S in range(1, full):
        low = S & -S
        dem[S] = dem[S ^ low] + q[low.bit_length()]
    INF = 10 ** 9
    # Held-Karp: H[S][j] = shortest path depot -> visits S -> ends at customer j (j in S)
    H = np.full((full, n), INF, dtype=np.int64)
    for j in range(n):
        H[1 << j, j] = d[0, j + 1]
    for S in range(1, full):
        if dem[S] > Q:
            continue
        for j in range(n):
            if not (S >> j) & 1 or H[S, j] >= INF:
                continue
            base = H[S, j]
            for k in range(n):
                if (S >> k) & 1:
                    continue
                T = S | (1 << k)
                if dem[T] > Q:
                    continue
                v = base + d[j + 1, k + 1]
                if v < H[T, k]:
                    H[T, k] = v
    tsp = np.full(full, INF, dtype=np.int64)
    for S in range(1, full):
        if dem[S] <= Q:
            tsp[S] = min(H[S, j] + d[j + 1, 0] for j in range(n) if (S >> j) & 1)
    # partition DP: F[t][S] = best cost covering S with exactly t routes
    F = [np.full(full, INF, dtype=np.int64) for _ in range(m + 1)]
    choice = [dict() for _ in range(m + 1)]
    F[0][0] = 0
    for t in range(1, m + 1):
        for S in range(1, full):
            low = S & -S
            rest = S ^ low
            T = rest
            best, arg = INF, None
            while True:          # enumerate subsets of rest; route contains lowest customer
                R = T | low
                if tsp[R] < INF and F[t - 1][S ^ R] < INF:
                    v = tsp[R] + F[t - 1][S ^ R]
                    if v < best:
                        best, arg = v, R
                if T == 0:
                    break
                T = (T - 1) & rest
            F[t][S] = best
            choice[t][S] = arg
    opt = int(F[m][full - 1])
    return opt if opt < INF else math.inf


def milp_lazy(model: ThreeIndexCVRP, time_limit: float = 600.0, max_rounds: int = 200):
    """Row generation on the MILP: solve, find subtours, add (9), repeat."""
    t0 = time.perf_counter()
    A_ub, b_ub = model.A_ub, model.b_ub
    rounds = 0
    while rounds < max_rounds:
        rounds += 1
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 0:
            return None, "time_limit", rounds, time.perf_counter() - t0
        cons = [LinearConstraint(model.A_eq, model.b_eq, model.b_eq),
                LinearConstraint(A_ub, -np.inf, b_ub)]
        res = milp(model.c, constraints=cons, integrality=model.integrality,
                   bounds=Bounds(model.lb, model.ub), options={"time_limit": rem})
        if res.x is None:
            return None, res.message, rounds, time.perf_counter() - t0
        z = np.rint(res.x)
        cuts = model.separate(z, tol=1e-9)
        if not cuts:
            return float(model.c @ z), "optimal", rounds, time.perf_counter() - t0
        rows = []
        for c in cuts:
            r = np.zeros(model.N); r[c.idx] = c.coef; rows.append(r)
        A_ub = sp.vstack([A_ub, sp.csr_matrix(np.array(rows))], format="csr")
        b_ub = np.concatenate([b_ub, np.zeros(len(rows))])
    return None, "max_rounds", rounds, time.perf_counter() - t0
