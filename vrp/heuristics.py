"""Heuristics for the CVRP with exactly m non-empty routes.

* clarke_wright      - classic savings construction (initial upper bound).
* local_search       - steepest-descent analogue on a discrete neighbourhood
                       (relocate / swap / 2-opt / 2-opt*); converges to a LOCAL
                       optimum that depends on the initial guess.
* penalty_sa         - simulated annealing on the exterior-penalty function
                           P(s; r) = cost(s) + r * sum_k max(0, load_k - Q)^2
                       (quadratic loss, Lecture 17). As in SUMT, r is increased
                       geometrically between outer iterations, and each
                       outer iteration is warm-started from the previous one.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .instance import Instance

Routes = list[list[int]]


def route_cost(r: list[int], d: np.ndarray) -> int:
    if not r:
        return 0
    c = d[0, r[0]] + d[r[-1], 0]
    for a, b in zip(r[:-1], r[1:]):
        c += d[a, b]
    return int(c)


def total_cost(routes: Routes, d: np.ndarray) -> int:
    return sum(route_cost(r, d) for r in routes)


def loads(routes: Routes, q: np.ndarray) -> list[int]:
    return [int(q[r].sum()) if r else 0 for r in routes]


def violation(routes: Routes, inst: Instance) -> int:
    return sum(max(0, l - inst.Q) for l in loads(routes, inst.demand))


def is_feasible(routes: Routes, inst: Instance) -> bool:
    cust = sorted(c for r in routes for c in r)
    return (len(routes) == inst.m and all(len(r) > 0 for r in routes)
            and cust == list(range(1, inst.n + 1)) and violation(routes, inst) == 0)


# ---------------------------------------------------------------- construction
def clarke_wright(inst: Instance) -> Routes | None:
    """Parallel savings algorithm, merging until exactly m routes remain.
    Returns None if capacity prevents reaching m routes."""
    n, d, q, Q = inst.n, inst.d, inst.demand, inst.Q
    routes = {i: [i] for i in range(1, n + 1)}
    owner = {i: i for i in range(1, n + 1)}
    load = {i: int(q[i]) for i in range(1, n + 1)}
    savings = sorted(((d[0, i] + d[0, j] - d[i, j], i, j)
                      for i in range(1, n + 1) for j in range(i + 1, n + 1)), reverse=True)
    for s, i, j in savings:
        if len(routes) <= inst.m:
            break
        ri, rj = owner[i], owner[j]
        if ri == rj or load[ri] + load[rj] > Q:
            continue
        A, B = routes[ri], routes[rj]
        # i and j must be route endpoints; orient so A ends with i and B starts with j
        if A[-1] != i:
            if A[0] == i:
                A = A[::-1]
            else:
                continue
        if B[0] != j:
            if B[-1] == j:
                B = B[::-1]
            else:
                continue
        merged = A + B
        routes[ri] = merged
        load[ri] += load[rj]
        del routes[rj], load[rj]
        for c in B:
            owner[c] = ri
    if len(routes) != inst.m:
        return None
    return [list(r) for r in routes.values()]


def random_solution(inst: Instance, rng: np.random.Generator) -> Routes:
    """Random giant tour cut into m non-empty pieces (capacity NOT enforced)."""
    perm = list(rng.permutation(np.arange(1, inst.n + 1)))
    cuts = sorted(rng.choice(np.arange(1, inst.n), size=inst.m - 1, replace=False).tolist())
    return [perm[a:b] for a, b in zip([0] + cuts, cuts + [inst.n])]


# ---------------------------------------------------------------- local search
def _penalized(routes: Routes, inst: Instance, r: float) -> float:
    pen = sum(max(0, l - inst.Q) ** 2 for l in loads(routes, inst.demand))
    return total_cost(routes, inst.d) + r * pen


def _neighbours(routes: Routes, rng: np.random.Generator):
    """Yield (description, new_routes) for every neighbour, in random order.
    Moves keep every route non-empty (exactly m routes, constraint (8'))."""
    m = len(routes)
    moves = []
    for a in range(m):
        for i in range(len(routes[a])):
            for b in range(m):
                if a == b and len(routes[a]) < 3:
                    continue
                if a != b and len(routes[a]) == 1:
                    continue
                for j in range(len(routes[b]) + (0 if a == b else 1)):
                    moves.append(("relocate", a, i, b, j))
            for b in range(a + 1, m):
                for j in range(len(routes[b])):
                    moves.append(("swap", a, i, b, j))
            for j in range(i + 2, len(routes[a]) + 1):
                moves.append(("2opt", a, i, a, j))
        for b in range(a + 1, m):
            for i in range(1, len(routes[a])):
                for j in range(1, len(routes[b])):
                    moves.append(("2opt*", a, i, b, j))
    rng.shuffle(moves)
    for mv in moves:
        yield mv, apply_move(routes, mv)


def apply_move(routes: Routes, mv) -> Routes:
    kind, a, i, b, j = mv
    R = [list(r) for r in routes]
    if kind == "relocate":
        c = R[a].pop(i)
        R[b].insert(j, c)
    elif kind == "swap":
        R[a][i], R[b][j] = R[b][j], R[a][i]
    elif kind == "2opt":
        R[a][i:j] = R[a][i:j][::-1]
    elif kind == "2opt*":
        R[a], R[b] = R[a][:i] + R[b][j:], R[b][:j] + R[a][i:]
    return R


def local_search(routes: Routes, inst: Instance, r: float = 1e6,
                 rng: np.random.Generator | None = None, max_iter: int = 10_000):
    """First-improvement descent on P(s; r). Returns (routes, n_iterations)."""
    rng = rng or np.random.default_rng()
    cur, fcur = routes, _penalized(routes, inst, r)
    for it in range(max_iter):
        for _, nb in _neighbours(cur, rng):
            f = _penalized(nb, inst, r)
            if f < fcur - 1e-9:
                cur, fcur = nb, f
                break
        else:
            return cur, it
    return cur, max_iter


# ---------------------------------------------------------- simulated annealing
@dataclass
class SAResult:
    routes: Routes | None
    cost: float
    time: float
    history: list = field(default_factory=list)   # (iter, r, T, penalized, cost, violation, best_feasible)


def _random_move(routes: Routes, rng: np.random.Generator):
    m = len(routes)
    while True:
        kind = rng.choice(["relocate", "swap", "2opt", "2opt*"], p=[0.4, 0.2, 0.25, 0.15])
        a = int(rng.integers(m)); b = int(rng.integers(m))
        La, Lb = len(routes[a]), len(routes[b])
        if kind == "relocate":
            if (a == b and La < 2) or (a != b and La == 1):
                continue
            i = int(rng.integers(La)); j = int(rng.integers(Lb + (0 if a == b else 1)))
            return (kind, a, i, b, j)
        if kind == "swap":
            if a == b:
                continue
            return (kind, a, int(rng.integers(La)), b, int(rng.integers(Lb)))
        if kind == "2opt":
            if La < 2:
                continue
            i, j = sorted(rng.choice(La + 1, size=2, replace=False).tolist())
            if j - i < 2:
                continue
            return (kind, a, i, a, j)
        if kind == "2opt*":
            if a == b or La < 2 or Lb < 2:
                continue
            return (kind, min(a, b), int(rng.integers(1, len(routes[min(a, b)]))),
                    max(a, b), int(rng.integers(1, len(routes[max(a, b)]))))


def penalty_sa(inst: Instance, seed: int = 0, init: Routes | None = None,
               r0: float = 1.0, growth: float = 10.0, outer: int = 5,
               iters_per_outer: int = 20_000, T0: float | None = None, Tend: float = 0.5,
               record_every: int = 200) -> SAResult:
    """Simulated annealing on the exterior quadratic-penalty function (SUMT)."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    cur = init if init is not None else random_solution(inst, rng)
    if T0 is None:
        T0 = float(np.mean(inst.d[0, 1:])) * 0.5
    best, best_cost = None, math.inf
    if is_feasible(cur, inst):
        best, best_cost = [list(x) for x in cur], total_cost(cur, inst.d)
    hist = []
    r = r0
    it_global = 0
    for o in range(outer):
        fcur = _penalized(cur, inst, r)
        for it in range(iters_per_outer):
            T = T0 * (Tend / T0) ** (it / max(1, iters_per_outer - 1))
            nb = apply_move(cur, _random_move(cur, rng))
            f = _penalized(nb, inst, r)
            if f <= fcur or rng.random() < math.exp(-(f - fcur) / T):
                cur, fcur = nb, f
                if violation(cur, inst) == 0:
                    c = total_cost(cur, inst.d)
                    if c < best_cost:
                        best, best_cost = [list(x) for x in cur], c
            if it_global % record_every == 0:
                hist.append((it_global, r, T, fcur, total_cost(cur, inst.d), violation(cur, inst), best_cost))
            it_global += 1
        # polish the outer-iteration result with descent before increasing r
        cur, _ = local_search(cur, inst, r=r, rng=rng)
        if violation(cur, inst) == 0 and total_cost(cur, inst.d) < best_cost:
            best, best_cost = [list(x) for x in cur], total_cost(cur, inst.d)
        r *= growth
    return SAResult(best, best_cost, time.perf_counter() - t0, hist)
