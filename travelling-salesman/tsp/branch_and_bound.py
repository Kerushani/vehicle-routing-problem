"""LP-based branch and bound for the MTZ formulation.

At every node of the search tree:
  1. Solve the LP relaxation (x_ij allowed anywhere in [0, 1]) with the simplex method,
     using the x bounds that this node has fixed.
  2. Prune if the LP is infeasible, or if its bound cannot beat the best tour found so far.
  3. If every x_ij is 0 or 1, the LP solution is a tour: record it if it is the best so far.
  4. Otherwise pick a fractional x_ij and create two children: x_ij = 0 and x_ij = 1.
When no nodes are left, the best tour found is the global optimum.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from .model import MTZModel

INT_TOL = 1e-6


@dataclass
class BBResult:
    status: str            # "optimal", or "time_limit" / "node_limit" (then gap > 0 is possible)
    tour: list | None
    cost: float            # best tour length found (upper bound)
    lower_bound: float     # proven lower bound on the optimal length
    nodes: int             # nodes taken off the list and processed
    lp_solves: int
    root_bound: float      # LP relaxation value at the root
    time: float
    history: list = field(default_factory=list)  # (nodes, lower_bound, upper_bound, seconds)

    @property
    def gap(self) -> float:
        return (self.cost - self.lower_bound) / self.cost if self.tour else math.inf


def solve_lp(model: MTZModel, x_lb: np.ndarray, x_ub: np.ndarray):
    """LP relaxation at one node. Returns (objective, z), or (None, None) if infeasible."""
    bounds = list(zip(x_lb, x_ub)) + model.u_bounds
    res = linprog(model.c, A_ub=model.A_ub, b_ub=model.b_ub, A_eq=model.A_eq, b_eq=model.b_eq,
                  bounds=bounds, method="highs-ds")   # dual simplex
    if res.status != 0:
        return None, None
    return res.fun, res.x


def pick_branch_variable(x: np.ndarray, x_lb: np.ndarray, x_ub: np.ndarray, rule: str) -> int | None:
    """Index of the x variable to branch on, or None if x is already integral."""
    frac = np.minimum(x - np.floor(x), np.ceil(x) - x)
    free = (frac > INT_TOL) & (x_lb < x_ub)
    if not free.any():
        return None
    if rule == "most_fractional":       # closest to 0.5: the LP is least sure about it
        return int(np.argmax(np.where(free, frac, -1)))
    if rule == "first":                 # first fractional index: the naive textbook rule
        return int(np.argmax(free))
    raise ValueError(rule)


def branch_and_bound(model: MTZModel, search: str = "best", branching: str = "most_fractional",
                     time_limit: float = 300.0, node_limit: int | None = None,
                     verbose: bool = False) -> BBResult:
    """search: 'best' = always expand the open node with the smallest bound (best-first),
               'depth' = always expand the most recently created node (depth-first)."""
    t0 = time.perf_counter()
    nx = model.nx
    counter = itertools.count()          # tie-breaker so the heap never compares arrays

    best_cost, best_z = math.inf, None
    nodes = lp_solves = 0
    history = []

    # An open node is (key, tiebreak, parent_bound, x_lb, x_ub).
    # Best-first: key = parent's LP bound. Depth-first: key = -depth (deepest first).
    open_nodes = [(0.0, next(counter), -math.inf, np.zeros(nx), np.ones(nx), 0)]
    root_bound = None
    status = "optimal"

    def global_lower_bound(current: float) -> float:
        rest = min((nd[2] for nd in open_nodes), default=math.inf)
        lb = min(current, rest, best_cost)
        return math.ceil(lb - 1e-6) if math.isfinite(lb) else lb   # tour lengths are integers

    while open_nodes:
        if time.perf_counter() - t0 > time_limit:
            status = "time_limit"
            break
        if node_limit is not None and nodes >= node_limit:
            status = "node_limit"
            break

        _, _, parent_bound, x_lb, x_ub, depth = heapq.heappop(open_nodes)
        # The parent's bound is also a valid bound for this child (a child is more constrained).
        if parent_bound > -math.inf and math.ceil(parent_bound - 1e-6) >= best_cost:
            continue                                          # pruned by bound without an LP

        nodes += 1
        bound, z = solve_lp(model, x_lb, x_ub)
        lp_solves += 1
        if root_bound is None:
            root_bound = bound if bound is not None else math.inf

        if bound is None:                                     # (a) infeasible: prune
            pass
        elif math.ceil(bound - 1e-6) >= best_cost:            # (b) cannot beat incumbent: prune
            pass
        else:
            x = z[:nx]
            j = pick_branch_variable(x, x_lb, x_ub, branching)
            if j is None:                                     # (c) integral: a new best tour
                best_cost, best_z = round(bound), np.round(z, 6)
                if verbose:
                    print(f"  node {nodes}: new best tour {best_cost}")
            else:                                             # (d) branch on x_j
                for val in (1, 0):
                    lb, ub = x_lb.copy(), x_ub.copy()
                    lb[j] = ub[j] = val
                    key = bound if search == "best" else -(depth + 1)
                    heapq.heappush(open_nodes, (key, next(counter), bound, lb, ub, depth + 1))

        cur = bound if (bound is not None and bound < best_cost) else math.inf
        history.append((nodes, global_lower_bound(cur), best_cost, time.perf_counter() - t0))
        if verbose and nodes % 500 == 0:
            print(f"  nodes={nodes} open={len(open_nodes)} LB={history[-1][1]} UB={best_cost}")

    lower = best_cost if status == "optimal" else global_lower_bound(math.inf)
    tour = model.tour_from_x(best_z) if best_z is not None else None
    if status == "optimal" and tour is None:
        status = "infeasible"
    return BBResult(status, tour, best_cost, lower, nodes, lp_solves, root_bound,
                    time.perf_counter() - t0, history)
