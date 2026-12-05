"""The proposal's formulation (directed TSP with Miller-Tucker-Zemlin subtour elimination).

    minimize   Z = sum_{i in N} sum_{j in N, j != i} d_ij x_ij                      (objective)
    subject to sum_{j != i} x_ij = 1                    for every city i            (leave once)
               sum_{j != i} x_ji = 1                    for every city j            (enter once)
               u_i - u_j + |N| x_ij <= |N| - 1          for i != j, i, j != start   (MTZ)
               1 <= u_i <= |N| - 1                      for i != start
               x_ij in {0, 1}

Design variables, stacked in one vector z = [x, u]:
  x_ij  one entry per ordered pair (i, j), i != j: 1 if the tour goes straight from i to j
  u_i   one entry per city except the start: its position in the tour (1st, 2nd, ...)

Why MTZ skips the start city (city 0): summing the MTZ inequality around any cycle cancels the u
terms and leaves |N| * (cycle length) <= (|N| - 1) * (cycle length), which is false. So MTZ
forbids *every* cycle it is applied to. Leaving city 0 out means it forbids only the cycles that
miss city 0 (the subtours) and still allows the full tour, which passes through city 0.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import lil_matrix


class MTZModel:
    def __init__(self, d: np.ndarray):
        d = np.asarray(d)
        n = len(d)
        self.n, self.d = n, d
        self.arcs = [(i, j) for i in range(n) for j in range(n) if i != j]
        self.arc_index = {a: k for k, a in enumerate(self.arcs)}
        self.nx = len(self.arcs)            # number of x variables = n(n-1)
        self.nu = n - 1                     # number of u variables
        self.N = self.nx + self.nu

        # objective coefficients: d_ij for x_ij, 0 for u_i
        self.c = np.concatenate([[d[i, j] for i, j in self.arcs], np.zeros(self.nu)])

        # equality constraints: n "leave once" rows, then n "enter once" rows
        A_eq = lil_matrix((2 * n, self.N))
        for k, (i, j) in enumerate(self.arcs):
            A_eq[i, k] = 1          # x_ij leaves i
            A_eq[n + j, k] = 1      # x_ij enters j
        self.A_eq, self.b_eq = A_eq.tocsr(), np.ones(2 * n)

        # MTZ inequalities, one per ordered pair of non-start cities
        rows = [(i, j) for i in range(1, n) for j in range(1, n) if i != j]
        A_ub = lil_matrix((len(rows), self.N))
        for r, (i, j) in enumerate(rows):
            A_ub[r, self.ui(i)] = 1
            A_ub[r, self.ui(j)] = -1
            A_ub[r, self.arc_index[(i, j)]] = n
        self.A_ub, self.b_ub = A_ub.tocsr(), np.full(len(rows), n - 1.0)

        # u bounds; x bounds are given per branch-and-bound node
        self.u_bounds = [(1, n - 1)] * self.nu

    def ui(self, i: int) -> int:
        """Position of u_i in z (i = 1..n-1)."""
        return self.nx + i - 1

    def x_of(self, z) -> np.ndarray:
        """x as an n-by-n matrix (diagonal is 0), easier to read than the flat vector."""
        X = np.zeros((self.n, self.n))
        for k, (i, j) in enumerate(self.arcs):
            X[i, j] = z[k]
        return X

    def tour_from_x(self, z):
        """Follow the arcs with x_ij = 1 starting from city 0. Returns the city order."""
        X = self.x_of(z)
        tour, cur = [0], 0
        for _ in range(self.n - 1):
            cur = int(np.argmax(X[cur]))
            if cur == 0:
                break
            tour.append(cur)
        return tour

    def tour_to_z(self, tour) -> np.ndarray:
        """Encode a tour as a feasible z (u_i = position of city i)."""
        z = np.zeros(self.N)
        for k in range(self.n):
            a, b = tour[k], tour[(k + 1) % self.n]
            z[self.arc_index[(a, b)]] = 1
        for pos, city in enumerate(tour):
            if city != 0:
                z[self.ui(city)] = pos
        return z

    def check(self, z, tol: float = 1e-6) -> dict:
        """Largest violation of each constraint family (0 means satisfied)."""
        x = z[: self.nx]
        return {
            "degree": float(np.abs(self.A_eq @ z - self.b_eq).max()),
            "MTZ": float(max(0.0, (self.A_ub @ z - self.b_ub).max())) if self.n > 2 else 0.0,
            "binary": float(np.minimum(x, 1 - x).clip(0).max()),
            "one_tour": len(self.tour_from_x(z)) == self.n,
        }
