"""
    minimize   Z = sum_{i in N} sum_{j in N, j != i} d_ij x_ij                      (objective)
    subject to sum_{j != i} x_ij = 1                    for every city i            (leave once)
               sum_{j != i} x_ji = 1                    for every city j            (enter once)
               u_i - u_j + |N| x_ij <= |N| - 1          for i != j, i, j != start   (MTZ)
               1 <= u_i <= |N| - 1                      for i != start
               x_ij in {0, 1}

Design variables, stacked in one vector z = [x, u]:
  x_ij  one entry per ordered pair (i, j), i != j: 1 if the tour goes straight from i to j
  u_i   one entry per city except the start: its position in the tour (1st, 2nd, ...)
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
        self.nx = len(self.arcs)     
        self.nu = n - 1          
        self.N = self.nx + self.nu

        self.c = np.concatenate([[d[i, j] for i, j in self.arcs], np.zeros(self.nu)])

        A_eq = lil_matrix((2 * n, self.N))
        for k, (i, j) in enumerate(self.arcs):
            A_eq[i, k] = 1     
            A_eq[n + j, k] = 1  
        self.A_eq, self.b_eq = A_eq.tocsr(), np.ones(2 * n)

        rows = [(i, j) for i in range(1, n) for j in range(1, n) if i != j]
        A_ub = lil_matrix((len(rows), self.N))
        for r, (i, j) in enumerate(rows):
            A_ub[r, self.ui(i)] = 1
            A_ub[r, self.ui(j)] = -1
            A_ub[r, self.arc_index[(i, j)]] = n
        self.A_ub, self.b_ub = A_ub.tocsr(), np.full(len(rows), n - 1.0)

        self.u_bounds = [(1, n - 1)] * self.nu

    def ui(self, i: int) -> int:
        return self.nx + i - 1

    def x_of(self, z) -> np.ndarray:
        X = np.zeros((self.n, self.n))
        for k, (i, j) in enumerate(self.arcs):
            X[i, j] = z[k]
        return X

    def tour_from_x(self, z):
        X = self.x_of(z)
        tour, cur = [0], 0
        for _ in range(self.n - 1):
            cur = int(np.argmax(X[cur]))
            if cur == 0:
                break
            tour.append(cur)
        return tour

    def tour_to_z(self, tour) -> np.ndarray:
        z = np.zeros(self.N)
        for k in range(self.n):
            a, b = tour[k], tour[(k + 1) % self.n]
            z[self.arc_index[(a, b)]] = 1
        for pos, city in enumerate(tour):
            if city != 0:
                z[self.ui(city)] = pos
        return z

    def check(self, z, tol: float = 1e-6) -> dict:
        x = z[: self.nx]
        return {
            "degree": float(np.abs(self.A_eq @ z - self.b_eq).max()),
            "MTZ": float(max(0.0, (self.A_ub @ z - self.b_ub).max())) if self.n > 2 else 0.0,
            "binary": float(np.minimum(x, 1 - x).clip(0).max()),
            "one_tour": len(self.tour_from_x(z)) == self.n,
        }
