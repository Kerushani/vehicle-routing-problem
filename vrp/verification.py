"""Independent check of the exact solver.

brute_force - exhaustive dynamic programming: Held-Karp TSP for every
              capacity-feasible customer subset, then an optimal partition
              of Vc into exactly m such subsets. Completely independent of
              the branch-and-cut machinery, so agreement between the two
              certifies the global optimum. Exponential (usable to n ~ 14).

Every reported branch-and-cut solution is additionally checked against each
constraint family (8)-(15) via `ThreeIndexCVRP.verify()`.
"""
from __future__ import annotations

import math


def brute_force(inst):
    n, m, d, q, Q = inst.n, inst.m, inst.d, inst.demand, inst.Q
    full = 1 << n
    # demand of each subset
    dem = [0] * full
    for S in range(1, full):
        low = S & -S
        dem[S] = dem[S ^ low] + q[low.bit_length()]
    INF = 10 ** 9
    # Held-Karp: H[S][j] = shortest path depot -> visits S -> ends at customer j (j in S)
    H = [[INF] * n for _ in range(full)]
    for j in range(n):
        H[1 << j][j] = d[0, j + 1]
    for S in range(1, full):
        if dem[S] > Q:
            continue
        for j in range(n):
            if not (S >> j) & 1 or H[S][j] >= INF:
                continue
            base = H[S][j]
            for k in range(n):
                if (S >> k) & 1:
                    continue
                T = S | (1 << k)
                if dem[T] > Q:
                    continue
                v = base + d[j + 1, k + 1]
                if v < H[T][k]:
                    H[T][k] = v
    tsp = [INF] * full
    for S in range(1, full):
        if dem[S] <= Q:
            tsp[S] = min(H[S][j] + d[j + 1, 0] for j in range(n) if (S >> j) & 1)
    # partition DP: F[t][S] = best cost covering S with exactly t routes
    F = [[INF] * full for _ in range(m + 1)]
    F[0][0] = 0
    for t in range(1, m + 1):
        for S in range(1, full):
            low = S & -S
            rest = S ^ low
            T = rest
            best = INF
            while True:          # enumerate subsets of rest; route contains lowest customer
                R = T | low
                if tsp[R] < INF and F[t - 1][S ^ R] < INF:
                    best = min(best, tsp[R] + F[t - 1][S ^ R])
                if T == 0:
                    break
                T = (T - 1) & rest
            F[t][S] = best
    opt = int(F[m][full - 1])
    return opt if opt < INF else math.inf
