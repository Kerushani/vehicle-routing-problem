from __future__ import annotations

import itertools

from .instance import tour_length


def brute_force(d) -> tuple[int, list]:
    n = len(d)
    best, best_tour = None, None
    for perm in itertools.permutations(range(1, n)):
        tour = [0, *perm]
        L = tour_length(tour, d)
        if best is None or L < best:
            best, best_tour = L, tour
    return best, best_tour


def held_karp(d) -> int:
    n = len(d)
    INF = float("inf")
    cost = [[INF] * n for _ in range(1 << n)]
    cost[1][0] = 0
    for S in range(1, 1 << n):
        if not S & 1:
            continue
        for j in range(n):
            cj = cost[S][j]
            if cj == INF:
                continue
            for k in range(1, n):
                if not S & (1 << k):
                    T = S | (1 << k)
                    v = cj + d[j][k]
                    if v < cost[T][k]:
                        cost[T][k] = v
    full = (1 << n) - 1
    return int(min(cost[full][j] + d[j][0] for j in range(1, n)))
