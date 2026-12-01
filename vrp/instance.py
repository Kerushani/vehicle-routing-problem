"""CVRP instance data: generation and basic helpers.

Notation follows Baldacci, Toth & Vigo (2010), Sect. 2:
    V  = {0, ..., n}   vertex set, 0 is the depot
    Vc = {1, ..., n}   customers
    d_ij               edge cost (symmetric)
    q_i                customer demand (q_0 = 0)
    m                  number of identical vehicles, capacity Q
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Instance:
    name: str
    coords: np.ndarray          # (n+1, 2), row 0 = depot
    demand: np.ndarray          # (n+1,), demand[0] = 0
    Q: int                      # vehicle capacity
    m: int                      # number of vehicles
    d: np.ndarray = field(init=False)  # (n+1, n+1) integer cost matrix

    def __post_init__(self):
        self.coords = np.asarray(self.coords, dtype=float)
        self.demand = np.asarray(self.demand, dtype=int)
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        # TSPLIB / CVRPLIB EUC_2D convention: nearest-integer Euclidean distance.
        # Integer costs let branch-and-bound prune with ceil(LP bound).
        self.d = np.rint(np.sqrt((diff ** 2).sum(-1))).astype(int)
        if self.demand[0] != 0:
            raise ValueError("depot demand must be 0")
        if self.demand[1:].max() > self.Q:
            raise ValueError("some customer demand exceeds Q")
        if self.m > self.n:
            raise ValueError("m must not exceed n (each vehicle performs one non-empty route)")

    @property
    def n(self) -> int:
        return len(self.coords) - 1

    @property
    def total_demand(self) -> int:
        return int(self.demand.sum())

    def summary(self) -> str:
        return (f"{self.name}: n={self.n} customers, m={self.m} vehicles, Q={self.Q}, "
                f"q(Vc)={self.total_demand}, tightness={self.total_demand / (self.m * self.Q):.2f}")


def _first_fit_decreasing_bins(demand: np.ndarray, Q: int) -> int:
    bins: list[int] = []
    for q in sorted(demand, reverse=True):
        for b in range(len(bins)):
            if bins[b] + q <= Q:
                bins[b] += q
                break
        else:
            bins.append(int(q))
    return len(bins)


def generate_random(n: int, m: int, seed: int = 0, tightness: float = 0.85,
                    demand_range=(1, 10), grid: float = 100.0, depot: str = "center") -> Instance:
    """Random Euclidean CVRP instance (Augerat-style).

    Capacity is set so that q(Vc) / (m Q) is approximately `tightness`; the
    instance is regenerated until first-fit-decreasing packs the demands into
    m bins, which guarantees that a feasible solution with m routes exists.
    """
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        cust = rng.uniform(0, grid, size=(n, 2))
        dep = np.array([[grid / 2, grid / 2]]) if depot == "center" else rng.uniform(0, grid, size=(1, 2))
        q = rng.integers(demand_range[0], demand_range[1] + 1, size=n)
        Q = int(np.ceil(q.sum() / (m * tightness)))
        Q = max(Q, int(q.max()))
        if _first_fit_decreasing_bins(q, Q) <= m:
            coords = np.vstack([dep, cust])
            demand = np.concatenate([[0], q])
            return Instance(f"rand-n{n}-m{m}-s{seed}", coords, demand, Q, m)
    raise RuntimeError("could not generate a feasible instance")
