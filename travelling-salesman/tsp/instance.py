"""TSP instances: n cities with integer (rounded Euclidean) distances."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Instance:
    name: str
    coords: np.ndarray  # (n, 2); city 0 is the start/finish city

    def __post_init__(self):
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        # TSPLIB convention: round to the nearest integer, so every tour length is an integer.
        self.d = np.rint(np.sqrt((diff ** 2).sum(-1))).astype(int)

    @property
    def n(self) -> int:
        return len(self.coords)


def generate_random(n: int, seed: int = 0, grid: int = 100) -> Instance:
    """n cities placed uniformly at random on a grid x grid square."""
    rng = np.random.default_rng(seed)
    return Instance(f"rand-n{n}-s{seed}", rng.integers(0, grid + 1, size=(n, 2)).astype(float))


def tour_length(tour, d) -> int:
    """Length of a closed tour given as a list of cities, e.g. [0, 3, 1, 2]."""
    return int(sum(d[tour[k], tour[(k + 1) % len(tour)]] for k in range(len(tour))))
