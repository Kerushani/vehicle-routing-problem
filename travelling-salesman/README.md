# Travelling salesman implementation

Exact TSP solver: **LP-based branch and bound** on the proposal's formulation (assignment
constraints + Miller-Tucker-Zemlin subtour elimination).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```bash
.venv/bin/python -m tsp.solve --n 10 --seed 0 --plot tour.png   # solve one random instance
.venv/bin/python -m tsp.solve --n 10 --search depth              # depth-first instead of best-first
.venv/bin/python -m experiments.run_all                          # all results + figures (~10-20 min)
.venv/bin/python -m unittest discover tests                      # checks vs brute force / Held-Karp
```

## Formulation (from the proposal)

| | Expression | Code |
|---|---|---|
| Objective | min Z = Σ_i Σ_{j≠i} d_ij x_ij | `MTZModel.c` |
| Leave each city once | Σ_{j≠i} x_ij = 1, ∀ i | `A_eq` rows 0..n-1 |
| Enter each city once | Σ_{i≠j} x_ij = 1, ∀ j | `A_eq` rows n..2n-1 |
| MTZ (no subtours) | u_i − u_j + n x_ij ≤ n − 1, ∀ i ≠ j, **i, j ≠ start city** | `A_ub` |
| Domains | x_ij ∈ {0,1}, 1 ≤ u_i ≤ n − 1 | node bounds / `u_bounds` |

The MTZ constraint must leave out the start city. Applied to *every* pair, it forbids every
cycle, including the full tour, and the problem has no solution (see `tsp/model.py`).

## Algorithm

At each node: solve the LP relaxation (simplex, HiGHS via `scipy.optimize.linprog`), then
prune (infeasible, or bound ≥ best tour) → accept (integral = new best tour) → or branch on the most
fractional x_ij (x_ij = 0 child and x_ij = 1 child). Best-first node selection by default.
No heuristics: the first upper bound comes from the search tree itself.

## Layout

```
tsp/instance.py          random instances, tour length
tsp/model.py             the formulation as matrices
tsp/branch_and_bound.py  the solver
tsp/verification.py      brute force and Held-Karp DP (independent checks)
tsp/plotting.py          figures
tsp/solve.py             command line
experiments/run_all.py   results/ and results/figures/
tests/                   unit tests
```
