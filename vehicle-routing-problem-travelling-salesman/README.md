Vehicle Routing Problem - Travelling Salesman Implementation

Exact TSP solver: LP-based branch and bound on the proposal's formulation (assignment
constraints + Miller-Tucker-Zemlin subtour elimination).

Initial Setup:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Useful commands:

```bash
# solve one random instance
.venv/bin/python -m tsp.solve --n 10 --seed 0 --plot tour.png
# depth-first instead of best-first
.venv/bin/python -m tsp.solve --n 10 --search depth
# all results + figures (~10-20 min)
.venv/bin/python -m experiments.run_all   
```

| | Expression | Code |
|---|---|---|
| Objective | min Z = Σ_i Σ_{j≠i} d_ij x_ij | `MTZModel.c` |
| Leave each city once | Σ_{j≠i} x_ij = 1, ∀ i | `A_eq` rows 0..n-1 |
| Enter each city once | Σ_{i≠j} x_ij = 1, ∀ j | `A_eq` rows n..2n-1 |
| MTZ (no subtours) | u_i − u_j + n x_ij ≤ n − 1, ∀ i ≠ j, i, j ≠ start city | `A_ub` |
| Domains | x_ij ∈ {0,1}, 1 ≤ u_i ≤ n − 1 | node bounds / `u_bounds` |

The MTZ constraint must leave out the start city. Applied to every pair, it forbids every cycle, including the full tour, and the problem has no solution (see `tsp/model.py`).