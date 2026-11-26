# Capacitated Vehicle Routing Problem: three-index formulation, exact branch-and-cut

SYDE 411 project. Numerical optimization project analyzing the vehicle routing problem.

The formulation is the **three-index vehicle-flow model, eqs. (7)–(15)** of
Baldacci, Toth & Vigo (2010), *Exact algorithms for routing problems under vehicle capacity
constraints*, Ann. Oper. Res. 175:213–245 (originally Golden et al., 1977). The main solver is an
**exact LP-based branch-and-cut** that proves global optimality. A **penalty-function simulated
annealing** heuristic supplies upper bounds and is used to study multimodality.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```bash
# solve one random instance (n customers, m vehicles) and verify every constraint
.venv/bin/python -m vrp.solve --n 14 --m 4 --seed 0 --plot routes.png

# solve a CVRPLIB benchmark (EUC_2D), e.g. downloaded from http://vrp.galgos.inf.puc-rio.br
.venv/bin/python -m vrp.solve --file A-n32-k5.vrp --time-limit 600

# reproduce every table/figure in results/ (about 30–60 min; --quick for a 30 s smoke run)
.venv/bin/python -m experiments.run_all
.venv/bin/python -m experiments.flowchart

# tests: exact solver vs brute-force DP vs HiGHS MILP on several instances
.venv/bin/python -m unittest discover tests
```

## Formulation (paper eqs. 7–15)

Decision variables, for each vehicle k = 1..m:
`x^k_ij` is the number of times vehicle k uses edge {i,j} (0/1, or 0/1/2 for depot edges),
and `y^k_i` = 1 if customer i is served by vehicle k.

| Eq. | Meaning | Implementation |
|---|---|---|
| (7) | min Σ d_ij Σ_k x^k_ij | `ThreeIndexCVRP.c` |
| (8) | degree of a served customer = 2 | `A_eq` rows |
| (9) | subtour elimination, one per (S, h ∈ S, k): exponentially many | **separated lazily** (`separate()`: connected components + exact max-flow/min-cut) |
| (10) | each customer is on exactly one vehicle | `A_eq` |
| (11) | all m vehicles used | `A_eq` |
| (12) | capacity Σ q_i y^k_i ≤ Q | `A_ub` |
| (13)–(15) | integrality / domains | bounds + branching |

Two documented modelling changes (both can be switched off):

* **(8′) depot degree** Σ_j x^k_0j = 2 y^k_0. As printed, (8) only covers customers, so a vehicle
  could stay idle or make several depot trips. (8′) enforces the paper's own definition: "each
  vehicle performs exactly one route". Use `--literal` to drop it.
* **Symmetry breaking** y^k_i = 0 for k > i. The vehicles are identical, so every solution has m!
  relabelled copies. This constraint removes them without cutting off any distinct solution.
  Use `--no-symmetry` to drop it.

## Algorithm

![flowchart](results/figures/flowchart.png)

* LP relaxations are solved with the **simplex method** (HiGHS dual simplex via `scipy.optimize.linprog`).
* Costs are integers (TSPLIB rounding), so a node is pruned when ceil(LP bound) ≥ UB.
* Separation of (9) is exact, so an integral LP point that passes separation is a feasible CVRP
  solution. When no open nodes remain, the incumbent is the **global** optimum.
* The heuristic (`vrp/heuristics.py`) is simulated annealing on the exterior quadratic penalty
  P(s; r) = cost + r Σ_k max(0, load_k − Q)², with r increased ×10 per outer iteration (SUMT).

## Verification

`vrp/verification.py` provides two independent solvers:

1. Brute-force dynamic programming: Held–Karp TSP on every feasible subset, then an optimal
   partition into m routes.
2. SciPy/HiGHS MILP with lazy subtour cuts.

`ThreeIndexCVRP.verify()` checks every constraint family (7)–(15), enumerating **all** subsets S for
(9) when n ≤ 12.

## Layout

```
vrp/instance.py        instance generation and CVRPLIB loader
vrp/model.py           formulation (7)-(15), separation of (9), constraint verifier
vrp/branch_and_cut.py  exact solver
vrp/heuristics.py      Clarke-Wright, local search, penalty simulated annealing
vrp/verification.py    brute-force DP and HiGHS MILP cross-checks
vrp/plotting.py        report figures
vrp/solve.py           CLI
experiments/           run_all.py (all results), flowchart.py
results/               JSON/CSV results and figures/
report/                report draft
tests/                 unit tests
```
