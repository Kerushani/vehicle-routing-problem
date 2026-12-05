# Capacitated Vehicle Routing Problem: three-index formulation, exact branch-and-cut

SYDE 411 project. Numerical optimization project analyzing the vehicle routing problem.

The formulation is the three-index vehicle-flow model based off of
Baldacci, Toth & Vigo (2010), Exact algorithms for routing problems under vehicle capacity
constraints*, Ann. Oper. Res. 175:213–245 (originally Golden et al., 1977). The main solver is an
exact LP-based branch-and-cut that proves global optimality. A penalty-function simulated
annealing heuristic supplies upper bounds and is used to study multimodality.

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