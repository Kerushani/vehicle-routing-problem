# Exact Optimization of the Capacitated Vehicle Routing Problem with a Three-Index Vehicle-Flow Formulation

*SYDE 411 Optimization and Numerical Methods: Group Project Report (DRAFT)*

> **Draft note for the group.** This draft was produced with generative-AI assistance (Claude, Anthropic)
> together with the code in this repository. Per the course GenAI policy, it must be reviewed,
> edited, and acknowledged/cited (see the Acknowledgement section at the end). All numbers are taken
> from `results/` and can be regenerated with `python -m experiments.run_all`.

---

## 1. Background and motivation

Last-mile delivery is commonly reported as the single most expensive leg of a supply chain. Every
day a depot must decide which truck serves which customers and in what order. The **Vehicle Routing
Problem (VRP)**, introduced by Dantzig and Ramser (1959), formalises this decision. Its basic
version, the **Capacitated VRP (CVRP)**, has m identical vehicles of capacity Q based at one depot.
Each customer i has a known demand q_i that may not be split, and the goal is to minimise total
travel cost while every vehicle performs one route that starts and ends at the depot and carries at
most Q (Baldacci, Toth & Vigo, 2010).

The CVRP generalises the Travelling Salesman Problem (take m = 1 and Q ≥ Σ q_i), so it is
**strongly NP-hard**. The number of possible solutions explodes: 14 customers on 4 identical routes
already admit about 14!·C(13,3)/4! ≈ 10^12 orderings. Finding a provably optimal plan therefore requires a systematic
optimization algorithm rather than hand calculation, which makes the CVRP a good fit for this
project.

## 2. Problem description and assumptions

Let G = (V, E) be a complete undirected graph, where V = {0, …, n}, vertex 0 is the depot and
V_c = {1, …, n} are the customers.

* Edge cost d_ij is the Euclidean distance rounded to the nearest integer (the TSPLIB/CVRPLIB
  convention). It is symmetric and non-negative.
* Demands q_i are deterministic, known in advance and not splittable, with q_i ≤ Q.
* There are m identical vehicles of capacity Q. All m must be used, each performing exactly one
  route, with m ≥ m_min (the bin-packing minimum).
* There are no time windows, route-length limits or heterogeneous vehicles (possible extensions are
  in Section 8).
* Test instances are random Euclidean (Augerat-style). Customers are uniform on a 100 × 100 grid,
  the depot is at the centre, q_i ~ U{1,…,10}, and Q is chosen so that Σq/(mQ) ≈ 0.85 (tight
  capacity). A CVRPLIB loader is included for standard benchmarks.

## 3. Mathematical formulation

We adopt the **three-index vehicle-flow formulation** of Golden et al. (1977), eqs. (7)–(15) in
Baldacci et al. (2010).

**Design variables.**
For each vehicle k = 1..m and edge {i,j} ∈ E, x^k_ij is the number of times vehicle k travels
edge {i,j}. It lies in {0,1}, or in {0,1,2} for depot edges, where the value 2 represents a
single-customer route. y^k_i ∈ {0,1} equals 1 if vertex i is served by vehicle k.

$$\min \sum_{\{i,j\}\in E} d_{ij}\sum_{k=1}^{m} x^k_{ij} \tag{7}$$

subject to

$$\sum_{\{i,j\}\in\delta(\{h\})} x^k_{ij} = 2y^k_h \quad \forall h\in V_c,\ k=1..m \tag{8}$$
$$\sum_{\{i,j\}\in\delta(S)} x^k_{ij} \ge 2y^k_h \quad \forall S\subseteq V_c, |S|\ge 2,\ h\in S,\ k=1..m \tag{9}$$
$$\sum_{k=1}^{m} y^k_i = 1 \quad \forall i\in V_c \tag{10}$$
$$\sum_{k=1}^{m} y^k_0 = m \tag{11}$$
$$\sum_{i\in V_c} q_i y^k_i \le Q \quad k=1..m \tag{12}$$
$$x^k_{ij}\in\{0,1\}\ (i,j\neq 0),\qquad x^k_{0j}\in\{0,1,2\},\qquad y^k_i\in\{0,1\} \tag{13–15}$$

(8) gives each served customer two incident edges of its vehicle. (9) eliminates subtours that do
not reach the depot. (10) assigns each customer to exactly one vehicle, (11) uses every vehicle,
and (12) is the capacity limit.

**Revisions** (the project guidelines allow the formulation to be revised):

1. **Depot-degree constraint (8′):** Σ_j x^k_0j = 2 y^k_0 for every k. As printed, (8) only
   covers h ∈ V_c, so the depot degree of each vehicle is unconstrained. A vehicle may then sit idle
   or make several trips out of the depot, which contradicts the paper's own definition ("all
   available vehicles must be used, each performing exactly one route"). Section 6.1 shows this
   numerically.
2. **Symmetry breaking:** y^k_i = 0 for k > i. Identical vehicles create m! equivalent copies of
   every solution. If routes are labelled in order of their smallest customer index, a route with
   label k has smallest customer ≥ k, so no distinct solution is removed.

**Problem size.** With n customers and m vehicles there are m·n(n+1)/2 x-variables and m(n+1)
y-variables, so n = 14, m = 4 gives 420 + 60 = **480 integer variables**. The subtour family (9)
contains m(n·2^(n−1) − n) inequalities, which is **458,696** for n = 14, m = 4. Writing them all
out is impossible for realistic n, so they are generated only when violated (Section 5).

## 4. Problem characteristics (feasible region, convexity, continuity, multimodality)

**Objective function.** (7) is *linear*, so it is continuous, infinitely differentiable, and both
convex and concave (Lecture 10: affine functions are convex and concave). Its Hessian is the zero
matrix, which is positive *semi*definite but not positive definite. A stationary-point analysis
(∇f = 0, Lectures 8–9) is therefore meaningless: ∇f = d is a nonzero constant vector, and any
optimum lies on the boundary of the feasible set.

**Feasible region.** Every constraint (8)–(12) is linear, so without (13)–(15) the feasible set
would be a convex polyhedron (Lecture 12). The integrality conditions (13)–(15), however, make the
feasible region a **finite set of isolated lattice points**, which is **not convex**. Lecture 9
defines a set C as convex if λx₁ + (1−λ)x₂ ∈ C for every x₁, x₂ ∈ C and λ ∈ [0,1]. Experiment E2
(Section 6.2) takes two feasible routings z₁, z₂ and shows that their midpoint ½(z₁+z₂) satisfies
every linear constraint, including all of (9), but violates (13)–(15) in many coordinates.
Consequently:

* the problem is a **non-convex** optimization problem, even though its objective is convex. The
  Lecture 9 guarantee that a convex problem has every local minimum global does **not** apply;
* the objective is continuous in R^N but, restricted to a discrete domain, has no useful gradient
  or Hessian. Gradient methods (steepest descent, Newton, quasi-Newton; Lectures 10–12) and the
  Lagrange/KKT conditions (Lectures 14–16) assume a continuous feasible set and cannot be applied
  directly;
* moving between neighbouring feasible points is a discrete jump. There is no step-size α to
  line-search (Lecture 11).

**Multimodality.** Local optimality only makes sense with respect to a neighbourhood, which here is
the set of solutions reachable by one relocate/swap/2-opt/2-opt* move. Under this neighbourhood the
CVRP is strongly **multimodal**: Experiment E3 (Section 6.4) finds many distinct local minima from
random starting solutions, and only a fraction of them are global. A purely local search is
therefore not enough to claim a global optimum.

**LP relaxation.** Dropping (13)–(15) gives a linear program whose feasible set is a convex
polytope, so its optimum is global and can be found by the **simplex method** (Lectures 12–14).
Its value is a valid **lower bound** on the integer optimum. The difference between the two values
(the *integrality gap*) measures how far the convex relaxation is from the convex hull of the
integer points (Section 6.3).

## 5. Choice and justification of the optimization algorithm

Section 4 rules out unconstrained gradient methods and Lagrange multipliers. Complete enumeration
is exponential. We therefore use an **LP-based branch-and-cut (B&C)** algorithm (flowchart in
Fig. 1, `results/figures/flowchart.png`). It is the exact method family that the reference paper
surveys, and every component is built from course material:

1. **Relaxation → simplex (L12–14).** Each B&B node solves the convex LP relaxation of
   (7),(8),(8′),(10)–(12), plus the subtour cuts found so far and that node's branching bounds,
   using the dual simplex method (HiGHS via `scipy.optimize.linprog`). The LP optimum is a lower
   bound for every integer solution in that node's subregion.
2. **Cutting planes for (9).** We do not write out 10^5–10^9 inequalities. After each LP solve, a
   *separation* routine searches for violated ones. It checks (a) connected components of each
   vehicle's support graph, and (b) **exact** separation, since for each k and h with y^k_h > 0 the
   minimum cut between h and the depot (max-flow/min-cut on capacities x^k) equals
   min_S x^k(δ(S)). If that minimum is below 2y^k_h, the minimising S gives a violated (9). Cuts are
   added and the LP is re-solved until none remain.
3. **Branching.** If the LP solution is fractional, the feasible region is split into two disjoint
   subregions, x_j ≤ ⌊v⌋ and x_j ≥ ⌈v⌉. The algorithm branches first on the most fractional
   assignment variable y, then on x. The integer points in the union are unchanged; only fractional
   points are cut away.
4. **Bounding / pruning.** Costs are integers, so a node can be discarded when ⌈LP bound⌉ ≥ UB.
5. **Best-bound search and termination.** The open node with the smallest bound is processed first.
   The global lower bound LB (smallest open bound) rises monotonically and the upper bound UB
   (incumbent) falls monotonically. When the open list is empty, LB = UB and the incumbent is a
   **certified global optimum**. Termination is **finite** because each branching reduces the box of
   a bounded integer variable and there are finitely many integer points.

**Initial upper bound: penalty simulated annealing (L17).** B&C runs faster with a good incumbent.
We obtain one with a metaheuristic that handles the capacity constraint (12) through the
**exterior quadratic penalty** of Lecture 17:

$$P(s; r) = \text{cost}(s) + r\sum_k \max(0,\ \text{load}_k - Q)^2,$$

which is zero inside the feasible region and grows quadratically outside it. As in a sequential
unconstrained minimisation technique (SUMT), r starts small (r₀ = 0.1), so the search may pass
through infeasible solutions, and r is multiplied by 10 after each outer iteration, with each
iteration warm-started from the previous result. Within an outer iteration, simulated annealing
accepts uphill moves with probability exp(−Δ/T), which helps it escape the local minima identified
in Section 4.

Lecture 17 advises starting penalty methods "from different initial points to avoid local optimum
points". This advice is tested directly in Experiment E3.

**Verification.** Two independent methods confirm the B&C optimum: (i) brute-force dynamic
programming (Held–Karp TSP for every capacity-feasible subset, then an optimal partition into m
routes), and (ii) SciPy's HiGHS MILP solver on the same model with lazily added (9). Every reported
solution is also checked against **every** constraint (8)–(15). For (9), all subsets S are enumerated
when n ≤ 12; for larger n, exact max-flow separation is used, which is equivalent.


## 6. Results

All experiments ran on a laptop CPU in Python 3.14 with SciPy 1.18 (HiGHS). The **main instance**
has n = 14, m = 4, Q = 29 and q(V_c) = 96 (capacity tightness 0.83). Branch-and-cut was given a
300 s limit for the scaling study and 600 s otherwise.

### 6.1 Main instance: optimal solution and verification

| Method | Objective | Time | Notes |
|---|---|---|---|
| Clarke–Wright savings | 533 | < 0.001 s | heuristic |
| Penalty SA (SUMT) | 533 | 1.7 s | heuristic, no proof |
| **Branch-and-cut (ours)** | **533 (proven optimal)** | **1.9 s** | 277 nodes, 340 LPs, 207 cuts |
| B&C without heuristic UB | 533 | 2.1 s | 281 nodes |
| B&C without symmetry breaking | 533 | 37.2 s | 4,081 nodes |
| HiGHS MILP + lazy (9) | 533 | 12.1 s | 9 rounds of row generation |
| Brute-force DP | 533 | 1.3 s | exhaustive |

The optimal routes (Fig. 2, `e1_routes.png`) are 0-1-7-6-8-0, 0-10-11-2-13-0, 0-5-3-14-0 and
0-4-12-9-0, with loads 23, 24, 25 and 24 out of 29. Every constraint family (8)–(15) has a
maximum violation of exactly 0. Three independent methods agree on the optimum.

**Effect of revision (8′).** On the main instance, the model exactly as printed (without (8′))
gives the same cost. On a loose-capacity instance (n = 10, m = 4, tightness 0.40), however, the
literal model returns cost 401 with **two idle vehicles** (Fig. `e6_literal_idle.png`). The revised
model returns 447 with four real routes. The printed model is therefore a relaxation of the stated
problem, and (8′) is required for "all vehicles are used".

### 6.2 Feasible region is not convex (E2)

Take z₁, the optimal solution (cost 533), and z₂, a different feasible solution (cost 541). Their
midpoint has objective 537, the average of the two, as expected for a linear objective. It satisfies
(8), (8′), (10), (11), (12) and all of (9) exactly, but **44 of its 480 coordinates equal 0.5**,
which violates (13)–(15). A convex combination of two feasible points is therefore infeasible, so
the feasible region is not convex.

### 6.3 Convex LP relaxation and integrality gap (Fig. `e2_lp_gap.png`)

The root LP without any (9) lies **6–35 % below** the integer optimum. Adding the separated
subtour cuts closes most of this gap, leaving **0–14 %**. On the main instance the bound moves
from 347.5 to 473.2, against an optimum of 533. The remaining gap is closed by branching. The gap
reflects how far the convex polytope is from the convex hull of the integer points, and it is
why an LP solution alone is not enough.

### 6.4 Multimodality and effect of the initial guess (E3, Fig. `e3_multimodality.png`)

We ran 200 first-improvement local descents (relocate/swap/2-opt/2-opt*), each from a different
random initial solution. Together they converged to **11 distinct local minima**. Only **125/200
(62.5 %)** reached the global optimum 533. The worst run stopped at 681 (+27.8 %), and the mean
gap was 1.4 %. Each descent took about 6 ms and 26 improving moves.

Penalty simulated annealing, which accepts uphill moves with probability exp(−Δ/T), reached the
global optimum in **30/30** runs (about 0.4 s each). Conclusions:

* The objective is **multimodal** with respect to the neighbourhood, and the result of a local
  method depends strongly on the initial guess.
* Multiple starts or stochastic acceptance improve robustness, but they never *prove* optimality.
* Branch-and-cut reaches the same certified optimum **regardless of the initial guess**. The
  initial upper bound only affects speed, and here only slightly (277 vs. 281 nodes), because
  most of the effort goes into raising the lower bound (Section 7).

### 6.5 Exterior-penalty parameter (E4, Fig. `e4_penalty_sumt.png`, `e4_penalty_schedules.csv`)

| Schedule (20 runs each) | Reached optimum | Mean best cost | Final violation of current state |
|---|---|---|---|
| fixed r = 0.1 (too soft) | 5/20 | 545.3 (+2.3 %) | 10.4 |
| fixed r = 10⁴ (very hard) | 20/20 | 533.0 | 0 |
| SUMT r₀ = 0.1, r ← 10r | 20/20 | 533.0 | 0 |

The SUMT trajectory shows the behaviour described in Lecture 17. With small r, the search sits
**outside** the feasible region (route cost about 400, below the optimum, with up to 10 units of
overload). Each increase of r pushes it toward the boundary. From r = 10 onward the iterates stay
feasible and converge to 533.

A penalty that stays too soft leaves the minimiser infeasible. One honest observation: a very large
fixed r performed just as well here. The ill-conditioning that Lecture 17 warns about affects
*gradient-based* minimisation of P. Simulated annealing compares function values only, so it is
much less sensitive to it.

### 6.6 Computational efficiency and scaling (E5, Fig. `e5_scaling.png`)

Medians over 3 random instances per size, with m = ⌈n/4⌉:

| n | m | B&C time | B&B nodes | Solved | SA gap to B&C lower bound |
|---|---|---|---|---|---|
| 10 | 3 | 0.22 s | 57 | 3/3 | 0 % |
| 14 | 4 | 1.35 s | 165 | 3/3 | 0 % |
| 18 | 5 | 6.2 s | 347 | 3/3 | 0 % |
| 20 | 5 | 25.6 s | 951 | 3/3 | 0 % |
| 25 | 7 | > 300 s | 3,288 | 0/3 | ≤ 2.4–6.0 % |
| 30 | 8 | > 300 s | 1,935 | 0/3 | ≤ 7.6–9.1 % |

* Solve time grows roughly **exponentially** in n. It rises about 100× from n = 10 to n = 20, and
  the 300 s limit is reached at n = 25. This matches the NP-hardness of the CVRP.
* **Symmetry breaking** is the most effective improvement. At n = 14 it cuts nodes from 1,049 to
  165 and time from 9.2 s to 1.35 s (median).
* Our B&C is about 2× faster than the general-purpose HiGHS MILP with lazy cuts at n = 14
  (1.35 s vs. 2.8 s median). The gain comes from exact fractional separation of (9) at every node.
* Penalty SA (about 1.5–2.4 s) found the **proven optimum in all 24 instances with n ≤ 20**. For
  n = 25–30 its solutions are within the reported gap of the B&C lower bound. That gap is an
  *upper bound* on SA's true suboptimality.

## 7. Discussion

**Global vs. local optimum.** The B&C solutions are **certified global optima**: the search ends
with LB = UB, and an independent brute-force enumeration and a commercial-grade MILP solver both
confirm them. Solutions from local descent are only local minima with respect to the move
neighbourhood (Section 6.4). Because the feasible set is non-convex, the Lecture 9 result that a
local minimum of a convex problem is global cannot be used to certify them.

**Convergence.** B&C converges finitely. The lower bound is non-decreasing and the upper bound is
non-increasing (Fig. `e1_convergence.png`). Run without a heuristic bound, the lower bound climbs in
steps from the root value 473.2 to 533 over 281 nodes. The first incumbent, which is already
optimal, appears only at node 170. Supplying the SA solution as an initial upper bound saves just
4 nodes, which shows that most of the work is *proving* optimality by raising the lower bound, not
finding the solution. Within each node, the cutting-plane loop converges in a finite number of rounds because
there are finitely many inequalities (9).

**Computational efficiency.** Each node costs one or more simplex solves (polynomial in practice)
plus O(m·n) max-flow computations. The *number* of nodes grows exponentially, so exact solution is
practical only up to about 20 customers with this formulation. The three-index model is known to
have weak LP bounds and heavy symmetry (Baldacci et al., 2010, Sect. 4). State-of-the-art exact
methods therefore use set-partitioning formulations with column generation.

**Constraint satisfaction.** Every reported solution satisfies (8)–(15) with zero violation.
Equality constraints hold exactly because the variables are integers.

**Effect of the initial guess.** For local methods, the initial solution determines which of the
many local minima is reached (11 different outcomes over 200 starts). For B&C, the initial upper
bound does not change the answer, only the pruning speed.

## 8. Conclusions and future work

We implemented the three-index CVRP formulation (7)–(15) of Baldacci, Toth & Vigo (2010), with two
justified revisions: the depot-degree constraint (8′) and symmetry breaking. We solved it with an
exact LP-based branch-and-cut algorithm built on the simplex method, plus exact max-flow
separation of the exponentially many subtour constraints. The problem has a convex (linear)
objective over a **non-convex, discrete** feasible region and is **multimodal** under local
moves, so gradient and Lagrange methods do not apply and local search is unreliable. B&C proved
global optimality for all test instances with up to 20 customers in under 30 s.

The penalty-based simulated annealing heuristic, which implements the SUMT idea from Lecture 17,
found the optimum in every case where it could be checked, and it scales to larger instances.

**Future steps:**
1. Add rounded-capacity inequalities (3) and comb inequalities to tighten the LP bound.
2. Use the two-index or set-partitioning formulation with column generation (paper Sect. 3.3) to
   reach n ≈ 100.
3. Test on CVRPLIB benchmark sets A, B and E; the loader is already included.
4. Extend to the heterogeneous fleet model (16)–(17) and to time windows.
5. Warm-start the LP between B&B nodes instead of solving each from scratch.

## References

* Baldacci, R., Toth, P., & Vigo, D. (2010). Exact algorithms for routing problems under vehicle
  capacity constraints. *Annals of Operations Research*, 175, 213–245.
  https://doi.org/10.1007/s10479-009-0650-0
* Dantzig, G. B., & Ramser, J. H. (1959). The truck dispatching problem. *Management Science*, 6(1), 80–91.
* Golden, B. L., Magnanti, T. L., & Nguyen, H. Q. (1977). Implementing vehicle routing algorithms.
  *Networks*, 7(2), 113–148.
* Clarke, G., & Wright, J. W. (1964). Scheduling of vehicles from a central depot to a number of
  delivery points. *Operations Research*, 12(4), 568–581.
* Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by simulated annealing.
  *Science*, 220(4598), 671–680.
* Huangfu, Q., & Hall, J. A. J. (2018). Parallelizing the dual revised simplex method.
  *Mathematical Programming Computation*, 10, 119–142. (HiGHS solver)
* SYDE 411 course notes, Lectures 6–17 (2026).

> **Group: verify every reference** against the original source before submission (the GenAI
> policy warns that AI tools can misstate references).

## Acknowledgement of generative AI use

Portions of the code in this repository and of this report draft were produced with the assistance
of Claude (Anthropic), a generative AI model, in November 2026. The group reviewed, tested and
edited all content and is responsible for its accuracy. *(Adapt this statement to the UW Library
citation guidance: https://subjectguides.uwaterloo.ca/chatgpt_generative_ai.)*

## Appendix: reproducing the results

```
python -m experiments.run_all          # E1-E5 (results/*.json, *.csv, figures/)
python -m experiments.depot_degree_demo
python -m experiments.replot_scaling
python -m experiments.flowchart
python -m unittest discover tests
```
