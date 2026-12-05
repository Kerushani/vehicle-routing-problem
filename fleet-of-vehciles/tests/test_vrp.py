"""Run with:  python -m unittest discover tests"""
import unittest

import numpy as np

from vrp.instance import generate_random
from vrp.model import ThreeIndexCVRP
from vrp.branch_and_cut import solve_exact
from vrp.heuristics import clarke_wright, penalty_sa, is_feasible, total_cost
from vrp.verification import brute_force, milp_lazy


class ExactSolverTests(unittest.TestCase):
    def test_matches_brute_force_and_highs(self):
        for n, m, seed in [(6, 2, 0), (7, 2, 3), (8, 3, 1), (9, 3, 2), (10, 3, 4)]:
            inst = generate_random(n, m, seed=seed)
            M = ThreeIndexCVRP(inst)
            res = solve_exact(M, time_limit=120)
            self.assertEqual(res.status, "optimal")
            self.assertEqual(res.obj, brute_force(inst), inst.name)
            self.assertEqual(res.obj, milp_lazy(M, time_limit=120)[0], inst.name)
            self.assertTrue(M.verify(res.z)["feasible"])

    def test_symmetry_breaking_preserves_optimum(self):
        inst = generate_random(9, 3, seed=5)
        a = solve_exact(ThreeIndexCVRP(inst, symmetry_breaking=True)).obj
        b = solve_exact(ThreeIndexCVRP(inst, symmetry_breaking=False)).obj
        self.assertEqual(a, b)

    def test_literal_model_is_relaxation(self):
        # without (8') vehicles may idle or make several trips: optimum can only be <=
        inst = generate_random(9, 3, seed=6)
        lit = solve_exact(ThreeIndexCVRP(inst, depot_degree=False)).obj
        rev = solve_exact(ThreeIndexCVRP(inst)).obj
        self.assertLessEqual(lit, rev)

    def test_route_encoding_roundtrip(self):
        inst = generate_random(8, 3, seed=1)
        M = ThreeIndexCVRP(inst)
        sa = penalty_sa(inst, seed=0, iters_per_outer=2000)
        z = M.routes_to_vector(sa.routes)
        self.assertTrue(M.verify(z)["feasible"])
        self.assertEqual(M.objective(z), total_cost(sa.routes, inst.d))

    def test_subtour_is_separated(self):
        inst = generate_random(6, 2, seed=0)
        M = ThreeIndexCVRP(inst)
        # vehicle 1 serves {1,2,3} with a subtour 1-2-3-1; vehicle 2 serves {4,5,6} via depot
        z = np.zeros(M.N)
        for k in range(2):
            z[M.yi(k, 0)] = 1
        for i in (1, 2, 3):
            z[M.yi(0, i)] = 1
        for a, b in [(1, 2), (2, 3), (3, 1)]:
            z[M.xi(0, M.edge(a, b))] = 1
        for i in (4, 5, 6):
            z[M.yi(1, i)] = 1
        for a, b in [(0, 4), (4, 5), (5, 6), (6, 0)]:
            z[M.xi(1, M.edge(a, b))] = 1
        cuts = M.separate(z)
        self.assertTrue(any(c.S == frozenset({1, 2, 3}) for c in cuts))
        self.assertGreater(M.verify(z)["(9)"], 0)


class HeuristicTests(unittest.TestCase):
    def test_heuristics_feasible(self):
        inst = generate_random(15, 4, seed=0)
        sa = penalty_sa(inst, seed=0, iters_per_outer=3000)
        self.assertTrue(is_feasible(sa.routes, inst))
        cw = clarke_wright(inst)
        if cw is not None:
            self.assertTrue(is_feasible(cw, inst))


if __name__ == "__main__":
    unittest.main()
