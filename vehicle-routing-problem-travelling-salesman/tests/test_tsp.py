"""Run with:  python -m unittest discover tests"""
import unittest

import numpy as np

from tsp.branch_and_bound import branch_and_bound, solve_lp
from tsp.instance import generate_random, tour_length
from tsp.model import MTZModel
from tsp.verification import brute_force, held_karp


class TestTSP(unittest.TestCase):
    def test_matches_brute_force(self):
        for n in range(4, 9):
            for seed in range(3):
                inst = generate_random(n, seed)
                for search in ("best", "depth"):
                    r = branch_and_bound(MTZModel(inst.d), search=search)
                    self.assertEqual(r.status, "optimal")
                    self.assertEqual(r.cost, brute_force(inst.d)[0], (n, seed, search))
                    self.assertEqual(tour_length(r.tour, inst.d), r.cost)

    def test_matches_held_karp(self):
        for seed in range(2):
            inst = generate_random(10, seed)
            self.assertEqual(branch_and_bound(MTZModel(inst.d)).cost, held_karp(inst.d))

    def test_tour_satisfies_every_constraint(self):
        inst = generate_random(9, 1)
        M = MTZModel(inst.d)
        c = M.check(M.tour_to_z(branch_and_bound(M).tour))
        self.assertLess(max(c["degree"], c["MTZ"], c["binary"]), 1e-9)
        self.assertTrue(c["one_tour"])

    def test_mtz_rejects_subtours(self):
        # two loops 0-1-2-0 and 3-4-5-3 satisfy the degree constraints but are not one tour
        M = MTZModel(generate_random(6, 0).d)
        lb, ub = np.zeros(M.nx), np.ones(M.nx)
        for a in [(3, 4), (4, 5), (5, 3)]:
            lb[M.arc_index[a]] = 1
        bound, _ = solve_lp(M, lb, ub)
        self.assertIsNone(bound)   # infeasible: MTZ forbids the loop 3-4-5-3

    def test_lp_relaxation_is_a_lower_bound(self):
        inst = generate_random(8, 2)
        M = MTZModel(inst.d)
        r = branch_and_bound(M)
        self.assertLessEqual(r.root_bound, r.cost + 1e-9)


if __name__ == "__main__":
    unittest.main()
