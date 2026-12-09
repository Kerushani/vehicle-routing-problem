"""Command line:  python -m tsp.solve --n 10 --seed 0 [--search depth] [--plot tour.png]"""
import argparse

from .branch_and_bound import branch_and_bound
from .instance import generate_random, tour_length
from .model import MTZModel


def main():
    p = argparse.ArgumentParser(description="Exact TSP by LP-based branch and bound (MTZ model)")
    p.add_argument("--n", type=int, default=10, help="number of cities")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--search", choices=["best", "depth"], default="best")
    p.add_argument("--branching", choices=["most_fractional", "first"], default="most_fractional")
    p.add_argument("--time-limit", type=float, default=300)
    p.add_argument("--plot", help="save the tour as a PNG")
    a = p.parse_args()

    inst = generate_random(a.n, a.seed)
    model = MTZModel(inst.d)
    print(f"{inst.name}: {model.nx} x-variables, {model.nu} u-variables, "
          f"{model.A_eq.shape[0]} equalities, {model.A_ub.shape[0]} MTZ inequalities")
    r = branch_and_bound(model, a.search, a.branching, a.time_limit, verbose=True)
    print(f"status: {r.status}   tour length: {r.cost}   lower bound: {r.lower_bound}")
    print(f"nodes: {r.nodes}   time: {r.time:.2f}s   root LP bound: {r.root_bound:.1f}")
    if r.tour:
        print("tour:", " -> ".join(map(str, r.tour + [0])))
        z = model.tour_to_z(r.tour)
        print("constraint check:", model.check(z))
        assert tour_length(r.tour, inst.d) == r.cost
        if a.plot:
            from .plotting import plot_tour
            plot_tour(inst, r.tour, r.cost, a.plot)
            print("saved", a.plot)


if __name__ == "__main__":
    main()
