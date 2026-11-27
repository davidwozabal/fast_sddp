"""Workload of the profile-guided build (setup.py with FSDDP_PGO, docs/dev/BUILDING.md section 1).

setup.py runs this script on the instrumented build of the extension (PYTHONPATH pointing at it)
and merges the profiles it writes. It exercises what a training spends its time on, on the
Brazilian hydro-thermal case (cases/brazil, 120 stages, 4 reservoirs), discounted with the case's
monthly factor (case.DISCOUNT_FACTOR = 0.9906, as run.py trains it):

1. lattice construction (node placement and transition counting) with 50 nodes per stage;
2. risk-neutral training, 150 iterations, forward paths on the process, and a simulation of the
   policy on 200 process paths;
3. experience replay ("worst", interval 10, batch 20), 30 iterations;
4. nested CVaR with forward paths on the lattice, 40 iterations.

About five minutes on four cores of a cloud machine with an earlier version of the case (not yet
timed with MSPPy's data), most of it in LP solves. The code paths of the optimized build follow
these proportions; other uses keep working, they are only not favoured by the profile.
"""
import os
import sys
import time

# The instrumented package first: cases/brazil/case.py puts the source tree's python/ directory in
# front of sys.path, and the package imported first is the one used.
import fast_sddp
from fast_sddp import DynamicOptimizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cases", "brazil"))
import case  # noqa: E402

THREADS = None   # all cores


def log(start, what):
    print("pgo workload: %-45s %7.1f s" % (what, time.perf_counter() - start), flush=True)


def main():
    print("pgo workload: fast_sddp from", fast_sddp.__file__, flush=True)
    t0 = time.perf_counter()
    process = case.build_process()
    lattice = case.build_lattice(process, nodes_per_stage=50, seed=1, lattice_paths=30000, num_threads=THREADS)
    log(t0, "lattice (50 nodes per stage, 30 000 paths)")

    common = dict(seed=1, num_threads=THREADS, discount_factor=case.DISCOUNT_FACTOR)
    t0 = time.perf_counter()
    opt = DynamicOptimizer(case.build_problem(), process, lattice=lattice, forward_on_process=True,
                           min_iterations=150, max_iterations=150, **common)
    opt.solve()
    opt.policy.simulate(200, process=process, seed=2, num_threads=THREADS)
    log(t0, "risk neutral, 150 iterations, simulation")

    t0 = time.perf_counter()
    DynamicOptimizer(case.build_problem(), process, lattice=lattice, forward_on_process=True,
                     min_iterations=30, max_iterations=30, replay_interval=10, replay_batch_size=20,
                     replay_selection="worst", **common).solve()
    log(t0, "experience replay, 30 iterations")

    t0 = time.perf_counter()
    DynamicOptimizer(case.build_problem(), lattice, risk_measure="nested_cvar", cvar_alpha=0.1, cvar_lambda=0.05,
                     min_iterations=40, max_iterations=40, **common).solve()
    log(t0, "nested CVaR on the lattice, 40 iterations")


if __name__ == "__main__":
    main()
