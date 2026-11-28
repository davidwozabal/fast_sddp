"""Robustness of training and evaluation through the Python API.

* risk-averse training (nested CVaR) on the hydro-thermal model, whose cut rows have slopes of
  several thousand next to storages of 1e5, finishes without error; when a solve fails, the
  recovery ladder of the stage LPs takes over. With MSPPy's deck and Clp 1.17.11 this test does
  not use the ladder;
* a stage LP that cannot be solved is written to ``error_dir`` and the error names the file;
* ``max_iterations`` is a hard cap for ``solve()``;
* Ctrl-C (SIGINT) stops ``Policy.simulate`` / ``simulate_paths`` promptly with KeyboardInterrupt;
* a value function saved and loaded into a fresh optimizer gives bit-identical simulations.
"""
import glob
import os
import signal
import tempfile
import threading
import time
import unittest

import numpy as np

from fast_sddp import DecisionProblem, DynamicOptimizer, Lattice, rand

from _models import hydro_inflow, hydro_model, inventory_model, random_demand_lattice

INFLOW = hydro_inflow()


@unittest.skipIf(INFLOW is None, "cases/brazil/data is not available")
class RiskAverseNumerics(unittest.TestCase):
    def test_nested_cvar_hydro_trains(self):
        """Nested CVaR (alpha 0.1, weight 0.9) on the 36-stage hydro model: the cut rows get slopes
        up to the largest deficit cost (5845.54) next to storages of 1e5. On such rows (an earlier
        deck of this model) the Dantzig dual simplex of the Clp master snapshot of
        build/coin_versions.txt reported LIMIT on one stage LP after 163 passes (cycling on
        round-off infeasibilities) and the recovery ladder solved it. With MSPPy's deck and Clp
        1.17.11 (the release variant of build/coin_versions.txt) the ladder is used 0 times in
        this test (measured on 2026-10-18). The model has complete recourse; the training must
        finish whether or not the ladder is used. No test exercises the ladder since the LP captured
        on an earlier version of the case was removed."""
        T = 36
        lattice = Lattice.from_process(INFLOW, num_stages=T, nodes_per_stage=10, placement_sample_size=5000,
                                       transition_sample_size=5000, seed=1)
        opt = DynamicOptimizer(hydro_model(T), INFLOW, lattice=lattice, forward_on_process=True,
                               risk_measure="nested_cvar", cvar_alpha=0.1, cvar_lambda=0.9,
                               min_iterations=200, max_iterations=200, seed=1)
        self.assertEqual(opt.solve(), "ITERATION_LIMIT")
        self.assertEqual(len(opt.forward_objective), 200)
        self.assertGreaterEqual(opt._sddp.num_recovered_solves(), 0)   # smoke check: the counter is readable


def _infeasible_model():
    """Demand 8 at stage 1 exceeds the initial inventory 5 and nothing else can cover it."""
    m = DecisionProblem("bad")
    m.maximize = False
    i0 = m.add_variable(0, "I", lb=0)
    m.add_constraint(i0 == 5.0, "init")
    i1 = m.add_variable(1, "I", lb=0)
    m.add_constraint(i1 - i0 == -rand("d"), "bal")
    return m


class ErrorDumps(unittest.TestCase):
    def _error(self, **kwargs):
        opt = DynamicOptimizer(_infeasible_model(), random_demand_lattice(), seed=3, num_threads=1, **kwargs)
        with self.assertRaises(RuntimeError) as cm:
            opt.iterate(1)
        return str(cm.exception)

    def test_error_dir(self):
        with tempfile.TemporaryDirectory() as d:
            msg = self._error(error_dir=d)
            self.assertIn("stage 1, node", msg)
            self.assertIn("is INFEASIBLE", msg)
            self.assertIn("model written to " + os.path.join(d, "fast_sddp_error_INFEASIBLE_stage1_node"), msg)
            files = glob.glob(os.path.join(d, "fast_sddp_error_INFEASIBLE_stage1_node*.mps"))
            self.assertEqual(len(files), 1)
            self.assertIn(files[0], msg)
            with open(files[0]) as f:
                self.assertIn("ROWS", f.read())

    def test_default_is_the_temporary_directory(self):
        msg = self._error()
        path = msg[msg.index("model written to ") + len("model written to "):].rstrip(")")
        self.assertEqual(os.path.dirname(path), tempfile.gettempdir())
        self.assertTrue(os.path.exists(path))
        os.remove(path)
        self.assertEqual(glob.glob("fast_sddp_error_*.mps"), [])   # nothing in the working directory

    def test_unwritable_directory_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            msg = self._error(error_dir=os.path.join(d, "missing"))
        self.assertIn("could not write the model to", msg)


class IterationCap(unittest.TestCase):
    def test_max_iterations_is_a_hard_cap(self):
        opt = DynamicOptimizer(inventory_model(3), random_demand_lattice(), seed=7, num_threads=2,
                               min_iterations=50, max_iterations=12)
        self.assertEqual(opt.solve(), "ITERATION_LIMIT")
        self.assertEqual(opt.summary.index.tolist(), list(range(1, 13)))   # one row per iteration
        self.assertEqual(len(opt.forward_objective), 12)
        # solve() after ITERATION_LIMIT runs no pass and adds no row, also in the background
        self.assertEqual(opt.solve(), "ITERATION_LIMIT")
        opt.solve(background=True)
        opt.join()
        self.assertEqual(len(opt.summary), 12)
        self.assertEqual(len(opt.forward_objective), 12)
        self.assertEqual(opt.status, "ITERATION_LIMIT")
        # iterate() runs the passes it is asked for
        self.assertEqual(opt.iterate(2)["iteration"], 14)

    def test_min_iterations_alone(self):
        opt = DynamicOptimizer(inventory_model(3), random_demand_lattice(), seed=7, num_threads=2,
                               min_iterations=7, max_iterations=7)
        self.assertEqual(opt.solve(), "ITERATION_LIMIT")
        self.assertEqual(opt.summary.index.tolist(), list(range(1, 8)))
        self.assertEqual(opt.summary["status"].tolist(), ["UNFINISHED"] * 6 + ["ITERATION_LIMIT"])


@unittest.skipIf(os.name == "nt", "SIGINT is delivered differently on Windows")
class SimulationInterrupt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.opt = DynamicOptimizer(inventory_model(3), random_demand_lattice(), seed=7, num_threads=2)
        cls.opt.iterate(20)
        start = time.perf_counter()
        cls.opt.policy.simulate(2000, seed=1, num_threads=2)
        per_path = (time.perf_counter() - start) / 2000
        cls.n = int(min(2e7, 4.0 / max(per_path, 1e-8)))   # about 4 s of work

    def _interrupted(self, run):
        """Sends SIGINT to the process from a timer thread 0.2 s after run() started; returns the
        seconds until KeyboardInterrupt reached the caller."""
        timer = threading.Timer(0.2, lambda: os.kill(os.getpid(), signal.SIGINT))
        start = time.perf_counter()
        timer.start()
        try:
            with self.assertRaises(KeyboardInterrupt):
                run()
        finally:
            timer.cancel()
        return time.perf_counter() - start

    def test_simulate(self):
        elapsed = self._interrupted(lambda: self.opt.policy.simulate(self.n, seed=2, num_threads=2))
        self.assertLess(elapsed, 2.0)
        # the policy stays usable and gives the same results as before
        a = self.opt.policy.simulate(100, seed=3, num_threads=2).stage_objective
        b = self.opt.policy.simulate(100, seed=3, num_threads=2).stage_objective
        self.assertTrue(np.array_equal(a, b))

    def test_simulate_paths(self):
        paths = np.full((self.n // 4, 3, 1), 6.0)
        elapsed = self._interrupted(lambda: self.opt.policy.simulate_paths(paths, num_threads=2))
        self.assertLess(elapsed, 2.0)
        self.assertEqual(self.opt.policy.simulate_paths(paths[:10]).sample_size, 10)

    def test_repeated_ctrl_c_waits_for_the_worker(self):
        """A second Ctrl-C while the interrupted work finishes must not return early: the caller
        holds the optimizer's lock, and returning would release it while the core still runs."""
        from fast_sddp.optimizer import _run_interruptible
        state = {"stops": 0, "finished": False}

        def target():
            # ignores the stop request for 0.6 s, like the paths that are still being evaluated
            time.sleep(0.6)
            state["finished"] = True

        def on_interrupt():
            state["stops"] += 1

        timers = [threading.Timer(s, lambda: os.kill(os.getpid(), signal.SIGINT)) for s in (0.1, 0.3)]
        for timer in timers:
            timer.start()
        try:
            with self.assertRaises(KeyboardInterrupt):
                _run_interruptible(target, on_interrupt, reraise=True)
        finally:
            for timer in timers:
                timer.cancel()
        self.assertTrue(state["finished"])   # the worker ended before the call returned
        self.assertEqual(state["stops"], 2)


@unittest.skipIf(INFLOW is None, "cases/brazil/data is not available")
class RestoredPolicy(unittest.TestCase):
    def test_restored_optimizer_simulates_identically(self):
        """The hydro model's stage LPs are degenerate: a policy restored from the JSON export (cuts
        only) chooses other optimal solutions on some paths; the binary file restores the cut rows
        and node bases, and the restored policy simulates bit for bit like the original."""
        T = 12
        lattice = Lattice.from_process(INFLOW, num_stages=T, nodes_per_stage=10, placement_sample_size=5000,
                                       transition_sample_size=5000, seed=1)
        opt = DynamicOptimizer(hydro_model(T), INFLOW, lattice=lattice, forward_on_process=True,
                               seed=1, min_iterations=60, max_iterations=60, num_threads=4)
        opt.solve()
        paths = INFLOW.simulate(500, num_stages=T, seed=7)
        with tempfile.TemporaryDirectory() as d:
            lattice_file = lattice.save(os.path.join(d, "hydro.lattice"))
            vf = opt.save_value_function(os.path.join(d, "hydro.vf"))
            restored = DynamicOptimizer(hydro_model(T), INFLOW, lattice=Lattice.load(lattice_file),
                                        num_threads=4)
            restored.load_value_function(vf)
            old = DynamicOptimizer(hydro_model(T), INFLOW, lattice=Lattice.load(lattice_file), num_threads=4)
            old.import_value_function(opt.export_value_function())
            # another thread count, and an initial slot count below the saved one (raised to it)
            one_thread = DynamicOptimizer(hydro_model(T), INFLOW, lattice=Lattice.load(lattice_file),
                                          num_threads=1, lp_options={"initial_cut_rows": 2})
            one_thread.load_value_function(vf)
            # an initial slot count above the saved one: the bases are padded with basic slacks
            wide = DynamicOptimizer(hydro_model(T), INFLOW, lattice=Lattice.load(lattice_file),
                                    num_threads=3, lp_options={"initial_cut_rows": 4096})
            wide.load_value_function(vf)

        sim_a = opt.policy.simulate_paths(paths, num_threads=4)
        sim_1 = one_thread.policy.simulate_paths(paths, num_threads=1)
        self.assertTrue(np.array_equal(sim_a.df.to_numpy(), sim_1.df.to_numpy(), equal_nan=True))
        sim_w = wide.policy.simulate_paths(paths, num_threads=3).total_objective
        self.assertLess(abs(sim_w.mean() - sim_a.total_objective.mean()), 0.01 * abs(sim_a.total_objective.mean()))
        self.assertAlmostEqual(wide.optimistic_bound() / opt.optimistic_bound(), 1.0, places=9)
        wide.iterate(2)   # training continues on the wider LPs

        def block(sim):
            return sim.df.to_numpy()   # every series of the simulation, (path, stage) x quantity

        for run in (lambda o: o.policy.simulate_paths(paths, num_threads=4),
                    lambda o: o.policy.simulate(500, process=INFLOW, seed=11, num_threads=4),
                    lambda o: o.policy.simulate(500, seed=12, num_threads=4)):
            a, b = block(run(opt)), block(run(restored))
            self.assertTrue(np.array_equal(a, b, equal_nan=True))
        self.assertEqual(opt.optimistic_bound(), restored.optimistic_bound())
        # without the LP state the same value functions give other decisions on some paths
        a = opt.policy.simulate_paths(paths, num_threads=4).total_objective
        c = old.policy.simulate_paths(paths, num_threads=4).total_objective
        self.assertFalse(np.array_equal(a, c))
        self.assertLess(abs(a.mean() - c.mean()), 0.01 * abs(a.mean()))


if __name__ == "__main__":
    unittest.main()
