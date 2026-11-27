"""Results that must not depend on the number of threads, repeatable simulations, stopping rules."""
import threading
import time
import unittest

import numpy as np

from _models import (RULES, inventory_model, independent_lattice, markov_lattice, optimizer, random_coef_model,
                     random_demand_lattice, reservoir_lattice, reservoir_model, reservoir_process)


class ThreadCountIndependence(unittest.TestCase):
    """With per-node bases every solve starts from the node's own basis (or the all-slack basis on
    the first visit), so bounds, pass rewards and simulations are bit-identical for 1, 4 and 8
    threads under every cut selection rule and forward-pass variant."""

    def test_bit_identical(self):
        T, K, passes = 6, 24, 40
        lattice = reservoir_lattice(T, K, 31)
        process = reservoir_process()
        for rule in RULES:
            for mode in ("single", "process", "all_nodes", "slot_growth"):
                with self.subTest(rule=rule, mode=mode):
                    runs = []
                    for threads in (1, 4, 8):
                        kw = dict(cut_selection=rule, activity_window=4)   # archives within the 40 passes
                        source = lattice                                   # train on the lattice
                        if mode in ("process", "slot_growth"):             # forward passes on the process
                            source = process
                            kw.update(lattice=lattice, forward_on_process=True)
                        if mode == "all_nodes":
                            kw.update(forward_pass="all_nodes")
                        if mode == "slot_growth":
                            kw["lp_options"] = {"initial_cut_rows": 3}         # many slot growths, at different times
                        opt = optimizer(reservoir_model(T), source, seed=23, threads=threads, **kw)
                        bounds = [opt.iterate(1)["optimistic_bound"] for _ in range(passes)]
                        sims = [opt.policy.simulate(50, seed=3, num_threads=threads),
                                opt.policy.simulate(50, seed=3, num_threads=threads, process=process)]
                        runs.append((np.array(bounds), opt.forward_objective, [s.stage_objective for s in sims]))
                    for bounds, rewards, sims in runs[1:]:
                        np.testing.assert_array_equal(bounds, runs[0][0])
                        np.testing.assert_array_equal(rewards, runs[0][1])
                        for a, b in zip(sims, runs[0][2]):
                            np.testing.assert_array_equal(a, b)

    def test_bit_identical_with_the_bound_test(self):
        # The convergence check after every iteration (window 4, many screens pass, the test paths
        # run on all threads) gives bit-identical summaries for 1, 2, 4 and 8 threads, with the
        # classic check and with the control variate.
        T = 5
        lattice = reservoir_lattice(T, 12, 31)
        for cv in (False, True):
            with self.subTest(control_variate=cv):
                runs = []
                for threads in (1, 2, 4, 8):
                    opt = optimizer(reservoir_model(T), lattice, seed=23, threads=threads, window_size=4,
                                    min_iterations=1, gap_tolerance=0.02, bound_test_initial_sample_size=50,
                                    control_variate=cv)
                    opt.iterate(60)
                    runs.append(opt)
                s = runs[0].summary
                np.testing.assert_array_equal(s["sample_size"], np.minimum(s.index, 4))   # the window in every row
                fresh = s.index[s["fresh_test"] != "NONE"]
                self.assertGreaterEqual(len(fresh), 3)                        # rows of tests
                self.assertTrue((np.diff(fresh) >= 4).all())
                for opt in runs[1:]:
                    self.assertTrue(opt.summary.drop(columns="seconds").equals(s.drop(columns="seconds")))
                    np.testing.assert_array_equal(opt.forward_objective, runs[0].forward_objective)
                    np.testing.assert_array_equal(opt.adjusted_forward_objective, runs[0].adjusted_forward_objective)

    def test_scaling_with_random_matrix_coefficients(self):
        # With Clp's scaling the scale factors are computed for the matrix of every solve (node
        # image and cut rows), not kept from the first matrix a thread's LP solved.
        lattice = markov_lattice()
        for args in ({"scaling": True}, {"scaling": True, "steepest_edge": True}):
            with self.subTest(**args):
                runs = []
                for threads in (1, 3):
                    opt = optimizer(random_coef_model(1.0), lattice, seed=17, threads=threads, lp_options=args)
                    bounds = [opt.iterate(1)["optimistic_bound"] for _ in range(30)]
                    sim = opt.policy.simulate(200, seed=3, num_threads=threads)
                    runs.append((bounds, sim))
                self.assertEqual(runs[1][0], runs[0][0])
                for name, values in runs[0][1].decisions.items():
                    np.testing.assert_array_equal(runs[1][1].decisions[name], values)

    def test_simulation_without_node_bases_is_repeatable(self):
        # Without per-node bases a policy solve warm-starts from the thread's previous solve of the
        # stage; every thread rolls out a fixed block of paths, so repeated simulations agree.
        lattice = reservoir_lattice(6, 24, 31)
        opt = optimizer(reservoir_model(6), lattice, seed=23, threads=4, per_node_basis=False)
        opt.iterate(30)
        first = opt.policy.simulate(200, seed=3, num_threads=4)
        for _ in range(3):
            again = opt.policy.simulate(200, seed=3, num_threads=4)
            np.testing.assert_array_equal(again.stage_objective, first.stage_objective)
            for name, values in first.decisions.items():
                np.testing.assert_array_equal(again.decisions[name], values)

    def test_lattice_construction(self):
        a = reservoir_lattice(5, 8, 99)
        from fast_sddp import Lattice
        b = Lattice.from_process(reservoir_process(), num_stages=5, nodes_per_stage=[1, 8, 8, 8, 8],
                                 placement_sample_size=20000, transition_sample_size=20000, seed=99, num_threads=1)
        for t in range(5):
            np.testing.assert_array_equal(a._inner.values(t), b._inner.values(t))
            np.testing.assert_array_equal(a._inner.prob(t), b._inner.prob(t))
            for x, y in zip(a._inner.transitions(t) + a._inner.posteriors(t),
                            b._inner.transitions(t) + b._inner.posteriors(t)):
                np.testing.assert_array_equal(x, y)
        c = reservoir_lattice(5, 8, 100)
        self.assertFalse(np.array_equal(a._inner.values(1), c._inner.values(1)))


class StoppingRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lattice = random_demand_lattice()
        cls.model = inventory_model(3)

    def test_iteration_limit(self):
        opt = optimizer(self.model, self.lattice, max_iterations=3, min_iterations=1)
        self.assertEqual(opt.solve(), "ITERATION_LIMIT")
        s = opt.summary
        self.assertEqual(len(s), 3)
        self.assertEqual(int(s.index[-1]), 3)
        self.assertEqual(s["status"].iloc[-1], "ITERATION_LIMIT")
        # one row per iteration whatever log_interval; solve() stops at max_iterations exactly
        opt = optimizer(self.model, self.lattice, max_iterations=7, min_iterations=1, log_interval=5)
        self.assertEqual(opt.solve(), "ITERATION_LIMIT")
        self.assertEqual(list(opt.summary.index), list(range(1, 8)))
        self.assertEqual(list(opt.summary["status"]), ["UNFINISHED"] * 6 + ["ITERATION_LIMIT"])

    def test_time_limit(self):
        opt = optimizer(self.model, self.lattice, time_limit=0.0)
        self.assertEqual(opt.iterate(1)["status"], "TIME_LIMIT")
        self.assertEqual(opt.solve(), "TIME_LIMIT")

    def test_user_interrupt(self):
        # stop() from another thread stops a running solve after the current iteration
        opt = optimizer(reservoir_model(6), reservoir_lattice(6, 24, 31), seed=1, threads=2,
                        min_iterations=10 ** 6, max_iterations=10 ** 6)
        opt.solve(background=True)
        time.sleep(0.3)
        self.assertTrue(opt.is_running)
        opt.stop()
        opt.join()
        self.assertEqual(opt.status, "INTERRUPTED")
        # the optimizer continues after an interrupt
        self.assertEqual(opt.iterate(2)["status"], "UNFINISHED")

    def test_interrupt_from_a_timer(self):
        opt = optimizer(reservoir_model(6), reservoir_lattice(6, 24, 31), seed=1, threads=2,
                        min_iterations=10 ** 6, max_iterations=10 ** 6)
        timer = threading.Timer(0.3, opt.stop)
        timer.start()
        self.assertEqual(opt.solve(), "INTERRUPTED")
        timer.join()

    def test_deltas_do_not_stop_the_run(self):
        # One node per stage: from iteration 4 on the stage-0 decisions and shadow prices no longer
        # change and every forward objective is the optimal cost 12. The deltas show it (NaN in the
        # first row) but are diagnostics only: the convergence check stops the run. Its screens at
        # iterations 5 and 6 see the cost 79 of the second policy and fail; the screen at 7, on
        # iterations 3 to 7 (costs 12.4 and 12), passes, and the test paths stop the run.
        lattice = independent_lattice([[0.0], [6.0], [4.0]], [[1.0]] * 3)
        opt = optimizer(inventory_model(3, [0.0, 6.0, 4.0]), lattice, window_size=5)
        self.assertEqual(opt.solve(), "BOUNDS_CONVERGED")
        s = opt.summary
        self.assertEqual(int(s.index[-1]), 7)
        self.assertTrue(np.isnan(s["primal_delta"].iloc[0]) and np.isnan(s["dual_delta"].iloc[0]))
        self.assertLess(s.loc[6:, ["primal_delta", "dual_delta"]].to_numpy().max(), 1e-3)
        # without the convergence check the run goes to max_iterations, although nothing changes
        off = optimizer(inventory_model(3, [0.0, 6.0, 4.0]), lattice, window_size=5, bound_test=False,
                        max_iterations=30)
        self.assertEqual(off.solve(), "ITERATION_LIMIT")
        self.assertLess(off.summary.loc[6:, ["primal_delta", "dual_delta"]].to_numpy().max(), 1e-3)

    def test_bound_convergence(self):
        # the test of a convergence check stops the run; the screens run after every
        # iteration from max(window_size, min_iterations) on
        opt = optimizer(self.model, self.lattice, min_iterations=5, window_size=20, gap_tolerance=0.5,
                        max_iterations=400)
        self.assertEqual(opt.solve(), "BOUNDS_CONVERGED")
        self.assertGreaterEqual(int(opt.summary.index[-1]), 20)
        self.assertGreaterEqual(opt.summary["test_sample_size"].iloc[-1], 100)   # the sample of the test paths (bound_test_initial_sample_size)
        opt = optimizer(self.model, self.lattice, min_iterations=5, window_size=5, gap_tolerance=0.2,
                        max_iterations=200)
        self.assertEqual(opt.solve(), "BOUNDS_CONVERGED")
        self.assertGreaterEqual(int(opt.summary.index[-1]), 5)
        self.assertGreaterEqual(opt.summary["test_sample_size"].iloc[-1], 100)


if __name__ == "__main__":
    unittest.main()
