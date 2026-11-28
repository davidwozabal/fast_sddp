"""The control variate of the convergence check (DynamicOptimizer(control_variate=True)) and its
diagnostic DynamicOptimizer.evaluate_control_variate; the derivation is in the user guide,
section "The control variate". The diagnostic:
the telescoping identity, centered controls, the variance reduction, an unchanged training, the
options. The check: the classic default, an unchanged training for every tangent store, the
window and the test paths on the adjusted objectives, the fallbacks (process paths, the
all-nodes forward pass), threads, persistence and the plot. Several stopping rules on one training run."""
import os
import tempfile
import unittest
import warnings

import numpy as np

from _models import inventory_model, random_demand_lattice
from fast_sddp import AutoregressiveModel, DecisionProblem, DynamicOptimizer, Lattice, NormalDist, rand
from fast_sddp._fast_sddp import StoppingRule


def markov_newsvendor(T=8):
    """The quick start's inventory problem (a maximization) with its geometric random walk demand."""
    p, c, h = 1.1, 0.9, 0.1
    model = DecisionProblem("inventory")
    I = [model.add_variable(0, "I", lb=0, ub=100)]
    model.obj = -c * I[0]
    for t in range(1, T):
        I.append(model.add_variable(t, "I", lb=0, ub=100))
        b = model.add_variable(t, "b", lb=0)
        s = model.add_variable(t, "s", lb=0)
        model.obj += p * s - c * b - h * (I[t - 1] - s)
        I[t] == I[t - 1] + b - s
        s <= I[t - 1]
        s <= rand("D")
    demand = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=1.0,
                                 error=NormalDist(mean=-0.02, std=0.2), kind="log")
    return model, demand


def newsvendor_lattice(T, K, seed=1):
    model, demand = markov_newsvendor(T)
    lattice = Lattice.from_process(demand, num_stages=T, nodes_per_stage=K, seed=seed, placement_sample_size=20000,
                                   transition_sample_size=20000)
    return model, demand, lattice


def z_score(x):
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def rows(opt):
    """The summary without the time column (equal for equal runs)."""
    return opt.summary.drop(columns="seconds")


class TrainedNewsvendor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model, demand = markov_newsvendor()
        # no cut selection: value functions only increase, so the local gaps have their sign
        cls.opt = DynamicOptimizer(model, demand, nodes_per_stage=10, seed=1, num_threads=2, control_variate=True,
                                   control_variate_size=10, cut_selection="off", bound_test=False, min_iterations=40,
                                   max_iterations=40)
        cls.opt.solve()

    def test_telescoping_identity(self):
        r = self.opt.evaluate_control_variate(300, seed=3, exact=True)
        scale = abs(r["bound"])
        np.testing.assert_allclose(r["objective"], r["bound"] + r["transition"].sum(axis=1) + r["gap"].sum(axis=1),
                                   rtol=0, atol=1e-9 * scale)
        np.testing.assert_allclose(r["local_gap"], r["bound"] + r["gap"].sum(axis=1))
        self.assertTrue((r["gap"][:, 0] == 0).all())
        np.testing.assert_array_equal(r["transition"][:, 0], r["root_value"] - r["bound"])
        # a maximization: the cuts over-estimate the expected value, so the local gaps are <= 0
        self.assertLessEqual(r["gap"].max(), 1e-9 * scale)
        self.assertAlmostEqual(self.opt.optimistic_bound(), r["bound"], places=9)

    def test_controls_are_centred(self):
        r = self.opt.evaluate_control_variate(6000, seed=4)
        for t in range(1, r["control"].shape[1]):
            with self.subTest(stage=t):
                self.assertLess(abs(z_score(r["control"][:, t])), 4.5)
        self.assertLess(abs(z_score(r["control"].sum(axis=1))), 4.5)
        np.testing.assert_allclose(r["adjusted"], r["objective"] - r["control"].sum(axis=1))

    def test_variance_reduction(self):
        r = self.opt.evaluate_control_variate(2000, seed=5)
        ratio = r["adjusted"].var(ddof=1) / r["objective"].var(ddof=1)
        self.assertLess(ratio, 0.2)
        exact = self.opt.evaluate_control_variate(300, seed=5, exact=True)
        self.assertLess(exact["local_gap"].var(ddof=1) / exact["objective"].var(ddof=1), ratio)

    def test_no_tangents(self):
        r = self.opt.evaluate_control_variate(50, seed=6, tangents=0)
        self.assertTrue((r["control"][:, 1:] == 0).all())
        np.testing.assert_array_equal(r["control"][:, 0], r["root_value"] - r["bound"])
        self.assertTrue((r["control"][:, 0] == 0).all())          # one root

    def test_paths_of_a_seed(self):
        a = self.opt.evaluate_control_variate(64, seed=7, tangents=3)
        b = self.opt.evaluate_control_variate(64, seed=7, tangents=3)
        for key in ("objective", "control", "adjusted"):
            np.testing.assert_array_equal(a[key], b[key])
        c = self.opt.evaluate_control_variate(32, seed=7, tangents=3)      # the first paths are the same
        np.testing.assert_array_equal(c["objective"], a["objective"][:32])
        self.assertFalse(np.array_equal(self.opt.evaluate_control_variate(64, seed=8)["objective"], a["objective"]))
        # all stored tangents (None) are the 10 most recent ones; more than stored are all of them
        d, e, f = (self.opt.evaluate_control_variate(64, seed=7, tangents=n) for n in (None, 50, 10))
        np.testing.assert_array_equal(d["control"], e["control"])
        np.testing.assert_array_equal(d["control"], f["control"])


class Minimization(unittest.TestCase):
    def test_identity_and_sign(self):
        opt = DynamicOptimizer(inventory_model(3), random_demand_lattice(), seed=2, num_threads=2,
                               control_variate=True, control_variate_size=5, cut_selection="off", bound_test=False,
                               min_iterations=10, max_iterations=10)
        opt.solve()
        r = opt.evaluate_control_variate(500, seed=1, exact=True)
        scale = max(1.0, abs(r["bound"]))
        np.testing.assert_allclose(r["objective"], r["bound"] + r["transition"].sum(axis=1) + r["gap"].sum(axis=1),
                                   rtol=0, atol=1e-9 * scale)
        self.assertGreaterEqual(r["gap"].min(), -1e-9 * scale)           # costs: local gaps >= 0
        self.assertGreaterEqual(r["local_gap"].mean(), r["bound"] - 1e-9 * scale)

    def test_maximisation_mirrors_minimisation(self):
        results, adjusted = [], []
        for sense in (1.0, -1.0):
            opt = DynamicOptimizer(inventory_model(3, sense=sense), random_demand_lattice(), seed=2, num_threads=2,
                                   control_variate=True, control_variate_size=5, bound_test=False, min_iterations=8,
                                   max_iterations=8)
            opt.solve()
            results.append(opt.evaluate_control_variate(200, seed=9, exact=True))
            adjusted.append(opt.adjusted_forward_objective)
        a, b = results
        for key in ("objective", "control", "adjusted", "transition", "gap", "local_gap"):
            with self.subTest(key=key):
                np.testing.assert_allclose(a[key], -b[key], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(adjusted[0], -adjusted[1], rtol=1e-9, atol=1e-9)


class Training(unittest.TestCase):
    def test_tangents_and_evaluations_do_not_change_the_training(self):
        model, demand = markov_newsvendor(6)
        runs = []
        for options, evaluate in (({}, False), ({"control_variate": True, "control_variate_size": 8}, False),
                                  ({"control_variate": True, "control_variate_size": 8}, True),
                                  ({"control_variate": True, "control_variate_cuts": "all"}, True),
                                  ({"control_variate": True, "control_variate_cuts": "level1"}, True)):
            opt = DynamicOptimizer(model, demand, nodes_per_stage=8, seed=3, num_threads=2, bound_test=False,
                                   min_iterations=1, max_iterations=100, **options)
            for _ in range(4):
                opt.iterate(5)
                if evaluate:
                    opt.evaluate_control_variate(30, seed=1, exact=True)
            columns = ["optimistic_bound", "num_cuts", "num_archived", "num_solves", "primal_delta", "dual_delta"]
            runs.append((opt.summary[columns], opt.forward_objective))
        for summary, forward in runs[1:]:
            self.assertTrue(summary.equals(runs[0][0]))
            np.testing.assert_array_equal(forward, runs[0][1])

    def test_thread_count(self):
        model, demand = markov_newsvendor(6)
        out = []
        for threads in (1, 3):
            opt = DynamicOptimizer(model, demand, nodes_per_stage=8, seed=3, num_threads=threads, control_variate=True,
                                   control_variate_size=4, bound_test=False, min_iterations=15, max_iterations=15)
            opt.solve()
            out.append(opt.evaluate_control_variate(100, seed=2, exact=True))
        for key in ("objective", "control", "transition", "gap"):
            with self.subTest(key=key):
                np.testing.assert_array_equal(out[0][key], out[1][key])


class Options(unittest.TestCase):
    def test_options(self):
        model, demand = markov_newsvendor(4)
        # the default: on where a check can run on lattice paths (here: no iteration limit)
        self.assertTrue(DynamicOptimizer(model, demand, nodes_per_stage=5, seed=1).options["control_variate"])
        opt = DynamicOptimizer(model, demand, nodes_per_stage=5, seed=1, control_variate=False)
        o = opt.options
        self.assertEqual((o["control_variate"], o["control_variate_cuts"], o["control_variate_size"]),
                         (False, "last", 20))
        self.assertNotIn("tangent_bundle_size", o)
        for kwargs in ({"control_variate_size": 0}, {"control_variate_cuts": "best"}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                DynamicOptimizer(model, demand, nodes_per_stage=5, **kwargs)
        with self.assertRaises(TypeError):
            DynamicOptimizer(model, demand, nodes_per_stage=5, tangent_bundle_size=5)
        # the classic check stores no tangents: zero controls, no count of recent tangents
        with self.assertRaises(ValueError):
            opt.evaluate_control_variate(10, tangents=1)
        r = opt.evaluate_control_variate(10, seed=1)
        self.assertTrue((r["control"] == 0).all())
        with self.assertRaises(ValueError):
            opt.evaluate_control_variate(0)
        stores = DynamicOptimizer(model, demand, nodes_per_stage=5, seed=1, control_variate=True,
                                  control_variate_cuts="ALL")
        self.assertEqual(stores.options["control_variate_cuts"], "all")
        with self.assertRaises(ValueError):                               # "all" has no order
            stores.evaluate_control_variate(10, tangents=1)
        kept = DynamicOptimizer(model, demand, nodes_per_stage=5, seed=1, control_variate=True,
                                control_variate_cuts="level1", control_variate_size=7)
        self.assertEqual((kept.options["control_variate"], kept.options["control_variate_cuts"],
                          kept.options["control_variate_size"]), (True, "level1", 7))
        self.assertEqual(DynamicOptimizer(model, demand, nodes_per_stage=5, **kept.options).options, kept.options)


class ConvergenceCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.demand, cls.lattice = newsvendor_lattice(8, 10)

    def optimizer(self, **kwargs):
        options = dict(seed=3, num_threads=2, window_size=10, min_iterations=1)
        options.update(kwargs)
        return DynamicOptimizer(self.model, self.lattice, **options)

    def test_the_default(self):
        """The control variate is the default where a convergence check can run on lattice paths; runs
        without a check (bound_test=False, a risk measure, a fixed iteration count) and runs on the
        process get the classic check, without the tangent store and without a warning."""
        runs = []
        for kwargs in ({}, {"control_variate": True}):
            opt = self.optimizer(gap_tolerance=0.02, max_iterations=80, **kwargs)
            opt.solve()
            runs.append(opt)
        a, b = runs
        self.assertTrue(a.options["control_variate"])
        self.assertTrue(rows(a).equals(rows(b)))
        self.assertFalse(a.summary["variance_ratio"].isna().all())
        for kwargs in ({"bound_test": False}, {"min_iterations": 30, "max_iterations": 30},
                       {"window_size": 10, "max_iterations": 10},
                       {"risk_measure": "nested_cvar", "cvar_alpha": 0.2, "cvar_lambda": 0.5}):
            with self.subTest(**kwargs):
                opt = self.optimizer(**dict({"max_iterations": 30}, **kwargs))
                self.assertFalse(opt.options["control_variate"])
                opt.solve()
                self.assertTrue(opt.summary["variance_ratio"].isna().all())
                np.testing.assert_array_equal(opt.adjusted_forward_objective, opt.forward_objective)
                with self.assertRaises(ValueError):                      # no tangents stored
                    opt.evaluate_control_variate(10, tangents=1)
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            on_process = DynamicOptimizer(self.model, self.demand, lattice=self.lattice, forward_on_process=True,
                                          seed=3, max_iterations=5)
        self.assertFalse(on_process.options["control_variate"])
        self.assertEqual([str(w.message) for w in caught if "control_variate" in str(w.message)], [])

    def test_training_is_unchanged_for_every_store(self):
        # gap_tolerance 10: every screen passes and runs a test on the test paths
        classic = self.optimizer(gap_tolerance=10.0)
        classic.iterate(40)
        for cuts in ("last", "all", "level1"):
            with self.subTest(cuts=cuts):
                opt = self.optimizer(gap_tolerance=10.0, control_variate=True, control_variate_cuts=cuts,
                                     control_variate_size=5)
                opt.iterate(40)
                np.testing.assert_array_equal(opt.forward_objective, classic.forward_objective)
                for column in ("optimistic_bound", "num_cuts", "num_archived", "primal_delta", "dual_delta"):
                    np.testing.assert_array_equal(opt.summary[column], classic.summary[column])
                fresh = opt.summary[opt.summary["fresh_test"] != "NONE"]
                self.assertEqual(list(fresh.index), [10, 20, 30, 40])
                self.assertTrue((fresh["test_variance_ratio"].iloc[1:] < 1.0).all())

    def test_rows_report_the_adjusted_window(self):
        w = 10
        opt = self.optimizer(gap_tolerance=0.001, control_variate=True, max_iterations=60)
        opt.solve()
        s = opt.summary
        adjusted, raw = opt.adjusted_forward_objective, opt.forward_objective
        self.assertEqual(adjusted[0], raw[0])                 # no surrogates yet
        self.assertFalse(np.array_equal(adjusted, raw))
        windows = 0
        tested = 0
        for k, row in s.iterrows():
            n = min(k, w)
            self.assertEqual(row["sample_size"], n)           # the window, also in the row of a test
            tested += row["fresh_test"] != "NONE"
            a, r = adjusted[k - n:k], raw[k - n:k]
            self.assertTrue(np.isclose(row["policy_value"], a.mean(), rtol=1e-12, atol=0))
            if n < 2:
                self.assertTrue(np.isnan(row["std_error"]) and np.isnan(row["variance_ratio"]))
                continue
            np.testing.assert_allclose(row["std_error"], a.std(ddof=1) / np.sqrt(n), rtol=1e-12)
            np.testing.assert_allclose(row["variance_ratio"], a.var(ddof=1) / r.var(ddof=1), rtol=1e-9)
            windows += 1
        self.assertGreater(windows, 40)
        self.assertGreaterEqual(tested, 1)

    def test_screen_is_centred(self):
        opt = self.optimizer(control_variate=True, bound_test=False, max_iterations=300)
        opt.solve()
        controls = opt.forward_objective - opt.adjusted_forward_objective
        self.assertEqual(controls[0], 0.0)
        self.assertLess(abs(z_score(controls[1:])), 4.5)

    def test_stops_no_later(self):
        classic = self.optimizer(gap_tolerance=0.005, max_iterations=200)
        cv = self.optimizer(gap_tolerance=0.005, max_iterations=200, control_variate=True)
        classic.solve()
        self.assertEqual(cv.solve(), "BOUNDS_CONVERGED")
        self.assertLessEqual(len(cv.summary), len(classic.summary))
        self.assertLess(cv.summary["variance_ratio"].iloc[-1], 0.2)
        # the same training while both run
        k = len(cv.summary)
        np.testing.assert_array_equal(cv.forward_objective, classic.forward_objective[:k])
        np.testing.assert_array_equal(cv.summary["optimistic_bound"], classic.summary["optimistic_bound"].iloc[:k])

    def test_process_paths_use_the_raw_objectives(self):
        options = dict(lattice=self.lattice, seed=3, num_threads=2, window_size=10, min_iterations=1,
                       forward_on_process=True, gap_tolerance=0.05, max_iterations=60)
        classic = DynamicOptimizer(self.model, self.demand, **options)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cv = DynamicOptimizer(self.model, self.demand, control_variate=True, **options)
        self.assertTrue(any(issubclass(w.category, UserWarning) and "forward_on_process" in str(w.message)
                            for w in caught))
        classic.solve()
        cv.solve()
        self.assertTrue(rows(cv).equals(rows(classic)))
        self.assertTrue(cv.summary["variance_ratio"].isna().all())
        np.testing.assert_array_equal(cv.adjusted_forward_objective, cv.forward_objective)

    def test_all_nodes_screens_the_raw_objectives(self):
        opt = self.optimizer(forward_pass="all_nodes", gap_tolerance=10.0, control_variate=True)
        opt.iterate(30)
        np.testing.assert_array_equal(opt.adjusted_forward_objective, opt.forward_objective)
        s = opt.summary
        self.assertTrue((s["sample_size"] == np.minimum(s.index, 10)).all())   # the window, in every row
        self.assertTrue(s["variance_ratio"].isna().all())                      # of raw objectives
        fresh = s["fresh_test"] != "NONE"
        self.assertTrue((s.loc[fresh, "test_variance_ratio"] < 1.0).all())    # the test paths of the lattice
        self.assertEqual(int(fresh.sum()), 3)

    def test_threads(self):
        runs = []
        for threads in (1, 3):
            opt = self.optimizer(num_threads=threads, gap_tolerance=0.005, control_variate=True,
                                 control_variate_cuts="level1", max_iterations=150)
            opt.solve()
            runs.append(opt)
        self.assertTrue(rows(runs[0]).equals(rows(runs[1])))
        np.testing.assert_array_equal(runs[0].adjusted_forward_objective, runs[1].adjusted_forward_objective)

    def test_save_and_load(self):
        opt = self.optimizer(control_variate=True, bound_test=False, max_iterations=30)
        opt.solve()
        with tempfile.TemporaryDirectory() as d:
            path = opt.save_value_function(os.path.join(d, "cv.vf"))
            loaded = self.optimizer(control_variate=True, bound_test=False, max_iterations=60)
            loaded.load_value_function(path)
            classic = self.optimizer(bound_test=False)
            classic.load_value_function(path)
            self.assertEqual(loaded.optimistic_bound(), opt.optimistic_bound())
            self.assertEqual(classic.optimistic_bound(), opt.optimistic_bound())
            loaded.iterate(3)
            adjusted, raw = loaded.adjusted_forward_objective, loaded.forward_objective
            self.assertEqual(adjusted[0], raw[0])                  # the surrogates are not in the file
            self.assertNotEqual(adjusted[2], raw[2])
            # loading into a trained optimizer clears the surrogates of the replaced value functions
            loaded.load_value_function(path)
        r = loaded.evaluate_control_variate(20, seed=1)
        self.assertTrue((r["control"][:, :-1] == 0).all())
        self.assertTrue((r["control"][:, -1] != 0).any())     # the last stage has no value function

    def test_plot_labels(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        opt = self.optimizer(gap_tolerance=0.005, control_variate=True, max_iterations=200)
        opt.solve()
        ax = opt.plot_convergence()
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        # the same labels with and without the control variate, which is a detail of the estimates
        classic = self.optimizer(gap_tolerance=0.05, max_iterations=60, control_variate=False)
        classic.solve()
        for opt, tol in ((opt, "0.5"), (classic, "5")):
            labels = [t.get_text() for t in opt.plot_convergence().get_legend().get_texts() if t.get_text()]
            self.assertEqual(sorted(labels), sorted(["Lower bound", "Upper bound", "Convergence check",
                                                     "Tolerance (%s %%)" % tol, "Confidence band ($\\gamma$ = 95 %)"]))
            self.assertFalse(any("adjusted" in label for label in labels))
        plt.close("all")


class StoppingRulesOnOneRun(unittest.TestCase):
    """Sddp.evaluate_stopping_rule: several stopping rules on one training run stop where separate runs
    stop, with the same tests and the same LP solves, and the training does not change."""

    @classmethod
    def setUpClass(cls):
        cls.model, cls.demand, cls.lattice = newsvendor_lattice(8, 10)

    def optimizer(self, **kwargs):
        options = dict(seed=3, num_threads=2, window_size=10, min_iterations=1, bound_test_schedule=50)
        options.update(kwargs)
        return DynamicOptimizer(self.model, self.lattice, **options)

    def test_same_stops_tests_and_solves(self):
        one = self.optimizer(control_variate=True, bound_test=False)
        rules = {(cv, gap): StoppingRule(gap, cv, 50) for cv in (True, False) for gap in (0.05, 0.02)}
        solves = {key: 0 for key in rules}
        tests = {key: [] for key in rules}
        stopped = {}
        while len(stopped) < len(rules) and len(one.summary) < 1500:
            row = one.iterate(1)
            training = row["num_solves"] - sum(solves.values())
            for key, rule in rules.items():
                if key in stopped:
                    continue
                check = one._sddp.evaluate_stopping_rule(rule)
                solves[key] += check["solves"]
                if check["fresh_test"] != "NONE":
                    # the result reports the rule's window, its "test" the sample of the test, as the
                    # summary row and the test columns of a run with this check
                    t = check["test"]
                    self.assertEqual((t["iteration"], t["trigger"]), (row["iteration"], check["fresh_test"]))
                    tests[key].append((row["iteration"], check["fresh_test"], t["sample_size"], t["mean"],
                                       t["std_dev"] / np.sqrt(t["sample_size"]), t["half_width"], t["certified_gap"],
                                       t["passed"], check["status"], check["policy_value"], check["std_error"],
                                       check["sample_size"]))
                else:
                    self.assertIsNone(check["test"])
                if check["status"] != "UNFINISHED":
                    stopped[key] = (check["status"], row["iteration"], row["optimistic_bound"], training + solves[key])
        self.assertEqual(len(stopped), len(rules))
        for (cv, gap), got in stopped.items():
            with self.subTest(control_variate=cv, gap=gap):
                run = self.optimizer(control_variate=cv, gap_tolerance=gap, max_iterations=1500)
                run.solve()
                last = run._stats[-1]
                self.assertEqual(got, (last["status"], last["iteration"], last["optimistic_bound"], last["num_solves"]))
                checked = [r for r in run._stats if r["fresh_test"] != "NONE"]
                self.assertEqual(len(checked), len(run._tests))
                want = [(r["iteration"], r["fresh_test"], r["test_sample_size"], r["test_value"], r["test_std_error"],
                         t["half_width"], t["certified_gap"], t["passed"], r["status"], r["policy_value"],
                         r["std_error"], r["sample_size"]) for r, t in zip(checked, run._tests)]
                self.assertEqual(tests[(cv, gap)], want)
                # the stopping test certifies a gap within the tolerance, the others do not
                self.assertLessEqual(want[-1][6], gap)
                self.assertTrue(all(w[6] > gap and not w[7] for w in want[:-1]))

    def test_the_rules_do_not_change_the_training(self):
        plain = self.optimizer(control_variate=True, bound_test=False, max_iterations=60)
        plain.solve()
        one = self.optimizer(control_variate=True, bound_test=False, max_iterations=60)
        rule = StoppingRule(0.001, True, 5)
        for _ in range(60):
            one.iterate(1)
            one._sddp.evaluate_stopping_rule(rule)
        self.assertGreater(rule.num_tests, 0)
        a, b = rows(plain), rows(one)
        self.assertTrue(a.drop(columns="num_solves").equals(b.drop(columns="num_solves")))

    def test_the_rules_own_options(self):
        # a rule with its own window, spending and spacing stops where a run with these options stops, with
        # the same tests; unset (None), the rule takes those of the run (here window 10 and g = 0.1, and with
        # bound_test_spending unset spending exactly when the rule uses the control variate)
        one = self.optimizer(control_variate=True, bound_test=False)
        rule = StoppingRule(0.02, True, 50, window_size=5, spending=False, spacing=0.3)
        self.assertEqual((rule.window_size, rule.spending, rule.spacing), (5, False, 0.3))
        default = StoppingRule(0.02, True, 50)
        self.assertEqual((default.window_size, default.spending, default.spacing), (None, None, None))
        keys = ("iteration", "trigger", "number", "level", "sample_size", "mean", "half_width", "passed")
        tests, status = [], None
        while status is None and len(one.summary) < 1500:
            row = one.iterate(1)
            check = one._sddp.evaluate_stopping_rule(rule)
            if check["test"] is not None:
                tests.append(tuple(check["test"][k] for k in keys))
            if check["status"] != "UNFINISHED":
                status = (check["status"], row["iteration"])
        run = self.optimizer(control_variate=True, gap_tolerance=0.02, max_iterations=1500, window_size=5,
                             bound_test_spending=False, bound_test_spacing=0.3)
        run.solve()
        self.assertEqual(tests, [tuple(t[k] for k in keys) for t in run._tests])
        self.assertEqual(status, (run._stats[-1]["status"], run._stats[-1]["iteration"]))
        self.assertGreaterEqual(len(tests), 2)
        self.assertTrue(all(t[3] == 0.95 for t in tests))
        k = [t[0] for t in tests]
        self.assertTrue(all(b - a >= max(5, 0.3 * a - 1e-9) for a, b in zip(k, k[1:])))
        with self.assertRaises(ValueError):
            one._sddp.evaluate_stopping_rule(StoppingRule(0.02, True, 50, spacing=-1.0))

    def test_the_run_it_needs(self):
        cases = [(dict(control_variate=True, bound_test=False), StoppingRule(0.05, True, 50), 0),   # no iteration yet
                 (dict(max_iterations=30), StoppingRule(0.05, False, 50), 1),                       # a run with its own check
                 (dict(control_variate=False, bound_test=False), StoppingRule(0.05, True, 50), 1)]  # no tangent store
        for kwargs, rule, iterations in cases:
            with self.subTest(**kwargs):
                opt = self.optimizer(**kwargs)
                if iterations:
                    opt.iterate(iterations)
                with self.assertRaises(RuntimeError):
                    opt._sddp.evaluate_stopping_rule(rule)


if __name__ == "__main__":
    unittest.main()
