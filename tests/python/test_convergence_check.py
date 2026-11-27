"""The convergence check on the test paths (DynamicOptimizer, class Notes, and the section "Stopping
rules" of the user guide): the table convergence_tests and its agreement with the summary rows, the
test paths as one fixed sequence whose first n paths every test simulates, the quantile of the
confidence level, the decision of a test (precision relative to the bound, early fail, the cap, no
early pass), both senses, the control variate on the test paths, the levels of the tests
(bound_test_spending) and their relative spacing (bound_test_spacing), the options
(bound_test_precision, confidence_level, bound_test_spending, bound_test_spacing) and the error bars
of plot_convergence."""
import unittest
from statistics import NormalDist

import numpy as np

from _models import inventory_model, random_demand_lattice
from fast_sddp import DynamicOptimizer

COLUMNS = ["trigger", "number", "optimistic_bound", "sample_size", "mean", "std_dev", "level", "half_width",
           "certified_gap", "variance_ratio", "passed"]


def spending_level(j, gamma=0.95):
    """The level of test j with bound_test_spending: 1 - (1 - gamma) / (j (j + 1))."""
    return 1.0 - (1.0 - gamma) / (j * (j + 1.0))


def optimizer(sense=1.0, **kwargs):
    """The three-stage inventory model on the random demand lattice, with tests from the screen of
    a window of 3 iterations and every scheduled iteration from 5 on."""
    options = dict(seed=13, num_threads=2, window_size=3, min_iterations=1, bound_test_schedule=5,
                   gap_tolerance=0.03, control_variate=False)
    options.update(kwargs)
    return DynamicOptimizer(inventory_model(3, sense=sense), random_demand_lattice(), **options)


def reward(opt, value):
    """value in reward scale (larger is better for the policy)."""
    return value if opt._sddp.maximize else -value


class TestTable(unittest.TestCase):
    def test_columns_and_agreement_with_the_summary(self):
        for cv in (False, True):
            with self.subTest(control_variate=cv):
                opt = optimizer(control_variate=cv, bound_test_initial_sample_size=50, bound_test_max_sample_size=400)
                self.assertEqual(list(opt.convergence_tests.columns), COLUMNS)
                self.assertEqual(len(opt.convergence_tests), 0)                   # before the first iteration
                opt.iterate(60)
                tests, s = opt.convergence_tests, opt.summary
                self.assertEqual(list(tests.columns), COLUMNS)
                self.assertEqual(str(tests["sample_size"].dtype), "int64")
                self.assertEqual(str(tests["passed"].dtype), "bool")
                self.assertGreaterEqual(len(tests), 5)
                fresh = s["fresh_test"] != "NONE"
                checked = s[fresh]
                self.assertEqual(list(tests.index), list(checked.index))
                np.testing.assert_array_equal(tests["trigger"], checked["fresh_test"])
                np.testing.assert_array_equal(tests["sample_size"], checked["test_sample_size"])
                np.testing.assert_array_equal(tests["mean"], checked["test_value"])
                np.testing.assert_array_equal(tests["optimistic_bound"], checked["optimistic_bound"])
                np.testing.assert_array_equal(tests["std_dev"] / np.sqrt(tests["sample_size"]), checked["test_std_error"])
                np.testing.assert_array_equal(tests["variance_ratio"], checked["test_variance_ratio"])
                self.assertEqual(np.isnan(tests["variance_ratio"]).all(), not cv)
                # the rows without a test have empty test columns
                self.assertTrue(s.loc[~fresh, ["test_value", "test_std_error", "test_variance_ratio"]].isna().all().all())
                self.assertTrue((s.loc[~fresh, "test_sample_size"] == 0).all())
                # every row reports the window of the last w = 3 forward objectives, also the row of a test
                y = opt.adjusted_forward_objective if cv else opt.forward_objective
                for k, row in checked.iterrows():
                    self.assertEqual(row["sample_size"], 3)
                    np.testing.assert_allclose(row["policy_value"], y[k - 3:k].mean(), rtol=1e-12)
                    # (with the control variate the adjusted objectives of this model are the bound up to
                    # round-off, so the standard error is compared on the scale of the values)
                    np.testing.assert_allclose(row["std_error"], y[k - 3:k].std(ddof=1) / np.sqrt(3), rtol=1e-9,
                                               atol=1e-9 * max(1.0, abs(row["policy_value"])))
                np.testing.assert_array_equal(tests["passed"], checked["status"] == "BOUNDS_CONVERGED")
                # test j at the level 1 - 0.05 / (j (j + 1)) with the control variate, at 0.95 in the classic
                # check (bound_test_spending unset, the default)
                self.assertEqual(str(tests["number"].dtype), "int64")
                np.testing.assert_array_equal(tests["number"], np.arange(1, len(tests) + 1))
                np.testing.assert_allclose(tests["level"], [spending_level(j) if cv else 0.95 for j in tests["number"]],
                                           rtol=1e-15)
                q = np.array([NormalDist().inv_cdf(level) for level in tests["level"]])
                np.testing.assert_allclose(tests["half_width"], q * checked["test_std_error"], rtol=1e-12)
                v = tests["optimistic_bound"]
                lower = reward(opt, tests["mean"]) - tests["half_width"]
                np.testing.assert_allclose(tests["certified_gap"], (reward(opt, v) - lower) / v.abs(), rtol=1e-12,
                                           atol=1e-15)
                # a test passes when its certified gap is within the tolerance
                np.testing.assert_array_equal(tests["passed"], tests["certified_gap"] <= 0.03)

    def test_the_quantile_of_the_confidence_level(self):
        # q is the exact quantile of the level: without spending 1.2816 for 0.9 (not the 1.645 of 0.95) for
        # every test, with spending that of 1 - 0.1 / (j (j + 1)) for test j (1.645, 2.128, 2.394, ...)
        for spending in (False, True):
            with self.subTest(spending=spending):
                opt = optimizer(confidence_level=0.9, bound_test_initial_sample_size=40, bound_test_max_sample_size=40,
                                bound_test_spending=spending)
                opt.iterate(30)
                tests = opt.convergence_tests
                self.assertGreaterEqual(len(tests), 3)
                levels = [spending_level(j, 0.9) if spending else 0.9 for j in tests["number"]]
                np.testing.assert_allclose(tests["level"], levels, rtol=1e-15)
                q = np.array([NormalDist().inv_cdf(level) for level in levels])
                np.testing.assert_allclose(tests["half_width"], q * tests["std_dev"] / np.sqrt(tests["sample_size"]),
                                           rtol=1e-12)


class TestTestPaths(unittest.TestCase):
    def test_every_test_simulates_the_first_n_paths_of_one_sequence(self):
        for cv in (False, True):
            with self.subTest(control_variate=cv):
                opt = optimizer(control_variate=cv, bound_test_initial_sample_size=25, bound_test_max_sample_size=200)
                seen = 0
                for _ in range(40):
                    opt.iterate(1)
                    tests = opt.convergence_tests
                    if len(tests) == seen:
                        continue
                    seen = len(tests)
                    t = tests.iloc[-1]
                    n = int(t["sample_size"])
                    values = opt._sddp.evaluate_test_paths(0, n, cv)
                    self.assertAlmostEqual(values.mean(), t["mean"], delta=1e-12 * max(1.0, abs(t["mean"])))
                    self.assertAlmostEqual(values.std(ddof=1), t["std_dev"], delta=1e-9 * max(1.0, abs(t["mean"])))
                    # a path's objective does not depend on the other paths of the call
                    np.testing.assert_array_equal(opt._sddp.evaluate_test_paths(7, 9, cv), values[7:16])
                self.assertGreaterEqual(seen, 4)

    def test_the_paths_do_not_depend_on_the_thread_count(self):
        tables = []
        for threads in (1, 4):
            opt = optimizer(num_threads=threads, bound_test_initial_sample_size=25, bound_test_max_sample_size=200)
            opt.iterate(40)
            tables.append(opt.convergence_tests)
            if threads == 4:
                np.testing.assert_array_equal(opt._sddp.evaluate_test_paths(0, 300, False), paths)
            else:
                paths = opt._sddp.evaluate_test_paths(0, 300, False)
        self.assertTrue(tables[0].equals(tables[1]))

    def test_the_seed_decides_the_paths(self):
        a, b, c = (optimizer(seed=s, bound_test=False) for s in (13, 13, 14))
        for opt in (a, b, c):
            opt.iterate(5)
        self.assertTrue(np.array_equal(a._sddp.evaluate_test_paths(0, 50, False),
                                       b._sddp.evaluate_test_paths(0, 50, False)))
        # another seed, another training and other paths: the values differ
        self.assertFalse(np.array_equal(a._sddp.evaluate_test_paths(0, 50, False),
                                        c._sddp.evaluate_test_paths(0, 50, False)))

    def test_bad_arguments(self):
        opt = optimizer(bound_test=False)
        opt.iterate(2)
        with self.assertRaises(ValueError):
            opt._sddp.evaluate_test_paths(0, 0, False)
        with self.assertRaises(ValueError):
            opt._sddp.evaluate_test_paths(-1, 5, False)
        with self.assertRaises(ValueError):                  # adjusted objectives need the control variate
            opt._sddp.evaluate_test_paths(0, 5, True)


def fail_factor(opt, level):
    """h_f / h: the half-width at bound_test_fail_level over that at the level of the test."""
    return NormalDist().inv_cdf(opt.options["bound_test_fail_level"]) / NormalDist().inv_cdf(level)


class TestDecision(unittest.TestCase):
    """Every test ends in one of three ways, and never passes before it is precise enough or at the cap."""

    def check(self, opt, gap, precision, n0, cap):
        tests = opt.convergence_tests
        ends = {"early": 0, "precise": 0, "cap": 0}
        for _, t in tests.iterrows():
            n, h = int(t["sample_size"]), t["half_width"]
            self.assertTrue(n == cap or (n % n0 == 0 and (n // n0) & (n // n0 - 1) == 0), n)   # n0 * 2^j or the cap
            v = reward(opt, t["optimistic_bound"])
            target, m = v - gap * abs(v), reward(opt, t["mean"])
            if m + fail_factor(opt, t["level"]) * h < target:   # clearly worse at bound_test_fail_level: fails at once
                self.assertFalse(t["passed"])
                ends["early"] += 1
            else:
                self.assertTrue(h <= precision * gap * abs(v) or n == cap)
                self.assertEqual(bool(t["passed"]), m - h >= target)
                ends["precise" if h <= precision * gap * abs(v) else "cap"] += 1
        return ends

    def test_both_senses(self):
        ends = {}
        for sense in (1.0, -1.0):
            opt = optimizer(sense=sense, bound_test_initial_sample_size=10, bound_test_max_sample_size=120,
                            bound_test_precision=0.25)
            opt.iterate(60)
            ends[sense] = self.check(opt, 0.03, 0.25, 10, 120)
            if sense > 0:
                minimisation = opt.convergence_tests
            else:
                maximisation = opt.convergence_tests
        self.assertEqual(ends[1.0], ends[-1.0])
        self.assertGreaterEqual(ends[1.0]["cap"], 3)
        np.testing.assert_array_equal(minimisation.index, maximisation.index)
        np.testing.assert_array_equal(minimisation["sample_size"], maximisation["sample_size"])
        np.testing.assert_array_equal(minimisation["passed"], maximisation["passed"])
        np.testing.assert_allclose(maximisation["mean"], -minimisation["mean"], rtol=1e-9)
        np.testing.assert_allclose(maximisation["certified_gap"], minimisation["certified_gap"], rtol=1e-7, atol=1e-9)

    def test_precision_relative_to_the_bound(self):
        # a precision of 0 can be met only without spread: every classic test runs to the cap or fails early
        opt = optimizer(bound_test_initial_sample_size=10, bound_test_max_sample_size=80, bound_test_precision=0.0)
        opt.iterate(40)
        ends = self.check(opt, 0.03, 0.0, 10, 80)
        self.assertEqual(ends["precise"], 0)
        self.assertGreaterEqual(ends["cap"], 3)
        # a generous precision decides with the first batch
        opt = optimizer(bound_test_initial_sample_size=10, bound_test_max_sample_size=80, bound_test_precision=1e6)
        opt.iterate(40)
        ends = self.check(opt, 0.03, 1e6, 10, 80)
        self.assertEqual(ends["cap"], 0)
        self.assertTrue((opt.convergence_tests["sample_size"] == 10).all())

    def test_the_early_failure_has_its_own_level(self):
        # the same training and the same tests, failing at once at the level of the pass (0.95) or at 0.999:
        # a test that fails at once at 0.95 but not at 0.999 continues with a larger sample, so no sample
        # shrinks, and every test still ends as the decision rule says
        runs = {}
        for level in (0.95, 0.999):
            opt = optimizer(bound_test_initial_sample_size=10, bound_test_max_sample_size=160, bound_test_fail_level=level)
            opt.iterate(60)                                      # iterate goes on after a pass: the same tests in both runs
            self.check(opt, 0.03, 0.25, 10, 160)
            runs[level] = opt.convergence_tests
        np.testing.assert_array_equal(runs[0.95].index, runs[0.999].index)
        self.assertTrue((runs[0.999]["sample_size"].to_numpy() >= runs[0.95]["sample_size"].to_numpy()).all())

    def test_control_variate_on_the_test_paths(self):
        # the adjusted objectives equal the bound up to round-off on this stagewise independent lattice:
        # the first batch is precise enough, and the tests pass
        opt = optimizer(control_variate=True, bound_test_initial_sample_size=10, bound_test_max_sample_size=120)
        opt.iterate(40)
        tests = opt.convergence_tests
        ends = self.check(opt, 0.03, 0.25, 10, 120)
        self.assertGreaterEqual(ends["precise"], 3)
        late = tests[tests.index >= 10]
        self.assertTrue((late["variance_ratio"] < 1e-6).all())
        self.assertTrue(late["passed"].all())


class TestSpendingAndSpacing(unittest.TestCase):
    """bound_test_spending: the levels of the tests; bound_test_spacing: after a test at l the next one
    at the earliest at (1 + g) l, in addition to the waiting period of w iterations."""

    def test_the_tests_are_spaced(self):
        # g = 0.5 with w = 3: from a test at 6 on, the spacing decides (0.5 l > 3); the first test after l
        # where the screen passes comes at or after l + max(3, ceil(0.5 l))
        for g in (0.0, 0.5):
            with self.subTest(spacing=g):
                opt = optimizer(bound_test_initial_sample_size=10, bound_test_max_sample_size=40, bound_test_spacing=g,
                                bound_test_schedule=0)
                opt.iterate(120)
                k = opt.convergence_tests.index.to_numpy()
                self.assertGreaterEqual(len(k), 5)
                gaps = np.diff(k)
                self.assertTrue((gaps >= 3).all())
                self.assertTrue((gaps >= np.ceil(g * k[:-1] - 1e-9)).all())
                if g:
                    self.assertGreater(gaps.max(), 3)

    def test_spending_follows_the_control_variate(self):
        # bound_test_spending unset (None) spends exactly when the check uses the control variate, True and
        # False force either, and options shows the value in effect
        for cv in (False, True):
            for setting in (None, False, True):
                with self.subTest(control_variate=cv, bound_test_spending=setting):
                    opt = optimizer(control_variate=cv, bound_test_spending=setting, bound_test_initial_sample_size=10,
                                    bound_test_max_sample_size=40, bound_test_spacing=0.0)
                    spending = cv if setting is None else setting
                    self.assertIs(opt.options["bound_test_spending"], spending)
                    opt.iterate(40)
                    tests = opt.convergence_tests
                    self.assertGreaterEqual(len(tests), 2)
                    np.testing.assert_allclose(tests["level"],
                                               [spending_level(j) if spending else 0.95 for j in tests["number"]],
                                               rtol=1e-15)

    def test_the_same_training_with_and_without_spending(self):
        runs = {}
        for spending in (False, True):
            opt = optimizer(bound_test_initial_sample_size=10, bound_test_max_sample_size=40, bound_test_spending=spending,
                            bound_test_spacing=0.0)
            opt.iterate(50)
            runs[spending] = opt
        np.testing.assert_array_equal(runs[False].summary.optimistic_bound, runs[True].summary.optimistic_bound)
        a, b = runs[False].convergence_tests, runs[True].convergence_tests
        self.assertEqual(a.index[0], b.index[0])                 # the first screen at 0.95 in both runs
        self.assertTrue((a["level"] == 0.95).all())
        self.assertTrue((np.diff(b["level"]) > 0).all())         # every later test at a higher level


class TestOptions(unittest.TestCase):
    def test_defaults(self):
        o = optimizer().options
        self.assertEqual((o["bound_test_initial_sample_size"], o["bound_test_precision"]), (1000, 0.25))
        self.assertEqual((o["bound_test_max_sample_size"], o["bound_test_fail_level"]), (100000, 0.999))
        # the classic check of optimizer() tests at confidence_level, the check with the control variate spends
        self.assertEqual((o["bound_test_spending"], o["bound_test_spacing"]), (False, 0.1))
        self.assertIs(optimizer(control_variate=True).options["bound_test_spending"], True)
        self.assertIs(optimizer(control_variate=None).options["bound_test_spending"], True)   # where a check can run
        again = DynamicOptimizer(inventory_model(3), random_demand_lattice(), **optimizer(control_variate=None).options)
        self.assertEqual(again.options, optimizer(control_variate=None).options)

    def test_spending_and_spacing_are_checked(self):
        for bad in (-0.1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                optimizer(bound_test_spacing=bad)
        with self.assertRaises(TypeError):
            optimizer(bound_test_spacing="0.1")
        with self.assertRaises(TypeError):
            optimizer(bound_test_spending=1)
        o = optimizer(bound_test_spending=False, bound_test_spacing=0).options
        self.assertEqual((o["bound_test_spending"], o["bound_test_spacing"]), (False, 0.0))

    def test_the_fail_level_is_checked(self):
        for bad in (0.4, 1.1):
            with self.assertRaises(ValueError):
                optimizer(bound_test_fail_level=bad)
        self.assertEqual(optimizer(bound_test_fail_level=0.95).options["bound_test_fail_level"], 0.95)

    def test_bound_test_precision_is_checked(self):
        with self.assertRaises(ValueError):
            optimizer(bound_test_precision=-0.1)
        with self.assertRaises(TypeError):
            optimizer(bound_test_precision="0.25")
        self.assertEqual(optimizer(bound_test_precision=0.5).options["bound_test_precision"], 0.5)

    def test_the_confidence_level_is_checked(self):
        for bad in (0.4, 1.1):
            with self.assertRaises(ValueError):
                optimizer(confidence_level=bad)


class TestPlot(unittest.TestCase):
    def test_error_bars_are_the_half_widths(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # every bar is +- the half-width of its test at the test's level: 0.95 in the classic check, and with
        # the control variate 1 - 0.05 / (j (j + 1)), higher for every later test (bound_test_spending unset)
        for cv in (True, False):
            opt = optimizer(control_variate=cv, bound_test_initial_sample_size=40, bound_test_max_sample_size=160)
            opt.iterate(40)
            ax = opt.plot_convergence()
            marks = [c for c in ax.containers if getattr(c, "get_label", lambda: "")() == "Convergence check"]
            self.assertEqual(len(marks), 1)
            segments = marks[0].lines[2][0].get_segments()
            tests = opt.convergence_tests
            self.assertEqual(len(segments), len(tests))
            self.assertGreaterEqual(len(tests), 2)
            for seg, (_, t) in zip(segments, tests.iterrows()):
                (_, y0), (_, y1) = seg
                self.assertAlmostEqual(y1 - y0, 2 * t["half_width"], delta=1e-9 * max(1.0, abs(t["mean"])))
                self.assertAlmostEqual((y0 + y1) / 2, t["mean"], delta=1e-9 * max(1.0, abs(t["mean"])))
                level = spending_level(t["number"]) if cv else 0.95
                self.assertAlmostEqual(t["level"], level, delta=1e-15)
                se = t["std_dev"] / np.sqrt(t["sample_size"])
                self.assertAlmostEqual(t["half_width"], NormalDist().inv_cdf(level) * se,
                                       delta=1e-12 * max(1.0, abs(t["mean"])))
            plt.close("all")
        # the line of the window has a point at every iteration, also at the tests
        s = opt.summary
        line = ax.lines[1]
        np.testing.assert_array_equal(line.get_xdata(), s.index.to_numpy())
        np.testing.assert_array_equal(line.get_ydata(), s.policy_value.to_numpy())
        # a given confidence draws every bar at that level
        ax = opt.plot_convergence(confidence=0.9)
        marks = [c for c in ax.containers if getattr(c, "get_label", lambda: "")() == "Convergence check"]
        z = NormalDist().inv_cdf(0.9)
        for seg, (_, t) in zip(marks[0].lines[2][0].get_segments(), tests.iterrows()):
            (_, y0), (_, y1) = seg
            se = t["std_dev"] / np.sqrt(t["sample_size"])
            self.assertAlmostEqual(y1 - y0, 2 * z * se, delta=1e-9 * max(1.0, abs(t["mean"])))
        plt.close("all")

    def test_a_summary_without_test_columns(self):
        # A summary of a version before 2026-11-15 has no test columns, and the row of a test reports
        # the test instead of the window: the line of the window skips these rows, the dots show them.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from fast_sddp.plotting import _plot_convergence
        opt = optimizer(bound_test_initial_sample_size=40, bound_test_max_sample_size=160)
        opt.iterate(40)
        s = opt.summary
        fresh = (s.fresh_test != "NONE").to_numpy()
        self.assertGreaterEqual(fresh.sum(), 3)
        old = s.drop(columns=["test_value", "test_std_error", "test_sample_size", "test_variance_ratio"])
        for new, column in (("test_value", "policy_value"), ("test_std_error", "std_error"),
                            ("test_sample_size", "sample_size")):
            old.loc[fresh, column] = s.loc[fresh, new]
        ax = _plot_convergence(old, window_size=3, maximize=False, risk_adjusted=False, confidence=0.95)
        np.testing.assert_array_equal(ax.lines[1].get_xdata(), s.index.to_numpy()[~fresh])
        np.testing.assert_array_equal(ax.lines[1].get_ydata(), s.policy_value.to_numpy()[~fresh])
        marks = [c for c in ax.containers if getattr(c, "get_label", lambda: "")() == "Convergence check"]
        np.testing.assert_array_equal(marks[0].lines[0].get_ydata(), s.test_value.to_numpy()[fresh])
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
