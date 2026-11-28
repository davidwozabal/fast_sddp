"""Optimizer layer: SDDP runs, summaries, policies, simulations, value functions, stopping."""
import json
import logging
import math
import os
import tempfile
import time
import unittest
from statistics import NormalDist as StandardNormal
import warnings

import numpy as np

from _models import inventory_model, random_demand_lattice, random_demand_process
from fast_sddp import (AutoregressiveModel, Averager, ConstantDist, DecisionProblem, DynamicOptimizer, IndependentProcess,
                       Lattice, NormalDist, Simulation, Solution, TimeSeriesSample, rand, set_log_level)
from fast_sddp import _fast_sddp

T = 12


def newsvendor(T=T, p=1.1, c=0.9, h=0.1):
    """Inventory problem of the getting-started example (inventory bounded by 100)."""
    b, s, I = ([None] * T for _ in range(3))
    demand = rand("demand")
    model = DecisionProblem()
    I[0] = model.add_variable(0, "I", lb=0, ub=100)
    for t in range(1, T):
        I[t] = model.add_variable(t, "I", lb=0, ub=100)
        b[t] = model.add_variable(t, "b", lb=0)
        s[t] = model.add_variable(t, "s", lb=0)
    model.obj = -c * I[0] + sum((p * s[t] - c * b[t] - h * (I[t - 1] - s[t])) for t in range(1, T))
    for t in range(1, T):
        I[t] == I[t - 1] + b[t] - s[t]
        s[t] <= I[t - 1]
        s[t] <= demand
    return model


def demand_process():
    return IndependentProcess("demand", distribution=NormalDist(mean=20.0, std=4.0), initial_state=[20.0])


def hydro(T=8, init_r=1300.0, g_max=990.0, r_max=5200.0, d=1000.0, cost=40.0):
    problem = DecisionProblem()
    problem.maximize = False
    for t in range(T):
        r = problem.add_variable(t, "r", lb=0, ub=r_max)
        g = problem.add_variable(t, "g", lb=0, ub=g_max)
        s = problem.add_variable(t, "s", lb=0)
        h = problem.add_variable(t, "h", lb=0, obj=cost)
        r == init_r - g - s + rand("inflow")
        g + h == d
        init_r = r
    return problem


def inflow_process():
    # ln x' = 0.5 ln x + N(0.5 ln 600, 0.3^2): stationary around 600, always positive
    return AutoregressiveModel("inflow", initial_state=600.0, lag_coefficients=0.5,
                               error=NormalDist(mean=0.5 * math.log(600.0), std=0.3), kind="log")


class Newsvendor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = newsvendor()
        cls.process = demand_process()
        cls.opt = DynamicOptimizer(cls.model, cls.process, nodes_per_stage=30, seed=7, num_threads=2)
        cls.status = cls.opt.solve()

    def test_converged(self):
        self.assertEqual(self.status, "BOUNDS_CONVERGED")
        summary = self.opt.summary
        self.assertEqual(list(summary.columns), ["optimistic_bound", "policy_value", "std_error", "sample_size",
                                                 "variance_ratio", "seconds", "num_cuts", "num_archived",
                                                 "num_solves", "num_replay_solves", "primal_delta", "dual_delta",
                                                 "fresh_test", "test_value", "test_std_error", "test_sample_size",
                                                 "test_variance_ratio", "status"])
        self.assertFalse(summary["variance_ratio"].isna().all())          # the control variate (the default)
        self.assertTrue((summary["num_replay_solves"] == 0).all())
        # the test columns: the sample of the test in the row of its iteration, empty (NaN, 0) elsewhere
        fresh = summary["fresh_test"] != "NONE"
        self.assertEqual(str(summary["test_sample_size"].dtype), "int64")
        self.assertTrue(summary.loc[~fresh, ["test_value", "test_std_error", "test_variance_ratio"]].isna().all().all())
        self.assertTrue((summary.loc[~fresh, "test_sample_size"] == 0).all())
        tests = self.opt.convergence_tests
        self.assertEqual(list(tests.index), list(summary.index[fresh]))
        np.testing.assert_array_equal(summary.loc[fresh, "test_value"], tests["mean"])
        np.testing.assert_array_equal(summary.loc[fresh, "test_sample_size"], tests["sample_size"])
        np.testing.assert_array_equal(summary.loc[fresh, "test_variance_ratio"], tests["variance_ratio"])
        self.assertEqual(summary.index.name, "iteration")
        self.assertEqual(summary["status"].iloc[-1], self.status)
        last = summary.iloc[-1]
        self.assertLess(abs(last.optimistic_bound - last.policy_value), 0.05 * abs(last.optimistic_bound))
        self.assertAlmostEqual(self.opt.optimistic_bound(), last.optimistic_bound, places=6)
        self.assertEqual(len(self.opt.forward_objective), summary.index[-1])
        self.assertEqual(self.opt.lattice.nodes_per_stage, [1] + [30] * (T - 1))
        self.assertIs(self.opt.process, self.process)       # the process of the lattice is attached
        options = self.opt.options
        self.assertEqual(options["seed"], 7)
        self.assertEqual(options["risk_measure"], "expectation")
        self.assertEqual(json.loads(json.dumps(options)), options)

    def test_first_stage_solution(self):
        sol = self.opt.policy.get_first_stage_solution()
        self.assertIsInstance(sol, Solution)
        self.assertEqual(list(sol.decisions), ["I"])
        self.assertEqual(list(sol.shadow_prices), ["I"])
        self.assertGreater(sol.decisions["I"], 10.0)
        self.assertLess(sol.decisions["I"], 30.0)
        # value of one more unit of stock: between the purchase cost and the sales price plus holding
        self.assertGreater(sol.shadow_prices["I"], 0.5)
        self.assertLess(sol.shadow_prices["I"], 1.3)
        # stage-0 objective: purchase cost 0.9 plus the holding cost 0.1 charged on I(t=0) at stage 1
        self.assertAlmostEqual(sol.stage_objective, -1.0 * sol.decisions["I"], places=6)
        self.assertAlmostEqual(sol.objective, self.opt.optimistic_bound(), places=6)
        self.assertEqual(sol.state.names, ["demand"])
        self.assertIsInstance(str(sol), str)
        nxt = self.opt.policy.get_solution(1, {"demand": 25.0}, resources=sol)
        self.assertEqual(set(nxt.decisions), {"I", "b", "s"})
        self.assertLessEqual(nxt.decisions["s"], min(25.0, sol.decisions["I"]) + 1e-7)
        same = self.opt.policy.get_solution(1, [25.0], resources={"I": sol.decisions["I"]})
        self.assertAlmostEqual(same.stage_objective, nxt.stage_objective, places=7)
        self.assertEqual(self.opt.resource_names(0), ["I"])
        self.assertEqual(self.opt.resource_names(T - 1), [])

    def test_simulation(self):
        sim = self.opt.policy.simulate(sample_size=200, seed=3)
        self.assertIsInstance(sim, Simulation)
        self.assertEqual((sim.sample_size, sim.num_stages), (200, T))
        self.assertEqual(repr(sim), "Simulation(sample_size=200, num_stages=%d)" % T)
        df = sim.df
        self.assertEqual(list(df.index.names), ["path", "stage"])
        self.assertEqual(len(df), 200 * T)
        self.assertEqual(list(df.columns.get_level_values(0).unique()),
                         ["stage_objective", "decisions", "shadow_prices", "state"])
        self.assertEqual(list(df.decisions.columns), ["I", "b", "s"])
        self.assertTrue(math.isnan(df.decisions.b.loc[(0, 0)]))
        self.assertTrue(math.isnan(df.shadow_prices.I.loc[(0, T - 1)]))
        self.assertEqual(sim.stage_objective.shape, (200, T))
        self.assertEqual(sim.decisions["I"].shape, (200, T))
        np.testing.assert_allclose(sim.total_objective,
                                   df.stage_objective.stage_objective.groupby(level="path").sum().values)
        np.testing.assert_allclose(sim.total_objective, sim.stage_objective.sum(axis=1))
        self.assertLess(abs(sim.total_objective.mean() - self.opt.optimistic_bound()),
                        0.05 * abs(self.opt.optimistic_bound()))
        self.assertEqual(sorted(sim.decisions.keys()), ["I", "b", "s"])
        sim.set_date_range("2024-01-01", freq="MS")
        self.assertEqual(sim.df.index.names, ["path", "datetime"])
        out = self.opt.policy.simulate(sample_size=50, process=self.process, seed=5, num_stages=6)
        self.assertEqual(out.stage_objective.shape, (50, 6))
        paths = TimeSeriesSample(np.full((4, T, 1), 20.0), ["demand"])
        hist = self.opt.policy.simulate_paths(paths)
        self.assertEqual(hist.stage_objective.shape, (4, T))
        np.testing.assert_allclose(hist.state["demand"], 20.0)

    def test_plots(self):
        import matplotlib
        matplotlib.use("Agg")
        sim = self.opt.policy.simulate(sample_size=20, seed=1)
        for kind in ("spaghetti", "fanchart", "boxplot"):
            self.assertIsNotNone(sim.plot_stage_objective(kind=kind, cumsum=True))
        self.assertIsNotNone(sim.plot_decision("I"))
        self.assertIsNotNone(sim.plot_shadow_price("I"))
        self.assertIsNotNone(sim.plot_state("demand", kind="spaghetti"))
        self.assertIsNotNone(self.opt.lattice.plot("demand"))
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        ax = sim.plot_decision("I")
        self.assertEqual((ax.get_xlabel(), ax.get_ylabel()), ("stage", "I"))
        self.assertFalse(ax.spines["top"].get_visible())
        self.assertEqual(sim.plot_stage_objective(cumsum=True).get_ylabel(), "cumulative objective")
        _, ax = plt.subplots()
        ax.set_ylabel("mine")
        self.assertEqual(sim.plot_shadow_price("I", ax=ax).get_ylabel(), "mine")   # labels are kept
        # dates on the x axis are shown as dates (not as day numbers)
        sim.set_date_range("2024-01-01", freq="MS")
        ax = sim.plot_stage_objective()
        self.assertIsInstance(ax.xaxis.get_major_formatter(), mdates.ConciseDateFormatter)
        ax = sim.plot_stage_objective(kind="boxplot")
        self.assertEqual(ax.get_xticklabels()[1].get_text(), "2024-02")
        plt.close("all")

    def test_plot_convergence(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = self.opt.summary
        k = s.index.to_numpy()
        fresh = (s.fresh_test != "NONE").to_numpy()   # the rows of the convergence checks
        self.assertTrue(fresh[-1])
        # every row reports the window, the row of a check also its test paths in the test columns
        window = np.minimum(k, self.opt.options["window_size"])
        np.testing.assert_array_equal(s.sample_size.to_numpy(), window)
        np.testing.assert_array_equal(s.test_sample_size.to_numpy()[fresh], self.opt.convergence_tests.sample_size)
        ax = self.opt.plot_convergence()
        bound, policy = ax.lines[:2]                # the bound and the window estimate
        marks, caps, bars = ax.containers[0].lines  # the estimates of the tests: dots, caps and intervals
        np.testing.assert_array_equal(bound.get_xdata(), k)
        np.testing.assert_array_equal(bound.get_ydata(), s.optimistic_bound.to_numpy())
        np.testing.assert_array_equal(policy.get_xdata(), k)              # the window at every iteration
        np.testing.assert_array_equal(policy.get_ydata(), s.policy_value.to_numpy())
        np.testing.assert_array_equal(marks.get_xdata(), k[fresh])
        np.testing.assert_array_equal(marks.get_ydata(), s.test_value.to_numpy()[fresh])
        # the intervals are drawn over the dots in a darker shade, with caps, clipped at the top and the
        # bottom of the axes but not at the sides (the dot at the last iteration is complete)
        from matplotlib.colors import to_rgb
        self.assertEqual(len(caps), 2)
        ax.figure.canvas.draw()
        axes_box = ax.get_window_extent()
        for artist in (marks,) + tuple(caps) + tuple(bars):
            box = artist.get_clip_box()
            self.assertTrue(artist.get_clip_on())
            self.assertAlmostEqual(box.y0, axes_box.y0, delta=1e-6)
            self.assertAlmostEqual(box.y1, axes_box.y1, delta=1e-6)
            self.assertLess(box.x0, axes_box.x0)
            self.assertGreater(box.x1, axes_box.x1)
        for artist in tuple(caps) + tuple(bars):
            self.assertGreater(artist.get_zorder(), marks.get_zorder())
        dark = np.array(to_rgb(bars[0].get_color()[0]))
        self.assertTrue(np.all(dark < np.array(to_rgb(marks.get_color()))))
        # legend, filled row by row: the curves and the checks, then the tolerance and the band
        labels = ["Upper bound", "Lower bound", "Convergence check", "Tolerance (5 %)", "Confidence band ($\\gamma$ = 95 %)"]
        # (the legend pads its columns with empty entries)
        self.assertEqual(sorted(t.get_text() for t in ax.get_legend().get_texts() if t.get_text()), sorted(labels))
        self.assertEqual((ax.get_xlabel(), ax.get_ylabel()), ("iteration", "objective"))
        # the band starts with the first full window, its ends are the one-sided bounds of the check
        band, = [c for c in ax.collections if c.get_label().startswith("Confidence band")]
        self.assertEqual(band.get_paths()[0].vertices[:, 0].min(), 20.0)
        z = 1.6448536269514722
        top = band.get_paths()[0].vertices
        row = s.loc[k[fresh & (k >= 20)][0]]         # the window of a row with a test is in the band too
        self.assertTrue(np.isclose(top[:, 1], row.policy_value + z * row.std_error).any())
        # the tolerance band hangs below the bound, gap_tolerance * |bound| wide
        tol, = [c for c in ax.collections if c.get_label().startswith("Tolerance")]
        ys = tol.get_paths()[0].vertices[:, 1]
        self.assertTrue(np.isclose(ys, row.optimistic_bound * (1 - 0.05)).any())
        # the artists carry their labels: a reference line joins them in a new legend
        ax.axhline(s.optimistic_bound.iloc[-1], ls=":", label="reference")
        self.assertEqual(ax.legend().get_texts()[0].get_text(), "Upper bound")
        self.assertEqual({t.get_text() for t in ax.get_legend().get_texts()}, set(labels) | {"reference"})
        # "auto" frames the later iterations: the first bound is out of view, the last values in
        lo, hi = ax.get_ylim()
        self.assertGreater(s.optimistic_bound.iloc[0], hi)
        self.assertTrue(lo < s.optimistic_bound.iloc[-1] < hi and lo < s.policy_value.iloc[-1] < hi)
        self.assertTrue(lo < s.test_value.iloc[-1] < hi)
        ax = self.opt.plot_convergence(ylim=None, x="SECONDS", confidence=0.9, legend="lower right")
        self.assertGreaterEqual(ax.get_ylim()[1], s.optimistic_bound.iloc[0])
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), s.seconds.to_numpy())   # the bound
        self.assertIn("Confidence band ($\\gamma$ = 90 %)", [t.get_text() for t in ax.get_legend().get_texts()])
        ax = self.opt.plot_convergence(ylim=(0.0, 1.0), show_fresh=False, legend=False)
        self.assertEqual(ax.get_ylim(), (0.0, 1.0))
        self.assertIsNone(ax.get_legend())
        self.assertEqual(len(ax.lines), 2)
        _, ax = plt.subplots()
        self.assertIs(self.opt.plot_convergence(ax=ax), ax)
        for kwargs, error in (({"x": "time"}, ValueError), ({"confidence": 1.0}, ValueError),
                              ({"confidence": "high"}, TypeError), ({"ylim": (1.0,)}, ValueError),
                              ({"ylim": "tight"}, ValueError), ({"show_fresh": 1}, TypeError)):
            with self.subTest(**kwargs), self.assertRaises(error):
                self.opt.plot_convergence(**kwargs)
        with self.assertRaises(TypeError):
            self.opt.plot_convergence("seconds")
        plt.close("all")
        with self.assertRaises(ValueError):                 # before the first iteration
            DynamicOptimizer(self.model, self.process, nodes_per_stage=3, seed=1).plot_convergence()
        # a risk-averse bound refers to the risk-adjusted objective; short runs get a band throughout
        averse = DynamicOptimizer(self.model, self.process, nodes_per_stage=3, seed=1, risk_measure="nested_cvar",
                                  cvar_alpha=0.2, cvar_lambda=0.5, max_iterations=5)
        averse.solve()
        ax = averse.plot_convergence(legend="lower right")
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        self.assertEqual(texts[:2], ["Upper bound (risk-adjusted)", "Policy value"])   # no bound, no tolerance
        self.assertFalse(any(t.startswith("Tolerance") for t in texts))
        band, = [c for c in ax.collections if c.get_label().startswith("Confidence band")]
        self.assertEqual(band.get_paths()[0].vertices[:, 0].min(), 2.0)   # row 1 has no std_error
        # the look does not depend on rcParams: only the y grid, fully opaque
        with matplotlib.rc_context({"axes.grid": True, "grid.alpha": 0.25}):
            _, ax = plt.subplots()
            self.opt.plot_convergence(ax=ax)
            self.assertFalse(any(g.get_visible() for g in ax.get_xgridlines()))
            self.assertTrue(all(g.get_visible() and g.get_alpha() == 1.0 for g in ax.get_ygridlines()))
        plt.close("all")

    @staticmethod
    def _pool_state(opt):
        """Per non-leaf node: active cuts (oldest first) and the value function at every stored point."""
        core, out = opt._sddp, {}
        for t in range(core.num_stages - 1):
            pts = core.points(t)
            for i in range(opt.lattice.nodes_per_stage[t]):
                _, g, c = core.cuts(t, i)
                stored = core.stored_points(t, i)
                values = (c[None, :] + pts[stored] @ g.T).max(axis=1) if len(c) and stored else np.zeros(0)
                out[(t, i)] = (g, c, list(stored), values)
        return out

    def _check_restored(self, src, dst, exported):
        """(a) same bound within 1e-12 relative, (b) every exported cut active, (c) same values at
        every stored point."""
        ref = src.optimistic_bound()
        self.assertLessEqual(abs(dst.optimistic_bound() - ref), 1e-12 * max(1.0, abs(ref)))
        a, b = self._pool_state(src), self._pool_state(dst)
        data = json.loads(exported)
        for (t, i), (g, c, stored, values) in a.items():
            g2, c2, stored2, values2 = b[(t, i)]
            key = str(src.lattice._inner.global_index(t, i))
            self.assertEqual(len(c2), len(data[key]))
            self.assertEqual(dst._sddp.num_archived(t, i), 0)
            np.testing.assert_array_equal(g2, g)
            np.testing.assert_allclose(c2, c, rtol=1e-14, atol=1e-12)
            self.assertEqual(stored2, stored)
            np.testing.assert_allclose(values2, values, rtol=1e-12, atol=1e-12)

    def test_value_function_round_trip(self):
        vf = self.opt.export_value_function()
        data = json.loads(vf)
        self.assertEqual(len(data), 1 + 30 * (T - 2) + 1)   # non-leaf nodes and the trial points
        tp = data["trial_points"]
        self.assertEqual(set(tp), {"stages", "nodes", "anchors"})
        self.assertEqual(sorted(tp["stages"], key=int), [str(t) for t in range(T - 1)])
        self.assertEqual(tp["stages"]["0"]["names"], ["I"])
        cut = data["0"][0]
        self.assertEqual(set(cut), {"objval", "decision", "gradient"})
        self.assertEqual(list(cut["decision"]), ["I"])
        fresh = DynamicOptimizer(self.model, self.opt.lattice, seed=8, num_threads=1)
        self.assertNotAlmostEqual(fresh.optimistic_bound(), self.opt.optimistic_bound(), places=3)
        with self.assertLogs("fast_sddp", level="INFO") as log:
            fresh.import_value_function(vf)
        self.assertIn("with trial points", "\n".join(log.output))
        self._check_restored(self.opt, fresh, vf)
        again = json.loads(fresh.export_value_function())
        self.assertEqual(again.keys(), data.keys())
        self.assertEqual(again["trial_points"], tp)
        # export -> import -> train -> export -> import
        fresh.iterate(10)
        later = fresh.export_value_function()
        self.assertGreater(len(json.loads(later)["trial_points"]["stages"]["1"]["points"]),
                           len(tp["stages"]["1"]["points"]))
        third = DynamicOptimizer(self.model, self.opt.lattice, seed=9, num_threads=1)
        third.import_value_function(later)
        self._check_restored(fresh, third, later)
        root = self.opt.get_value_function(0, [20.0])
        x = [cut["decision"]["I"]]
        # maximization: the value function is concave, the minimum over its cuts
        self.assertAlmostEqual(root.get_value(x), min(c["objval"] + c["gradient"]["I"] * (x[0] - c["decision"]["I"])
                                                      for c in data["0"]), places=6)
        self.assertEqual(root.size, len(data["0"]))
        self.assertEqual(len(root.get_slope(x)), 1)

    def test_binary_value_function(self):
        """save_value_function / load_value_function: exact round trip, same bound as the JSON import,
        clear errors for another lattice, another model and a truncated file."""
        with tempfile.TemporaryDirectory() as d:
            path = self.opt.save_value_function(os.path.join(d, "vf.bin"))
            fresh = DynamicOptimizer(self.model, self.opt.lattice, seed=8, num_threads=1)
            fresh.iterate(2)
            info = fresh.load_value_function(path)
            self.assertEqual(info["cut_selection"], self.opt.options["cut_selection"])
            self.assertFalse(info["has_archive"])
            a, b = self._pool_state(self.opt), self._pool_state(fresh)
            # a shared pool (independent demand, share_cuts) is stored once
            self.assertEqual(info["num_cuts"], sum(len(v[1]) for (t, i), v in a.items()
                                                   if i == 0 or not self.opt._sddp.shared_pool(t)))
            for key, (g, c, stored, values) in a.items():
                g2, c2, stored2, values2 = b[key]
                np.testing.assert_array_equal(g2, g)
                np.testing.assert_array_equal(c2, c)   # exact intercepts
                self.assertEqual(stored2, stored)
                np.testing.assert_array_equal(values2, values)
            self.assertEqual(fresh.optimistic_bound(), self.opt.optimistic_bound())
            # the JSON import of the same value function gives the same bound
            via_json = DynamicOptimizer(self.model, self.opt.lattice, seed=9, num_threads=1)
            via_json.import_value_function(self.opt.export_value_function())
            self.assertLessEqual(abs(via_json.optimistic_bound() - fresh.optimistic_bound()),
                                 1e-12 * abs(fresh.optimistic_bound()))
            fresh.iterate(3)
            # another lattice (same node counts), another model, a truncated file
            other_lat = Lattice.from_process(self.process, num_stages=T, nodes_per_stage=30,
                                             placement_sample_size=2000, transition_sample_size=2000, seed=5)
            other = DynamicOptimizer(self.model, other_lat, seed=8, num_threads=1)
            with self.assertRaisesRegex(RuntimeError, "different lattice"):
                other.load_value_function(path)
            shorter = DynamicOptimizer(newsvendor(T=T - 1), self.opt.lattice, seed=8, num_threads=1)
            with self.assertRaisesRegex(RuntimeError, "model with %d stages, this model has %d" % (T, T - 1)):
                shorter.load_value_function(path)
            with open(path, "rb") as f:
                data = f.read()
            with open(path, "wb") as f:
                f.write(data[:len(data) // 2])
            bound = fresh.optimistic_bound()
            with self.assertRaisesRegex(RuntimeError, "truncated"):
                fresh.load_value_function(path)
            self.assertEqual(fresh.optimistic_bound(), bound)

    def test_binary_lattice_and_value_function(self):
        """A value function saved with a lattice loads into an optimizer on the reloaded lattice."""
        with tempfile.TemporaryDirectory() as d:
            lat = Lattice.load(self.opt.lattice.save(os.path.join(d, "lattice.bin")))
            vf = self.opt.save_value_function(os.path.join(d, "vf.bin"))
            other = DynamicOptimizer(self.model, lat, seed=8, num_threads=1)
            other.load_value_function(vf)
            self.assertEqual(other.optimistic_bound(), self.opt.optimistic_bound())

    def test_value_function_without_trial_points(self):
        """Files without "trial_points" (older files): imported cuts are pinned."""
        data = json.loads(self.opt.export_value_function())
        del data["trial_points"]
        fresh = DynamicOptimizer(self.model, self.opt.lattice, seed=8, num_threads=1)
        with self.assertLogs("fast_sddp", level="INFO") as log:
            fresh.import_value_function(json.dumps(data))
        self.assertIn("without trial points", "\n".join(log.output))
        self.assertAlmostEqual(fresh.optimistic_bound(), self.opt.optimistic_bound(), places=6)
        for key, cuts in data.items():
            t, i = fresh._node_of(key)
            self.assertEqual(fresh._sddp.num_cuts(t, i), len(cuts))
        # the trial points of the import are the anchors; export -> import keeps the value function
        exported = fresh.export_value_function()
        fresh.iterate(5)
        other = DynamicOptimizer(self.model, self.opt.lattice, seed=9, num_threads=1)
        other.import_value_function(json.loads(fresh.export_value_function()))   # the parsed dict
        self.assertLessEqual(abs(other.optimistic_bound() - fresh.optimistic_bound()),
                             1e-12 * abs(fresh.optimistic_bound()))
        self.assertIn("trial_points", json.loads(exported))


class BoundTestSymmetry(unittest.TestCase):
    """The convergence check is the same for a maximization and for the same problem written as a
    minimization (negated objective): the runs mirror each other row by row. Before the fix the
    minimization check stopped after one batch of test paths, whatever the precision."""

    @staticmethod
    def problem(maximize, T=8, p=1.1, c=0.9, h=0.1):
        m = DecisionProblem("inventory")
        I = [m.add_variable(0, "I", lb=0, ub=100)] + [None] * (T - 1)
        obj = -c * I[0]
        for t in range(1, T):
            I[t] = m.add_variable(t, "I", lb=0, ub=100)
            b, s = m.add_variable(t, "b", lb=0), m.add_variable(t, "s", lb=0)
            I[t] == I[t - 1] + b - s
            s <= I[t - 1]
            s <= rand("D")
            obj += p * s - c * b - h * (I[t - 1] - s)
        m.obj = obj if maximize else -obj
        m.maximize = maximize
        return m

    def test_minimisation_mirrors_maximisation(self):
        demand = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=1.0,
                                     error=NormalDist(mean=-0.02, std=0.2), kind="log")
        for cv in (False, True):
            runs = {}
            for maximize in (True, False):
                opt = DynamicOptimizer(self.problem(maximize), demand, nodes_per_stage=10, seed=1, gap_tolerance=0.02,
                                       max_iterations=800, control_variate=cv)
                runs[maximize] = (opt.solve(), opt.summary)
            (st_max, a), (st_min, b) = runs[True], runs[False]
            with self.subTest(control_variate=cv):
                self.assertEqual(st_max, "BOUNDS_CONVERGED")
                self.assertEqual(st_min, st_max)
                self.assertEqual(list(a.index), list(b.index))
                self.assertEqual(list(a.status), list(b.status))
                self.assertEqual(list(a.fresh_test), list(b.fresh_test))
                np.testing.assert_array_equal(a.sample_size, b.sample_size)
                np.testing.assert_array_equal(a.test_sample_size, b.test_sample_size)
                np.testing.assert_allclose(a.optimistic_bound, -b.optimistic_bound, rtol=1e-12)
                np.testing.assert_allclose(a.policy_value, -b.policy_value, rtol=1e-12)
                np.testing.assert_allclose(a.test_value, -b.test_value, rtol=1e-12)    # NaN where no test ran
                if not cv:   # the final classic test needed several batches of test paths in both senses
                    self.assertGreater(int(b.test_sample_size.iloc[-1]), 100)


class StoppingRules(unittest.TestCase):
    """The stopping rules of the user guide's section "Stopping rules": one summary row and one
    check of the rules per iteration, a screen after every iteration and tests at least
    window_size iterations apart (the waiting period), the target theta = v +- gap_tolerance |v|
    without a slack, and training that does not depend on the checks."""

    @staticmethod
    def constant_demand():
        # demand 6 at stages 1 and 2: a lattice with one node per stage
        return IndependentProcess("d", distribution=ConstantDist(6.0), initial_state=0.0)

    def test_one_row_per_iteration(self):
        lattice = random_demand_lattice()
        runs = []
        for every in (1, 3):
            opt = DynamicOptimizer(inventory_model(3), lattice, seed=2, num_threads=2, min_iterations=9,
                                   max_iterations=9, log_interval=every)
            set_log_level(1)                           # the default
            with self.assertLogs("fast_sddp", level="INFO") as cm:
                self.assertEqual(opt.solve(), "ITERATION_LIMIT")
            logged = [int(m.split()[0]) for m in (r.getMessage() for r in cm.records) if m.split()[0].isdigit()]
            runs.append((opt.summary.drop(columns="seconds"), logged))
        (a, logged_a), (b, logged_b) = runs
        self.assertEqual(a.index.tolist(), list(range(1, 10)))
        self.assertEqual(a.status.tolist(), ["UNFINISHED"] * 8 + ["ITERATION_LIMIT"])
        self.assertTrue(a.equals(b))                 # log_interval changes the log only
        self.assertEqual(logged_a, list(range(1, 10)))
        self.assertEqual(logged_b, [3, 6, 9])
        # iterate(n) adds n rows and returns the last; the default is one iteration
        opt = DynamicOptimizer(inventory_model(3), lattice, seed=2, num_threads=2)
        row = opt.iterate(4)
        self.assertEqual((row["iteration"], len(opt.summary)), (4, 4))
        self.assertEqual(opt.iterate()["iteration"], 5)
        self.assertEqual(opt.summary.index.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(opt.summary["sample_size"].tolist(), [1, 2, 3, 4, 5])   # the window so far

    def test_screen_every_iteration(self):
        # The forward objective is 19.9, 78, 16.44 and then 16 (up to round-off) at every iteration; the
        # bound is 16 from iteration 3 on. A window of iterations >= 3 passes the screen (target
        # 16.8), and the test paths, all equal, confirm the bound at the same row.
        demand = self.constant_demand()
        # min_iterations above the window: the first screen at min_iterations, where the run stops
        opt = DynamicOptimizer(inventory_model(3), demand, seed=1, num_threads=2, window_size=5, min_iterations=9,
                               bound_test_initial_sample_size=7)
        self.assertEqual(opt.lattice.nodes_per_stage, [1, 1, 1])
        self.assertEqual(opt.solve(), "BOUNDS_CONVERGED")
        s = opt.summary
        self.assertEqual(s.index.tolist(), list(range(1, 10)))
        self.assertEqual(s.sample_size.tolist(), [1, 2, 3, 4, 5, 5, 5, 5, 5])   # the window in every row
        self.assertEqual(s.test_sample_size.tolist(), [0] * 8 + [7])            # the sample of the test paths
        # the first screen, at the window size 4, fails (window 1..4), and so does the next one
        # (window 2..5): a failed screen has no waiting period. The screen at 6 (window 3..6)
        # passes, and the run stops at 6, not a multiple of the window.
        opt = DynamicOptimizer(inventory_model(3), demand, seed=1, num_threads=2, window_size=4, min_iterations=1,
                               bound_test_initial_sample_size=7)
        self.assertEqual(opt.solve(), "BOUNDS_CONVERGED")
        s, y = opt.summary, opt.forward_objective
        self.assertEqual(s.index[-1], 6)
        theta = 16.0 * 1.05
        self.assertGreater(y[1], theta)              # iteration 2, in the windows 1..4 and 2..5
        self.assertLess(y[2:6].max(), theta)
        self.assertEqual(s.sample_size.tolist(), [1, 2, 3, 4, 4, 4])
        self.assertEqual(s.test_sample_size.tolist(), [0, 0, 0, 0, 0, 7])
        # solve() again: the windows 4..7 to 6..9 would pass, but they lie in the waiting period of
        # the test at 6; the screen at 10 passes and stops the run
        self.assertEqual(opt.solve(), "BOUNDS_CONVERGED")
        self.assertEqual(opt.summary.index[-1], 10)
        self.assertEqual(opt.summary.sample_size.tolist()[6:], [4, 4, 4, 4])
        self.assertEqual(opt.summary.test_sample_size.tolist()[6:], [0, 0, 0, 7])

    def test_tests_apart(self):
        # The log (log_interval far above the run) shows exactly the rows of tests. A screen passes
        # when the upper end m + z s / sqrt(w) of the mean of its window reaches the target
        # theta_k = v_k + gap |v_k|: a test runs at every iteration k >= w outside the waiting
        # period whose window passes, at none whose window fails, and at none in the waiting period
        # (k - last test < w, or k - last test < g * last test with the relative spacing g = 0.1, the
        # default); windows within 1e-12 of theta_k are not checked (round-off).
        w, n = 3, 150
        opt = DynamicOptimizer(inventory_model(3), random_demand_lattice(), seed=11, num_threads=2, window_size=w,
                               min_iterations=1, log_interval=10 ** 9, gap_tolerance=0.03,
                               bound_test_initial_sample_size=10, bound_test_max_sample_size=40,
                               control_variate=False, bound_test_schedule=0)   # the classic screen alone
        set_log_level(1)
        with self.assertLogs("fast_sddp", level="INFO") as cm:
            opt.iterate(n)
        tests = [int(m.split()[0]) for m in (r.getMessage() for r in cm.records) if m.split()[0].isdigit()]
        s, y = opt.summary, opt.forward_objective
        self.assertGreaterEqual(len(tests), 10)
        self.assertGreaterEqual(min(tests), w)
        self.assertGreaterEqual(min(np.diff(tests)), w)                 # at least w iterations apart
        self.assertTrue(any(k % w for k in tests))                     # not only at multiples of w
        failed = [k for k in tests if s.status[k] == "UNFINISHED"]
        self.assertGreaterEqual(len(failed), 3)                        # tests that did not stop the run
        self.assertTrue(any(k + w in tests for k in failed))           # the waiting period is w - 1 iterations
        self.assertTrue((s.status[[k for k in s.index if k not in tests]] == "UNFINISHED").all())
        z = StandardNormal().inv_cdf(0.95)
        self.assertEqual(opt.options["bound_test_spacing"], 0.1)
        last, forced, unchecked = 0, 0, 0
        for k in range(1, n + 1):
            if k < w or k - last < w or (last and k - last < 0.1 * last * (1.0 - 1e-12)):
                self.assertNotIn(k, tests)
            else:
                v = s.optimistic_bound[k]
                theta = v + 0.03 * abs(v)
                window = y[k - w:k]
                upper = window.mean() + z * window.std(ddof=1) / np.sqrt(w)
                margin = 1e-12 * max(1.0, abs(theta))
                if upper <= theta - margin:
                    self.assertIn(k, tests)
                    forced += 1
                elif upper > theta + margin:
                    self.assertNotIn(k, tests)
                else:
                    unchecked += 1
            if k in tests:
                last = k
        self.assertGreaterEqual(forced, 3)
        self.assertEqual(unchecked, 0)

    def test_target_has_no_slack(self):
        # theta = v + gap_tolerance |v| exactly, and the comparison is not strict: the forward
        # objectives and the test paths equal the bound 16 or exceed it by round-off (4e-15 with
        # some builds). gap_tolerance = 1e-12 accepts the round-off at the first screen. With
        # gap_tolerance = 0 a screen and a test pass exactly when their upper confidence bound is not
        # above 16, so the run stops at the first screen without round-off (its certified gap is
        # then 0) and never with it (no test before the schedule's 50)
        for gap in (0.0, 1e-12):
            opt = DynamicOptimizer(inventory_model(3), self.constant_demand(), seed=1, num_threads=2, window_size=3,
                                   min_iterations=6, max_iterations=30, gap_tolerance=gap)
            status = opt.solve()
            v = opt.summary.optimistic_bound.iloc[-1]
            self.assertEqual(v, 16.0)
            self.assertTrue((opt.forward_objective[3:] >= v).all())
            self.assertTrue((opt.forward_objective[3:] < v * (1 + 1e-12)).all())
            if gap == 0.0 and status == "ITERATION_LIMIT":
                self.assertEqual((len(opt.summary), len(opt.convergence_tests)), (30, 0))
                self.assertTrue((opt.forward_objective[3:] > v).any())
            else:
                self.assertEqual((status, len(opt.summary)), ("BOUNDS_CONVERGED", 6))
                self.assertLessEqual(opt.convergence_tests["certified_gap"].iloc[-1], gap)

    def test_checks_do_not_change_the_training(self):
        lattice, process = random_demand_lattice(), random_demand_process()
        for kw in (dict(), dict(cut_selection="activity", activity_window=3), dict(forward_pass="all_nodes"),
                   dict(forward_pass="all_nodes", cut_selection="activity", activity_window=3),
                   dict(forward_on_process=True), dict(forward_on_process=True, cut_selection="activity",
                                                       activity_window=3)):
            with self.subTest(**kw):
                source = dict(process=process, lattice=lattice) if kw.get("forward_on_process") else \
                    dict(process=lattice)
                runs = []
                for checks in (dict(window_size=3, gap_tolerance=10.0, bound_test_initial_sample_size=20),
                               dict(window_size=4, gap_tolerance=0.2, log_interval=2),
                               dict(bound_test=False)):
                    opt = DynamicOptimizer(inventory_model(3), seed=5, num_threads=2, min_iterations=1, **source,
                                           **checks, **kw)
                    for _ in range(18):
                        opt.iterate()
                    runs.append(opt)
                fresh = runs[0].summary.fresh_test != "NONE"
                self.assertTrue((runs[0].summary.test_sample_size[fresh] == 20).all())
                self.assertGreater(fresh.sum(), 2)                    # the checks simulated test paths
                self.assertTrue((np.diff(fresh.index[fresh]) >= 3).all())   # at least window_size apart
                for other in runs[1:]:
                    np.testing.assert_array_equal(other.forward_objective, runs[0].forward_objective)
                    for column in ("optimistic_bound", "num_cuts", "num_archived"):
                        np.testing.assert_array_equal(other.summary[column], runs[0].summary[column])

    def test_removed_options_and_status(self):
        lattice = random_demand_lattice()
        for name, value in (("summary_interval", 5), ("delta_threshold", 0.0), ("primal_delta_threshold", 1e-3),
                            ("dual_delta_threshold", 1e-3)):
            with self.subTest(option=name), self.assertRaises(TypeError):
                DynamicOptimizer(inventory_model(3), lattice, **{name: value})
        opt = DynamicOptimizer(inventory_model(3), lattice, log_interval=7)
        self.assertEqual(opt.options["log_interval"], 7)
        self.assertNotIn("summary_interval", opt.options)
        self.assertFalse(any("delta" in key for key in opt.options))
        self.assertFalse(hasattr(_fast_sddp.SddpOptions(), "primal_delta_threshold"))
        with self.assertRaises(ValueError):
            DynamicOptimizer(inventory_model(3), lattice, log_interval=0)
        # no delta test: no DELTA_CONVERGED status, in the code or the documentation
        from fast_sddp import optimizer
        self.assertEqual(optimizer._TERMINAL, ("BOUNDS_CONVERGED", "TIME_LIMIT", "ITERATION_LIMIT", "INTERRUPTED"))
        for doc in (DynamicOptimizer.__doc__, DynamicOptimizer.solve.__doc__, DynamicOptimizer.status.__doc__,
                    DynamicOptimizer.summary.__doc__):
            self.assertNotIn("DELTA_CONVERGED", doc)
            self.assertNotIn("delta test", doc)
        # the deltas stay as diagnostics: NaN in the first row, then the change since the previous row
        opt.iterate(3)
        self.assertTrue(math.isnan(opt.summary.primal_delta.iloc[0]))
        self.assertTrue((opt.summary.primal_delta.iloc[1:] >= 0).all())


    def test_samples_double(self):
        # the sample of a test starts with bound_test_initial_sample_size test paths and doubles
        # with every batch, cut at bound_test_max_sample_size
        demand = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=1.0,
                                     error=NormalDist(mean=-0.02, std=0.2), kind="log")
        for cap in (100000, 150):
            allowed = {min(100 * 2 ** j, cap) for j in range(11)}
            opt = DynamicOptimizer(BoundTestSymmetry.problem(True), demand, nodes_per_stage=10, seed=1,
                                   gap_tolerance=0.01, max_iterations=400, bound_test_initial_sample_size=100,
                                   bound_test_max_sample_size=cap)
            opt.solve()
            s = opt.summary
            np.testing.assert_array_equal(s.sample_size, np.minimum(s.index.to_numpy(), 20))   # the window in every row
            fresh = s.test_sample_size.to_numpy()[(s.fresh_test != "NONE").to_numpy()]          # the samples of the tests
            with self.subTest(cap=cap):
                self.assertGreater(len(fresh), 0)
                self.assertTrue(set(fresh.astype(int).tolist()) <= allowed, sorted(set(fresh.tolist())))
        self.assertGreater(int(fresh.max()), 100)              # a test that needed a second batch
        with self.assertRaises(ValueError):
            DynamicOptimizer(inventory_model(3), random_demand_lattice(), bound_test_initial_sample_size=0)


class ConvergencePlotZoom(unittest.TestCase):
    """ylim="auto": the bound and the policy estimates of the rows from k0 = max(w, min(ceil(K / 10) + w,
    ceil(K / 2))) on (K the last iteration, w the window size; ceil(K / 2) while no window is full), with
    6 % of the span added below and above; the bands and the intervals do not set the range."""

    @staticmethod
    def summary(K=50, w=20, fresh_at=()):
        import pandas as pd
        k = np.arange(1, K + 1)
        bound = 40.0 + 30.0 / k                              # falls towards 40
        value = 38.0 - 20.0 / k                              # rises towards 38
        error = np.where(k < 30, 5.0, 0.5)                   # wide early bands
        sample = np.minimum(k, w)
        for j in fresh_at:
            sample[j - 1], error[j - 1] = 100, 0.1
        return pd.DataFrame({"optimistic_bound": bound, "policy_value": value, "std_error": error,
                             "sample_size": sample, "seconds": k * 0.01}, index=pd.Index(k, name="iteration"))

    def plot(self, summary, w=20):
        import matplotlib
        matplotlib.use("Agg")
        from fast_sddp.plotting import _plot_convergence
        return _plot_convergence(summary, window_size=w, maximize=True, risk_adjusted=False, confidence=0.95)

    def expected(self, summary, w=20):
        k = summary.index.to_numpy()
        K = int(k[-1])
        late = k >= (max(w, min(-(-K // 10) + w, -(-K // 2))) if K >= w else -(-K // 2))
        v = np.concatenate([summary["optimistic_bound"].to_numpy()[late], summary["policy_value"].to_numpy()[late]])
        pad = 0.06 * (v.max() - v.min())
        return v.min() - pad, v.max() + pad

    def test_rule(self):
        import matplotlib.pyplot as plt
        for K, fresh_at in ((50, ()), (50, (50,)), (100, (60, 100)), (300, (100, 200)), (44, ()), (30, ()), (12, ())):
            with self.subTest(K=K, fresh=fresh_at):
                s = self.summary(K, fresh_at=fresh_at)
                np.testing.assert_allclose(self.plot(s).get_ylim(), self.expected(s), rtol=1e-12)
        # K = 50: the rows from 25 = ceil(50 / 10) + 20 on, the first whose window lies after the first tenth;
        # the bound and the estimate of row 25 set the range, the wide bands of rows 25 .. 29 do not
        lo, hi = self.plot(self.summary(50)).get_ylim()
        span = (40.0 + 30.0 / 25) - (38.0 - 20.0 / 25)
        np.testing.assert_allclose((lo, hi), (38.0 - 20.0 / 25 - 0.06 * span, 40.0 + 30.0 / 25 + 0.06 * span))
        # K = 44: ceil(44 / 10) + 20 = 25 lies beyond ceil(44 / 2) = 22, so the frame starts at 22
        lo, hi = self.plot(self.summary(44)).get_ylim()
        span = (40.0 + 30.0 / 22) - (38.0 - 20.0 / 22)
        np.testing.assert_allclose((lo, hi), (38.0 - 20.0 / 22 - 0.06 * span, 40.0 + 30.0 / 22 + 0.06 * span))
        plt.close("all")


class ScheduledTests(unittest.TestCase):
    """Scheduled tests in addition to the screen (bound_test_schedule, default 50): from
    iteration s_j on (50, 100, 200, ...) a test is due until any test runs."""

    @staticmethod
    def fresh_tests(opt):
        s = opt.summary
        return [(int(k), t) for k, t in zip(s.index, s.fresh_test) if t != "NONE"]

    def test_screen_never_passes(self):
        # With gap_tolerance 0 and confidence level 1 the classic screen asks every forward cost of
        # the window to lie below the lower bound, which none does here: only the scheduled tests run.
        kw = dict(seed=5, min_iterations=1, gap_tolerance=0.0, confidence_level=1.0, control_variate=False,
                  bound_test_initial_sample_size=10, bound_test_max_sample_size=40)
        opt = DynamicOptimizer(inventory_model(3), random_demand_lattice(), num_threads=2, **kw)
        self.assertEqual(opt.options["bound_test_schedule"], 50)
        opt.iterate(210)
        self.assertEqual(self.fresh_tests(opt), [(50, "SCHEDULE"), (100, "SCHEDULE"), (200, "SCHEDULE")])
        self.assertTrue((opt.summary.status == "UNFINISHED").all())
        # the rows of tests report the window and, in the test columns, the sample of the test paths
        self.assertEqual(opt.summary.sample_size[[50, 100, 200]].tolist(), [20, 20, 20])
        self.assertEqual(opt.summary.test_sample_size[[50, 100, 200]].tolist(), [40, 40, 40])
        off = DynamicOptimizer(inventory_model(3), random_demand_lattice(), num_threads=2, bound_test_schedule=0, **kw)
        off.iterate(210)
        self.assertEqual(self.fresh_tests(off), [])
        np.testing.assert_array_equal(off.summary.optimistic_bound, opt.summary.optimistic_bound)   # same training
        late = DynamicOptimizer(inventory_model(3), random_demand_lattice(), num_threads=2, bound_test_schedule=30,
                                **dict(kw, min_iterations=70))
        late.iterate(130)
        # the first check at 70 satisfies 30 and 60; the next is due at 120
        self.assertEqual(self.fresh_tests(late), [(70, "SCHEDULE"), (120, "SCHEDULE")])
        with self.assertRaises(ValueError):
            DynamicOptimizer(inventory_model(3), random_demand_lattice(), bound_test_schedule=-1)

    def test_rule_with_a_passing_screen(self):
        # The screen passes now and then (window 3, gap 3 %), s_1 = 10: tests only where a check can
        # run (after the waiting period and the relative spacing of 10 %), a scheduled one only when
        # due, never a due test left pending where a check can run.
        w = 3
        for cv in (False, True):
            opt = DynamicOptimizer(inventory_model(3), random_demand_lattice(), seed=11, num_threads=2, window_size=w,
                                   min_iterations=1, gap_tolerance=0.03, bound_test_initial_sample_size=10,
                                   bound_test_max_sample_size=40, bound_test_schedule=10, control_variate=cv)
            opt.iterate(150)
            last, due_at, cleared, scheduled = 0, 10, 0, 0
            for k, trigger in zip(opt.summary.index, opt.summary.fresh_test):
                can = k >= w and k - last >= w and (last == 0 or k - last >= 0.1 * last * (1.0 - 1e-12))
                due = k >= due_at
                with self.subTest(control_variate=cv, iteration=k):
                    if not can:
                        self.assertEqual(trigger, "NONE")
                    elif due:
                        self.assertNotEqual(trigger, "NONE")
                    if trigger == "SCHEDULE":
                        self.assertTrue(due)
                scheduled += trigger == "SCHEDULE"
                cleared += trigger == "SCREEN" and due
                if trigger != "NONE":
                    last = k
                    while due_at <= k:
                        due_at *= 2
            self.assertGreaterEqual(cleared, 1)
            if not cv:
                self.assertGreaterEqual(scheduled, 1)

    def test_threads(self):
        """Rows bit-identical for 1, 2, 4 and 8 threads, with and without the control variate."""
        cols = ["optimistic_bound", "policy_value", "std_error", "sample_size", "variance_ratio", "num_solves",
                "fresh_test", "test_value", "test_std_error", "test_sample_size", "test_variance_ratio", "status"]
        for cv in (False, True):
            frames = []
            for threads in (1, 2, 4, 8):
                opt = DynamicOptimizer(inventory_model(3), random_demand_lattice(), seed=5, num_threads=threads,
                                       min_iterations=1, gap_tolerance=0.0, confidence_level=1.0,
                                       bound_test_initial_sample_size=10, bound_test_max_sample_size=40,
                                       control_variate=cv)
                opt.iterate(110)
                frames.append(opt.summary[cols])
            for f in frames[1:]:
                with self.subTest(control_variate=cv):
                    self.assertTrue(f.equals(frames[0]))
            # the level 1 (z = +infinity) lets a screen pass only without spread, which neither the
            # costs nor their adjusted values (the bound up to round-off) have: scheduled tests only
            self.assertEqual(set(frames[0].fresh_test), {"NONE", "SCHEDULE"})


class Options(unittest.TestCase):
    def test_cut_selection(self):
        model, proc = newsvendor(T=4), demand_process()
        lat = Lattice.from_process(proc, num_stages=4, nodes_per_stage=5,
                                   placement_sample_size=2000, transition_sample_size=2000, seed=1)
        # values in any case, reported in lower case
        names = {"DOMINANCE": "dominance", "dominance": "dominance", "LEVEL1": "level1", "Level1": "level1",
                 "Activity": "activity", "OFF": "off"}
        for name, rule in names.items():
            opt = DynamicOptimizer(model, lat, cut_selection=name, seed=3, num_threads=1)
            self.assertEqual(opt.options["cut_selection"], rule)
        default = DynamicOptimizer(model, lat, seed=3, num_threads=1)
        self.assertEqual(default.options["cut_selection"], _fast_sddp.SddpOptions().cut_selection)
        self.assertEqual(default.options["activity_window"], 50)
        for rule in ("SOMETIMES", "OPTIMAL"):
            with self.assertRaises(ValueError):
                DynamicOptimizer(model, lat, cut_selection=rule)
        with self.assertRaises(ValueError):
            DynamicOptimizer(model, lat, cut_selection="activity", activity_window=0)
        runs = {}
        for name in ("dominance", "level1", "activity", "off"):
            opt = DynamicOptimizer(model, lat, cut_selection=name, seed=3, num_threads=1, min_iterations=40,
                                   max_iterations=40, log_interval=10, cut_impact_tolerance=1e-9,
                                   cut_coef_tolerance=1e-9, max_archived_cuts=-1, activity_window=2)
            self.assertEqual(opt.solve(), "ITERATION_LIMIT")
            summary = opt.summary
            self.assertIn("num_archived", summary.columns)
            self.assertEqual(list(summary.columns).index("num_archived"), list(summary.columns).index("num_cuts") + 1)
            runs[name] = summary.iloc[-1]
        self.assertGreater(runs["level1"].num_archived, 0)
        self.assertGreater(runs["activity"].num_archived, 0)
        self.assertEqual(runs["dominance"].num_archived, 0)
        self.assertEqual(runs["off"].num_archived, 0)
        self.assertLessEqual(runs["dominance"].num_cuts, runs["off"].num_cuts)
        self.assertLess(runs["level1"].num_cuts, runs["off"].num_cuts)
        # all selections give the same bound up to the solver tolerance
        for name in ("dominance", "level1", "activity"):
            self.assertAlmostEqual(runs[name].optimistic_bound, runs["off"].optimistic_bound,
                                   delta=1e-3 * abs(runs["off"].optimistic_bound))

    def test_value_function_across_rules(self):
        """A value function exported under one rule imports under every rule with the same bound."""
        model, proc = newsvendor(T=4), demand_process()
        lat = Lattice.from_process(proc, num_stages=4, nodes_per_stage=5,
                                   placement_sample_size=2000, transition_sample_size=2000, seed=1)
        for source in ("dominance", "level1", "activity", "off"):
            opt = DynamicOptimizer(model, lat, cut_selection=source, seed=3, num_threads=1)
            opt.iterate(30)
            vf, bound = opt.export_value_function(), opt.optimistic_bound()
            stages = json.loads(vf)["trial_points"]["stages"]
            self.assertGreater(len(stages["1"]["points"]), 0)
            for target in ("dominance", "level1", "activity", "off"):
                other = DynamicOptimizer(model, lat, cut_selection=target, seed=4, num_threads=1)
                other.import_value_function(vf)
                self.assertLessEqual(abs(other.optimistic_bound() - bound), 1e-9 * max(1.0, abs(bound)),
                                     "%s -> %s" % (source, target))
                other.iterate(5)

    def test_kwargs(self):
        model, proc = newsvendor(T=4), demand_process()
        lat = Lattice.from_process(proc, num_stages=4, nodes_per_stage=5,
                                   placement_sample_size=2000, transition_sample_size=2000, seed=1)
        with self.assertRaises(TypeError):                  # an unknown keyword
            DynamicOptimizer(model, lat, no_such_option=1)
        with self.assertRaises(ValueError):
            DynamicOptimizer(model, lat, risk_measure="nested_cvar")
        with self.assertRaises(ValueError):                 # a lattice as the process attaches no process
            DynamicOptimizer(model, lat, forward_on_process=True)
        # the multi-path forward pass was removed
        for value in ("multi_path", "MULTI_PATH", "unknown"):
            with self.assertRaises(ValueError):
                DynamicOptimizer(model, lat, forward_pass=value)
        for value in ("unknown", "cvar"):
            with self.assertRaises(ValueError):
                DynamicOptimizer(model, lat, risk_measure=value, cvar_alpha=0.1, cvar_lambda=0.5)
        # option values in any case
        upper = DynamicOptimizer(model, lat, forward_pass="ALL_NODES", risk_measure="NESTED_CVAR",
                                 cvar_alpha=0.1, cvar_lambda=0.5, replay_interval=2, replay_selection="Recent")
        self.assertEqual([upper.options[k] for k in ("forward_pass", "risk_measure", "replay_selection")],
                         ["all_nodes", "nested_cvar", "recent"])
        # keywords that are not options, and the old name of a renamed option
        for kw in (dict(unknown_option=1), dict(bound_test_batch_size=100), dict(process=proc)):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                with self.assertRaises(TypeError):
                    DynamicOptimizer(model, lat, **kw)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            DynamicOptimizer(model, lat, lp_options={"scaling": False, "presolve": True})
            self.assertEqual(len(w), 1)
            self.assertIn("presolve", str(w[0].message))
        opt = DynamicOptimizer(model, lat, max_iterations=7, seed=3, forward_pass="all_nodes", cut_selection="off")
        self.assertEqual(opt.solve(), "ITERATION_LIMIT")
        self.assertEqual(opt.summary.index[-1], 7)
        # the options of a run repeat it: the same options, the same bounds
        again = DynamicOptimizer(model, lat, **json.loads(json.dumps(opt.options)))
        self.assertEqual(again.options, opt.options)
        self.assertEqual(again.solve(), "ITERATION_LIMIT")
        self.assertEqual(again.summary["optimistic_bound"].tolist(), opt.summary["optimistic_bound"].tolist())
        self.assertEqual(Averager(model, proc).num_stages, model.num_stages)

    def test_stop_ends_background_solve(self):
        model, proc = newsvendor(T=6), demand_process()
        lat = Lattice.from_process(proc, num_stages=6, nodes_per_stage=10,
                                   placement_sample_size=2000, transition_sample_size=2000, seed=1)
        opt = DynamicOptimizer(model, lat, min_iterations=10 ** 7, seed=1)
        opt.solve(background=True)
        time.sleep(0.3)
        self.assertTrue(opt.is_running)
        opt.stop()
        opt.join(30)
        self.assertFalse(opt.is_running)
        self.assertEqual(opt.status, "INTERRUPTED")
        n = opt.summary.index[-1]
        opt.iterate(2)   # a stopped optimizer can continue
        self.assertEqual(opt.summary.index[-1], n + 2)

    def test_keyboard_interrupt(self):
        import os
        import signal
        import threading
        model, proc = newsvendor(T=6), demand_process()
        lat = Lattice.from_process(proc, num_stages=6, nodes_per_stage=10,
                                   placement_sample_size=2000, transition_sample_size=2000, seed=1)
        opt = DynamicOptimizer(model, lat, min_iterations=10 ** 7, seed=1)
        timer = threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGINT))
        timer.start()
        status = opt.solve()   # Ctrl-C ends the run cleanly
        timer.join()
        self.assertEqual(status, "INTERRUPTED")
        self.assertEqual(opt.summary["status"].iloc[-1], "INTERRUPTED")

    def test_forward_on_process(self):
        model, proc = newsvendor(T=5), demand_process()
        lat = Lattice.from_process(proc, num_stages=5, nodes_per_stage=8,
                                   placement_sample_size=4000, transition_sample_size=4000, seed=2)
        opt = DynamicOptimizer(model, proc, lattice=lat, forward_on_process=True, seed=4, max_iterations=30)
        status = opt.solve()
        self.assertIn(status, ("ITERATION_LIMIT", "BOUNDS_CONVERGED"))
        self.assertTrue(opt.options["forward_on_process"])
        base = DynamicOptimizer(model, lat, seed=4, max_iterations=30)
        base.solve()
        self.assertAlmostEqual(opt.optimistic_bound(), base.optimistic_bound(),
                               delta=0.02 * abs(base.optimistic_bound()))

    def test_logging(self):
        model, proc = newsvendor(T=3), demand_process()
        lat = Lattice.from_process(proc, num_stages=3, nodes_per_stage=3,
                                   placement_sample_size=500, transition_sample_size=500, seed=1)
        opt = DynamicOptimizer(model, lat, seed=1)
        set_log_level(1)
        with self.assertLogs("fast_sddp", level="INFO") as cm:
            opt.iterate(5)                         # logs row 5 (log_interval 5)
            replay = DynamicOptimizer(model, lat, seed=1, replay_interval=1, min_iterations=2, max_iterations=2,
                                      log_interval=1)
            self.assertEqual(replay.solve(), "ITERATION_LIMIT")
        lines = [record.getMessage() for record in cm.records]
        header = [line for line in lines if line.split()[:3] == ["iter", "bound", "policy"]]
        self.assertEqual(len(header), 2)
        self.assertIn("replays", header[1])
        self.assertIn("status ITERATION_LIMIT", lines)
        # the progress lines (headers and rows) fit in 100 characters
        rows = [line for line in lines if line.split() and line.split()[0].isdigit()]
        self.assertEqual(len(rows), 3)
        for line in header + rows:
            self.assertLessEqual(len(line), 100, line)


class Hydro(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T = 8
        cls.problem = hydro(cls.T)
        cls.lattice = Lattice.from_process(inflow_process(), num_stages=cls.T, nodes_per_stage=10,
                                           placement_sample_size=10000, transition_sample_size=10000, seed=3)

    def run_risk(self, **kwargs):
        opt = DynamicOptimizer(self.problem, self.lattice, seed=5, max_iterations=40, **kwargs)
        opt.solve()
        return opt

    def test_nested_cvar(self):
        neutral = self.run_risk()
        cvar = self.run_risk(risk_measure="nested_cvar", cvar_alpha=0.1, cvar_lambda=0.5)
        worst = self.run_risk(risk_measure="worst_case")
        self.assertEqual(cvar.status, "ITERATION_LIMIT")
        e_n, e_c, e_w = (o.optimistic_bound() for o in (neutral, cvar, worst))
        self.assertGreater(e_n, 0.0)   # costs (minimization)
        self.assertGreaterEqual(e_c, e_n - 1e-6 * e_n)
        self.assertGreaterEqual(e_w, e_c - 1e-6 * e_c)
        sol = cvar.policy.get_first_stage_solution()
        self.assertEqual(list(sol.decisions), ["r", "g", "s", "h"])
        self.assertEqual(list(sol.shadow_prices), ["r"])
        self.assertLessEqual(sol.shadow_prices["r"], 1e-9)   # water has a non-positive cost slope
        self.assertAlmostEqual(sol.decisions["g"] + sol.decisions["h"], 1000.0, places=6)
        sim = cvar.policy.simulate(100, seed=2)
        self.assertTrue((sim.total_objective > 0).all())
        self.assertEqual(cvar.options["risk_measure"], "nested_cvar")


if __name__ == "__main__":
    unittest.main()
