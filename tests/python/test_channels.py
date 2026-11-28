"""The Python-C++ data channels: results shared with the core without copies, bulk model building,
pandas and polars views of the results (polars tests are skipped when polars is not installed)."""
import gc
import importlib.util
import subprocess
import sys
import unittest

import numpy as np

from fast_sddp import DecisionProblem, Lattice, TimeSeriesSample, rand

from _models import converge, inventory_model, optimizer, random_demand_lattice, reservoir_lattice, reservoir_model

HAVE_POLARS = importlib.util.find_spec("polars") is not None


class SimulationBlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lattice = random_demand_lattice()
        cls.opt = optimizer(inventory_model(3), cls.lattice, seed=7, threads=2)
        converge(cls.opt)
        cls.sim = cls.opt.policy.simulate(400, seed=5)

    def test_arrays_are_views_of_one_block(self):
        sim = self.sim
        block = sim._block
        self.assertEqual(block.shape, (1 + 3 + 2 + 1 + 1, 400, 3))
        self.assertTrue(block.flags.c_contiguous)
        for arr in [sim.stage_objective] + list(sim.decisions.values()) + list(sim.duals.values()) + \
                list(sim.shadow_prices.values()) + list(sim.state.values()):
            self.assertEqual(arr.shape, (400, 3))
            self.assertTrue(np.shares_memory(arr, block))
        # the block owns the core's memory: it outlives the optimizer's policy objects
        objective = sim.stage_objective.copy()
        del sim
        gc.collect()
        np.testing.assert_array_equal(self.sim.stage_objective, objective)

    def test_dataframe_wraps_the_block(self):
        df = self.sim.df
        self.assertEqual(df.shape, (400 * 3, 8))
        self.assertEqual(list(df.index.names), ["path", "stage"])
        self.assertEqual(df.columns.tolist()[:2], [("stage_objective", "stage_objective"), ("decisions", "q")])
        self.assertTrue(np.shares_memory(df[("decisions", "I")].to_numpy(), self.sim._block))
        np.testing.assert_array_equal(df.loc[(7, 2), ("decisions", "I")], self.sim.decisions["I"][7, 2])
        np.testing.assert_array_equal(df.stage_objective.to_numpy().reshape(400, 3), self.sim.stage_objective)
        self.assertEqual(list(df.decisions.columns), ["q", "I", "u"])

    def test_simulate_paths_reads_samples_in_place(self):
        sample = self.sim.paths
        again = self.opt.policy.simulate_paths(sample)
        np.testing.assert_array_equal(again.stage_objective, self.sim.stage_objective)
        # longer paths are cut to the problem's stages
        longer = np.concatenate([sample.values, sample.values[:, :1]], axis=1)
        np.testing.assert_array_equal(self.opt.policy.simulate_paths(longer).stage_objective, self.sim.stage_objective)

    @unittest.skipUnless(HAVE_POLARS, "polars is not installed")
    def test_polars_wide_and_long(self):
        import polars as pl
        wide = self.sim.to_polars()
        self.assertEqual(wide.columns, ["path", "stage", "stage_objective", "decisions.q", "decisions.I", "decisions.u",
                                        "duals.init", "duals.bal", "shadow_prices.I", "state.d"])
        self.assertEqual(wide.height, 1200)
        np.testing.assert_array_equal(wide["decisions.I"].to_numpy().reshape(400, 3), self.sim.decisions["I"])
        row = wide.filter((pl.col("path") == 7) & (pl.col("stage") == 2))
        self.assertEqual(row["stage_objective"].item(), self.sim.stage_objective[7, 2])
        tidy = self.sim.to_polars(long=True, kinds=["decisions", "shadow_prices"])
        self.assertEqual(tidy.columns, ["path", "stage", "kind", "name", "value"])
        self.assertEqual(tidy.height, 400 * 3 * 3 + 400 * 2)               # no NaN entries (last-stage shadow price)
        v = tidy.filter((pl.col("kind") == "shadow_prices") & (pl.col("path") == 3) & (pl.col("stage") == 1))
        self.assertEqual(v["value"].item(), self.sim.shadow_prices["I"][3, 1])
        self.sim.set_date_range("2026-01-01", freq="MS")
        try:
            self.assertEqual(str(self.sim.to_polars()["stage"].dtype)[:8], "Datetime")
        finally:
            self.sim._index = None
            self.sim._df = None
        with self.assertRaises(ValueError):
            self.sim.to_polars(kinds=["costs"])

    @unittest.skipUnless(HAVE_POLARS, "polars is not installed")
    def test_polars_other_tables(self):
        nodes = self.lattice.to_polars()
        self.assertEqual(nodes.columns, ["stage", "node", "index", "probability", "d"])
        self.assertEqual(nodes.height, self.lattice.num_nodes)
        arcs = self.lattice.to_polars("transitions")
        self.assertEqual(arcs.height, 3 + 9)
        self.assertAlmostEqual(arcs.filter(arcs["from_index"] == 1)["probability"].sum(), 1.0, places=12)
        summary = self.opt.summary_to_polars()
        self.assertEqual(summary.columns, ["iteration"] + list(self.opt.summary.columns))
        np.testing.assert_array_equal(summary["optimistic_bound"].to_numpy(),
                                      self.opt.summary["optimistic_bound"].to_numpy())
        tss = self.sim.paths.to_polars()
        self.assertEqual(tss.columns, ["path", "stage", "d"])


class LatticeViews(unittest.TestCase):
    def test_views_are_read_only_and_keep_the_lattice(self):
        lat = reservoir_lattice(4, 5, 3)
        inner = lat._inner
        values, prob, (ptr, idx, val, _) = inner.values(2), inner.prob(2), inner.transitions(1)
        for a in (values, prob, ptr, idx, val):
            self.assertFalse(a.flags.writeable)
        with self.assertRaises(ValueError):
            values[0, 0] = 1.0
        self.assertTrue(np.shares_memory(inner.values(2), values))           # no copy per call
        expected = values.copy()
        del lat, inner
        gc.collect()
        np.testing.assert_array_equal(values, expected)                     # the view keeps the core alive

    def test_simulate_matches_node_paths(self):
        lat = reservoir_lattice(4, 5, 3)
        nodes = lat._inner.sample_paths(50, 9)
        sample = lat.simulate(50, seed=9)
        for t in range(4):
            np.testing.assert_array_equal(sample.values[:, t, :], lat._inner.values(t)[nodes[:, t]])
        self.assertFalse(sample.values.flags.writeable)
        with self.assertRaises(ValueError):
            sample.values[0, 0, 0] = 1.0


class ModelBuilding(unittest.TestCase):
    def test_linear_constraints_in_bulk(self):
        # the same problem with expressions and with add_constraints: identical LPs
        def build(bulk):
            m = DecisionProblem("bulk")
            m.maximize = False
            prev = None
            for t in range(3):
                x = m.add_variables(t, size=3, prefix="x", lb=0, ub=[4.0, 5.0, 6.0], obj=[1.0, 2.0, 3.0])
                s = m.add_variable(t, "s", lb=0, ub=10.0, obj=0.1)
                cols = list(x) + [s] + ([prev] if prev is not None else [])
                A = np.zeros((2, len(cols)))
                A[0, :3] = 1.0
                A[0, 3] = -1.0
                if prev is not None:
                    A[0, 4] = 1.0
                A[1, 1:3] = [2.0, -1.0]
                if bulk:
                    m.add_constraints(cols, A, ["==", "<="], [rand("d") if t else 3.0, 1.0],
                                      names=["bal", None])
                else:
                    for r, (sense, rhs, name) in enumerate((("==", rand("d") if t else 3.0, "bal"),
                                                            ("<=", 1.0, None))):
                        e = sum((A[r, j] * cols[j] for j in range(len(cols)) if A[r, j]), 0.0 * cols[0])
                        c = (e == rhs) if sense == "==" else (e <= rhs)
                        if name:
                            m.add_constraint(c, name)
                prev = s
            return m
        a, b = build(False), build(True)
        self.assertEqual(str(a), str(b))
        self.assertEqual(a.to_dict(), b.to_dict())
        lattice = Lattice.from_arrays("d", values=[[0.0], [1.0, 2.0], [1.0, 2.0]],
                                      transitions=[[[0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]])
        oa, ob = optimizer(a, lattice), optimizer(b, lattice)
        self.assertEqual(oa.iterate(10)["optimistic_bound"], ob.iterate(10)["optimistic_bound"])
        self.assertEqual(oa.resource_names(0), ["s"])

    @unittest.skipUnless(importlib.util.find_spec("scipy") is not None, "scipy is not installed")
    def test_bulk_errors_and_sparse_input(self):
        import scipy.sparse as sp
        m = DecisionProblem()
        x = m.add_variables(0, size=3, lb=0, prefix="x")
        rows = m.add_constraints(x, sp.csr_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 1.0]])), "GEQ", [1.0, 2.0])
        self.assertEqual([str(c) for c in rows], ["x_0(t=0) + 2.0 x_2(t=0) >= 1.0", "x_2(t=0) >= 2.0"])
        self.assertEqual(rows[0].name, "")
        with self.assertRaises(ValueError):
            m.add_constraints(x, np.zeros((1, 3)), "<=", 1.0)               # empty row
        with self.assertRaises(ValueError):
            m.add_constraints(x, np.ones((1, 2)), "<=", 1.0)                 # wrong width
        with self.assertRaises(ValueError):
            m.add_constraints(x, np.ones((1, 3)), "<>", 1.0)
        other = DecisionProblem().add_variable(0, "y", lb=0)
        with self.assertRaises(ValueError):
            m.add_constraints([other], np.ones((1, 1)), "<=", 1.0)

    def test_many_variables_scale_linearly(self):
        # variable lookup by (stage, name) is a hash lookup: 20 000 variables in well under a second
        import time
        m = DecisionProblem()
        t0 = time.perf_counter()
        for k in range(20000):
            m.add_variable(k % 10, "v%d" % k, lb=0, ub=1.0)
        self.assertLess(time.perf_counter() - t0, 2.0)
        self.assertEqual(m.get_variable(3, "v13").name, "v13")
        with self.assertRaises(ValueError):
            m.add_variable(3, "v13", lb=0)


class Imports(unittest.TestCase):
    def test_import_does_not_load_pandas_or_matplotlib(self):
        code = "import sys, fast_sddp; print(sorted(m for m in ('pandas', 'matplotlib', 'polars') if m in sys.modules))"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                             env={**__import__("os").environ, "PYTHONPATH": ":".join(sys.path)})
        self.assertEqual(out.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
