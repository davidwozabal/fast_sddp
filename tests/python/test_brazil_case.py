"""Discounting of the Brazilian case (cases/brazil): the case's discount factor in run.py's optimizer
options and in the benchmark variants (benchmarks/cases/brazil50.py, brazil_small.py), the discounted
and undiscounted totals that run.py stores (and its gap to the bound, for risk-neutral runs only), and
the check by which figures.py and bench_channels.py use only runs of
the current data files and the case's discount factor. The TS model (MSPPy's TS.ipynb): its data,
noise process, stage problems and lattice, a short training, MSPPy's recursion of the inflow states on
simulated paths and on the historical windows, run.py --model ts, the skipping of TS runs by
figures.py and bench_channels.py, and a fingerprint of the MC model, which the TS model must not
change."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BRAZIL = os.path.join(REPO, "cases", "brazil")
BENCH = os.path.join(REPO, "benchmarks")
HAVE_DATA = all(os.path.exists(os.path.join(BRAZIL, "data", f)) for f in ("hydro.csv", "hist_0.csv"))


def _module(name, path):
    """The module of the file `path`, imported under `name` (the case's scripts have generic names)."""
    if name not in sys.modules:
        if BRAZIL not in sys.path:
            sys.path.insert(0, BRAZIL)
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _case():
    return _module("case", os.path.join(BRAZIL, "case.py"))


def _bench_cases():
    """benchmarks/cases/brazil50.py and brazil_small.py (brazil_small imports `cases.brazil50`)."""
    if BENCH not in sys.path:
        sys.path.insert(0, BENCH)
    from cases import brazil50, brazil_small
    return brazil50, brazil_small


def _msppy_parameters():
    """exp_mu (12, 4), gamma (12, 4) and sigma (12, 4, 4) read from the CSV files with numpy alone
    (header row and first column skipped), independently of case.py."""
    def read(name):
        return np.loadtxt(os.path.join(BRAZIL, "data", name), delimiter=",", skiprows=1, encoding="utf-8-sig")[:, 1:]
    return read("exp_mu.csv"), read("gamma.csv"), np.stack([read("sigma_%d.csv" % m) for m in range(12)])


def _msppy_inflows(noise, initial, exp_mu, gamma):
    """The inflow states of MSPPy's TS.ipynb along noise paths (paths, T, 4): inflow_now = initial at
    t = 0; for t >= 1 its sampler's coef = -noise gamma[t%12] exp_mu[t%12] / exp_mu[(t-1)%12] and
    rhs = noise (1 - gamma[t%12]) exp_mu[t%12] in inflow_now + coef inflow_past = rhs. The stage-0
    factor noise[:, 0] scales the initial inflow (1 in MSPPy's model)."""
    a = np.empty_like(noise)
    a[:, 0] = noise[:, 0] * initial
    for t in range(1, noise.shape[1]):
        coef = -noise[:, t] * gamma[t % 12] * exp_mu[t % 12] / exp_mu[(t - 1) % 12]
        rhs = noise[:, t] * (1 - gamma[t % 12]) * exp_mu[t % 12]
        a[:, t] = rhs - coef * a[:, t - 1]
    return a


def _timing(case, **changes):
    """A timing record of run.py for the current case, with `changes` applied (None removes a key)."""
    t = {"data_sha256": case.data_fingerprint(), "discount_factor": case.DISCOUNT_FACTOR, "train_wall_s": 1.0,
         "train_cpu_s": 2.0, "final_lb": 1.0e8, "solves": 100, "cuts": 10, "solves_per_s": 100.0}
    for k, v in changes.items():
        if v is None:
            t.pop(k, None)
        else:
            t[k] = v
    return t


@unittest.skipUnless(HAVE_DATA, "cases/brazil/data is not available")
class Constant(unittest.TestCase):
    def test_msppy_discount_factor(self):
        case = _case()
        self.assertEqual(case.DISCOUNT_FACTOR, 0.9906)
        brazil50, _ = _bench_cases()
        self.assertEqual(brazil50.DISCOUNT_FACTOR, case.DISCOUNT_FACTOR)

    def test_discounted_total(self):
        case = _case()
        c = np.arange(1.0, 25.0).reshape(2, 12)
        expected = [sum(c[p, t] * 0.9906 ** t for t in range(12)) for p in range(2)]
        np.testing.assert_allclose(case.discounted_total(c), expected, rtol=1e-14)
        np.testing.assert_array_equal(case.discounted_total(c, 1.0), c.sum(axis=1))
        self.assertEqual(case.discounted_total(c)[0], (c[0] * 0.9906 ** np.arange(12)).sum())


@unittest.skipUnless(HAVE_DATA, "cases/brazil/data is not available")
class Options(unittest.TestCase):
    """run.py and the benchmark variants optimise the case with its discount factor."""

    def test_run_optimizer_options(self):
        case = _case()
        run = _module("brazil_run", os.path.join(BRAZIL, "run.py"))
        a = run.parse_args([])
        self.assertEqual(a.discount, case.DISCOUNT_FACTOR)
        for argv in ([], ["--risk", "cvar"], ["--forward", "all-nodes"], ["--replay-interval", "5"]):
            self.assertEqual(run.optimizer_options(run.parse_args(argv), None)["discount_factor"],
                             case.DISCOUNT_FACTOR, argv)
        self.assertEqual(run.optimizer_options(run.parse_args(["--discount", "1"]), 2)["discount_factor"], 1.0)

    def test_optimizer_gets_the_discount(self):
        """The options of run.py build an optimizer whose discount factor is the case's."""
        from fast_sddp import DynamicOptimizer
        case = _case()
        run = _module("brazil_run", os.path.join(BRAZIL, "run.py"))
        process = case.build_process(num_stages=3)
        lattice = case.build_lattice(process, nodes_per_stage=2, num_stages=3, lattice_paths=200, num_threads=1)
        a = run.parse_args(["--stages", "3", "--iterations", "2"])
        opt = DynamicOptimizer(case.build_problem(3), process, lattice=lattice, **run.optimizer_options(a, 1))
        self.assertEqual(opt.options["discount_factor"], case.DISCOUNT_FACTOR)

    def test_benchmark_variants(self):
        case = _case()
        for mod in _bench_cases():
            for name, v in mod.variants().items():
                self.assertEqual(v["fast"].get("discount_factor"), case.DISCOUNT_FACTOR, (mod.__name__, name))
        brazil50, brazil_small = _bench_cases()
        self.assertEqual([v["iterations"] for v in brazil50.variants().values()], [300, 200])
        self.assertEqual([v["iterations"] for v in brazil_small.variants().values()], [600, 600])


@unittest.skipUnless(HAVE_DATA, "cases/brazil/data is not available")
class RunOutputs(unittest.TestCase):
    """A short run of run.py (12 stages, 3 nodes): the stored totals are the discounted and the plain
    sums of the stored stage costs, and the timing file records the optimizer's discount factor."""

    @classmethod
    def setUpClass(cls):
        cls.case = _case()
        run = _module("brazil_run", os.path.join(BRAZIL, "run.py"))
        cls.tmp = tempfile.TemporaryDirectory()
        argv = ["--stages", "12", "--nodes", "3", "--iterations", "8", "--lattice-paths", "300", "--sim-paths", "40",
                "--threads", "2", "--no-vf", "--progress", "0", "--tag", "t", "--out", cls.tmp.name]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            run.main(argv)
        cls.stdout = out.getvalue()
        cls.ev = dict(np.load(os.path.join(cls.tmp.name, "py_t_eval.npz")))
        with open(os.path.join(cls.tmp.name, "py_t_timing.json")) as fh:
            cls.timing = json.load(fh)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_discount_recorded(self):
        self.assertEqual(self.timing["model"], "mc")
        self.assertEqual(self.timing["discount_factor"], self.case.DISCOUNT_FACTOR)
        self.assertEqual(self.timing["args"]["discount"], self.case.DISCOUNT_FACTOR)
        self.assertEqual(self.timing["data_sha256"], self.case.data_fingerprint())
        self.assertIsNone(self.case.stale_run_reason(self.timing))

    def test_totals(self):
        gamma = self.case.DISCOUNT_FACTOR
        for pre, n in (("sim", 40), ("hist", None)):
            c = self.ev[pre + "_stage_costs"]
            self.assertEqual(c.shape[1], 12)
            if n is not None:
                self.assertEqual(c.shape[0], n)
            disc = (c * gamma ** np.arange(12)).sum(axis=1)
            np.testing.assert_allclose(self.ev[pre + "_total_discounted"], disc, rtol=1e-13)
            np.testing.assert_allclose(self.ev[pre + "_total_undiscounted"], c.sum(axis=1), rtol=1e-13)
            # costs are positive after stage 0, so discounting lowers every total
            self.assertTrue(np.all(self.ev[pre + "_total_discounted"] < self.ev[pre + "_total_undiscounted"]))
        t = self.timing
        for key in ("sim_total_discounted", "sim_total_undiscounted", "hist_total_discounted",
                    "hist_total_undiscounted"):
            self.assertAlmostEqual(t[key + "_mean"] / self.ev[key].mean(), 1.0, places=13)
        for key in ("sim_total_discounted", "sim_total_undiscounted"):
            x = self.ev[key]
            self.assertAlmostEqual(t[key + "_se"] / (x.std(ddof=1) / np.sqrt(len(x))), 1.0, places=12)
        np.testing.assert_allclose(self.ev["sim_quantiles_discounted"],
                                   np.quantile(self.ev["sim_total_discounted"], self.ev["sim_quantile_levels"]))
        np.testing.assert_allclose(self.ev["sim_quantiles_undiscounted"],
                                   np.quantile(self.ev["sim_total_undiscounted"], self.ev["sim_quantile_levels"]))
        mean = self.ev["sim_total_discounted"].mean()
        self.assertAlmostEqual(t["sim_gap_to_bound"], (mean - self.ev["lower_bound"][-1]) / mean, places=12)
        # months 13-24 do not exist in 12 stages: an empty (zero) sum, undiscounted
        np.testing.assert_array_equal(self.ev["hist_cost_13_24_undiscounted"],
                                      self.ev["hist_stage_costs"][:, 12:24].sum(axis=1))
        self.assertNotIn("sim_costs", self.ev)
        self.assertNotIn("hist_total", self.ev)

    def test_printed(self):
        self.assertIn("discount=%g" % self.case.DISCOUNT_FACTOR, self.stdout)
        self.assertRegex(self.stdout, r"SIM paths=40 .* total cost discounted: mean=.* \(gap to the bound -?[\d.]+%\)")
        self.assertRegex(self.stdout, r"RESULT final_lb=\S+ mean_last8_path=\S+ gap=")
        self.assertRegex(self.stdout, r"HIST windows=\d+ .* total cost discounted: mean=.* undiscounted: mean=")


@unittest.skipUnless(HAVE_DATA, "cases/brazil/data is not available")
class CvarRunOutputs(unittest.TestCase):
    """A short nested-CVaR run of run.py: its bound is the risk-adjusted objective, not an expected
    cost, so run.py stores no gap between the simulated cost and the bound and prints none."""

    def test_no_gap(self):
        run = _module("brazil_run", os.path.join(BRAZIL, "run.py"))
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--risk", "cvar", "--stages", "12", "--nodes", "3", "--iterations", "8", "--lattice-paths",
                    "300", "--sim-paths", "40", "--threads", "2", "--no-vf", "--progress", "4", "--tag", "c",
                    "--out", tmp]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                run.main(argv)
            with open(os.path.join(tmp, "py_c_timing.json")) as fh:
                timing = json.load(fh)
        stdout = out.getvalue()
        self.assertIn("sim_gap_to_bound", timing)
        self.assertIsNone(timing["sim_gap_to_bound"])
        self.assertIn("(the bound is the nested CVaR objective; no gap)", stdout)
        self.assertIn("(bound: nested CVaR objective)", stdout)
        self.assertNotIn("gap to the bound", stdout)
        self.assertNotIn("gap=", stdout)
        self.assertEqual(len(re.findall(r"^iter +\d+ ", stdout, re.M)), 2)
        self.assertNotRegex(stdout, r"(?m)^iter .* gap ")


@unittest.skipUnless(HAVE_DATA, "cases/brazil/data is not available")
class StaleRuns(unittest.TestCase):
    """figures.py and bench_channels.py skip runs of other data files, runs without a
    discount factor (made before the case was discounted) and runs with another discount factor."""

    CASES = {"current": {}, "nodisc": {"discount_factor": None}, "undisc": {"discount_factor": 1.0},
             "olddata": {"data_sha256": "0" * 64}, "nofp": {"data_sha256": None}}

    def test_case_reason(self):
        case = _case()
        self.assertIsNone(case.stale_run_reason(_timing(case)))
        self.assertIn("before the case was discounted", case.stale_run_reason(_timing(case, discount_factor=None)))
        self.assertIn("discount factor 1.0", case.stale_run_reason(_timing(case, discount_factor=1.0)))
        self.assertIn("other data files", case.stale_run_reason(_timing(case, data_sha256="0" * 64)))
        self.assertIn("no data fingerprint", case.stale_run_reason(_timing(case, data_sha256=None)))
        # the model: a record without one is a run of the MC model
        self.assertIsNone(case.stale_run_reason(_timing(case, model="mc")))
        self.assertIn("a run of the TS model", case.stale_run_reason(_timing(case, model="ts")))
        self.assertIsNone(case.stale_run_reason(_timing(case, model="ts"), model="ts"))
        self.assertIn("a run of the MC model", case.stale_run_reason(_timing(case), model="ts"))
        self.assertIn("other data files", case.stale_run_reason(_timing(case, model="ts", data_sha256="0" * 64),
                                                                model="ts"))
        with self.assertRaises(ValueError):
            case.stale_run_reason(_timing(case), model="other")

    def test_figures_and_bench_channels_skip_ts_runs(self):
        """A run of the TS model is not used by figures.py and bench_channels.py, whatever its tag."""
        case = _case()
        figures = _module("brazil_figures", os.path.join(BRAZIL, "figures.py"))
        bench = _module("brazil_bench_channels", os.path.join(BRAZIL, "bench_channels.py"))
        with tempfile.TemporaryDirectory() as tmp:
            for tag, model in (("final_k100", "ts"), ("mc", "mc")):
                with open(os.path.join(tmp, "py_%s_timing.json" % tag), "w") as fh:
                    json.dump(_timing(case, model=model), fh)
            old_out, old_cache = figures.OUT, dict(figures._CURRENT)
            figures.OUT = type(figures.OUT)(tmp)
            figures._CURRENT.clear()
            try:
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.assertIsNone(figures.current_run("final_k100"))
                    self.assertIsNotNone(figures.current_run("mc"))
                self.assertIn("a run of the TS model", err.getvalue())
                self.assertIn("a run of the TS model",
                              bench.stored_run_problem(case, type(figures.OUT)(tmp) / "py_final_k100_timing.json"))
                self.assertIsNone(bench.stored_run_problem(case, type(figures.OUT)(tmp) / "py_mc_timing.json"))
            finally:
                figures.OUT = old_out
                figures._CURRENT.clear()
                figures._CURRENT.update(old_cache)

    def test_figures_and_bench_channels(self):
        case = _case()
        figures = _module("brazil_figures", os.path.join(BRAZIL, "figures.py"))
        bench = _module("brazil_bench_channels", os.path.join(BRAZIL, "bench_channels.py"))
        with tempfile.TemporaryDirectory() as tmp:
            for tag, changes in self.CASES.items():
                with open(os.path.join(tmp, "py_%s_timing.json" % tag), "w") as fh:
                    json.dump(_timing(case, **changes), fh)
            old_out, old_cache = figures.OUT, dict(figures._CURRENT)
            figures.OUT = type(figures.OUT)(tmp)
            figures._CURRENT.clear()
            try:
                for tag in self.CASES:
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        used = figures.current_run(tag)
                    self.assertEqual(used is not None, tag == "current", tag)
                    self.assertEqual("skipped" in err.getvalue(), tag != "current", tag)
                    problem = bench.stored_run_problem(case, type(figures.OUT)(tmp) / ("py_%s_timing.json" % tag))
                    self.assertEqual(problem is None, tag == "current", (tag, problem))
                self.assertIsNone(figures.current_run("missing"))
            finally:
                figures.OUT = old_out
                figures._CURRENT.clear()
                figures._CURRENT.update(old_cache)


@unittest.skipUnless(HAVE_DATA, "cases/brazil/data is not available")
class McModelUnchanged(unittest.TestCase):
    """The TS model must not change the MC model: Clp's results depend on the order of the columns,
    rows and row terms. The digests were computed with the case of commit c380d65 (before the TS
    model) over DecisionProblem.to_dict() without its format version, which lists every variable
    (stage, name, bounds, cost) and every row (name, sense, stage, terms, right-hand side) in order.
    A change of the MC model, of the data or of the to_dict format changes them."""

    DIGESTS = {3: "47914f6fef50aa4fdb69443ae167038bfc509e48461e2794577b8980a64b00ad",
               13: "dd350789eb51155438198f253db52e1e87887e887c0da96e5df76293eaddb154"}

    def test_problem_digest(self):
        case = _case()
        for n, digest in self.DIGESTS.items():
            d = case.build_problem(n).to_dict()
            d.pop("version", None)
            self.assertEqual(hashlib.sha256(json.dumps(d).encode()).hexdigest(), digest, n)


@unittest.skipUnless(HAVE_DATA, "cases/brazil/data is not available")
class TsModel(unittest.TestCase):
    """The TS model: MSPPy's parameters and index conventions, the noise process, the stage problems
    (the MC model's plus the inflow states and their rows), a short training on a lattice with
    shared transition rows, and MSPPy's recursion of the inflow states on simulated paths and on the
    historical windows."""

    T = 12

    @classmethod
    def setUpClass(cls):
        from fast_sddp import DynamicOptimizer
        cls.case = case = _case()
        cls.exp_mu, cls.gamma, cls.sigma = _msppy_parameters()
        cls.process = case.build_ts_process(num_stages=cls.T)
        cls.lattice = case.build_ts_lattice(cls.process, nodes_per_stage=5, num_stages=cls.T, lattice_paths=500,
                                            num_threads=2)
        cls.opt = DynamicOptimizer(case.build_ts_problem(cls.T), cls.process, lattice=cls.lattice,
                                   forward_on_process=True, min_iterations=8, max_iterations=8, seed=1,
                                   discount_factor=case.DISCOUNT_FACTOR, num_threads=2)
        cls.bounds = [cls.opt.iterate(1)["optimistic_bound"] for _ in range(8)]

    def test_parameters(self):
        """TS_DATA holds the files' rows in month order, and ts_coefficients uses MSPPy's rows: month
        t % 12 and, for the previous month, (t - 1) % 12 (December for January)."""
        P = self.case.TS_DATA
        np.testing.assert_array_equal(P["exp_mu"], self.exp_mu)
        np.testing.assert_array_equal(P["gamma"], self.gamma)
        np.testing.assert_array_equal(P["sigma"], self.sigma)
        for t in (1, 5, 11, 12, 13, 119):
            c, r = self.case.ts_coefficients(t)
            m, prev = t % 12, (t - 1) % 12
            np.testing.assert_allclose(c, self.gamma[m] * self.exp_mu[m] / self.exp_mu[prev], rtol=1e-15)
            np.testing.assert_allclose(r, (1 - self.gamma[m]) * self.exp_mu[m], rtol=1e-15)
        c12, _ = self.case.ts_coefficients(12)                          # January after December
        np.testing.assert_allclose(c12, self.gamma[0] * self.exp_mu[0] / self.exp_mu[11], rtol=1e-15)
        with self.assertRaises(ValueError):
            self.case.ts_coefficients(0)

    def test_noise(self):
        """Stage 0 is 1; the log noise of stage t has mean 0 and the covariance of sigma_<t % 12>.csv
        (MSPPy's sigma[t % 12]): the sample covariance is nearest to that month's matrix."""
        case = self.case
        self.assertTrue(self.process.is_stagewise_independent)
        self.assertEqual(self.process.names, case.TS_NOISE_NAMES)
        z = self.process.simulate(20000, num_stages=14, seed=3).values
        np.testing.assert_array_equal(z[:, 0], 1.0)
        for t in range(1, 14):
            lz = np.log(z[:, t])
            cov = np.cov(lz.T)
            dist = [np.abs(cov - self.sigma[m]).max() for m in range(12)]
            self.assertEqual(int(np.argmin(dist)), t % 12, t)
            self.assertLess(dist[t % 12], 0.1 * np.abs(self.sigma[t % 12]).max(), t)
            self.assertLess(np.abs(lz.mean(axis=0)).max(), 0.02, t)

    def test_problem(self):
        """Per stage the MC model's 133 variables and 9 rows in their order, then a_SE..a_N and the
        rows ts_SE..ts_N; the water balances take a_<r> instead of rand("inflow_<r>")."""
        case = self.case
        ts, mc = case.build_ts_problem(3), case.build_problem(3)
        self.assertEqual(ts.num_stages, 3)
        for t in range(3):
            tv = [v.name for v in ts.variables if v.stage == t]
            mv = [v.name for v in mc.variables if v.stage == t]
            self.assertEqual(len(tv), 137)
            self.assertEqual(tv, mv + ["a_" + r for r in case.REGIONS])
            tc = [c.name for c in ts.constraints if c.stage == t]
            mc_rows = [c.name for c in mc.constraints if c.stage == t]
            self.assertEqual(tc, mc_rows + ["ts_" + r for r in case.REGIONS])
        text = ts.to_lp()
        self.assertNotIn("rand(inflow_", text)
        self.assertIn("water_SE: v_SE(t=1) + gh_SE(t=1) + sp_SE(t=1) - v_SE(t=0) - a_SE(t=1) = 0.0", text)
        self.assertIn("rand(noise_SE)) a_SE(t=0)", text)

    def test_lattice_rows_shared(self):
        """Every node of a stage has the same transition probabilities (one cut pool per stage)."""
        lat = self.lattice
        self.assertEqual(len(lat.get_nodes(0)), 1)
        np.testing.assert_array_equal([lat.get_nodes(0)[0][n] for n in self.case.TS_NOISE_NAMES], 1.0)
        for t in range(1, self.T - 1):
            nxt = lat.get_nodes(t + 1)
            rows = [[node.get_transition_probability(m) for m in nxt] for node in lat.get_nodes(t)]
            for row in rows[1:]:
                self.assertEqual(row, rows[0], t)

    def test_training(self):
        """A short training (12 stages, 5 nodes, 8 iterations): finite, positive, non-decreasing bound."""
        b = np.array(self.bounds)
        self.assertTrue(np.all(np.isfinite(b)))
        self.assertGreater(b[-1], 0.0)
        self.assertTrue(np.all(np.diff(b) >= -1e-6 * np.abs(b[1:])), b)
        self.assertGreater(b[-1], b[0])

    def test_recursion_on_simulated_paths(self):
        """On paths of the process, the inflow states of the policy follow MSPPy's recursion for the
        sampled noise, to 1e-9 relative, and start from the initial inflow of hydro.csv."""
        case = self.case
        sim = self.opt.policy.simulate(30, process=self.process, seed=11, num_threads=2)
        noise = np.stack([sim.state[n] for n in case.TS_NOISE_NAMES], axis=2)
        a = np.stack([sim.decisions["a_" + r] for r in case.REGIONS], axis=2)
        self.assertEqual(a.shape, (30, self.T, 4))
        np.testing.assert_array_equal(noise[:, 0], 1.0)
        self.assertGreater(float(np.std(noise[:, 1:])), 0.05)          # the noise varies
        expected = _msppy_inflows(noise, case.DATA["initial_inflow"], self.exp_mu, self.gamma)
        np.testing.assert_allclose(a, expected, rtol=1e-9, atol=0)
        np.testing.assert_allclose(a[:, 0], np.broadcast_to(case.DATA["initial_inflow"], (30, 4)), rtol=1e-12)
        np.testing.assert_allclose(case.ts_inflows(noise), expected, rtol=1e-12)
        # the water balances use the inflow states
        v = np.stack([sim.decisions["v_" + r] for r in case.REGIONS], axis=2)
        out = sum(np.stack([sim.decisions[k + r] for r in case.REGIONS], axis=2) for k in ("v_", "gh_", "sp_"))
        v_prev = np.concatenate([np.broadcast_to(case.DATA["storage_initial"], (30, 1, 4)), v[:, :-1]], axis=1)
        np.testing.assert_allclose(out - v_prev, a, rtol=1e-7, atol=1e-5)

    def test_historical_windows(self):
        """ts_noise backs out the noise of the windows (eta_t = log(X_t / ((1 - gamma) mu_m + gamma
        mu_m / mu_{m-1} X_{t-1})) with mu_m = exp_mu[m], stage 0 X_0 / inflow_0); replayed with
        simulate_paths, the inflow states equal the record."""
        case = self.case
        paths, years = case.historical_paths(num_stages=self.T)
        noise = case.ts_noise(paths)
        self.assertTrue(np.all(np.isfinite(noise)) and np.all(noise > 0))
        np.testing.assert_allclose(noise[:, 0], paths[:, 0] / case.DATA["initial_inflow"], rtol=1e-15)
        for t in (1, 11):
            m = t % 12
            g, mu = self.gamma[m], self.exp_mu
            pred = (1 - g) * mu[m] + g * mu[m] / mu[m - 1] * paths[:, t - 1]
            np.testing.assert_allclose(np.log(noise[:, t]), np.log(paths[:, t] / pred), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(_msppy_inflows(noise, case.DATA["initial_inflow"], self.exp_mu, self.gamma), paths,
                                   rtol=1e-12)
        hs = self.opt.policy.simulate_paths(noise, num_threads=2)
        a = np.stack([hs.decisions["a_" + r] for r in case.REGIONS], axis=2)
        np.testing.assert_allclose(a, paths, rtol=1e-9, atol=0)
        with self.assertRaises(ValueError):
            case.ts_noise(-paths)


@unittest.skipUnless(HAVE_DATA, "cases/brazil/data is not available")
class TsRunOutputs(unittest.TestCase):
    """run.py --model ts end to end (12 stages, 3 nodes, 6 iterations): the model is recorded, the
    inflow states follow the recursion and the record, the totals are those of the stage costs,
    --inspect labels the shadow prices of storages and inflow states apart, and the lattice file's
    sidecar keeps TS and MC lattices apart."""

    @classmethod
    def setUpClass(cls):
        cls.case = _case()
        cls.run_py = _module("brazil_run", os.path.join(BRAZIL, "run.py"))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.lattice_file = os.path.join(cls.tmp.name, "lattice_ts.bin")
        argv = ["--model", "ts", "--stages", "12", "--nodes", "3", "--iterations", "6", "--lattice-paths", "300",
                "--sim-paths", "30", "--threads", "2", "--no-vf", "--progress", "3", "--inspect", "--tag", "ts",
                "--out", cls.tmp.name, "--lattice-file", cls.lattice_file]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cls.run_py.main(argv)
        cls.stdout = out.getvalue()
        cls.ev = dict(np.load(os.path.join(cls.tmp.name, "py_ts_eval.npz")))
        with open(os.path.join(cls.tmp.name, "py_ts_timing.json")) as fh:
            cls.timing = json.load(fh)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_default_model(self):
        self.assertEqual(self.run_py.parse_args([]).model, "mc")
        self.assertEqual(self.run_py.parse_args(["--model", "ts"]).nodes, 100)

    def test_inspect(self):
        number = r"-?[\d.]+(?:e[-+]\d+)?"
        for label in ("storage", "the inflow states"):
            self.assertRegex(self.stdout, r"\n  shadow prices of %s: %s( %s){3}\n" % (label, number, number))

    def test_recorded(self):
        t = self.timing
        self.assertEqual(t["model"], "ts")
        self.assertEqual(t["args"]["model"], "ts")
        self.assertEqual(t["discount_factor"], self.case.DISCOUNT_FACTOR)
        self.assertIsNone(self.case.stale_run_reason(t, model="ts"))
        self.assertIn("a run of the TS model", self.case.stale_run_reason(t))
        self.assertLess(t["ts_sim_inflow_max_rel_dev"], 1e-9)
        self.assertLess(t["ts_hist_inflow_max_rel_dev"], 1e-9)
        self.assertTrue(np.isfinite(t["final_lb"]) and t["final_lb"] > 0)

    def test_outputs(self):
        gamma = self.case.DISCOUNT_FACTOR
        windows = len(self.case.historical_paths(num_stages=12)[1])
        for pre, n in (("sim", 30), ("hist", windows)):
            c = self.ev[pre + "_stage_costs"]
            self.assertEqual(c.shape, (n, 12))
            np.testing.assert_allclose(self.ev[pre + "_total_discounted"], (c * gamma ** np.arange(12)).sum(axis=1),
                                       rtol=1e-13)
            np.testing.assert_allclose(self.ev[pre + "_total_undiscounted"], c.sum(axis=1), rtol=1e-13)
        self.assertEqual(len(self.ev["lower_bound"]), 6)

    def test_printed(self):
        self.assertIn("brazil: model=ts ", self.stdout)
        self.assertEqual(len(re.findall(r"^iter +\d+ ", self.stdout, re.M)), 2)
        self.assertRegex(self.stdout, r"SIM paths=30 .* total cost discounted: mean=.* \(gap to the bound -?[\d.]+%\)")
        self.assertRegex(self.stdout, r"HIST windows=\d+ ")
        self.assertRegex(self.stdout, r"CHECK inflow states, largest relative deviation: from the recursion "
                                      r"\(simulation\) \S+, from the record \(historical windows\) \S+")

    def test_lattice_sidecar(self):
        """The sidecar of a TS lattice records the model; a run of the MC model does not load it."""
        with open(self.lattice_file + ".json") as fh:
            self.assertEqual(json.load(fh)["model"], "ts")
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--stages", "12", "--nodes", "3", "--iterations", "1", "--lattice-paths", "300", "--threads", "2",
                    "--no-eval", "--no-vf", "--progress", "0", "--tag", "mc", "--out", tmp,
                    "--lattice-file", self.lattice_file]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.run_py.main(argv)
        self.assertIn("not used", out.getvalue())
        with open(self.lattice_file + ".json") as fh:
            self.assertNotIn("model", json.load(fh))         # overwritten by the MC run's lattice


if __name__ == "__main__":
    unittest.main()
