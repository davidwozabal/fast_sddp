"""Stochastic layer: distributions, processes, lattices and their persistence."""
import math
import os
import tempfile
import unittest

import numpy as np

from fast_sddp import (AutoregressiveModel, CombinedProcess, ConstantDist, EmpiricalDist, IndependentProcess, Lattice,
                      LognormalDist, MarkovProcess, Node, NormalDist, Seasonal, State, StateSpaceModel, StudentTDist,
                      TimeSeriesSample, UniformDist)


def small_lattice():
    proc = AutoregressiveModel("price", initial_state=10.0, lag_coefficients=0.8, error=NormalDist(mean=2.0, std=1.0))
    return Lattice.from_process(proc, num_stages=4, nodes_per_stage=5,
                                placement_sample_size=5000, transition_sample_size=5000, seed=11, num_threads=2)


class Distributions(unittest.TestCase):
    def test_moments(self):
        n = NormalDist(mean=[1.0, 2.0], std=[1.0, 2.0], correlation=[[1.0, 0.5], [0.5, 1.0]])
        x = n.sample(100000, seed=3)
        self.assertEqual(x.shape, (100000, 2))
        np.testing.assert_allclose(x.mean(axis=0), [1.0, 2.0], atol=0.03)
        np.testing.assert_allclose(np.cov(x.T), [[1.0, 1.0], [1.0, 4.0]], atol=0.05)
        ln = LognormalDist(log_mean=1.0, log_std=1.0)
        self.assertAlmostEqual(ln.mean[0], math.exp(1.5))
        self.assertEqual(UniformDist(low=[0, 1], high=[1, 3]).mean.tolist(), [0.5, 2.0])
        self.assertEqual(ConstantDist([4.0]).sample(2, seed=1).tolist(), [[4.0], [4.0]])
        e = EmpiricalDist(np.arange(10.0).reshape(5, 2), bootstrap=False)
        rows = {tuple(r) for r in e.sample(5, seed=2)}
        self.assertEqual(len(rows), 5)
        self.assertEqual(e.size, 5)
        self.assertEqual(NormalDist(mean=[0, 0], std=[1, 2]).dim, 2)
        self.assertEqual(NormalDist(mean=0.0, std=[1, 2]).dim, 2)         # scalars broadcast

    def test_parameter_names(self):
        """NormalDist takes the mean and std, LognormalDist the log-space log_mean and log_std, all
        by keyword."""
        self.assertEqual(NormalDist(mean=1.0, std=2.0).cov.tolist(), [[4.0]])
        self.assertEqual(NormalDist(mean=[0.0, 1.0], std=[1.0, 3.0]).cov.tolist(), [[1.0, 0.0], [0.0, 9.0]])
        ln = LognormalDist(log_mean=1.0, log_std=0.5)
        self.assertAlmostEqual(ln.mean[0], math.exp(1.0 + 0.125))
        self.assertEqual(ln.underlying_normal().mean.tolist(), [1.0])
        self.assertEqual(LognormalDist(log_mean=[0.0, 1.0], log_std=[1.0, 2.0]).log_cov.tolist(),
                         [[1.0, 0.0], [0.0, 4.0]])
        corr = [[1.0, 0.5], [0.5, 1.0]]
        self.assertEqual(LognormalDist(log_mean=[0.0, 0.0], log_std=[1.0, 2.0], log_correlation=corr).log_cov.tolist(),
                         [[1.0, 1.0], [1.0, 4.0]])
        with self.assertRaises(TypeError):
            NormalDist(mean=1.0, stdev=2.0)
        with self.assertRaises(TypeError):
            LognormalDist(mean=1.0, log_std=2.0)          # the true mean is not a parameter
        with self.assertRaises(TypeError):
            LognormalDist(mu=1.0, sigma=2.0)
        with self.assertRaises(TypeError):                # the numbers are keyword-only
            NormalDist(1.0, 2.0)

    def test_student_t(self):
        corr = [[1.0, 0.3], [0.3, 1.0]]
        t = StudentTDist(location=[1.0, 2.0], scale=[1.0, 0.5], correlation=corr, degrees_of_freedom=6)
        self.assertEqual((t.dim, t.mean.tolist(), t.location.tolist()), (2, [1.0, 2.0], [1.0, 2.0]))
        same = StudentTDist(location=[1.0, 2.0], scale=[1.0, 0.5], correlation=corr, degrees_of_freedom=[6, 6])
        np.testing.assert_array_equal(t.sample(100, seed=4), same.sample(100, seed=4))
        # the same distribution given by its loading matrix diag(scale) L, L L^T = correlation (the
        # Cholesky factor is computed by numpy here and by the core above)
        same = StudentTDist(location=[1.0, 2.0], loadings=np.diag([1.0, 0.5]) @ np.linalg.cholesky(corr),
                            degrees_of_freedom=6)
        np.testing.assert_allclose(t.sample(100, seed=4), same.sample(100, seed=4), rtol=1e-12, atol=1e-12)
        x = StudentTDist(location=0.0, scale=2.0, degrees_of_freedom=[10.0]).sample(200000, seed=5)
        self.assertAlmostEqual(float(x.var()), 4.0 * 10.0 / 8.0, delta=0.05)
        self.assertEqual(StudentTDist(location=[0.0, 0.0], loadings=[[1.0], [-1.0]], degrees_of_freedom=5).dim, 2)
        with self.assertRaises(ValueError):
            StudentTDist(location=[0.0, 0.0], scale=[1.0, 1.0], correlation=[[1.0, 0.0], [0.0, 1.0]],
                         degrees_of_freedom=[3, 4, 5])


class Processes(unittest.TestCase):
    def test_autoregressive(self):
        ar = AutoregressiveModel("D", initial_state=40.0, lag_coefficients=0.9, error=NormalDist(mean=4.0, std=2.0))
        sim = ar.simulate(2000, num_stages=10, seed=5)
        self.assertIsInstance(sim, TimeSeriesSample)
        self.assertEqual(sim.values.shape, (2000, 10, 1))
        # E[x_t] = 0.9^t 40 + 4 (1 - 0.9^t) / 0.1
        t = 9
        self.assertAlmostEqual(sim.values[:, t, 0].mean(), 0.9 ** t * 40 + 40 * (1 - 0.9 ** t), delta=0.3)
        ar2 = AutoregressiveModel("D", initial_state=[5, 6], lag_coefficients={1: 0.9, 2: -0.8},
                                  error=NormalDist(mean=5, std=2))
        self.assertEqual(ar2.names, ["D", "D:1"])
        self.assertEqual(ar2.simulate(3, num_stages=5, seed=1).values.shape, (3, 5, 2))
        geo = AutoregressiveModel("P", initial_state=1.0, lag_coefficients=1.0, error=NormalDist(mean=-0.005, std=0.1),
                                  kind="LOG")
        self.assertTrue((geo.simulate(50, num_stages=12, seed=2).values > 0).all())
        self.assertEqual(geo.kind, "log")                  # any case accepted, reported in lower case
        with self.assertRaises(ValueError):
            AutoregressiveModel("P", initial_state=1.0, lag_coefficients=1.0, error=NormalDist(std=0.1),
                                kind="exponential")

    def test_intercepts(self):
        """An intercept argument and an error mean give the same model."""
        a = AutoregressiveModel("D", initial_state=[40.0, 30.0], lag_coefficients={1: 0.5, 2: 0.3},
                                error=NormalDist(mean=0.0, std=2.0), intercept=4.0)
        b = AutoregressiveModel("D", initial_state=[40.0, 30.0], lag_coefficients={1: 0.5, 2: 0.3},
                                error=NormalDist(mean=4.0, std=2.0))
        np.testing.assert_allclose(a.expected_next(0, [40.0, 30.0]), b.expected_next(0, [40.0, 30.0]))
        np.testing.assert_allclose(a.simulate(500, num_stages=6, seed=3).values,
                                   b.simulate(500, num_stages=6, seed=3).values, rtol=1e-12)
        st = AutoregressiveModel(["x", "y"], initial_state=[1.0, 2.0], lag_coefficients=np.eye(2) * 0.5,
                                 error=NormalDist(mean=[0.0, 0.0], std=[0.1, 0.1]), intercept=[1.0, -1.0])
        np.testing.assert_allclose(st.expected_next(0, [2.0, 4.0]), [2.0, 1.0])
        self.assertEqual(st.initial_state.tolist(), [1.0, 2.0])
        with self.assertRaises(TypeError):                  # keyword-only
            AutoregressiveModel(["x"], [1.0], [[0.5]], NormalDist(std=1.0), [1.0])

    def test_periodic(self):
        # stage 0 in season 1: stage 1 is in season 0 (intercept 0), stage 2 in season 1 (intercept 5)
        errors = Seasonal([NormalDist(mean=0, std=0.1), NormalDist(mean=0, std=0.2)])
        p = AutoregressiveModel(["x"], initial_state=[1.0], lag_coefficients=Seasonal([[[0.5]], [[0.5]]]),
                                error=errors, intercept=Seasonal([[0.0], [5.0]]), initial_season=1, num_stages=6)
        v = p.simulate(1000, seed=1).values[:, :, 0]
        self.assertAlmostEqual(v[:, 1].mean(), 0.5, delta=0.02)
        self.assertAlmostEqual(v[:, 2].mean(), 5.25, delta=0.03)
        np.testing.assert_allclose(p.expected_next(0, [1.0]), [0.5])
        # without intercepts
        ns = AutoregressiveModel(["a", "b"], initial_state=[1, 1],
                                 lag_coefficients=Seasonal([np.eye(2), 2 * np.eye(2)]),
                                 error=Seasonal([ConstantDist([0, 0]), ConstantDist([1, 1])]), initial_season=1,
                                 num_stages=4)
        np.testing.assert_allclose(ns.simulate(1).values[0], [[1, 1], [1, 1], [3, 3], [3, 3]])
        with self.assertRaises(ValueError):                 # one error per coefficient matrix
            AutoregressiveModel(["a", "b"], initial_state=[1, 1], lag_coefficients=Seasonal([np.eye(2), 2 * np.eye(2)]),
                                error=Seasonal([ConstantDist([0, 0])]))
        with self.assertRaises(ValueError):                 # an initial state is required
            AutoregressiveModel(["a"], initial_state=None, lag_coefficients=Seasonal([[[0.5]]]),
                                error=Seasonal([ConstantDist([0])]))
        with self.assertRaises(TypeError):
            AutoregressiveModel(["a"], lag_coefficients=0.5, error=ConstantDist([0]))
        st = AutoregressiveModel(["demand", "price"], initial_state=[100, 50], lag_coefficients=[[0.8, 0], [0, 0.5]],
                                 error=NormalDist(mean=[20, 25], std=[1, 1]))
        np.testing.assert_allclose(st.expected_next(0, [100, 50]), [100, 50])

    def test_independent(self):
        d = NormalDist(mean=3, std=0.2)
        p = IndependentProcess("D", distribution=d)
        self.assertIs(p.distribution, d)
        self.assertEqual(p.period, 1)
        self.assertIsNone(p.initial_state)
        self.assertEqual(p.simulate(10, num_stages=5, seed=1).values.shape, (10, 5, 1))
        q = IndependentProcess("D", distribution=Seasonal([ConstantDist([1]), ConstantDist([2])]))
        np.testing.assert_allclose(q.simulate(1, num_stages=4).values[0, :, 0], [1, 2, 1, 2])
        r = IndependentProcess(["a"], distribution=UniformDist(low=[0], high=[1]), initial_state=[0.5])
        self.assertEqual(r.simulate(2, num_stages=3, seed=1).values[:, 0, 0].tolist(), [0.5, 0.5])
        # a random initial state of another distribution
        s = IndependentProcess("a", distribution=UniformDist(low=[0], high=[1]), initial_state=ConstantDist([7.0]))
        self.assertEqual(s.simulate(2, num_stages=2, seed=1).values[:, 0, 0].tolist(), [7.0, 7.0])
        with self.assertRaises(ValueError):
            IndependentProcess("a", distribution=UniformDist(low=[0], high=[1]), initial_state=[1.0, 2.0])
        with self.assertRaises(TypeError):                  # seeds are keyword-only
            p.simulate(10, 5, 1)

    def test_time_series_sample(self):
        data = np.arange(24.0).reshape(3, 4, 2)
        tss = TimeSeriesSample(data, ["a", "b"])
        df = tss.df
        self.assertEqual(list(df.index.names), ["path", "stage"])
        self.assertEqual(list(df.columns), ["a", "b"])
        self.assertEqual(df.loc[(1, 2), "b"], data[1, 2, 1])
        self.assertEqual(tss.names, ["a", "b"])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sample.csv")
            tss.to_csv(path)
            back = TimeSeriesSample.from_csv(path)
        np.testing.assert_allclose(back.values, data)
        # replay as a process: round-robin over the stored paths
        np.testing.assert_allclose(tss.simulate(3, num_stages=4).values, data)
        self.assertFalse(tss.bootstrap)
        tss.bootstrap = True
        self.assertTrue(tss.bootstrap)
        self.assertTrue(TimeSeriesSample(data, ["a", "b"], bootstrap=True).bootstrap)
        with self.assertRaises(TypeError):
            tss.bootstrap = 1


class NoAliases(unittest.TestCase):
    """Attributes and arguments that are not part of the API do not exist (no aliases)."""

    def test_attributes(self):
        import fast_sddp
        from fast_sddp import MarkovProcess, StateSpaceModel
        self.assertFalse(hasattr(fast_sddp, "Tdist"))
        for cls, names in ((AutoregressiveModel, ("create_stationary", "create_non_stationary", "non_stationary")),
                           (IndependentProcess, ("create_stationary", "create_non_stationary")),
                           (StateSpaceModel, ("non_stationary", "hidden_states")),
                           (MarkovProcess, ("get_initial_state", "initial_state")),
                           (TimeSeriesSample, ("is_bootstrap",)),
                           (LognormalDist, ("log_normal",)),
                           (Lattice, ("get_node",)),
                           (Node, ("get_expected_state", "is_root_node", "is_leaf_node"))):
            for name in names:
                with self.subTest(cls=cls.__name__, name=name):
                    self.assertFalse(hasattr(cls, name))

    def test_arguments(self):
        e = NormalDist(mean=0.0, std=1.0)
        proc = IndependentProcess("x", distribution=e)
        ar = dict(initial_state=1.0, lag_coefficients=0.5, error=e)
        data = np.ones((10, 2)) + np.arange(20).reshape(10, 2)
        calls = (lambda: Lattice.from_process(proc, num_stages=3, num_nodes=2),
                 lambda: Lattice.from_process(proc, num_stages=3, sample_size=10),
                 lambda: Lattice.from_process(proc, 3),                          # keyword-only
                 lambda: Lattice.from_arrays("x", values=[[0.0]], transitions=[], weights=[1.0]),
                 lambda: IndependentProcess("x", distribution=e, x0=[0.0]),
                 lambda: IndependentProcess("x", [e]),                           # keyword-only
                 lambda: IndependentProcess(["x"], distribution=e, initial=e),
                 lambda: IndependentProcess("x", distribution=e, phase=1),
                 lambda: AutoregressiveModel("x", coefficients=[0.5], **ar),
                 lambda: AutoregressiveModel("x", error_dist=e, **ar),
                 lambda: AutoregressiveModel(["x"], x0=[1.0], **ar),
                 lambda: StateSpaceModel("y", hidden=AutoregressiveModel("x", **ar), initial_output=0.0,
                                         output_matrix=1.0, geometric=True),
                 lambda: AutoregressiveModel.fit_periodic(data, "x", 2, "log"),
                 lambda: AutoregressiveModel.fit_periodic(data, "x", period=2, diagonal=True),
                 lambda: proc.simulate(2, 3))                                    # num_stages is keyword-only
        for k, call in enumerate(calls):
            with self.subTest(call=k):
                with self.assertRaises(TypeError):
                    call()


class Lattices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lat = small_lattice()

    def test_structure(self):
        lat = self.lat
        self.assertEqual(lat.num_stages, 4)
        self.assertEqual(lat.nodes_per_stage, [1, 5, 5, 5])
        self.assertEqual(lat.num_nodes, 16)
        self.assertEqual(lat.names, ["price"])
        root = lat.root_nodes[0]
        self.assertTrue(root.is_root and not root.is_leaf)
        self.assertAlmostEqual(root.values[0], 10.0, places=6)
        self.assertAlmostEqual(root.unconditional_probability, 1.0)
        succ = root.successors
        self.assertAlmostEqual(sum(root.get_transition_probability(n) for n in succ), 1.0)
        for t in range(4):
            self.assertAlmostEqual(sum(n.unconditional_probability for n in lat.get_nodes(t)), 1.0)
        leaf = lat.leaf_nodes[2]
        self.assertTrue(leaf.is_leaf)
        self.assertEqual(leaf.index, 1 + 5 + 5 + 2)
        self.assertAlmostEqual(sum(leaf.get_posterior_probability(n) for n in leaf.predecessors), 1.0)
        self.assertEqual(leaf.successors, [])
        # nearest node
        n1 = lat.get_nodes(1)
        target = n1[3].values + 1e-3
        self.assertEqual(lat.nearest_node(1, target), n1[3])
        self.assertEqual(lat.nearest_node(1, {"price": float(target[0])}), n1[3])
        self.assertEqual(lat.get_node_by_index(n1[3].index), n1[3])
        # conditional expectation from the transitions
        e = root.expected_state(stages_ahead=1)["price"]
        self.assertEqual(root.expected_state()["price"], e)          # one stage ahead by default
        self.assertEqual(root.expected_state(stages_ahead=0)["price"], root["price"])
        with self.assertRaises(TypeError):                           # keyword-only
            root.expected_state(1)
        self.assertAlmostEqual(e, sum(n.values[0] * root.get_transition_probability(n) for n in succ))
        self.assertAlmostEqual(e, 10.0, delta=0.5)

    def test_simulate(self):
        sim = self.lat.simulate(500, seed=4)
        self.assertEqual(sim.values.shape, (500, 4, 1))
        vals1 = {round(n.values[0], 9) for n in self.lat.get_nodes(1)}
        self.assertTrue({round(v, 9) for v in sim.values[:, 1, 0]} <= vals1)
        self.assertEqual(self.lat.simulate(3, num_stages=2).values.shape, (3, 2, 1))
        with self.assertRaises(TypeError):                  # the same keyword-only arguments as a process
            self.lat.simulate(3, 4)

    def _same(self, a, b):
        self.assertEqual(a.nodes_per_stage, b.nodes_per_stage)
        self.assertEqual(a.names, b.names)
        for t in range(a.num_stages):
            np.testing.assert_allclose(a._inner.values(t), b._inner.values(t))
            np.testing.assert_allclose(a._inner.prob(t), b._inner.prob(t), atol=1e-12)
            for x, y in zip(a._inner.transitions(t), b._inner.transitions(t)):
                np.testing.assert_allclose(x, y, atol=1e-12)

    def test_geometric_normal_error(self):
        """A geometric VAR(1) price model with a normal multiplicative error.

        The error's standard deviation is 0.1 instead of 0.25: the recursion takes
        ln x, and with 0.25 a negative error (probability 8e-6 per draw, 0.6 expected among the
        80 000 draws of the first transition) makes a state negative and its successor NaN."""
        proc = AutoregressiveModel(names=["p0", "p1"], initial_state=[1.0, 1.0], lag_coefficients=np.eye(2),
                                   error=NormalDist(mean=[1.08, 1.08], std=[0.1, 0.1]), kind="geometric")
        self.assertEqual(proc.kind, "geometric")
        paths = proc.simulate(40000, num_stages=3, seed=3).values.reshape(40000, 3, 2)
        self.assertAlmostEqual(float(paths[:, 1, :].mean()), 1.08, delta=0.01)
        self.assertAlmostEqual(float(paths[:, 2, :].mean()), 1.08 ** 2, delta=0.015)
        lognormal = AutoregressiveModel(names=["p"], initial_state=[1.0], lag_coefficients=np.eye(1),
                                        error=NormalDist(mean=0.0, std=0.1), kind="log")
        self.assertEqual(lognormal.kind, "log")
        with self.assertRaises(TypeError):     # the kind is the only switch
            AutoregressiveModel(["p"], initial_state=[1.0], lag_coefficients=np.eye(1), error=NormalDist(std=0.1),
                                geometric=True)

    def test_json_root_probabilities(self):
        """Root probabilities are written only for several unequal roots (one root: no probability key)."""
        import json
        with tempfile.TemporaryDirectory() as d:
            with open(self.lat.to_json(os.path.join(d, "single"))) as f:
                self.assertFalse(any("probability" in v for v in json.load(f).values()))
            vals = [np.array([[1.0], [2.0]]), np.array([[0.0], [3.0]])]
            mats = [np.array([[0.5, 0.5], [0.2, 0.8]])]
            multi = Lattice.from_arrays(["x"], values=vals, transitions=mats, root_probabilities=np.array([0.3, 0.7]))
            path = multi.to_json(os.path.join(d, "multi"))
            with open(path) as f:
                data = json.load(f)
            self.assertEqual(sorted(v["probability"] for v in data.values() if v["stage"] == 0), [0.3, 0.7])
            back = Lattice.from_json(path)
            self.assertAlmostEqual(back.root_nodes[0].unconditional_probability +
                                   back.root_nodes[1].unconditional_probability, 1.0)
            self.assertAlmostEqual(min(n.unconditional_probability for n in back.root_nodes), 0.3)

    def test_binary_round_trip(self):
        """Lattice.save / Lattice.load reproduce the lattice bit for bit (several roots, weights)."""
        vals = [np.array([[1.0, 0.0], [2.0, 1.0]]), np.array([[0.0, 1.0], [3.0, 2.0], [1.0, 1.0]])]
        mats = [np.array([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])]
        multi = Lattice.from_arrays(["x", "y"], values=vals, transitions=mats, root_probabilities=np.array([0.3, 0.7]),
                                    distance_weights=[1.0, 0.5])
        with tempfile.TemporaryDirectory() as d:
            for lat in (self.lat, multi):
                back = Lattice.load(lat.save(os.path.join(d, "lat.bin")))
                self.assertEqual(back.names, lat.names)
                self.assertEqual(back.nodes_per_stage, lat.nodes_per_stage)
                self.assertEqual(back._inner.fingerprint, lat._inner.fingerprint)
                np.testing.assert_array_equal(back._inner.distance_weights, lat._inner.distance_weights)
                for t in range(lat.num_stages):
                    np.testing.assert_array_equal(back._inner.values(t), lat._inner.values(t))
                    np.testing.assert_array_equal(back._inner.prob(t), lat._inner.prob(t))
                    for a, b in zip(back._inner.transitions(t) + back._inner.posteriors(t),
                                    lat._inner.transitions(t) + lat._inner.posteriors(t)):
                        np.testing.assert_array_equal(a, b)
            path = os.path.join(d, "lat.bin")
            with open(path, "rb") as f:
                data = f.read()
            with open(path, "wb") as f:
                f.write(data[:-3])
            with self.assertRaisesRegex(RuntimeError, "truncated"):
                Lattice.load(path)
            with self.assertRaisesRegex(RuntimeError, "cannot open"):
                Lattice.load(os.path.join(d, "missing.bin"))

    def test_json_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.lat.to_json(os.path.join(d, "lat"))
            self.assertTrue(path.endswith(".lattice.json"))
            back = Lattice.from_json(os.path.join(d, "lat"))
            self._same(self.lat, back)
            short = Lattice.from_json(path, num_stages=2)
        self.assertEqual(short.nodes_per_stage, [1, 5])

    def test_csv_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            prefix = os.path.join(d, "lat")
            self.lat.to_csv(prefix)
            for suffix in ("_stages.csv", "_nodes.csv", "_transitions.csv"):
                self.assertTrue(os.path.exists(prefix + suffix))
            back = Lattice.from_csv(prefix)
        self._same(self.lat, back)

    def test_manual_lattice(self):
        lat = Lattice.from_arrays(["price"], values=[[1.0], [[1.2], [0.8]], [[1.4], [1.0], [0.6]]],
                                  transitions=[[[0.5, 0.5]], [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]])
        self.assertEqual(lat.nodes_per_stage, [1, 2, 3])
        probs = [n.unconditional_probability for n in lat.get_nodes(2)]
        np.testing.assert_allclose(probs, [0.25, 0.5, 0.25])
        self.assertAlmostEqual(lat.root_nodes[0].expected_state(stages_ahead=2)["price"], 1.0)
        mid = lat.get_nodes(2)[1]
        self.assertAlmostEqual(mid.get_posterior_probability(lat.get_nodes(1)[0]), 0.5)

    def test_distance_measure(self):
        proc = IndependentProcess("x", distribution=NormalDist(mean=0, std=1))
        for measure in ("WASSERSTEIN", "EUCLIDEAN"):
            with self.assertRaises(ValueError):
                Lattice.from_process(proc, num_stages=3, nodes_per_stage=2, distance_measure=measure)
        lat = Lattice.from_process(proc, num_stages=3, nodes_per_stage=2, placement_sample_size=200,
                                   transition_sample_size=200, distance_measure="fourth", seed=1)
        self.assertEqual(lat.nodes_per_stage, [1, 2, 2])

    def test_state(self):
        s = State([1.0, 2.0], ["a", "b"])
        self.assertEqual(s["b"], 2.0)
        self.assertEqual(s.names, ["a", "b"])
        with self.assertRaises(KeyError):
            s["c"]
        self.assertIsInstance(self.lat.root_nodes[0], Node)



def dense(lattice, t):
    """The transition matrix of stage t as a dense array."""
    from fast_sddp.lattice import _span
    csr = lattice._fwd(t)
    out = np.zeros((lattice.nodes_per_stage[t], lattice.nodes_per_stage[t + 1]))
    for i in range(out.shape[0]):
        b, e = _span(csr, i)
        out[i, csr[1][b:e]] = csr[2][b:e]
    return out


class CombinedLattices(unittest.TestCase):
    """Lattice.combine: the product of independent lattices, node (i, j, l) at local index (i * K_b + j) * K_c + l."""

    @classmethod
    def setUpClass(cls):
        ar = AutoregressiveModel("x", initial_state=1.0, lag_coefficients=0.5, error=NormalDist(mean=0.5, std=1.0))
        cls.a = Lattice.from_process(ar, num_stages=4, nodes_per_stage=[1, 3, 4, 2], placement_sample_size=3000,
                                     transition_sample_size=3000, seed=1)             # a Markov lattice
        iid = IndependentProcess("y", distribution=NormalDist(mean=0.0, std=1.0), initial_state=0.0)
        cls.b = Lattice.from_process(iid, num_stages=4, nodes_per_stage=5, placement_sample_size=3000,
                                     transition_sample_size=3000, seed=2)             # stagewise independent
        cls.c = Lattice.from_arrays("z", values=[[0.0], [1.0, 2.0], [1.5, 2.5], [1.0, 3.0]],
                                    transitions=[[[0.3, 0.7]], [[0.5, 0.5], [0.1, 0.9]], [[1, 1], [1, 1]]],
                                    distance_weights=[2.0])                           # Markov at stage 1 only
        cls.parts = (cls.a, cls.b, cls.c)
        cls.p = Lattice.combine(cls.a, cls.b, cls.c)

    def components(self, t, r):
        """The component nodes of node r of stage t of the product."""
        idx = np.unravel_index(r, [x.nodes_per_stage[t] for x in self.parts])
        return [x.get_nodes(t)[int(i)] for x, i in zip(self.parts, idx)]

    def test_structure(self):
        p = self.p
        self.assertEqual(p.names, ["x", "y", "z"])
        self.assertEqual(p.nodes_per_stage, [1, 30, 40, 20])
        np.testing.assert_array_equal(p._inner.distance_weights, [1.0, 1.0, 2.0])
        for t in range(4):
            self.assertAlmostEqual(sum(n.unconditional_probability for n in p.get_nodes(t)), 1.0, places=12)
            for r, node in enumerate(p.get_nodes(t)):
                parts = self.components(t, r)
                np.testing.assert_array_equal(node.values, np.concatenate([n.values for n in parts]))
                self.assertAlmostEqual(node.unconditional_probability,
                                       np.prod([n.unconditional_probability for n in parts]), places=14)
            # the marginals are the components
            prob = np.array([n.unconditional_probability for n in p.get_nodes(t)]).reshape(
                [x.nodes_per_stage[t] for x in self.parts])
            for d, x in enumerate(self.parts):
                other = tuple(k for k in range(3) if k != d)
                np.testing.assert_allclose(prob.sum(axis=other), [n.unconditional_probability for n in x.get_nodes(t)],
                                           atol=1e-14)
        for t in range(3):
            np.testing.assert_allclose(dense(p, t), np.kron(np.kron(dense(self.a, t), dense(self.b, t)),
                                                            dense(self.c, t)), atol=1e-15)
            np.testing.assert_allclose(dense(p, t).sum(axis=1), 1.0, atol=1e-14)

    def test_root_probabilities(self):
        u = Lattice.from_arrays("u", values=[[[0.0], [1.0]], [[2.0]]], transitions=[[[1.0], [1.0]]],
                                root_probabilities=[0.3, 0.7])
        v = Lattice.from_arrays("v", values=[[[5.0], [6.0], [7.0]], [[8.0]]], transitions=[[[1.0]] * 3],
                                root_probabilities=[0.2, 0.3, 0.5])
        uv = Lattice.combine(u, v)
        np.testing.assert_allclose([n.unconditional_probability for n in uv.root_nodes],
                                   np.kron([0.3, 0.7], [0.2, 0.3, 0.5]), atol=1e-15)
        self.assertEqual([n.values.tolist() for n in uv.root_nodes][:2], [[0.0, 5.0], [0.0, 6.0]])

    def test_stagewise_independence(self):
        """A stage of the product shares one transition row if and only if that stage of every component does."""
        shared = lambda lat, t: lat._fwd(t)[3] >= 0
        b2 = Lattice.from_process(IndependentProcess("w", distribution=NormalDist(mean=1.0, std=2.0)), num_stages=4,
                                  nodes_per_stage=3, placement_sample_size=2000, transition_sample_size=2000, seed=5)
        for parts in ((self.a, self.b, self.c), (self.b, b2), (self.c, self.b), (self.c, b2, self.b)):
            p = Lattice.combine(*parts)
            for t in range(3):
                with self.subTest(names=p.names, stage=t):
                    self.assertEqual(shared(p, t), all(shared(x, t) for x in parts))
        self.assertTrue(all(shared(Lattice.combine(self.b, b2), t) for t in range(3)))
        self.assertFalse(shared(Lattice.combine(self.c, self.b), 1))
        self.assertTrue(shared(Lattice.combine(self.c, self.b), 2))

    def test_nearest_node(self):
        """With the squared distance the nearest node of the product is the combination of the nearest nodes."""
        rng = np.random.default_rng(3)
        for t in range(1, 4):
            for x in rng.normal([1.0, 0.0, 2.0], [1.5, 1.5, 1.0], size=(200, 3)):
                idx = [lat.nearest_node(t, [v]).local_index for lat, v in zip(self.parts, x)]
                want = int(np.ravel_multi_index(idx, [lat.nodes_per_stage[t] for lat in self.parts]))
                self.assertEqual(self.p.nearest_node(t, x).local_index, want)
                self.assertEqual(self.p.nearest_node(t, dict(zip(["x", "y", "z"], x))).local_index, want)

    def test_expected_state(self):
        for t in range(3):
            for k in range(0, 4 - t):
                for r, node in enumerate(self.p.get_nodes(t)):
                    want = np.concatenate([n.expected_state(stages_ahead=k).values for n in self.components(t, r)])
                    got = node.expected_state(stages_ahead=k)
                    self.assertEqual(got.stage, t + k)
                    np.testing.assert_allclose(got.values, want, rtol=1e-13, atol=1e-13)

    def test_simulate(self):
        """Paths of the product have the law of the components sampled independently (MarkovProcess.combine)."""
        n = 100000
        index = [{tuple(node.values): r for r, node in enumerate(self.p.get_nodes(t))} for t in range(4)]
        samples = {"product": self.p.simulate(n, seed=8).values,
                   "process": MarkovProcess.combine(*self.parts).simulate(n, seed=9).values}
        for t in range(3):
            exact = np.array([n_.unconditional_probability for n_ in self.p.get_nodes(t)])[:, None] * dense(self.p, t)
            for what, x in samples.items():
                with self.subTest(sample=what, stage=t):
                    pairs = np.zeros_like(exact)
                    for u, v in zip(x[:, t], x[:, t + 1]):
                        pairs[index[t][tuple(u)], index[t + 1][tuple(v)]] += 1
                    pairs /= n
                    np.testing.assert_array_less(np.abs(pairs - exact), 5 * np.sqrt(exact * (1 - exact) / n) + 1e-12)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            back = Lattice.load(self.p.save(os.path.join(d, "product.lattice")))
        self.assertEqual(back._inner.fingerprint, self.p._inner.fingerprint)
        self.assertEqual(back.names, self.p.names)
        np.testing.assert_array_equal(back._inner.distance_weights, self.p._inner.distance_weights)
        for t in range(4):
            np.testing.assert_array_equal(back._inner.values(t), self.p._inner.values(t))
            np.testing.assert_array_equal(back._inner.prob(t), self.p._inner.prob(t))

    def test_arguments(self):
        import warnings
        self.assertIs(Lattice.combine(self.a), self.a)
        self.assertEqual(Lattice.combine([self.a, self.c]).names, ["x", "z"])        # a sequence
        with self.assertRaises(TypeError):
            Lattice.combine(self.a, IndependentProcess("q", distribution=NormalDist(std=1.0)))
        with self.assertRaises(ValueError):
            Lattice.combine()
        with self.assertRaisesRegex(ValueError, "same number"):
            Lattice.combine(self.a, Lattice.from_arrays("q", values=[[0.0], [1.0]], transitions=[[[1.0]]]))
        with self.assertRaisesRegex(ValueError, "occurs in two lattices"):
            Lattice.combine(self.a, self.b, self.a)
        # MarkovProcess.combine keeps combining processes, also lattices
        self.assertIsInstance(MarkovProcess.combine(self.a, self.b), CombinedProcess)
        wide = [Lattice.from_arrays(s, values=[[0.0], np.arange(k, dtype=float)], transitions=[[np.ones(k)]])
                for s, k in (("u", 101), ("v", 100))]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Lattice.combine(self.a, self.b)
            self.assertEqual(caught, [])
            self.assertEqual(Lattice.combine(*wide).nodes_per_stage, [1, 10100])
        self.assertRegex(str(caught[0].message), "10100 nodes at stage 1")

    def test_thread_count_and_deterministic_equivalent(self):
        """random_coef_model on the product of a demand lattice and a (retention, price) lattice: bounds
        bit-identical for 1 and 4 threads, and the bound of the deterministic equivalent of the product."""
        from _models import converge, optimizer, random_coef_de, random_coef_model, rel_close
        d = Lattice.from_arrays("d", values=[[0.0], [3.0, 6.0], [2.0, 5.0, 8.0], [4.0, 7.0]],
                                transitions=[[[0.4, 0.6]], [[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]],
                                             [[0.5, 0.5], [0.1, 0.9], [0.7, 0.3]]])
        mp = Lattice.from_arrays(["m", "p"], values=[[[1.0, 1.0]], [[0.9, 1.6], [0.7, 1.1]], [[1.0, 2.2], [0.8, 1.4]],
                                                     [[0.85, 2.5], [0.9, 1.3]]],
                                 transitions=[[[0.3, 0.7]], [[0.5, 0.5], [0.2, 0.8]], [[0.6, 0.4], [0.1, 0.9]]])
        product = Lattice.combine(d, mp)
        self.assertEqual(product.nodes_per_stage, [1, 4, 6, 4])
        runs = []
        for threads in (1, 4):
            opt = optimizer(random_coef_model(1.0), product, seed=5, threads=threads)
            runs.append([opt.iterate(1)["optimistic_bound"] for _ in range(30)])
        np.testing.assert_array_equal(runs[1], runs[0])
        try:
            import scipy  # noqa: F401  (the deterministic equivalent)
        except ImportError:
            return
        de, _ = random_coef_de(product)
        rel_close(self, converge(optimizer(random_coef_model(1.0), product, seed=5)), de, 1e-6)


class NonFiniteSamples(unittest.TestCase):
    def test_geometric_model_with_negative_errors(self):
        """A geometric model whose errors can be negative gives NaN states; the lattice builder
        stops with an error naming the variable instead of placing NaN nodes."""
        from fast_sddp import AutoregressiveModel, NormalDist
        bad = AutoregressiveModel("price", initial_state=1.0, lag_coefficients=1.0, error=NormalDist(mean=1.0, std=1.0),
                                  kind="geometric")
        with self.assertRaisesRegex(RuntimeError, "non-finite value .* for 'price'"):
            Lattice.from_process(bad, num_stages=4, nodes_per_stage=5, placement_sample_size=2000,
                                 transition_sample_size=2000, seed=3)
        good = AutoregressiveModel("price", initial_state=1.0, lag_coefficients=1.0,
                                   error=NormalDist(mean=1.0, std=0.01), kind="geometric")
        lattice = Lattice.from_process(good, num_stages=4, nodes_per_stage=5, placement_sample_size=2000,
                                       transition_sample_size=2000, seed=3)
        self.assertTrue(all(math.isfinite(v) for t in range(4) for node in lattice.get_nodes(t) for v in node.values))


if __name__ == "__main__":
    unittest.main()
