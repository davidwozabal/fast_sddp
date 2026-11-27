"""Distributions, processes and lattices through the Python API: moments, conditional means,
determinism, replay, and the structure and probabilities of lattices."""
import math
import unittest

import numpy as np

from fast_sddp import (AutoregressiveModel, ConstantDist, EmpiricalDist, IndependentProcess, Lattice, LognormalDist,
                      NormalDist, Seasonal, TimeSeriesSample, UniformDist)


def normal_cdf(z):
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


class DistributionMoments(unittest.TestCase):
    def test_lognormal(self):
        d = LognormalDist(log_mean=[0.1, -0.2], log_cov=[[0.04, 0.01], [0.01, 0.09]])
        mean = d.mean
        self.assertAlmostEqual(mean[0], math.exp(0.1 + 0.02), places=12)
        self.assertAlmostEqual(mean[1], math.exp(-0.2 + 0.045), places=12)
        x = d.sample(100000, seed=3)
        np.testing.assert_allclose(x.mean(axis=0), mean, atol=0.005)
        # Var = exp(2 mu + s2) (exp(s2) - 1)
        self.assertAlmostEqual(x[:, 0].var(), math.exp(0.2 + 0.04) * (math.exp(0.04) - 1.0), delta=0.002)
        # shape errors name the arguments: log_mean is the log-space mean, not the mean
        with self.assertRaisesRegex(ValueError, "^LognormalDist: log_mean must be a number or a vector"):
            LognormalDist(log_mean=[[1.0]], log_cov=[[1.0]])
        with self.assertRaisesRegex(ValueError, "^LognormalDist: log_cov must be a square matrix"):
            LognormalDist(log_mean=[1.0], log_cov=[1.0])

    def test_uniform_and_constant(self):
        x = UniformDist(low=[0.0, 1.0], high=[1.0, 3.0]).sample(100000, seed=1)
        np.testing.assert_allclose(x.mean(axis=0), [0.5, 2.0], atol=0.01)
        np.testing.assert_allclose(x.var(axis=0), [1.0 / 12.0, 4.0 / 12.0], atol=0.005)
        self.assertTrue(((x[:, 0] >= 0.0) & (x[:, 0] <= 1.0)).all())
        np.testing.assert_array_equal(ConstantDist([4.0, -1.0]).sample(3, seed=1), [[4.0, -1.0]] * 3)

    def test_empirical_with_and_without_replacement(self):
        rows = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
        with_rep = EmpiricalDist(rows, bootstrap=True)
        x = with_rep.sample(100000, seed=4)
        np.testing.assert_allclose(x.mean(axis=0), [2.5, 25.0], rtol=0.01)
        self.assertEqual(with_rep.mean.tolist(), [2.5, 25.0])
        without = EmpiricalDist(rows, bootstrap=False)
        x = without.sample(12, seed=4)
        np.testing.assert_array_equal(x[:, 1], 10.0 * x[:, 0])            # whole rows
        for cycle in range(3):                                              # every row once per cycle
            self.assertEqual(sorted(x[4 * cycle:4 * cycle + 4, 0].tolist()), [1.0, 2.0, 3.0, 4.0])

    def test_seed_determinism(self):
        d = NormalDist(mean=[0.0, 1.0], std=[1.0, 2.0])
        np.testing.assert_array_equal(d.sample(50, seed=9), d.sample(50, seed=9))
        self.assertFalse(np.array_equal(d.sample(50, seed=9), d.sample(50, seed=10)))


class ProcessMoments(unittest.TestCase):
    def test_linear_stationary_mean(self):
        # x' = 1 + 0.5 x + eps, eps ~ N(0, 0.1^2): stationary mean 2, variance 0.01 / 0.75
        ar = AutoregressiveModel(["x"], initial_state=[0.0], lag_coefficients=[[0.5]], intercept=[1.0],
                                 error=NormalDist(mean=0.0, std=0.1))
        v = ar.simulate(100000, num_stages=30, seed=5).values[:, :, 0]
        self.assertTrue((v[:, 0] == 0.0).all())
        self.assertAlmostEqual(v[:, 1].mean(), 1.0, delta=0.002)
        self.assertAlmostEqual(v[:, -1].mean(), 2.0, delta=0.002)
        self.assertAlmostEqual(v[:, -1].var(), 0.01 / 0.75, delta=0.0005)
        self.assertAlmostEqual(float(ar.expected_next(0, [3.0])[0]), 2.5, places=15)

    def test_log_conditional_mean(self):
        # ln x' = 0.2 + 0.7 ln x + eps, eps ~ N(0, 0.3^2): E[x'|x] = exp(0.2 + 0.7 ln x + 0.045)
        ar = AutoregressiveModel(["x"], initial_state=[1.5], lag_coefficients=[[0.7]], intercept=[0.2],
                                 error=NormalDist(mean=0.0, std=0.3), kind="log")
        analytical = math.exp(0.2 + 0.7 * math.log(1.5) + 0.045)
        v = ar.simulate(100000, num_stages=2, seed=6).values[:, 1, 0]
        self.assertAlmostEqual(v.mean(), analytical, delta=0.005 * analytical)
        self.assertAlmostEqual(float(ar.expected_next(0, [1.5])[0]), analytical, places=12)

    def test_geometric_normal_error(self):
        # x' = exp(0.1 + 0.9 ln x) e, e ~ N(1.08, 0.25^2): E[x'|x] = exp(0.1 + 0.9 ln x) 1.08
        ar = AutoregressiveModel(["x"], initial_state=[2.0], lag_coefficients=[[0.9]], intercept=[0.1],
                                 error=NormalDist(mean=1.08, std=0.25), kind="geometric")
        analytical = math.exp(0.1 + 0.9 * math.log(2.0)) * 1.08
        v = ar.simulate(200000, num_stages=2, seed=8).values[:, 1, 0]
        self.assertAlmostEqual(v.mean(), analytical, delta=0.005 * analytical)
        self.assertAlmostEqual(float(ar.expected_next(0, [2.0])[0]), analytical, places=12)

    def test_multiplicative_and_periodic(self):
        # two seasons, stage 0 in season 0: the transition t -> t+1 uses the intercept of season (t + 1) % 2
        eps = NormalDist(mean=0.0, std=0.2)
        ar = AutoregressiveModel(["x"], initial_state=[1.0], lag_coefficients=[[0.0]],
                                 intercept=Seasonal([[1.0], [2.0]]), error=eps, kind="multiplicative", initial_season=0)
        v = ar.simulate(100000, num_stages=3, seed=7).values[:, :, 0]
        f = math.exp(0.02)
        self.assertAlmostEqual(v[:, 1].mean(), 2.0 * f, delta=0.01)
        self.assertAlmostEqual(v[:, 2].mean(), 1.0 * f, delta=0.005)
        self.assertAlmostEqual(float(ar.expected_next(0, [5.0])[0]), 2.0 * f, places=12)
        # non-normal errors give no closed form for the multiplicative kind
        ar2 = AutoregressiveModel(["x"], initial_state=[1.0], lag_coefficients=[[0.0]], intercept=[1.0],
                                  error=UniformDist(low=[0.0], high=[1.0]), kind="multiplicative")
        self.assertIsNone(ar2.expected_next(0, [5.0]))

    def test_vector_and_random_initial_state(self):
        eps = NormalDist(mean=[0.0, 0.0], cov=[[0.04, 0.01], [0.01, 0.04]])
        init = NormalDist(mean=[1.0, 2.0], std=[0.5, 0.5])
        ar = AutoregressiveModel(["a", "b"], initial_state=init, lag_coefficients=[[0.5, 0.2], [0.1, 0.3]],
                                 intercept=[0.5, -0.5], error=eps)
        v = ar.simulate(100000, num_stages=2, seed=8).values
        np.testing.assert_allclose(v[:, 0].mean(axis=0), [1.0, 2.0], atol=0.01)
        np.testing.assert_allclose(v[:, 1].mean(axis=0), [0.5 + 0.5 + 0.4, -0.5 + 0.1 + 0.6], atol=0.01)

    def test_sample_determinism(self):
        ar = AutoregressiveModel(["x"], initial_state=[1.0], lag_coefficients=[[0.8]], intercept=[0.1],
                                 error=NormalDist(mean=0.0, std=0.2), kind="log")
        a, b, c = (ar.simulate(20, num_stages=10, seed=s).values for s in (42, 42, 43))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_independent_process(self):
        p = IndependentProcess(["x"], distribution=Seasonal([NormalDist(mean=10.0, std=1.0),
                                                             NormalDist(mean=20.0, std=1.0)]), initial_state=[5.0])
        v = p.simulate(20000, num_stages=4, seed=9).values[:, :, 0]
        self.assertTrue((v[:, 0] == 5.0).all())
        np.testing.assert_allclose(v[:, 1:].mean(axis=0), [20.0, 10.0, 20.0], atol=0.05)
        self.assertAlmostEqual(float(p.expected_next(1, [0.0])[0]), 10.0, places=15)

    def test_time_series_sample_replay(self):
        # 3 paths of 2 stages: path i is (i, 10 i)
        data = np.array([[[0.0], [0.0]], [[1.0], [10.0]], [[2.0], [20.0]]])
        tss = TimeSeriesSample(data, ["x"])
        self.assertEqual((tss.sample_size, tss.num_stages, tss.dim), (3, 2, 1))
        v = tss.simulate(7, num_stages=2).values[:, :, 0]
        np.testing.assert_array_equal(v[:, 0], [k % 3 for k in range(7)])       # round robin
        np.testing.assert_array_equal(v[:, 1], 10.0 * v[:, 0])
        tss.bootstrap = True
        counts = np.bincount(tss.simulate(30000, num_stages=2, seed=10).values[:, 0, 0].astype(int), minlength=3)
        np.testing.assert_allclose(counts / 30000.0, [1 / 3] * 3, atol=0.015)


def random_walk(T):
    """x_0 = 0, x_{t+1} = x_t + N(0, 1)."""
    return AutoregressiveModel(["x"], initial_state=[0.0], lag_coefficients=[[1.0]], intercept=[0.0],
                               error=NormalDist(mean=0.0, std=1.0), num_stages=T)


def cell(values, i):
    """Voronoi cell (lo, hi) of value i among the one-dimensional node values."""
    v = values[i]
    lo = max([0.5 * (v + w) for w in values if w < v], default=-math.inf)
    hi = min([0.5 * (v + w) for w in values if w > v], default=math.inf)
    return lo, hi


def transition(lattice, t, i, j):
    """Transition probability from node i of stage t to node j of stage t + 1 (0 without an arc)."""
    ptr, idx, val, shared = lattice._inner.transitions(t)
    b, e = (ptr[0], ptr[1]) if shared >= 0 else (ptr[i], ptr[i + 1])
    hit = np.flatnonzero(idx[b:e] == j)
    return float(val[b + hit[0]]) if len(hit) else 0.0


class LatticeStructure(unittest.TestCase):
    def test_finalize_prunes_and_normalises(self):
        # stage 1 node 2 is unreachable, stage 1 node 1 has no successor: both are dropped
        lat = Lattice.from_arrays("x", values=[[0.0], [-1.0, 0.0, 1.0], [-2.0, 2.0]],
                                  transitions=[[[3.0, 1.0, 0.0]], [[2.0, 2.0], [0.0, 0.0], [5.0, 0.0]]])
        self.assertEqual(lat.nodes_per_stage, [1, 1, 2])
        self.assertEqual(lat.get_nodes(1)[0].values[0], -1.0)
        self.assertEqual(lat.num_nodes, 4)
        self.assertEqual(lat.get_nodes(2)[1].index, 3)
        root = lat.root_nodes[0]
        self.assertAlmostEqual(root.get_transition_probability(lat.get_nodes(1)[0]), 1.0, places=15)
        self.assertAlmostEqual(lat.get_nodes(1)[0].get_transition_probability(lat.get_nodes(2)[0]), 0.5, places=15)
        self.assertAlmostEqual(lat.get_nodes(2)[1].unconditional_probability, 0.5, places=15)
        self.assertEqual(root.expected_state(stages_ahead=2)["x"], 0.0)
        self.assertEqual(root.expected_state(stages_ahead=1)["x"], -1.0)

    def test_posteriors_expectations_and_root_weights(self):
        # two roots with weights 1:3, dense transitions
        lat = Lattice.from_arrays("x", values=[[0.0, 1.0], [10.0, 20.0]], transitions=[[[1.0, 1.0], [1.0, 3.0]]],
                                  root_probabilities=[1.0, 3.0])
        roots, kids = lat.get_nodes(0), lat.get_nodes(1)
        self.assertAlmostEqual(roots[0].unconditional_probability, 0.25, places=15)
        self.assertAlmostEqual(kids[0].unconditional_probability, 0.3125, places=15)     # 0.25 * 0.5 + 0.75 * 0.25
        self.assertAlmostEqual(kids[0].get_posterior_probability(roots[0]), 0.4, places=15)   # 0.125 / 0.3125
        self.assertAlmostEqual(roots[1].expected_state(stages_ahead=1)["x"], 0.25 * 10.0 + 0.75 * 20.0, places=12)
        roots_drawn = lat.simulate(20000, seed=1).values[:, 0, 0]          # root values 0 and 1
        self.assertAlmostEqual(roots_drawn.mean(), 0.75, delta=0.015)

    def test_nearest_matches_brute_force_weighted(self):
        rng = np.random.default_rng(2)
        values = rng.standard_normal((200, 3))
        lat = Lattice.from_arrays(["a", "b", "c"], values=[values], transitions=[], distance_weights=[1.0, 4.0, 0.25])
        w = np.array([1.0, 4.0, 0.25])
        for v in rng.standard_normal((2000, 3)):
            best = int(np.argmin(((values - v) ** 2 * w).sum(axis=1)))
            self.assertEqual(lat.nearest_node(0, v).local_index, best)

    def test_random_walk_lattice(self):
        T = 4
        lat = Lattice.from_process(random_walk(T), num_stages=T, nodes_per_stage=[1, 5, 5, 5],
                                   placement_sample_size=20000, transition_sample_size=20000, seed=7, num_threads=2)
        self.assertEqual(lat.nodes_per_stage, [1, 5, 5, 5])
        self.assertEqual(lat.root_nodes[0].values[0], 0.0)
        for t in range(T):
            prob = lat._inner.prob(t)
            self.assertAlmostEqual(prob.sum(), 1.0, places=12)
            for node in lat.get_nodes(t):
                if t + 1 < T:
                    self.assertAlmostEqual(sum(node.get_transition_probability(s) for s in node.successors), 1.0,
                                           places=12)
                if t > 0:
                    # Bayes: P(pred | node) P(node) = P(pred) p(pred -> node)
                    total = 0.0
                    for pred in node.predecessors:
                        post = node.get_posterior_probability(pred)
                        total += post
                        self.assertAlmostEqual(post * node.unconditional_probability,
                                               pred.unconditional_probability * pred.get_transition_probability(node),
                                               places=12)
                    self.assertAlmostEqual(total, 1.0, places=12)
        for t in range(1, T):
            s = math.sqrt(t)
            vals = np.sort(lat._inner.values(t)[:, 0])
            self.assertTrue(vals[0] < -1.2 * s and vals[-1] > 1.2 * s)
            self.assertTrue((np.diff(vals) > 0.5 * s).all())
            # node probabilities match the Gaussian cell masses
            raw = lat._inner.values(t)[:, 0]
            for i in range(5):
                lo, hi = cell(raw, i)
                self.assertAlmostEqual(lat._inner.prob(t)[i], normal_cdf(hi / s) - normal_cdf(lo / s), delta=0.02)
            self.assertAlmostEqual(float(lat._inner.prob(t) @ raw), 0.0, delta=0.05 * s)

    def test_transition_probabilities_match_gaussian_cells(self):
        lat = Lattice.from_process(random_walk(3), num_stages=3, nodes_per_stage=[1, 3, 5],
                                   placement_sample_size=100000, transition_sample_size=100000, seed=11, num_threads=4)
        x1, x2 = lat._inner.values(1)[:, 0], lat._inner.values(2)[:, 0]
        for i in range(3):
            lo, hi = cell(x1, i)
            grid = np.linspace(max(lo, -8.0), min(hi, 8.0), 4001)
            mid = 0.5 * (grid[1:] + grid[:-1])
            w = np.exp(-0.5 * mid ** 2)
            for j in range(5):
                lo2, hi2 = cell(x2, j)
                mass = np.array([normal_cdf(hi2 - x) - normal_cdf(lo2 - x) for x in mid])
                self.assertAlmostEqual(transition(lat, 1, i, j), float((w * mass).sum() / w.sum()), delta=0.03)

    def test_fourth_distance_and_two_dimensions(self):
        eps = NormalDist(mean=[0.0, 0.0], cov=[[0.04, 0.02], [0.02, 0.09]])
        ar = AutoregressiveModel(["a", "b"], initial_state=[1.0, 2.0], lag_coefficients=[[0.8, 0.0], [0.1, 0.7]],
                                 intercept=[0.1, 0.0], error=eps, kind="log")
        lat = Lattice.from_process(ar, num_stages=3, nodes_per_stage=10, placement_sample_size=5000,
                                   transition_sample_size=5000, distance_measure="fourth", seed=5, num_threads=2)
        self.assertEqual(lat.nodes_per_stage[0], 1)
        np.testing.assert_array_equal(lat.root_nodes[0].values, [1.0, 2.0])
        self.assertTrue(8 <= lat.nodes_per_stage[1] <= 10)
        for t in (1, 2):
            self.assertTrue((lat._inner.values(t) > 0).all())
        e = lat.root_nodes[0].expected_state(stages_ahead=1)
        m = ar.expected_next(0, [1.0, 2.0])
        np.testing.assert_allclose([e["a"], e["b"]], m, rtol=0.03)

    def test_lattice_as_process(self):
        lat = Lattice.from_process(random_walk(4), num_stages=4, nodes_per_stage=[1, 5, 5, 5],
                                   placement_sample_size=5000, transition_sample_size=5000, seed=3, num_threads=2)
        self.assertEqual((lat.num_stages, lat.dim, lat.names), (4, 1, ["x"]))
        paths = lat.simulate(100, seed=4).values[:, :, 0]
        for t in range(4):
            self.assertTrue(np.isin(paths[:, t], lat._inner.values(t)[:, 0]).all())   # node values only
        node = lat.get_nodes(1)[2]
        e = lat.expected_next(1, node.values + 1e-6)                          # nearest node's expectation
        self.assertAlmostEqual(float(e[0]), node.expected_state(stages_ahead=1)["x"], places=15)
        with self.assertRaises(ValueError):                                  # no stage after the last
            lat.expected_next(3, node.values)


if __name__ == "__main__":
    unittest.main()
