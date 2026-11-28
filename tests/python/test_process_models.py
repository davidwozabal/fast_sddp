"""Process models: Student-t and Gaussian-copula distributions, combined distributions and
processes, state space models; lattices and optimizer runs on them (the gas storage notebook)."""
import math
import unittest

import numpy as np

from fast_sddp import (AutoregressiveModel, CombinedDist, CombinedProcess, ConstantDist, DecisionProblem,
                      DynamicOptimizer, GaussianCopula, IndependentProcess, Lattice, LognormalDist, MarkovProcess,
                      NormalDist, ProbabilityDist, Seasonal, StateSpaceModel, StudentTDist, TimeSeriesSample,
                      UniformDist, rand)


def spearman(a, b):
    """Spearman rank correlation (average ranks for ties)."""
    import pandas as pd
    return pd.Series(a).corr(pd.Series(b), method="spearman")


class Distributions(unittest.TestCase):
    def test_tdist(self):
        # Equal degrees of freedom nu: covariance nu / (nu - 2) S with S = D R D.
        t = StudentTDist(location=[50, 30], scale=[20, 10], correlation=[[1.0, -0.5], [-0.5, 1.0]],
                         degrees_of_freedom=[8, 8])
        self.assertEqual(t.mean.tolist(), [50.0, 30.0])
        x = t.sample(400000, seed=1)
        np.testing.assert_allclose(x.mean(axis=0), [50, 30], atol=0.2)
        S = np.array([[400.0, -100.0], [-100.0, 100.0]])
        np.testing.assert_allclose(np.cov(x.T), 8 / 6 * S, atol=0.03 * 8 / 6 * 400)
        d = StudentTDist(location=[50, 30], scale=[20, 10], degrees_of_freedom=6)   # one value for every component
        np.testing.assert_allclose(np.cov(d.sample(400000, seed=2).T), np.diag([400.0, 100.0]) * 1.5, atol=0.03 * 600)
        r = StudentTDist(location=[0, 0], loadings=[[3.0], [6.0]], degrees_of_freedom=[10.0])   # one factor
        self.assertEqual(r.dim, 2)
        np.testing.assert_allclose(np.cov(r.sample(400000, seed=3).T), 9 * 10 / 8 * np.array([[1, 2], [2, 4]]),
                                   rtol=0.05)
        # a t distribution as a stagewise independent process
        process = IndependentProcess(["demand", "price"], distribution=t)
        self.assertEqual(process.simulate(3, num_stages=3).values.shape, (3, 3, 2))

    def test_gaussian_copula(self):
        rng = np.random.default_rng(5)
        sample = np.column_stack([rng.exponential(2.0, 250), rng.uniform(-1, 4, 250), rng.normal(0, 1, 250)])
        rho = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.0], [-0.3, 0.0, 1.0]])
        c = GaussianCopula(sample, rank_correlation=rho)
        np.testing.assert_allclose(c.mean, sample.mean(axis=0), rtol=1e-12)
        draws = IndependentProcess(range(3), distribution=c).simulate(100000, num_stages=1, seed=4).values[:, 0, :]
        for i in range(3):
            # every draw is a sample value, and the quantiles of the draws are the sample's quantiles
            self.assertTrue(np.isin(draws[:, i], sample[:, i]).all())
            srt = np.sort(sample[:, i])
            for q in (0.05, 0.5, 0.95):
                rank = np.searchsorted(srt, np.quantile(draws[:, i], q, method="lower"))
                self.assertLessEqual(abs(rank - int(q * 250)), 2)
            # every sample value has probability 1/250, the smallest and the largest included, so the
            # mean of the draws is the reported mean (frequency standard error 2e-4; the rank
            # round(u (n - 1)) would give the extremes 1 / 498)
            self.assertAlmostEqual(np.mean(draws[:, i] == srt[0]), 1 / 250, delta=8e-4)
            self.assertAlmostEqual(np.mean(draws[:, i] == srt[-1]), 1 / 250, delta=8e-4)
            self.assertAlmostEqual(draws[:, i].mean(), c.mean[i], delta=4 * draws[:, i].std() / np.sqrt(len(draws)))
        self.assertAlmostEqual(spearman(draws[:, 0], draws[:, 1]), 0.6, delta=0.015)
        self.assertAlmostEqual(spearman(draws[:, 0], draws[:, 2]), -0.3, delta=0.015)
        self.assertAlmostEqual(spearman(draws[:, 1], draws[:, 2]), 0.0, delta=0.015)

    def test_combine(self):
        normal, uniform = NormalDist(mean=1, std=2), UniformDist.standard(2)
        self.assertIs(ProbabilityDist.combine(normal), normal)
        combined = ProbabilityDist.combine(normal, uniform)
        self.assertIsInstance(combined, CombinedDist)
        self.assertEqual(combined.dim, 3)
        self.assertEqual(combined.mean.tolist(), [1.0, 0.5, 0.5])
        x = combined.sample(50000, seed=1)
        np.testing.assert_allclose(x.mean(axis=0), [1.0, 0.5, 0.5], atol=0.03)
        process = IndependentProcess(["D", "P", "Q"], distribution=combined)
        self.assertEqual(process.simulate(3, num_stages=2).values.shape, (3, 2, 3))
        self.assertEqual(ConstantDist.zero(3).mean.tolist(), [0.0] * 3)
        self.assertEqual(ConstantDist.one(1).mean.tolist(), [1.0])


def schwartz_smith(expose_hidden=True, days_per_stage=30):
    """The gas storage notebook's two-factor spot price model, parameters as printed there."""
    beta = 0.117441 * days_per_stage
    mu = [0.0, 0.000124 * days_per_stage]
    sigma_y = math.sqrt(0.032343 * 0.032343 * days_per_stage)
    sigma_z = math.sqrt(0.003316 * 0.003316 * days_per_stage)
    cov = [[(1 - math.exp(-2 * beta)) * sigma_y * sigma_y / (2 * beta), 0.0], [0.0, sigma_z * sigma_z]]
    ar_model = AutoregressiveModel(["s0", "s1"], initial_state=[0.0152, 3.3094],
                                   lag_coefficients=[[math.exp(-beta), 0], [0, 1]], error=NormalDist(mean=mu, cov=cov))
    ssm = StateSpaceModel(["price"], hidden=ar_model, initial_output=[27.0], output_matrix=[[1, 1]], kind="geometric",
                          expose_hidden=expose_hidden)
    return ssm, beta, mu, cov


def gas_storage_model(num_stages):
    """The gas storage notebook's decision model."""
    initial_storage, max_storage, max_inject, max_withdraw, loss, price_spread = 0.0, 1.0, 0.3, 0.3, 0.01, 0.02
    model = DecisionProblem()
    for t in range(num_stages):
        inject = model.add_variable(t, "inject", lb=0, ub=max_inject)
        withdraw = model.add_variable(t, "withdraw", lb=0, ub=max_withdraw)
        storage = model.add_variable(t, "storage", lb=0, ub=max_storage)
        storage == initial_storage + (1 - loss) * inject - (1 + loss) * withdraw
        initial_storage = storage
        model.obj += (1. - price_spread / 2.) * rand("price") * withdraw - (1. + price_spread / 2.) * rand("price") * inject
    return model


class StateSpaceModels(unittest.TestCase):
    def test_state_space_example(self):
        """A state space model with an AR(1) hidden state and a linear output."""
        ar = AutoregressiveModel("demand", initial_state=100.0, lag_coefficients=0.8,
                                 error=NormalDist(mean=100 * .2, std=10))
        ssm = StateSpaceModel(["price"], hidden=ar, initial_output=[10.0], output_matrix=[[0.1]],
                              error=NormalDist(mean=0.0, std=2))
        self.assertFalse(ssm.expose_hidden)
        self.assertEqual(ssm.names, ["price"])
        self.assertEqual(ssm.initial_output.tolist(), [10.0])
        self.assertEqual(ssm.simulate(1, num_stages=1).values[0, 0].tolist(), [10.0])
        # The outputs alone do not determine the hidden state: no conditional expectation.
        self.assertIsNone(ssm.expected_next(0, [10.0]))
        ssm.expose_hidden = True
        self.assertEqual(ssm.names, ["demand", "price"])
        self.assertEqual(ssm.simulate(1, num_stages=1).values[0, 0].tolist(), [100.0, 10.0])
        with self.assertRaises(TypeError):
            ssm.expose_hidden = 0
        # (100, 10) is the fixed point: 0.8 * 100 + 20 = 100, 0.1 * 100 = 10.
        np.testing.assert_allclose(ssm.expected_next(0, [100.0, 10.0]), [100.0, 10.0])
        sim = ssm.simulate(20000, num_stages=6, seed=3).values
        np.testing.assert_allclose(sim[:, 5, 1].mean(), 10.0, atol=0.06)
        # price_t - 0.1 demand_t is the output error N(0, 2^2) for t >= 1
        resid = sim[:, 1:, 1] - 0.1 * sim[:, 1:, 0]
        self.assertAlmostEqual(resid.mean(), 0.0, delta=0.02)
        self.assertAlmostEqual(resid.std(), 2.0, delta=0.02)

        # geometric, default error one: price = exp(0.1 * demand) exactly from stage 1 on
        hidden = NormalDist(mean=1 * .2, std=10)
        ar = AutoregressiveModel("demand", initial_state=1.0, lag_coefficients=0.8, error=hidden)
        geo = StateSpaceModel(["price"], hidden=ar, initial_output=[1.0], output_matrix=[[0.1]], kind="geometric",
                              expose_hidden=True)
        v = geo.simulate(10, num_stages=4, seed=1).values
        np.testing.assert_allclose(v[:, 1:, 1], np.exp(0.1 * v[:, 1:, 0]))
        np.testing.assert_allclose(v[:, 0, 1], 1.0)

        # seasonal (one season) with a random initial output and lognormal errors
        ns = StateSpaceModel(["price"], hidden=ar, initial_output=LognormalDist(log_mean=1, log_std=0.2),
                             output_matrix=Seasonal([[[0.1]]]),
                             error=Seasonal([LognormalDist(log_mean=0.0, log_std=2)]), kind="geometric",
                             expose_hidden=True, num_stages=2)
        self.assertEqual(ns.names, ["demand", "price"])
        self.assertEqual(ns.num_stages, 2)
        v = ns.simulate(2000, seed=2).values
        self.assertTrue((v[:, :, 1] > 0).all())
        self.assertAlmostEqual(np.log(v[:, 0, 1]).mean(), 1.0, delta=0.02)

    def test_periodic_and_intercepts(self):
        ar = AutoregressiveModel("h", initial_state=1.0, lag_coefficients=0.5, error=NormalDist(mean=0.0, std=0.0))
        ssm = StateSpaceModel("y", hidden=ar, initial_output=[0.0], output_matrix=Seasonal([[[1.0]], [[2.0]]]),
                              intercept=Seasonal([[10.0], [20.0]]), initial_season=1, num_stages=4)
        # h = 1, 0.5, 0.25, 0.125; y_t = c_k + D_k h_t with the season k = (1 + t) % 2 of stage t >= 1
        np.testing.assert_allclose(ssm.simulate(1, seed=1).values[0, :, 0], [0.0, 10.5, 20.5, 10.125])
        # the default error of a linear output is 0
        same = StateSpaceModel("y", hidden=ar, initial_output=[0.0], output_matrix=Seasonal([[[1.0]], [[2.0]]]),
                               intercept=Seasonal([[10.0], [20.0]]), error=ConstantDist([0.0]), initial_season=1,
                               num_stages=4)
        np.testing.assert_array_equal(same.simulate(1, seed=1).values, ssm.simulate(1, seed=1).values)
        st = StateSpaceModel("y", hidden=ar, initial_output=[0.0], output_matrix=[[1.0]], intercept=[3.0], num_stages=3)
        np.testing.assert_allclose(st.simulate(1, seed=1).values[0, :, 0], [0.0, 3.5, 3.25])
        with self.assertRaises(ValueError):                 # one error per output matrix
            StateSpaceModel("y", hidden=ar, initial_output=[0.0], output_matrix=Seasonal([[[1.0]], [[2.0]]]),
                            error=Seasonal([ConstantDist([0.0])]))
        with self.assertRaises(ValueError):                 # an initial output is required
            StateSpaceModel("y", hidden=ar, initial_output=None, output_matrix=[[1.0]], error=ConstantDist([0.0]))
        with self.assertRaises(TypeError):                  # also as an argument
            StateSpaceModel("y", hidden=ar, output_matrix=[[1.0]], error=ConstantDist([0.0]))

    def test_duplicate_names(self):
        ar = AutoregressiveModel("x", initial_state=1.0, lag_coefficients=0.5, error=NormalDist(mean=0, std=1))
        ssm = StateSpaceModel(["x"], hidden=ar, initial_output=[1.0], output_matrix=[[1.0]])
        with self.assertRaisesRegex(ValueError, "duplicate state variable x"):
            ssm.expose_hidden = True

    def test_schwartz_smith_moments(self):
        ssm, beta, mu, cov = schwartz_smith(expose_hidden=True)
        self.assertEqual(ssm.names, ["s0", "s1", "price"])
        v = ssm.simulate(100000, num_stages=3, seed=7).values
        self.assertTrue((v[:, 0, :] == [0.0152, 3.3094, 27.0]).all())
        # E[price_1] = exp(E[s0' + s1'] + Var(s0' + s1') / 2)
        m = 0.0152 * math.exp(-beta) + 3.3094 + mu[1]
        expected = math.exp(m + 0.5 * (cov[0][0] + cov[1][1]))
        self.assertAlmostEqual(v[:, 1, 2].mean(), expected, delta=0.003 * expected)
        np.testing.assert_allclose(ssm.expected_next(0, [0.0152, 3.3094, 27.0])[2], expected, rtol=1e-12)
        np.testing.assert_allclose(v[:, 1:, 2], np.exp(v[:, 1:, 0] + v[:, 1:, 1]), rtol=1e-12)


class Combined(unittest.TestCase):
    def test_combine(self):
        demand = IndependentProcess("demand", distribution=LognormalDist(log_mean=math.pow(100, .2), log_std=1))
        price = AutoregressiveModel("price", initial_state=50.0, lag_coefficients=0.5,
                                    error=NormalDist(mean=25.0, std=1.0))
        self.assertIs(MarkovProcess.combine(demand), demand)
        proc = MarkovProcess.combine(demand, price)
        self.assertIsInstance(proc, CombinedProcess)
        self.assertEqual(proc.names, ["demand", "price"])
        self.assertEqual(proc.dim, 2)
        sim = proc.simulate(5, num_stages=3, seed=9)
        self.assertEqual(sim.values.shape, (5, 3, 2))
        np.testing.assert_array_equal(sim.values, proc.simulate(5, num_stages=3, seed=9).values)
        self.assertFalse(np.array_equal(sim.values, proc.simulate(5, num_stages=3, seed=10).values))
        e = proc.expected_next(0, [1.0, 40.0])
        np.testing.assert_allclose(e, [math.exp(math.pow(100, .2) + 0.5), 45.0])
        with self.assertRaisesRegex(ValueError, "duplicate state variable price"):
            MarkovProcess.combine(proc, price)
        # A fixed-length sample sets the default number of stages; it has no expectations.
        tss = TimeSeriesSample(np.ones((2, 4, 1)), ["x"])
        both = MarkovProcess.combine(price, tss)
        self.assertEqual(both.num_stages, 4)
        self.assertIsNone(both.expected_next(0, [1.0, 1.0]))


class GasStorage(unittest.TestCase):
    """The gas storage notebook: Schwartz-Smith state space model, lattice on the hidden states
    (distance weights 1, 1, 0), DynamicOptimizer, policy simulation on the true process.
    Changes: a smaller lattice and sample sizes, squared instead of maximum distance (not
    available), an iteration limit and fixed seeds."""

    T = 12

    @classmethod
    def setUpClass(cls):
        cls.process = schwartz_smith(expose_hidden=True)[0]
        cls.lattice = Lattice.from_process(cls.process, num_stages=cls.T, nodes_per_stage=10,
                                           placement_sample_size=10000, transition_sample_size=10000,
                                           distance_weights=[1, 1, 0], seed=3)
        cls.model = gas_storage_model(cls.T)

    def test_lattice(self):
        lat = self.lattice
        self.assertEqual(lat.names, ["s0", "s1", "price"])
        self.assertEqual(lat.nodes_per_stage, [1] + [10] * (self.T - 1))
        root = lat.root_nodes[0]
        np.testing.assert_allclose(root.values, [0.0152, 3.3094, 27.0])
        # Node prices are cell means of the sampled prices (positive, around the model's mean level).
        prices = lat._inner.values(self.T - 1)[:, 2]
        self.assertTrue((prices > 0).all())
        # same seed, same lattice
        again = Lattice.from_process(self.process, num_stages=self.T, nodes_per_stage=10, placement_sample_size=10000,
                                     transition_sample_size=10000, distance_weights=[1, 1, 0], seed=3)
        for t in range(self.T):
            np.testing.assert_array_equal(lat._inner.values(t), again._inner.values(t))
            np.testing.assert_array_equal(lat._inner.prob(t), again._inner.prob(t))

    def test_optimize(self):
        opt = DynamicOptimizer(self.model, self.lattice, seed=1, max_iterations=40)
        status = opt.solve()
        self.assertIn(status, ("ITERATION_LIMIT", "BOUNDS_CONVERGED"))
        bound = opt.optimistic_bound()
        # A 10-node lattice: the bound lies between 1.5 and 3.5.
        self.assertGreater(bound, 1.5)
        self.assertLess(bound, 3.5)
        sim = opt.policy.simulate(sample_size=300, process=self.process, seed=2)
        total = sim.df.stage_objective.groupby(level=0).sum().iloc[:, 0]
        self.assertAlmostEqual(total.mean(), bound, delta=0.35 * bound)

        # Training passes on the true process.
        fop = DynamicOptimizer(self.model, self.process, lattice=self.lattice, forward_on_process=True,
                               seed=1, max_iterations=40)
        self.assertIn(fop.solve(), ("ITERATION_LIMIT", "BOUNDS_CONVERGED"))
        self.assertAlmostEqual(fop.optimistic_bound(), bound, delta=0.1 * bound)

    def test_hidden_states_lattice(self):
        """With hidden states (the default) the lattice is built on the price alone."""
        hidden = schwartz_smith(expose_hidden=False)[0]
        lat = Lattice.from_process(hidden, num_stages=4, nodes_per_stage=5,
                                   placement_sample_size=2000, transition_sample_size=2000, seed=1)
        self.assertEqual(lat.names, ["price"])
        model = gas_storage_model(4)
        opt = DynamicOptimizer(model, hidden, lattice=lat, forward_on_process=True, seed=1, max_iterations=20)
        self.assertIn(opt.solve(), ("ITERATION_LIMIT", "BOUNDS_CONVERGED"))


if __name__ == "__main__":
    unittest.main()
