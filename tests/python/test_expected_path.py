"""MarkovProcess.expected_path: exact expectations of the states, and the Averager that uses them.

Log models (and geometric ones with lognormal errors) propagate the mean and covariance of the
logarithm; the expectations are checked against the closed form and against Monte Carlo means.
Models whose one-step expectation is affine chain it; geometric models with other errors keep the
plug-in chain. The Averager's expected-value path on a process equals expected_path.
"""
import math
import unittest

import numpy as np

from fast_sddp import (AutoregressiveModel, Averager, DecisionProblem, IndependentProcess, LognormalDist,
                       MarkovProcess, NormalDist, Seasonal, TimeSeriesSample, rand)

T = 8


def mc_mean(process, n=200_000, seed=11):
    """Monte Carlo means of every stage and their standard errors, shape (T, dim)."""
    v = process.simulate(n, num_stages=T, seed=seed).values
    return v.mean(axis=0), v.std(axis=0, ddof=1) / math.sqrt(n)


def chained(process, x0, n):
    """The plug-in chain E[x_{s+1} | x_s = E[x_s]] from x0, n rows including x0."""
    rows, x = [np.asarray(x0, dtype=float)], np.asarray(x0, dtype=float)
    for s in range(n - 1):
        x = process.expected_next(s, x)
        rows.append(x)
    return np.array(rows)


class ExpectedPath(unittest.TestCase):
    def assert_mc(self, process, path, tol=4.5):
        mean, se = mc_mean(process)
        z = np.abs(path - mean) / np.maximum(se, 1e-12)
        self.assertLess(z.max(), tol, "largest deviation %.2f standard errors" % z.max())

    def test_univariate_log_closed_form(self):
        # ln x' = 0.2 + 0.8 ln x + e, e ~ N(0, 0.3^2), x_0 = 5
        ar = AutoregressiveModel("x", initial_state=5.0, lag_coefficients=0.8, intercept=0.2,
                                 error=NormalDist(mean=0.0, std=0.3), kind="log")
        path = ar.expected_path(num_stages=T)[:, 0]
        m, v, exact = math.log(5.0), 0.0, []
        for s in range(T):
            exact.append(math.exp(m + v / 2))
            m, v = 0.2 + 0.8 * m, 0.64 * v + 0.09
        np.testing.assert_allclose(path, exact, rtol=1e-12)
        plug_in = chained(ar, [5.0], T)[:, 0]
        self.assertGreater(abs(plug_in[-1] / path[-1] - 1), 1e-3)   # the chain misses the variance terms
        self.assertEqual(plug_in[1], path[1])                         # one step is exact either way
        self.assert_mc(ar, path[:, None])

    def test_correlated_log_var_and_conditional(self):
        cov = [[0.04, 0.03], [0.03, 0.09]]
        A = [[0.6, 0.2], [0.1, 0.7]]
        ar = AutoregressiveModel(["a", "b"], initial_state=[3.0, 4.0], lag_coefficients=A, intercept=[0.4, 0.3],
                                 error=NormalDist(mean=[0.0, 0.05], cov=cov), kind="log")
        path = ar.expected_path(num_stages=T)
        self.assert_mc(ar, path)
        cond = ar.expected_path(num_stages=T, state={"a": 2.0, "b": 6.0}, stage=3)
        self.assertEqual(cond.shape, (T - 3, 2))
        np.testing.assert_array_equal(cond[0], [2.0, 6.0])
        np.testing.assert_allclose(cond[1], ar.expected_next(3, [2.0, 6.0]), rtol=1e-14)

    def test_periodic_log_with_lognormal_initial_state(self):
        errs = [NormalDist(mean=0.0, std=s) for s in (0.1, 0.4, 0.2)]
        init = LognormalDist(log_mean=math.log(10.0), log_std=0.25)
        ar = AutoregressiveModel("x", initial_state=init, lag_coefficients=Seasonal([[[0.9]], [[0.7]], [[0.95]]]),
                                 intercept=Seasonal([[0.1], [0.5], [0.0]]), error=Seasonal(errs), kind="log",
                                 initial_season=2)
        path = ar.expected_path(num_stages=T)
        self.assertAlmostEqual(path[0, 0], math.exp(math.log(10.0) + 0.25 ** 2 / 2), places=12)
        self.assert_mc(ar, path)

    def test_geometric(self):
        # lognormal multiplicative error: exact; normal error: the plug-in chain
        ln_err = LognormalDist(log_mean=-0.02, log_std=0.2)
        geo = AutoregressiveModel("x", initial_state=8.0, lag_coefficients=0.7, intercept=0.6, error=ln_err,
                                  kind="geometric")
        self.assert_mc(geo, geo.expected_path(num_stages=T))
        n_err = NormalDist(mean=1.0, std=0.1)
        geo_n = AutoregressiveModel("x", initial_state=8.0, lag_coefficients=0.7, intercept=0.6, error=n_err,
                                    kind="geometric")
        np.testing.assert_allclose(geo_n.expected_path(num_stages=T), chained(geo_n, [8.0], T), rtol=1e-14)

    def test_affine_models_chain(self):
        lin = AutoregressiveModel("x", initial_state=10.0, lag_coefficients=0.5, error=NormalDist(mean=2.0, std=1.0))
        np.testing.assert_allclose(lin.expected_path(num_stages=T), chained(lin, [10.0], T), rtol=1e-14)
        mult = AutoregressiveModel("x", initial_state=10.0, lag_coefficients=0.9, intercept=1.0,
                                   error=NormalDist(mean=0.0, std=0.3), kind="multiplicative")
        np.testing.assert_allclose(mult.expected_path(num_stages=T), chained(mult, [10.0], T), rtol=1e-14)
        self.assert_mc(mult, mult.expected_path(num_stages=T))
        ind = IndependentProcess("d", distribution=NormalDist(mean=3.0, std=1.0), initial_state=[1.0])
        np.testing.assert_allclose(ind.expected_path(num_stages=T)[:, 0], [1.0] + [3.0] * (T - 1))

    def test_combined_and_unavailable(self):
        log = AutoregressiveModel("p", initial_state=5.0, lag_coefficients=0.8, intercept=0.2,
                                  error=NormalDist(mean=0.0, std=0.3), kind="log")
        ind = IndependentProcess("d", distribution=NormalDist(mean=3.0, std=1.0), initial_state=[1.0])
        both = MarkovProcess.combine(log, ind)
        path = both.expected_path(num_stages=T)
        np.testing.assert_allclose(path[:, 0], log.expected_path(num_stages=T)[:, 0], rtol=1e-14)
        np.testing.assert_allclose(path[:, 1], ind.expected_path(num_stages=T)[:, 0], rtol=1e-14)
        sample = TimeSeriesSample(np.ones((3, T, 1)), ["y"])
        self.assertIsNone(sample.expected_path(num_stages=T, state=[1.0], stage=0))
        with self.assertRaises(ValueError):
            log.expected_path(num_stages=T, stage=2)          # a stage needs a state
        with self.assertRaises(TypeError):                    # the options are keyword-only
            log.expected_path(T)

    def test_averager_uses_the_exact_path(self):
        """The expected-value problem on a log process prices every stage at E[x_s]."""
        ar = AutoregressiveModel("P", initial_state=30.0, lag_coefficients=0.9, error=NormalDist(mean=0.3, std=0.2),
                                 kind="log")
        m = DecisionProblem("price")
        for t in range(T):
            m.add_variable(t, "x", lb=1.0, ub=1.0, obj=rand("P"))
        ev = Averager(m, ar).solve()
        np.testing.assert_allclose(ev.state["P"][0], ar.expected_path(num_stages=T)[:, 0], rtol=1e-12)
        self.assertAlmostEqual(ev.total_objective[0], ar.expected_path(num_stages=T)[:, 0].sum(), places=8)


if __name__ == "__main__":
    unittest.main()
