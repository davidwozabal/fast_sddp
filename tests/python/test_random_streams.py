"""Random streams through the Python API.

The first values for fixed seeds are pinned: the samplers are the library's own (no standard
library distributions), so a seed gives the same draws on every platform. The wheel builds run this
module against each installed wheel on Linux, macOS and Windows (pyproject.toml, test-command), the
CI on Linux runs it with the other tests. Integers and lattice paths are compared exactly; values
computed with floating-point arithmetic (uniform, normal and Student-t variates, processes) to a
relative 1e-13, since math libraries and fused multiply-add may change the last bits. These values
are a subset of those pinned in C++ (tests/cpp/test_random.cpp, same seeds), whose tests run in CI
on Linux x86_64 only.

The statistical checks draw large samples and compare moments, Kolmogorov-Smirnov statistics
against the exact distribution functions, and frequencies with their expectations. The samples are
seeded, so the statistics are fixed numbers; the bounds are the 0.1 % quantiles of the statistics
under a correct sampler, so a sampler that is wrong by more than sampling noise fails. The large
samples also pin their last draw (and the normal sample its tail draws): an accept/reject decision
of the ziggurat (wedge, tail) or of the gamma's acceptance test that came out differently would
shift the stream and change every later draw. So each wheel checks, with the math library of its
platform, that tens of thousands of wedge decisions, hundreds of tail draws and millions of gamma
decisions come out as pinned.
"""
import math
import unittest

import numpy as np

from fast_sddp import AutoregressiveModel, EmpiricalDist, Lattice, NormalDist, StudentTDist, UniformDist

REL = 1e-13
# 0.1 % quantile of the Kolmogorov distribution (sqrt(n) times the KS distance) and of the
# chi-square distribution with 6 degrees of freedom.
KS_LIMIT = 1.95
CHI2_6_LIMIT = 22.46

_erfc = np.frompyfunc(math.erfc, 1, 1)


def normal_cdf(x):
    return 0.5 * _erfc(-np.asarray(x) / math.sqrt(2.0)).astype(float)


def ks_statistic(sample, cdf):
    """sqrt(n) times the Kolmogorov-Smirnov distance between a sample and a distribution function."""
    x = np.sort(np.asarray(sample, dtype=float).ravel())
    n = len(x)
    f = cdf(x)
    i = np.arange(n)
    return math.sqrt(n) * max(float(np.max(f - i / n)), float(np.max((i + 1) / n - f)))


def chi_square(counts, probabilities):
    counts = np.asarray(counts, dtype=float)
    expected = counts.sum() * np.asarray(probabilities, dtype=float)
    return float(np.sum((counts - expected) ** 2 / expected))


class PinnedValues(unittest.TestCase):
    """The first draws for fixed seeds (the same seeds and values as tests/cpp/test_random.cpp)."""

    def assert_rel(self, actual, expected):
        np.testing.assert_allclose(np.asarray(actual, dtype=float).ravel(), np.asarray(expected, dtype=float).ravel(),
                                   rtol=REL, atol=0.0)

    def test_normal(self):
        d = NormalDist(mean=[1.0, -2.0], cov=[[4.0, 1.2], [1.2, 1.0]])
        self.assert_rel(d.sample(3, seed=11), [-0.19832536751805629, -1.7141239089729077, -0.88434062521548107,
                                               -2.6573542546436002, 3.3085855341274666, -1.1134463131609842])

    def test_uniform(self):
        x = UniformDist(low=[-1.0, 10.0], high=[1.0, 20.0]).sample(3, seed=12)
        self.assert_rel(x, [-0.21172824671086898, 10.518257826914484, -0.022751237587487871,
                            10.146886043335156, -0.39618529761149945, 10.63825010743084])

    def test_student_t(self):
        x = StudentTDist(location=[0.0, 5.0], scale=[1.0, 2.0], degrees_of_freedom=[4.0, 1.5]).sample(3, seed=13)
        self.assert_rel(x, [0.897705063314433, 4.5162997276144194, 1.2600676682475935,
                            5.2337843233868231, -0.28120671111949691, 6.3082930025791377])

    def test_empirical(self):
        rows = np.arange(7.0)
        self.assertEqual(EmpiricalDist(rows, bootstrap=True).sample(10, seed=14)[:, 0].tolist(),
                         [5, 4, 6, 2, 5, 3, 3, 3, 5, 1])
        self.assertEqual(EmpiricalDist(rows, bootstrap=False).sample(14, seed=15)[:, 0].tolist(),
                         [0, 5, 1, 3, 2, 6, 4, 6, 3, 1, 2, 0, 4, 5])

    def test_autoregressive_paths(self):
        ar = AutoregressiveModel(["a", "b"], initial_state=[3.0, 2.0], lag_coefficients=[[0.5, 0.0], [0.0, 0.5]],
                                 intercept=[1.5, 1.0], error=NormalDist(mean=[0.0, 0.0], std=[1.0, 0.8]), kind="linear")
        self.assert_rel(ar.simulate(1, num_stages=4, seed=16).values,
                        [3, 2, 2.7711791019248864, 2.9068084600507254, 4.1868747451461008, 2.8773875407155414,
                         1.8260460857244796, 2.0536362037599218])
        # The log kind: exp and log of the states.
        lg = AutoregressiveModel(["x"], initial_state=[2.0], lag_coefficients=[[0.8]], intercept=[0.2],
                                 error=NormalDist(mean=[0.0], std=[0.3]), kind="log")
        self.assert_rel(lg.simulate(1, num_stages=5, seed=19).values,
                        [2, 3.126037259361849, 4.664883941240537, 5.315383120607949, 4.86788704429697])

    def test_lattice_paths(self):
        lattice = Lattice.from_arrays("x", values=[[0.0], [1.0, 2.0, 3.0], [4.0, 5.0]],
                                      transitions=[[[0.2, 0.5, 0.3]], [[0.9, 0.1], [0.5, 0.5], [0.25, 0.75]]])
        paths = lattice.simulate(8, seed=17).values[:, :, 0]
        nodes = [(0, 2, 1), (0, 1, 0), (0, 1, 1), (0, 1, 0), (0, 2, 1), (0, 1, 1), (0, 0, 0), (0, 0, 0)]
        expected = [[0.0, [1.0, 2.0, 3.0][i], [4.0, 5.0][j]] for _, i, j in nodes]
        self.assertEqual(paths.tolist(), expected)


class SamplerStatistics(unittest.TestCase):
    """Large samples against the exact distributions."""

    def test_standard_normal(self):
        n = 1_000_000
        z = NormalDist(mean=0.0, std=1.0).sample(n, seed=101)[:, 0]
        se = 1.0 / math.sqrt(n)
        self.assertLess(abs(z.mean()), 4 * se)
        self.assertLess(abs(z.var() - 1.0), 4 * math.sqrt(2.0) * se)
        self.assertLess(abs(np.mean(z ** 3)), 4 * math.sqrt(15.0) * se)
        self.assertLess(abs(np.mean(z ** 4) - 3.0), 4 * math.sqrt(96.0) * se)
        self.assertLess(ks_statistic(z, normal_cdf), KS_LIMIT)
        # The tail beyond the ziggurat's base strip (r = 3.654) and the region of its wedges.
        q = 2.0 * 0.5 * math.erfc(3.6541528853610088 / math.sqrt(2.0))
        tail = np.abs(z) > 3.6541528853610088
        self.assertLess(abs(tail.sum() - q * n), 4 * math.sqrt(q * n))
        # Pinned: the tail draws (count, the first one) and the last draw of the stream.
        first = int(np.argmax(tail))
        self.assertEqual((int(tail.sum()), first), (254, 8445))
        np.testing.assert_allclose([z[first], z[-1]], [-3.660439649065744, 0.3621177564339204], rtol=REL, atol=0.0)
        beyond = np.abs(z[np.abs(z) > 2.5])
        p25 = 0.5 * math.erfc(2.5 / math.sqrt(2.0))
        self.assertLess(ks_statistic(beyond, lambda x: 1.0 - (1.0 - normal_cdf(x)) / p25), KS_LIMIT)

    def test_uniform(self):
        u = UniformDist(low=0.0, high=1.0).sample(1_000_000, seed=102)[:, 0]
        self.assertTrue(u.min() >= 0.0 and u.max() < 1.0)
        self.assertLess(ks_statistic(u, lambda x: x), KS_LIMIT)

    def test_student_t(self):
        # Closed-form distribution functions for 1, 2 and 4 degrees of freedom: gamma shapes 0.5
        # (the branch below 1), 1 and 2 of the chi-square variate; scipy's (if installed) for 0.7,
        # 7.5 and 40. The last draw of each sample is pinned.
        try:
            from scipy import stats
        except ImportError:
            stats = None
        cdfs = {
            1.0: lambda t: 0.5 + np.arctan(t) / math.pi,
            2.0: lambda t: 0.5 + t / (2.0 * np.sqrt(2.0 + t * t)),
            4.0: lambda t: 0.5 + 0.375 * (t / np.sqrt(1.0 + t * t / 4.0)) * (1.0 - t * t / (12.0 * (1.0 + t * t / 4.0))),
        }
        # Degrees of freedom: (seed, last draw).
        samples = {1.0: (104, 0.8090732560827824), 2.0: (105, -0.604425318350002), 4.0: (107, -1.5894480996486076),
                   0.7: (110, 0.7742367228719054), 7.5: (117, 1.4940242354259492), 40.0: (150, -0.30788145996859945)}
        for df, (seed, last) in samples.items():
            with self.subTest(df=df):
                t = StudentTDist(location=[0.0], scale=[1.0], degrees_of_freedom=[df]).sample(400_000, seed=seed)[:, 0]
                np.testing.assert_allclose(t[-1], last, rtol=REL, atol=0.0)
                if df in cdfs:
                    self.assertLess(ks_statistic(t, cdfs[df]), KS_LIMIT)
                elif stats is not None:
                    self.assertLess(ks_statistic(t, lambda x: stats.t.cdf(x, df)), KS_LIMIT)

    def test_empirical_frequencies(self):
        rows = np.arange(7.0)
        x = EmpiricalDist(rows, bootstrap=True).sample(700_000, seed=104)[:, 0].astype(int)
        self.assertLess(chi_square(np.bincount(x, minlength=7), [1 / 7] * 7), CHI2_6_LIMIT)
        # Without replacement: every block of 7 draws is a permutation (one shuffle per cycle), and
        # each row is equally likely at each position.
        y = EmpiricalDist(rows, bootstrap=False).sample(7 * 20_000, seed=105)[:, 0].astype(int).reshape(-1, 7)
        self.assertTrue(np.all(np.sort(y, axis=1) == np.arange(7)))
        for pos in (0, 3, 6):
            self.assertLess(chi_square(np.bincount(y[:, pos], minlength=7), [1 / 7] * 7), CHI2_6_LIMIT)

    def test_lattice_transition_frequencies(self):
        lattice = Lattice.from_arrays("x", values=[[0.0], [1.0, 2.0, 3.0], [4.0, 5.0]],
                                      transitions=[[[0.2, 0.5, 0.3]], [[0.9, 0.1], [0.5, 0.5], [0.25, 0.75]]])
        v = lattice.simulate(300_000, seed=106).values[:, :, 0]
        stage1 = np.bincount(v[:, 1].astype(int) - 1, minlength=3)
        self.assertLess(chi_square(stage1, [0.2, 0.5, 0.3]), 13.82)        # 2 degrees of freedom
        after_first = v[v[:, 1] == 1.0, 2]
        self.assertLess(chi_square([np.sum(after_first == 4.0), np.sum(after_first == 5.0)], [0.9, 0.1]), 10.83)


if __name__ == "__main__":
    unittest.main()
