"""The constructors of the distributions and processes: shape rules and their error messages, lags,
initial states, the season convention shared by all processes, state-space kinds and default
errors, and equivalent ways of giving the same model."""
import inspect
import math
import unittest

import numpy as np

from fast_sddp import (AutoregressiveModel, ConstantDist, EmpiricalDist, GaussianCopula, IndependentProcess,
                       LognormalDist, NormalDist, ProbabilityDist, Seasonal, State, StateSpaceModel, StudentTDist,
                       TimeSeriesSample, UniformDist)

LAG_MESSAGE = r"lag_coefficients: use one weight \(a (number|\d x \d matrix)\) for lag 1"


def path(process, num_stages=6, seed=1):
    """The first simulated path, shape (num_stages, dim)."""
    return process.simulate(1, num_stages=num_stages, seed=seed).values[0]


def constants(*values):
    """Seasonal point masses: the value of a stage shows the season whose parameters produced it."""
    return Seasonal([ConstantDist(float(v)) for v in values])


class LagCoefficients(unittest.TestCase):
    def ar(self, names="D", **kw):
        n = 1 if isinstance(names, str) else len(names)
        kw.setdefault("initial_state", 1.0)
        kw.setdefault("error", NormalDist(mean=[0.0] * n, std=0.1))
        return AutoregressiveModel(names, **kw)

    def test_a_plain_list_is_a_type_error(self):
        # for one variable a list could mean lags or seasons, for two a diagonal: all rejected
        for names, value in [("D", [0.6, 0.3]), (["a", "b"], [0.8, 0.5]), ("D", [[[0.5]], [[0.5]]]),
                             (["a", "b"], [np.eye(2), 2 * np.eye(2)]), ("D", (0.6, 0.3))]:
            with self.subTest(value=value), self.assertRaises(TypeError) as cm:
                self.ar(names, lag_coefficients=value)
            self.assertRegex(str(cm.exception), LAG_MESSAGE)
            self.assertIn("numpy.diag", str(cm.exception))
        for value in ["0.5", None, Seasonal([{1: 0.5}]), {1: [0.5, 0.2]}]:
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.ar(lag_coefficients=value)

    def test_a_bad_weight_inside_a_dict_or_seasonal_is_named(self):
        with self.assertRaisesRegex(TypeError, r"lag_coefficients\[2\]: a weight is a number, got \[0.3\]"):
            self.ar(lag_coefficients={1: 0.5, 2: [0.3]})
        with self.assertRaisesRegex(TypeError, "lag_coefficients, season 0: a weight is a number"):
            self.ar(lag_coefficients=Seasonal([[0.5], [0.6]]))
        with self.assertRaisesRegex(TypeError, r"lag_coefficients\[1\], season 1: a weight is a 2 x 2 matrix"):
            self.ar(["a", "b"], lag_coefficients={1: Seasonal([np.eye(2), [0.5, 0.5]])})

    def test_weights_of_the_wrong_shape(self):
        with self.assertRaisesRegex(ValueError, "a number is the weight of one variable.*numpy.diag"):
            self.ar(["a", "b"], lag_coefficients=0.5)
        with self.assertRaisesRegex(ValueError, r"must be a 2 x 2 matrix"):
            self.ar(["a", "b"], lag_coefficients=[[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
        with self.assertRaisesRegex(ValueError, r"lag_coefficients\[2\] must be a 2 x 2 matrix"):
            self.ar(["a", "b"], lag_coefficients={1: np.eye(2), 2: np.eye(3)})
        with self.assertRaisesRegex(ValueError, "integers >= 1"):
            self.ar(lag_coefficients={0: 0.5})
        with self.assertRaisesRegex(TypeError, "integers >= 1"):
            self.ar(lag_coefficients={"1": 0.5})
        with self.assertRaisesRegex(ValueError, "at least one lag"):
            self.ar(lag_coefficients={})

    def test_forms_of_lag_one(self):
        # a number, a 1 x 1 matrix, {1: weight} and a Seasonal of one weight are the same model
        forms = [0.9, [[0.9]], np.array([[0.9]]), {1: 0.9}, {1: [[0.9]]}, Seasonal([0.9]), np.float64(0.9)]
        paths = [path(self.ar(lag_coefficients=f, error=NormalDist(std=0.5)), seed=4) for f in forms]
        for f, p in zip(forms, paths):
            with self.subTest(form=f):
                np.testing.assert_array_equal(p, paths[0])
        m = self.ar(lag_coefficients=0.9)
        self.assertEqual(list(m.lag_coefficients), [1])
        self.assertEqual(m.lag_coefficients[1].tolist(), [[0.9]])
        self.assertEqual(m.num_lags, 1)

    def test_sparse_lags(self):
        m = self.ar(lag_coefficients={3: 0.2, 1: 0.5}, intercept=1.0, initial_state=[4.0, 3.0, 2.0])
        self.assertEqual(m.names, ["D", "D:1", "D:2"])
        self.assertEqual(m.num_lags, 3)
        self.assertEqual(list(m.lag_coefficients), [1, 3])            # ordered by lag; lag 2 is 0
        self.assertEqual(m.initial_state.tolist(), [4.0, 3.0, 2.0])
        # D' = 1 + 0.5 D + 0 D:1 + 0.2 D:2, and the lags shift
        np.testing.assert_allclose(m.expected_next(0, [4.0, 3.0, 2.0]), [1.0 + 2.0 + 0.4, 4.0, 3.0], rtol=1e-15)

    def test_var2_state_names_and_transition(self):
        W1 = np.array([[0.5, 0.1], [0.0, 0.4]])
        W2 = np.array([[0.2, 0.0], [0.1, 0.3]])
        m = self.ar(["a", "b"], lag_coefficients={1: W1, 2: W2}, intercept=[1.0, 2.0],
                    initial_state=[10.0, 20.0, 9.0, 19.0])
        self.assertEqual(m.names, ["a", "b", "a:1", "b:1"])
        self.assertEqual(m.initial_state.tolist(), [10.0, 20.0, 9.0, 19.0])
        x, x1 = np.array([10.0, 20.0]), np.array([9.0, 19.0])
        expected = np.concatenate([[1.0, 2.0] + W1 @ x + W2 @ x1, x])
        np.testing.assert_allclose(m.expected_next(0, np.concatenate([x, x1])), expected, rtol=1e-14)
        p = path(m, num_stages=8)
        np.testing.assert_array_equal(p[1:, 2:], p[:-1, :2])        # the lags are exact copies

    def test_seasonal_weight_of_one_lag(self):
        m = self.ar(lag_coefficients={1: Seasonal([0.5, 0.9]), 2: 0.1}, error=ConstantDist(0.0),
                    initial_state=[1.0, 1.0])
        self.assertEqual(m.period, 2)
        # stage 1 is in season 1 (weight 0.9), stage 2 in season 0 (weight 0.5)
        p = path(m, num_stages=3)[:, 0]
        self.assertAlmostEqual(p[1], 0.9 + 0.1, places=15)
        self.assertAlmostEqual(p[2], 0.5 * p[1] + 0.1 * 1.0, places=15)

    def test_lag_copies_are_exact(self):
        # The lags of an AR(p) model carry no error: they are exact copies of the earlier values in
        # every kind, also through exp(ln x) (they used to differ by about 1e-6 * std).
        for kind in AutoregressiveModel.KINDS:
            mean, std = (1.0, 0.01) if kind == "geometric" else (0.0, 0.2)
            m = AutoregressiveModel("D", initial_state=[20.0, 19.0], lag_coefficients={1: 0.5, 2: 0.3},
                                    intercept=0.1 if kind in ("log", "geometric") else 4.0,
                                    error=NormalDist(mean=mean, std=std), kind=kind)
            v = m.simulate(200, num_stages=30, seed=1).values
            with self.subTest(kind=kind):
                np.testing.assert_array_equal(v[:, 1:, 1], v[:, :-1, 0])
                self.assertEqual(m.expected_next(0, [20.0, 19.0])[1], 20.0)

    def test_more_lags_need_a_normal_or_constant_error(self):
        with self.assertRaises(NotImplementedError):
            AutoregressiveModel("D", initial_state=1.0, lag_coefficients={1: 0.5, 2: 0.2},
                                error=UniformDist(low=-1.0, high=1.0))


class InitialStateForms(unittest.TestCase):
    def ar(self, names, p, initial_state):
        n = 1 if isinstance(names, str) else len(names)
        lags = {k: np.eye(n) * 0.1 for k in range(1, p + 1)}
        return AutoregressiveModel(names, initial_state=initial_state, lag_coefficients=lags,
                                   error=NormalDist(mean=[0.0] * n, std=1.0))

    def test_ar_p_initial_state(self):
        cases = [("D", 1, 5.0, [5.0]), ("D", 3, 5.0, [5.0] * 3), ("D", 3, [5.0], [5.0] * 3),
                 ("D", 3, [3.0, 2.0, 1.0], [3.0, 2.0, 1.0]),
                 (["a", "b"], 1, 7.0, [7.0, 7.0]), (["a", "b"], 2, [1.0, 2.0], [1.0, 2.0, 1.0, 2.0]),
                 (["a", "b"], 2, [1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])]          # a, b, a:1, b:1
        for names, p, value, expected in cases:
            with self.subTest(names=names, p=p, value=value):
                m = self.ar(names, p, value)
                self.assertEqual(m.initial_state.tolist(), expected)
                self.assertEqual(path(m)[0].tolist(), expected)
                again = self.ar(names, p, m.initial_state)          # the attribute goes back in
                self.assertEqual(again.initial_state.tolist(), expected)

    def test_distributions_of_the_initial_state(self):
        self.assertIsInstance(self.ar(["a", "b"], 1, NormalDist(mean=[1.0, 2.0], std=0.1)).initial_state, NormalDist)
        m = self.ar(["a", "b"], 2, NormalDist(mean=[1.0, 2.0, 3.0, 4.0], std=0.1))   # n * p, in state order
        self.assertEqual(m.dim, 4)
        with self.assertRaisesRegex(ValueError, "dimension 2; the state has 4"):
            self.ar(["a", "b"], 2, NormalDist(mean=[1.0, 2.0], std=0.1))

    def test_wrong_shapes(self):
        # a 2-D array is rejected: with n == p a row per lag and a row per variable look alike
        for names, p, value in [("D", 3, [1.0, 2.0]), (["a", "b"], 2, [[1.0, 2.0], [3.0, 4.0]]),
                                ("D", 2, [[3.0], [2.0]]), (["a", "b"], 2, [[1.0, 2.0]]),
                                (["a", "b"], 1, [1.0, 2.0, 3.0])]:
            with self.subTest(names=names, p=p, value=value), self.assertRaisesRegex(ValueError, "initial_state"):
                self.ar(names, p, value)
        with self.assertRaisesRegex(ValueError, "initial_state is required"):
            self.ar("D", 1, None)
        with self.assertRaises(TypeError):
            AutoregressiveModel("D", lag_coefficients=0.5, error=NormalDist(std=1.0))   # missing keyword


class ShapeRules(unittest.TestCase):
    def test_intercept_of_the_wrong_length_mentions_seasonal(self):
        with self.assertRaisesRegex(ValueError, r"intercept must be a number or have 1 value.*Seasonal"):
            AutoregressiveModel("D", initial_state=1.0, lag_coefficients=0.5, error=NormalDist(std=1.0),
                                intercept=[0.1] * 12)
        with self.assertRaisesRegex(ValueError, r"intercept must be a number or have 2 value.*Seasonal"):
            StateSpaceModel(["p", "q"], hidden=self.hidden(), initial_output=0.0, output_matrix=[[1.0], [1.0]],
                            intercept=[0.1, 0.2, 0.3])

    def test_error_is_never_broadcast(self):
        with self.assertRaisesRegex(ValueError, "error of dimension 1 for 2 variable"):
            AutoregressiveModel(["a", "b"], initial_state=1.0, lag_coefficients=np.eye(2), error=NormalDist(std=1.0))
        with self.assertRaisesRegex(TypeError, "error must be a ProbabilityDist.*Seasonal"):
            AutoregressiveModel("D", initial_state=1.0, lag_coefficients=0.5,
                                error=[NormalDist(std=1.0), NormalDist(std=2.0)])

    def hidden(self):
        return IndependentProcess("h", distribution=ConstantDist(1.0), initial_state=1.0)

    def test_seasonal_lengths_must_agree(self):
        with self.assertRaisesRegex(ValueError, "same length.*intercept: 12, error: 4"):
            AutoregressiveModel("D", initial_state=1.0, lag_coefficients=0.5, intercept=Seasonal([0.0] * 12),
                                error=Seasonal([NormalDist(std=1.0)] * 4))
        with self.assertRaisesRegex(ValueError, r"lag_coefficients\[2\]: 3"):
            AutoregressiveModel("D", initial_state=1.0, lag_coefficients={1: 0.5, 2: Seasonal([0.1] * 3)},
                                intercept=Seasonal([0.0] * 2), error=NormalDist(std=1.0))
        with self.assertRaisesRegex(ValueError, "same length"):
            StateSpaceModel("y", hidden=self.hidden(), initial_output=0.0, output_matrix=Seasonal([1.0, 2.0]),
                            intercept=Seasonal([0.0, 1.0, 2.0]))

    def test_seasonal_where_it_is_not_allowed(self):
        s = Seasonal([1.0, 2.0])
        e = NormalDist(std=1.0)
        calls = {
            "AR names": lambda: AutoregressiveModel(Seasonal(["a", "b"]), initial_state=1.0, lag_coefficients=0.5,
                                                    error=e),
            "AR initial_state": lambda: AutoregressiveModel("D", initial_state=s, lag_coefficients=0.5, error=e),
            "AR kind": lambda: AutoregressiveModel("D", initial_state=1.0, lag_coefficients=0.5, error=e,
                                                   kind=Seasonal(["log", "linear"])),
            "AR initial_season": lambda: AutoregressiveModel("D", initial_state=1.0, lag_coefficients=0.5, error=e,
                                                             initial_season=Seasonal([0, 1])),
            "SSM hidden": lambda: StateSpaceModel("y", hidden=Seasonal([self.hidden()]), initial_output=0.0,
                                                  output_matrix=1.0),
            "SSM initial_output": lambda: StateSpaceModel("y", hidden=self.hidden(), initial_output=s,
                                                          output_matrix=1.0),
            "SSM kind": lambda: StateSpaceModel("y", hidden=self.hidden(), initial_output=0.0, output_matrix=1.0,
                                                kind=Seasonal(["linear", "geometric"])),
            "SSM expose_hidden": lambda: StateSpaceModel("y", hidden=self.hidden(), initial_output=0.0,
                                                         output_matrix=1.0, expose_hidden=Seasonal([True])),
            "independent initial_state": lambda: IndependentProcess("D", distribution=e, initial_state=s),
            "independent names": lambda: IndependentProcess(Seasonal(["D"]), distribution=e),
            "NormalDist mean": lambda: NormalDist(mean=s, std=1.0),
            "NormalDist std": lambda: NormalDist(std=s),
            "LognormalDist log_std": lambda: LognormalDist(log_std=s),
            "UniformDist low": lambda: UniformDist(low=s, high=3.0),
            "ConstantDist values": lambda: ConstantDist(s),
            "StudentTDist location": lambda: StudentTDist(location=s, scale=1.0, degrees_of_freedom=4),
            "EmpiricalDist data": lambda: EmpiricalDist(s),
            "GaussianCopula rank_correlation": lambda: GaussianCopula([[1.0], [2.0]], rank_correlation=Seasonal([1.0])),
        }
        for what, call in calls.items():
            with self.subTest(what), self.assertRaisesRegex(TypeError, "Seasonal"):
                call()

    def test_seasonal_values(self):
        with self.assertRaises(ValueError):
            Seasonal([])
        for bad in ("abc", 1.0, NormalDist(std=1.0), Seasonal([1.0]), [Seasonal([1.0])], {0: 1.0}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                Seasonal(bad)
        s = Seasonal(np.array([1.0, 2.0, 3.0]))
        self.assertEqual((s.period, len(s), s.values), (3, 3, [1.0, 2.0, 3.0]))
        with self.assertRaises(TypeError):     # not a sequence for numpy: a forgotten check fails loudly
            np.array(s, dtype=float)

    def test_initial_season_range(self):
        e = NormalDist(std=1.0)
        with self.assertRaisesRegex(ValueError, "initial_season must be 0 without Seasonal values"):
            AutoregressiveModel("D", initial_state=1.0, lag_coefficients=0.5, error=e, initial_season=1)
        for bad in (-1, 3):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, r"initial_season must lie in \[0, 2\]"):
                    AutoregressiveModel("D", initial_state=1.0, lag_coefficients=0.5, error=e,
                                        intercept=Seasonal([0.0, 1.0, 2.0]), initial_season=bad)
                with self.assertRaisesRegex(ValueError, r"initial_season must lie in \[0, 2\]"):
                    IndependentProcess("D", distribution=constants(0, 1, 2), initial_season=bad)
                with self.assertRaisesRegex(ValueError, r"initial_season must lie in \[0, 2\]"):
                    StateSpaceModel("y", hidden=self.hidden(), initial_output=0.0,
                                    output_matrix=Seasonal([0.0, 1.0, 2.0]), initial_season=bad)
                with self.assertRaisesRegex(ValueError, r"initial_season must lie in \[0, 2\]"):
                    AutoregressiveModel.fit_periodic(np.ones((10, 3)) + np.arange(30).reshape(10, 3), "x", period=3,
                                                     initial_season=bad)
        with self.assertRaises(TypeError):
            IndependentProcess("D", distribution=e, initial_season=0.0)

    def test_numbers_and_options_are_keyword_only(self):
        with self.assertRaises(TypeError):
            NormalDist(0.0, 1.0)
        with self.assertRaises(TypeError):
            AutoregressiveModel("D", 1.0, 0.5, NormalDist(std=1.0))
        with self.assertRaises(TypeError):
            IndependentProcess("D", NormalDist(std=1.0))
        with self.assertRaises(TypeError):
            NormalDist(std=1.0).sample(3, 1)
        with self.assertRaises(TypeError):      # unknown keywords: Python's own TypeError
            AutoregressiveModel("D", initial_state=1.0, lag_coefficients=0.5, error=NormalDist(std=1.0), phase=1)
        with self.assertRaises(TypeError):
            NormalDist(mu=0.0, std=1.0)
        for f in (NormalDist, LognormalDist, UniformDist, StudentTDist, AutoregressiveModel, StateSpaceModel,
                  IndependentProcess, AutoregressiveModel.fit_periodic, TimeSeriesSample.from_2d_array,
                  AutoregressiveModel.expected_path, State, TimeSeriesSample.set_date_range):
            params = list(inspect.signature(f).parameters.values())
            positional = [p.name for p in params if p.kind == p.POSITIONAL_OR_KEYWORD and p.name not in ("self", "cls")]
            with self.subTest(f=f.__qualname__):
                self.assertLessEqual(len(positional), 2, positional)


class SeasonConvention(unittest.TestCase):
    """Stage t is in season (initial_season + t) % period, and the parameters of season s produce the
    values of the stages in season s, in every process. Point masses make the season visible."""

    def seasons(self, initial_season, num_stages=7, period=3):
        return [float((initial_season + t) % period) for t in range(1, num_stages)]

    def test_autoregressive_model(self):
        for s0 in range(3):
            with self.subTest(initial_season=s0):
                by_intercept = AutoregressiveModel("x", initial_state=-1.0, lag_coefficients=0.0,
                                                   intercept=Seasonal([0.0, 1.0, 2.0]), error=ConstantDist(0.0),
                                                   initial_season=s0)
                self.assertEqual(path(by_intercept, 7)[1:, 0].tolist(), self.seasons(s0))
                by_error = AutoregressiveModel("x", initial_state=-1.0, lag_coefficients=0.0, error=constants(0, 1, 2),
                                               initial_season=s0)
                self.assertEqual(path(by_error, 7)[1:, 0].tolist(), self.seasons(s0))
                by_weight = AutoregressiveModel("x", initial_state=1.0, lag_coefficients=Seasonal([0.0, 1.0, 2.0]),
                                                error=ConstantDist(0.0), initial_season=s0, kind="multiplicative")
                self.assertEqual(path(by_weight, 2)[1, 0], float((s0 + 1) % 3))
                self.assertEqual(by_intercept.expected_next(0, [5.0]).tolist(), [float((s0 + 1) % 3)])

    def test_state_space_model(self):
        hidden = IndependentProcess("h", distribution=ConstantDist(1.0), initial_state=1.0)
        for s0 in range(3):
            with self.subTest(initial_season=s0):
                by_intercept = StateSpaceModel("y", hidden=hidden, initial_output=-1.0, output_matrix=0.0,
                                               intercept=Seasonal([0.0, 1.0, 2.0]), initial_season=s0)
                self.assertEqual(path(by_intercept, 7)[1:, 0].tolist(), self.seasons(s0))
                by_matrix = StateSpaceModel("y", hidden=hidden, initial_output=-1.0,
                                            output_matrix=Seasonal([0.0, 1.0, 2.0]), initial_season=s0)
                self.assertEqual(path(by_matrix, 7)[1:, 0].tolist(), self.seasons(s0))
                by_error = StateSpaceModel("y", hidden=hidden, initial_output=-1.0, output_matrix=0.0,
                                           error=constants(0, 1, 2), initial_season=s0, expose_hidden=True)
                self.assertEqual(path(by_error, 7)[1:, 1].tolist(), self.seasons(s0))
                self.assertEqual(by_error.expected_next(0, [1.0, 5.0]).tolist(), [1.0, float((s0 + 1) % 3)])

    def test_independent_process(self):
        for s0 in range(3):
            with self.subTest(initial_season=s0):
                p = IndependentProcess("x", distribution=constants(0, 1, 2), initial_state=-1.0, initial_season=s0)
                self.assertEqual(path(p, 7)[1:, 0].tolist(), self.seasons(s0))
                self.assertEqual(p.expected_next(0, [5.0]).tolist(), [float((s0 + 1) % 3)])
                # without an initial state, stage 0 is a draw of the distribution of its own season
                q = IndependentProcess("x", distribution=constants(0, 1, 2), initial_season=s0)
                self.assertEqual(path(q, 2)[0, 0], float(s0))

    def test_monthly_example(self):
        # season 0 = January, stage 0 in December: stage 1 uses the January parameters
        months = AutoregressiveModel("x", initial_state=0.0, lag_coefficients=0.0, intercept=Seasonal(range(12)),
                                     error=ConstantDist(0.0), initial_season=11)
        self.assertEqual(path(months, 14)[:, 0].tolist(), [0.0] + [float(m) for m in range(12)] + [0.0])

    def test_fit_periodic_indexes_parameters_by_the_season_they_produce(self):
        true = AutoregressiveModel("q", initial_state=10.0, lag_coefficients=Seasonal([0.6, 0.8, 0.2]),
                                   intercept=Seasonal([1.0, 0.5, 2.0]),
                                   error=Seasonal([NormalDist(std=0.05), NormalDist(std=0.1), NormalDist(std=0.15)]),
                                   kind="log")
        data = path(true, 3000, seed=9)                       # stage 0 is season 0, as fit_periodic reads it
        fit = AutoregressiveModel.fit_periodic(data, "q", period=3)
        np.testing.assert_allclose([w[0, 0] for w in fit.lag_coefficients[1].values], [0.6, 0.8, 0.2], atol=0.05)
        np.testing.assert_allclose(fit.fit_report.residual_std[:, 0], [0.05, 0.1, 0.15], rtol=0.1)
        self.assertEqual(fit.fit_report.num_obs.tolist(), [999, 1000, 1000])   # the first value has no predecessor
        self.assertFalse(fit.fit_report.cross_lags)
        self.assertEqual((fit.period, fit.initial_season), (3, 0))
        # the observations of season m are the values of season m
        np.testing.assert_array_equal(fit.fit_report.observed[1][:, 0], np.log(data[1::3, 0]))
        shifted = AutoregressiveModel.fit_periodic(data, "q", period=3, initial_season=2)
        self.assertEqual(shifted.initial_season, 2)
        self.assertAlmostEqual(shifted.initial_state[0], data[2::3, 0].mean(), places=12)
        for a, b in zip(shifted.lag_coefficients[1].values, fit.lag_coefficients[1].values):
            np.testing.assert_array_equal(a, b)


class StateSpaceKinds(unittest.TestCase):
    def hidden(self, value=0.0):
        return IndependentProcess("h", distribution=ConstantDist(value), initial_state=value)

    def test_default_error_per_output(self):
        # Regression test: a list-valued kind once chose the default error 1 for every output, which
        # added 1 to a linear output at every stage ([0, 1, 1] instead of [0, 0, 0]).
        linear = StateSpaceModel("y", hidden=self.hidden(), initial_output=0.0, output_matrix=1.0, kind=["linear"])
        self.assertEqual(path(linear, 3)[:, 0].tolist(), [0.0, 0.0, 0.0])
        mixed = StateSpaceModel(["lin", "geo"], hidden=self.hidden(), initial_output=0.0, output_matrix=[0.0, 0.0],
                                intercept=[2.0, 0.5], kind=["linear", "geometric"])
        self.assertEqual(mixed.kind, ["linear", "geometric"])
        self.assertEqual(mixed.error.values.tolist(), [0.0, 1.0])
        self.assertEqual(path(mixed, 3)[1:].tolist(), [[2.0, math.exp(0.5)]] * 2)

    def test_kind_per_output(self):
        h = AutoregressiveModel("s", initial_state=0.3, lag_coefficients=0.9, error=NormalDist(std=0.1))
        m = StateSpaceModel(["lin", "geo"], hidden=h, initial_output=[0.0, 1.0], output_matrix=[2.0, 1.0],
                            intercept=[1.0, 0.5], error=NormalDist(mean=[0.0, 1.0], std=[0.0, 0.0]),
                            kind=["Linear", "GEOMETRIC"], expose_hidden=True)
        self.assertEqual(m.kind, ["linear", "geometric"])
        v = m.simulate(20, num_stages=5, seed=2).values
        s = v[:, 1:, 0]
        np.testing.assert_allclose(v[:, 1:, 1], 1.0 + 2.0 * s, rtol=1e-14)
        np.testing.assert_allclose(v[:, 1:, 2], np.exp(0.5 + s), rtol=1e-14)
        self.assertEqual(StateSpaceModel("y", hidden=h, initial_output=0.0, output_matrix=1.0, kind="geometric").kind,
                         ["geometric"])
        with self.assertRaisesRegex(ValueError, "kind must be one of"):
            StateSpaceModel("y", hidden=h, initial_output=0.0, output_matrix=1.0, kind="log")
        with self.assertRaisesRegex(ValueError, "one entry per output"):
            StateSpaceModel(["a", "b"], hidden=h, initial_output=0.0, output_matrix=[1.0, 1.0], kind=["linear"])

    def test_output_matrix_shapes(self):
        h2 = AutoregressiveModel(["s0", "s1"], initial_state=0.0, lag_coefficients=np.eye(2),
                                 error=NormalDist(mean=[0.0, 0.0], std=1.0))
        h1 = self.hidden(1.0)
        self.assertEqual(StateSpaceModel("y", hidden=h2, initial_output=0.0, output_matrix=[1.0, 2.0])
                         .output_matrix.tolist(), [[1.0, 2.0]])                         # a row (one output)
        self.assertEqual(StateSpaceModel(["a", "b"], hidden=h1, initial_output=0.0, output_matrix=[1.0, 2.0])
                         .output_matrix.tolist(), [[1.0], [2.0]])                       # a column (one factor)
        self.assertEqual(StateSpaceModel("y", hidden=h1, initial_output=0.0, output_matrix=3.0)
                         .output_matrix.tolist(), [[3.0]])
        for names, hidden, value in [(["a", "b"], h2, 1.0), (["a", "b"], h2, [1.0, 2.0]), ("y", h2, [[1.0], [2.0]]),
                                     ("y", h2, None)]:
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                StateSpaceModel(names, hidden=hidden, initial_output=0.0, output_matrix=value)

    def test_attributes(self):
        h = self.hidden(2.0)
        m = StateSpaceModel(["a", "b"], hidden=h, initial_output=1.0, output_matrix=Seasonal([[1.0, 2.0], [3.0, 4.0]]),
                            initial_season=1)
        self.assertIs(m.hidden, h)
        self.assertEqual((m.period, m.initial_season, m.output_names), (2, 1, ["a", "b"]))
        self.assertEqual(m.initial_output.tolist(), [1.0, 1.0])
        self.assertEqual([c.tolist() for c in m.output_matrix.values], [[[1.0], [2.0]], [[3.0], [4.0]]])
        self.assertEqual(m.intercept.tolist(), [0.0, 0.0])
        self.assertFalse(hasattr(m, "process") or hasattr(m, "geometric") or hasattr(m, "params"))


class Equivalences(unittest.TestCase):
    def test_normal_std_and_cov(self):
        for mean, std in [(0.3, 0.7), (-0.02, 0.2), (1.0, 1.2345678901234567)]:
            with self.subTest(std=std):
                a = NormalDist(mean=mean, std=std).sample(1000, seed=3)
                np.testing.assert_array_equal(a, NormalDist(mean=mean, cov=std ** 2).sample(1000, seed=3))
                np.testing.assert_array_equal(a, NormalDist(mean=[mean], cov=[[std ** 2]]).sample(1000, seed=3))
        std = np.array([0.5, 2.0, 1.5])
        R = np.array([[1.0, 0.3, 0.0], [0.3, 1.0, -0.2], [0.0, -0.2, 1.0]])
        np.testing.assert_array_equal(NormalDist(mean=1.0, std=std).sample(500, seed=4),
                                      NormalDist(mean=[1.0] * 3, cov=np.diag(std ** 2)).sample(500, seed=4))
        np.testing.assert_array_equal(NormalDist(mean=0.0, std=std, correlation=R).sample(500, seed=5),
                                      NormalDist(mean=0.0, cov=R * np.outer(std, std)).sample(500, seed=5))
        self.assertEqual(NormalDist(std=0.5, correlation=[[1.0, 0.2], [0.2, 1.0]]).dim, 2)
        self.assertFalse(hasattr(NormalDist(std=1.0), "mu"))

    def test_lognormal(self):
        d = LognormalDist(log_mean=[0.1, 0.2], log_std=[0.3, 0.4], log_correlation=[[1.0, 0.5], [0.5, 1.0]])
        n = NormalDist(mean=[0.1, 0.2], std=[0.3, 0.4], correlation=[[1.0, 0.5], [0.5, 1.0]])
        np.testing.assert_allclose(d.sample(200, seed=6), np.exp(n.sample(200, seed=6)), rtol=1e-15)
        np.testing.assert_array_equal(d.log_cov, n.cov)
        np.testing.assert_array_equal(d.log_mean, [0.1, 0.2])
        np.testing.assert_allclose(d.mean, np.exp(d.log_mean + np.diag(d.log_cov) / 2), rtol=1e-15)
        np.testing.assert_array_equal(d.underlying_normal().cov, d.log_cov)

    def test_student_t_scale_and_loadings(self):
        a = StudentTDist(location=[1.0, 2.0], scale=[0.5, 3.0], degrees_of_freedom=[4.0, 7.0])
        b = StudentTDist(location=[1.0, 2.0], loadings=np.diag([0.5, 3.0]), degrees_of_freedom=[4.0, 7.0])
        np.testing.assert_array_equal(a.sample(300, seed=7), b.sample(300, seed=7))
        one = StudentTDist(location=0.0, loadings=[[1.0], [2.0], [-1.0]], degrees_of_freedom=5.0)
        x = one.sample(10, seed=8)
        np.testing.assert_array_equal(x[:, 1], 2.0 * x[:, 0])
        self.assertEqual((one.dim, one.location.tolist()), (3, [0.0, 0.0, 0.0]))
        for kw in [dict(scale=1.0, loadings=[[1.0]]), dict(), dict(correlation=[[1.0]], loadings=[[1.0]]),
                   dict(scale=1.0, degrees_of_freedom=[4.0, 5.0], location=[0.0, 0.0, 0.0]),
                   dict(loadings=[[1.0, 1.0]], degrees_of_freedom=[4.0, 5.0, 6.0]),
                   dict(scale=1.0, degrees_of_freedom=0.0)]:
            kw.setdefault("degrees_of_freedom", 4.0)
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                StudentTDist(**kw)

    def test_processes(self):
        e = NormalDist(std=0.5)
        a = AutoregressiveModel("D", initial_state=2.0, lag_coefficients=0.9, intercept=0.5, error=e)
        b = AutoregressiveModel("D", initial_state=[2.0], lag_coefficients=[[0.9]], intercept=[0.5], error=e)
        c = AutoregressiveModel("D", initial_state=2.0, lag_coefficients=Seasonal([0.9, 0.9]),
                                intercept=Seasonal([0.5, 0.5]), error=Seasonal([e, e]), initial_season=1)
        for m in (b, c):
            np.testing.assert_array_equal(path(a, 10, seed=3), path(m, 10, seed=3))
        d = NormalDist(mean=20.0, std=4.0)
        p = IndependentProcess("D", distribution=d, initial_state=20.0)
        q = IndependentProcess("D", distribution=Seasonal([d]), initial_state=[20.0])
        np.testing.assert_array_equal(path(p, 10, seed=3), path(q, 10, seed=3))
        np.testing.assert_array_equal(UniformDist.standard(2).sample(5, seed=1),
                                      UniformDist(low=0.0, high=[1.0, 1.0]).sample(5, seed=1))
        np.testing.assert_array_equal(EmpiricalDist([1.0, 2.0, 3.0]).data, [[1.0], [2.0], [3.0]])

    def test_removed_names(self):
        removed = {NormalDist: ("univariate", "diagonal", "multivariate"),
                   LognormalDist: ("univariate", "diagonal", "multivariate"), UniformDist: ("univariate",),
                   EmpiricalDist: ("univariate", "multivariate"), StudentTDist: ("multivariate", "diagonal", "reduced"),
                   GaussianCopula: ("multivariate",), ProbabilityDist: ("as_process",),
                   AutoregressiveModel: ("univariate", "stationary", "periodic"),
                   StateSpaceModel: ("stationary", "periodic"), IndependentProcess: ("periodic",)}
        for cls, names in removed.items():
            for name in names:
                with self.subTest(name="%s.%s" % (cls.__name__, name)):
                    self.assertFalse(hasattr(cls, name))
        g = GaussianCopula([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]], rank_correlation=[[1.0, 0.2], [0.2, 1.0]])
        self.assertEqual(g.rank_correlation.tolist(), [[1.0, 0.2], [0.2, 1.0]])
        u = UniformDist(low=[0.0, 1.0], high=2.0)
        self.assertEqual((u.low.tolist(), u.high.tolist()), ([0.0, 1.0], [2.0, 2.0]))
        m = AutoregressiveModel("D", initial_state=1.0, lag_coefficients=0.5, error=NormalDist(std=1.0))
        for name in ("params", "phase"):
            self.assertFalse(hasattr(m, name))
        p = IndependentProcess("D", distribution=NormalDist(std=1.0))
        self.assertFalse(hasattr(p, "dists") or hasattr(p, "phase"))


class DistributionErrors(unittest.TestCase):
    def test_normal(self):
        for kw, pattern in [(dict(), "exactly one of std and cov"), (dict(std=1.0, cov=1.0), "exactly one"),
                            (dict(cov=1.0, correlation=[[1.0]]), "correlation goes with std"),
                            (dict(mean=[0.0, 0.0, 0.0], std=[1.0, 2.0]), "different dimensions"),
                            (dict(std=-1.0), "non-negative"),
                            (dict(std=[1.0, 1.0], correlation=[[2.0, 0.0], [0.0, 1.0]]), "unit diagonal"),
                            (dict(mean=[0.0, 0.0], cov=[[1.0, 0.0, 0.0]]), "square matrix")]:
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, pattern):
                NormalDist(**kw)
        with self.assertRaisesRegex(ValueError, "exactly one of log_std and log_cov"):
            LognormalDist(log_mean=1.0)
        with self.assertRaisesRegex(ValueError, "low must not exceed high"):
            UniformDist(low=1.0, high=0.0)
        with self.assertRaises(TypeError):
            NormalDist(mean=None, std=1.0)


class OtherSignatures(unittest.TestCase):
    def test_from_2d_array_infers_the_sample_size(self):
        s = TimeSeriesSample.from_2d_array(np.arange(12.0).reshape(6, 2), ["a", "b"], num_stages=3)
        self.assertEqual((s.sample_size, s.num_stages, s.dim), (2, 3, 2))
        with self.assertRaisesRegex(ValueError, "multiple of num_stages"):
            TimeSeriesSample.from_2d_array(np.arange(7.0), "x", num_stages=3)
        with self.assertRaisesRegex(ValueError, "expected num_stages"):
            TimeSeriesSample.from_2d_array(np.arange(6.0), "x", num_stages=3, sample_size=3)

    def test_expected_path_state_and_set_date_range(self):
        ar = AutoregressiveModel("D", initial_state=1.0, lag_coefficients=0.5, error=NormalDist(std=1.0))
        self.assertEqual(ar.expected_path(num_stages=3).shape, (3, 1))
        self.assertEqual(ar.expected_path(num_stages=4, stage=1, state=[2.0])[:, 0].tolist(), [2.0, 1.0, 0.5])
        with self.assertRaises(TypeError):
            ar.expected_path(3)
        self.assertEqual(State([1.0], ["x"], stage=2).stage, 2)
        with self.assertRaises(TypeError):
            State([1.0], ["x"], 2)
        s = TimeSeriesSample(np.ones((2, 3)), "x")
        with self.assertRaises(TypeError):
            s.set_date_range("2025-01-01", "MS")
        s.set_date_range("2025-01-01", freq="MS")
        self.assertEqual(len(s.index), 3)


class Validation(unittest.TestCase):
    """Invalid input fails in Python with the names of the Python arguments."""

    def test_distribution_parameters(self):
        not_psd = [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]]   # unit diagonal, entries in [-1, 1]
        with self.assertRaisesRegex(ValueError, "correlation must be positive semidefinite"):
            NormalDist(std=[1.0, 1.0, 1.0], correlation=not_psd)
        with self.assertRaisesRegex(ValueError, "cov must be symmetric"):
            NormalDist(cov=[[1.0, 0.5], [0.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "log_cov must be positive semidefinite"):
            LognormalDist(log_cov=[[1.0, 2.0], [2.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "rank_correlation must have a unit diagonal"):
            GaussianCopula([[1.0, 2.0], [2.0, 1.0], [3.0, 5.0]], rank_correlation=[[2.0, 0.0], [0.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "scale must be non-negative"):
            StudentTDist(scale=-1.0, degrees_of_freedom=4)
        for make in (lambda: UniformDist(low=[], high=[]), lambda: UniformDist.standard(0)):
            with self.assertRaisesRegex(ValueError, "UniformDist: the parameters are empty"):
                make()
        with self.assertRaisesRegex(TypeError, "bootstrap must be a bool"):
            EmpiricalDist([1.0, 2.0], bootstrap="no")
        e = EmpiricalDist([1.0, 2.0])
        with self.assertRaisesRegex(TypeError, "bootstrap must be a bool"):
            e.bootstrap = Seasonal([False])

    def test_process_parameters(self):
        with self.assertRaisesRegex(ValueError, "duplicate state variable name"):
            AutoregressiveModel(["a", "a"], initial_state=1.0, lag_coefficients=np.eye(2), error=NormalDist(std=[1.0, 1.0]))
        with self.assertRaisesRegex(ValueError, "duplicate state variable name.*a:1"):     # a lag copy of a
            AutoregressiveModel(["a", "a:1"], initial_state=1.0, lag_coefficients={1: np.eye(2), 2: np.eye(2)},
                                error=NormalDist(std=[1.0, 1.0]))
        hidden = AutoregressiveModel("h", initial_state=0.0, lag_coefficients=0.5, error=NormalDist(std=1.0))
        for kind in (None, True, ["linear", 1]):
            with self.subTest(kind=kind), self.assertRaisesRegex(TypeError, "kind must be"):
                StateSpaceModel("y", hidden=hidden, initial_output=0.0, output_matrix=1.0, kind=kind)
        with self.assertRaisesRegex(ValueError, r"data\[\.\.\., None\]"):
            AutoregressiveModel.fit_periodic(np.ones((5, 12)), "q", period=12)


if __name__ == "__main__":
    unittest.main()
