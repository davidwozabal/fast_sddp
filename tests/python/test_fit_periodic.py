"""AutoregressiveModel.fit_periodic: estimates, diagnostics, layouts and the fitted process."""
import os
import subprocess
import sys
import unittest

import numpy as np

from fast_sddp import AutoregressiveModel, FitReport, NormalDist, Seasonal

BRAZIL = os.path.join(os.path.dirname(__file__), "..", "..", "cases", "brazil")
SERIES = ["SE", "S", "NE", "N"]


def _brazil():
    """The case module of the Brazilian case, the inflow record (83, 12, 4) with NaN where a
    value is missing, and its years (1931..2013)."""
    if BRAZIL not in sys.path:
        sys.path.insert(0, BRAZIL)
    import case
    X, years = case.load_history()
    return case, X, years


def _ols(y, x):
    """OLS of y on [1, x]; row 0 of the result is the intercept."""
    design = np.column_stack([np.ones(len(x)), x])
    return np.linalg.lstsq(design, y, rcond=None)[0]


def month_pairs(X, m):
    """The log inflows of calendar month m and of the month before, one row per year (January is
    paired with the previous December, so the first January has none), without the pairs in which
    a series is missing (NaN) at either time."""
    logx = np.log(X)
    y, lag = (logx[1:, 0], logx[:-1, 11]) if m == 0 else (logx[:, m], logx[:, m - 1])
    keep = ~np.isnan(y).any(axis=1) & ~np.isnan(lag).any(axis=1)
    return y[keep], lag[keep]


def reference_fit(X, cross_lags):
    """An independent month-by-month estimation: set m produces the inflow of calendar month m from
    that of the previous month (set 0: December -> January), on the pairs of ``month_pairs``.
    Returns eta (12, 4), Phi (12, 4, 4), Sigma (12, 4, 4) and the pooled R2 in logs and in levels
    (lognormal one-step mean), with the per-series R2."""
    k = X.shape[2]
    eta, Phi, Sigma = np.zeros((12, k)), np.zeros((12, k, k)), np.zeros((12, k, k))
    ys, preds, half = [], [], []
    for m in range(12):
        y, lag = month_pairs(X, m)
        if not cross_lags:
            for r in range(k):
                c = _ols(y[:, r], lag[:, r])
                eta[m, r], Phi[m, r, r] = c[0], c[1]
        else:
            c = _ols(y, lag)
            eta[m], Phi[m] = c[0], c[1:].T
        pred = eta[m] + lag @ Phi[m].T
        Sigma[m] = np.cov(y - pred, rowvar=False, ddof=1)
        ys.append(y)
        preds.append(pred)
        half.append(np.broadcast_to(0.5 * np.diag(Sigma[m]), y.shape))
    y, p, h = np.concatenate(ys), np.concatenate(preds), np.concatenate(half)
    r2 = {}
    for name, obs, pr in (("log", y, p), ("level", np.exp(y), np.exp(p + h))):
        rss, tss = (obs - pr) ** 2, (obs - obs.mean(axis=0)) ** 2
        r2[name] = 1.0 - rss.sum() / tss.sum()
        r2[name + "_per_series"] = 1.0 - rss.sum(axis=0) / tss.sum(axis=0)
    return eta, Phi, Sigma, r2


def _params(model):
    """Intercepts, weight matrices and error covariances of a fitted model as arrays (season first)."""
    return (np.array(model.intercept.values), np.array(model.lag_coefficients[1].values),
            np.array([e.cov for e in model.error.values]))


class BrazilianInflows(unittest.TestCase):
    """The fit against an independent estimation, and the Brazilian case's process
    (case.build_process uses fit_periodic). Both estimations index the parameters by the month
    they produce: season m of the fitted model and of its FitReport is calendar month m."""

    @classmethod
    def setUpClass(cls):
        cls.case, cls.X, cls.years = _brazil()
        cls.gaps = int(np.isnan(cls.X).any(axis=(1, 2)).sum())     # years with a missing value

    def test_parameters(self):
        model = AutoregressiveModel.fit_periodic(self.X, SERIES)
        eta, Phi, Sigma = _params(model)
        ref_eta, ref_Phi, ref_Sigma, _ = reference_fit(self.X, False)
        # the same regressions on the same rows in the same order: identical to the last bit
        np.testing.assert_array_equal(eta, ref_eta)
        np.testing.assert_array_equal(Phi, ref_Phi)
        np.testing.assert_array_equal(Sigma, ref_Sigma)
        self.assertEqual(model.kind, "log")
        self.assertEqual(model.fit_report.kind, "log")
        self.assertFalse(model.fit_report.cross_lags)
        self.assertEqual((model.period, model.initial_season, model.num_lags), (12, 0, 1))
        for value in (model.intercept, model.lag_coefficients[1], model.error):
            self.assertIsInstance(value, Seasonal)
            self.assertEqual(value.period, 12)
        # season m of the report: the observations of month m and their fitted values; the first
        # January has no predecessor, and a missing year inside the record removes two pairs of
        # January (into it and out of it) and one of every other month
        rep = model.fit_report
        n = len(self.years)
        self.assertGreater(self.gaps, 0)
        self.assertEqual(rep.num_obs.tolist(), [n - 1 - 2 * self.gaps] + [n - self.gaps] * 11)
        for m in range(12):
            y, lag = month_pairs(self.X, m)
            np.testing.assert_array_equal(rep.observed[m], y)
            np.testing.assert_array_equal(rep.fitted[m], eta[m] + lag @ Phi[m].T)
            np.testing.assert_array_equal(rep.covariances[m], Sigma[m])
        # the process uses the parameters of season m for the transition into month m: stage 0 is
        # January (season 0), stage 1 February
        x0 = self.X[3, 0]
        self.assertTrue(np.all(np.isfinite(x0)))
        np.testing.assert_allclose(model.expected_next(0, x0),
                                   np.exp(eta[1] + Phi[1] @ np.log(x0) + 0.5 * np.diag(Sigma[1])), rtol=1e-12)
        np.testing.assert_allclose(model.expected_next(11, x0),
                                   np.exp(eta[0] + Phi[0] @ np.log(x0) + 0.5 * np.diag(Sigma[0])), rtol=1e-12)

    def test_full_matrix_and_r2(self):
        for cross_lags in (False, True):
            ref_eta, ref_Phi, ref_Sigma, r2 = reference_fit(self.X, cross_lags)
            model = AutoregressiveModel.fit_periodic(self.X, SERIES, cross_lags=cross_lags)
            eta, Phi, Sigma = _params(model)
            np.testing.assert_allclose(eta, ref_eta, rtol=0, atol=1e-10)
            np.testing.assert_allclose(Phi, ref_Phi, rtol=0, atol=1e-10)
            np.testing.assert_allclose(Sigma, ref_Sigma, rtol=0, atol=1e-10)
            rep = model.fit_report
            self.assertIs(rep.cross_lags, cross_lags)
            self.assertAlmostEqual(rep.r2_log, r2["log"], places=12)
            self.assertAlmostEqual(rep.r2_level, r2["level"], places=12)
            np.testing.assert_allclose(rep.r2_level_per_series, r2["level_per_series"], rtol=0, atol=1e-12)
        self.assertFalse(np.allclose(Phi, np.diagonal(Phi, axis1=1, axis2=2)[:, :, None] * np.eye(4)))
        # the regression of a series on all lags contains the one on its own lag (same pairs), so
        # its log R2 is at least as large, per series and pooled
        own, cross = reference_fit(self.X, False)[3], reference_fit(self.X, True)[3]
        self.assertGreaterEqual(cross["log"], own["log"])
        self.assertTrue(np.all(cross["log_per_series"] >= own["log_per_series"]))

    def test_missing_values_left_out(self):
        """The pairs that touch the missing year leave out every series: the SE values of that
        year (observed) do not enter the fit, while changing an observed value elsewhere does."""
        a = _params(AutoregressiveModel.fit_periodic(self.X, SERIES))
        gap = np.flatnonzero(np.isnan(self.X).any(axis=(1, 2)))
        Y = self.X.copy()
        Y[gap] = np.nan                                        # the whole year missing
        for x, y in zip(a, _params(AutoregressiveModel.fit_periodic(Y, SERIES))):
            np.testing.assert_array_equal(x, y)
        Z = self.X.copy()
        Z[gap[0] + 2, 5, 0] *= 1.1
        self.assertFalse(np.array_equal(a[0], _params(AutoregressiveModel.fit_periodic(Z, SERIES))[0]))

    def test_historical_windows(self):
        """case.historical_paths returns exactly the windows that start in a January and contain
        no missing value, in time order, as slices of the record."""
        flat = self.X.reshape(-1, 4)
        for T in (120, 24):
            paths, starts = self.case.historical_paths(num_stages=T)
            self.assertEqual(paths.shape, (len(starts), T, 4))
            self.assertEqual(starts, sorted(starts))
            for w, y in enumerate(starts):
                k = self.years.index(y)
                np.testing.assert_array_equal(paths[w], flat[12 * k:12 * k + T])
            self.assertFalse(np.isnan(paths).any())
            for k, y in enumerate(self.years):               # every other January start is incomplete
                if y not in starts:
                    window = flat[12 * k:12 * k + T]
                    self.assertTrue(len(window) < T or np.isnan(window).any())

    def test_case_loads_without_pandas(self):
        """The profile-guided build runs the case as its workload in a build environment with
        numpy only (pyproject.toml): importing case.py, reading the data and building the process,
        the historical windows and the problem must not need pandas."""
        code = ("import sys; sys.modules['pandas'] = None; sys.path.insert(0, %r); import case; "
                "case.build_process(num_stages=12); paths, _ = case.historical_paths(); case.build_problem(2); "
                "print(paths.shape, len(case.data_fingerprint()))" % os.path.abspath(BRAZIL))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "(64, 120, 4) 64")

    def test_reference_parameters_give_the_case_process(self):
        """Stage 0 in January (season 0): the parameters of the independent estimation, indexed by
        the month they produce, as Seasonal values give the case's process (fit_periodic), bit for
        bit; likewise for a fit whose stage 0 is in June (initial_season=5)."""
        process = self.case.build_process(num_stages=30)
        eta, Phi, Sigma, _ = reference_fit(self.X, False)
        errors = Seasonal([NormalDist(mean=np.zeros(4), cov=Sigma[m]) for m in range(12)])

        def reference(initial_state, initial_season):
            return AutoregressiveModel(self.case.INFLOW_NAMES, initial_state=initial_state,
                                       lag_coefficients=Seasonal(list(Phi)), intercept=Seasonal(list(eta)),
                                       error=errors, kind="log", initial_season=initial_season, num_stages=30)

        a = reference(process.initial_state, 0).simulate(50, num_stages=30, seed=11).values
        b = process.simulate(50, num_stages=30, seed=11).values
        np.testing.assert_array_equal(a, b)
        self.assertEqual(process.names, self.case.INFLOW_NAMES)
        import pandas as pd
        hydro = pd.read_csv(os.path.join(BRAZIL, "data", "hydro.csv"), encoding="utf-8-sig", index_col=0)
        np.testing.assert_array_equal(process.initial_state, hydro.loc[["inflow_%d" % i for i in range(4)], "INITIAL"])
        june = AutoregressiveModel.fit_periodic(self.X, self.case.INFLOW_NAMES, initial_season=5, num_stages=30)
        np.testing.assert_array_equal(reference(june.initial_state, 5).simulate(50, seed=12).values,
                                      june.simulate(50, seed=12).values)

    def test_report(self):
        rep = AutoregressiveModel.fit_periodic(self.X, SERIES).fit_report
        self.assertIsInstance(rep, FitReport)
        self.assertEqual(rep.covariances.shape, (12, 4, 4))
        self.assertEqual(rep.residual_std.shape, (12, 4))
        for m in range(12):
            self.assertEqual(rep.residuals[m].shape, (rep.num_obs[m], 4))
            np.testing.assert_allclose(rep.residuals[m].mean(axis=0), 0.0, atol=1e-12)   # OLS with intercept
            np.testing.assert_allclose(np.cov(rep.residuals[m], rowvar=False), rep.covariances[m], rtol=1e-12)
        df = rep.summary()
        self.assertEqual(list(df.index), SERIES + ["pooled"])
        self.assertEqual(list(df.columns), ["r2_log", "r2_level"])
        self.assertAlmostEqual(df.loc["pooled", "r2_log"], rep.r2_log)
        self.assertIn("r2_log", repr(rep))

    def test_layouts_and_default_initial_state(self):
        a = AutoregressiveModel.fit_periodic(self.X, SERIES)
        b = AutoregressiveModel.fit_periodic(self.X.reshape(-1, 4), SERIES)
        for x, y in zip(_params(a), _params(b)):
            np.testing.assert_array_equal(x, y)
        # the default initial state: the mean of the observed values of the season (NaN left out)
        np.testing.assert_allclose(a.initial_state, np.nanmean(self.X[:, 0, :], axis=0))
        self.assertTrue(np.all(np.isfinite(a.initial_state)))
        c = AutoregressiveModel.fit_periodic(self.X, SERIES, initial_season=5, num_stages=24)
        np.testing.assert_allclose(c.initial_state, np.nanmean(self.X[:, 5, :], axis=0))
        self.assertEqual(c.initial_season, 5)
        self.assertEqual(c.num_stages, 24)
        for x, y in zip(_params(a), _params(c)):               # the stage-0 season does not change the fit
            np.testing.assert_array_equal(x, y)
        # a long series that ends within a year (in July): August to December have one observation
        # less than in the full record
        full = a.fit_report.num_obs.tolist()
        d = AutoregressiveModel.fit_periodic(self.X.reshape(-1, 4)[:-5], SERIES)
        self.assertEqual(d.fit_report.num_obs.tolist(), full[:7] + [x - 1 for x in full[7:]])


class Synthetic(unittest.TestCase):
    def test_linear_kind_recovers_parameters(self):
        rng = np.random.default_rng(4)
        a = [np.array([5.0, 1.0]), np.array([-2.0, 3.0]), np.array([0.0, 0.0])]
        A = [np.array([[0.5, 0.2], [0.0, 0.7]]), np.array([[0.9, 0.0], [0.1, 0.3]]), np.array([[0.2, 0.0], [0.0, 0.2]])]
        x = np.zeros(2)
        rows = [x]                                  # row r is in season r % 3
        for t in range(30000):
            m = (t + 1) % 3                         # the parameters of the season of the new row
            x = a[m] + A[m] @ x + rng.normal(0.0, 0.5, 2)
            rows.append(x)
        model = AutoregressiveModel.fit_periodic(np.array(rows), ["u", "v"], period=3, kind="linear", cross_lags=True)
        self.assertEqual(model.kind, "linear")
        fit = (model.intercept.values, model.lag_coefficients[1].values, model.error.values)
        for m, (am, Am, eps) in enumerate(zip(*fit)):
            np.testing.assert_allclose(Am, A[m], atol=0.03)
            np.testing.assert_allclose(am, a[m], atol=0.15)
            np.testing.assert_allclose(eps.cov, 0.25 * np.eye(2), atol=0.02)
        rep = model.fit_report
        self.assertTrue(np.isnan(rep.r2_log))
        self.assertTrue(0.0 < rep.r2_level < 1.0)

    def test_missing_year(self):
        # NaN marks a missing value; a missing year removes the 13 pairs that involve it and does not
        # link the years around it. The fit equals an independent regression on the remaining pairs.
        rng = np.random.default_rng(5)
        X = np.exp(rng.normal(3.0, 0.3, (30, 12, 2)) + np.sin(np.arange(12))[None, :, None])
        X[12, :, 1] = np.nan                                  # year 12 missing for series 1
        model = AutoregressiveModel.fit_periodic(X, ["a", "b"])
        self.assertEqual(model.fit_report.num_obs.tolist(), [27] + [29] * 11)   # 29 / 30 pairs without the gap
        flat = np.log(X.reshape(-1, 2))
        for s in (0, 5):
            src = np.arange((s - 1) % 12, len(flat) - 1, 12)
            src = src[~np.isnan(flat[src]).any(axis=1) & ~np.isnan(flat[src + 1]).any(axis=1)]
            for r in range(2):
                c = _ols(flat[src + 1, r], flat[src, r])
                self.assertAlmostEqual(model.intercept.values[s][r], c[0], places=12)
                self.assertAlmostEqual(model.lag_coefficients[1].values[s][r, r], c[1], places=12)
        np.testing.assert_allclose(model.initial_state, np.nanmean(X[:, 0], axis=0))

    def test_one_series_vector(self):
        y = np.exp(np.sin(np.arange(200)) + 3.0)
        model = AutoregressiveModel.fit_periodic(y, "q", period=4)
        self.assertEqual(model.names, ["q"])
        self.assertEqual((model.period, len(model.intercept), len(model.lag_coefficients[1]), len(model.error)),
                         (4, 4, 4, 4))

    def test_errors(self):
        X = np.ones((10, 12, 2)) + np.arange(240).reshape(10, 12, 2)
        with self.assertRaises(ValueError):
            AutoregressiveModel.fit_periodic(X, ["a", "b"], period=6)            # seasons per row
        with self.assertRaises(ValueError):
            AutoregressiveModel.fit_periodic(X, ["a"])                           # names
        with self.assertRaises(ValueError):
            AutoregressiveModel.fit_periodic(-X, ["a", "b"])                     # "log" needs positive data
        with self.assertRaises(ValueError):
            AutoregressiveModel.fit_periodic(X, ["a", "b"], kind="geometric")
        with self.assertRaises(ValueError):
            AutoregressiveModel.fit_periodic(X[:3], ["a", "b"])                  # too few pairs
        bad = X.copy()
        bad[0, 0, 0] = np.inf                                                   # NaN means missing, inf is an error
        with self.assertRaises(ValueError):
            AutoregressiveModel.fit_periodic(bad, ["a", "b"])
        with self.assertRaises(ValueError):
            AutoregressiveModel.fit_periodic(np.ones((5, 2, 2, 2)), ["a", "b"])
        with self.assertRaises(TypeError):
            AutoregressiveModel.fit_periodic(X, ["a", "b"], cross_lags=1)
        for season in (-1, 12):                                                  # 0 <= initial_season < period
            with self.assertRaises(ValueError):
                AutoregressiveModel.fit_periodic(X, ["a", "b"], initial_season=season)


if __name__ == "__main__":
    unittest.main()
