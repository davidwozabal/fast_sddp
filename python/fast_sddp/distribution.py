"""Probability distributions (wrappers of the core distributions).

Every distribution has a dimension, a mean and can be sampled. Distributions are the building
blocks of the stochastic processes in :mod:`fast_sddp.process`: the errors of autoregressive and
state-space models, the stage distributions of an :class:`~fast_sddp.IndependentProcess` and random
initial states.

Each class has one constructor, and its parameters are given by keyword (only the observations of
:class:`EmpiricalDist` and :class:`GaussianCopula` and the values of :class:`ConstantDist` are
positional). The parameter names are the same in all classes:

* normal: ``mean``, ``std`` (standard deviations), ``correlation`` (Pearson) or ``cov``;
* lognormal: the same names with the prefix ``log_``, because they describe the logarithm:
  ``log_mean``, ``log_std``, ``log_correlation`` or ``log_cov``;
* uniform: ``low``, ``high``;
* Student-t: ``location``, ``scale``, ``correlation`` or ``loadings``, ``degrees_of_freedom``;
* observations: ``data`` (one row per draw), ``rank_correlation`` (Spearman).

A number stands for the same value in every component. The dimension of a distribution is the
common length of its vector parameters or the size of its matrices; it is 1 when every parameter
is a number.

Examples
--------
>>> from fast_sddp import NormalDist, LognormalDist, ProbabilityDist
>>> demand = NormalDist(mean=20.0, std=4.0)            # N(20, 4^2)
>>> demand.sample(1000, seed=1).shape
(1000, 1)
>>> prices = LognormalDist(log_mean=[3.0, 2.5], log_std=[0.2, 0.3])
>>> both = ProbabilityDist.combine(demand, prices)    # independent, dimension 3
>>> both.dim
3
"""
import numpy as np

from . import _fast_sddp
from ._util import check_bool, float_array, is_numeric, seed_value

__all__ = ["ProbabilityDist", "NormalDist", "LognormalDist", "UniformDist", "ConstantDist", "EmpiricalDist",
           "StudentTDist", "GaussianCopula", "CombinedDist"]


class ProbabilityDist:
    """Base class of all distributions: a multivariate distribution of fixed dimension.

    Instances are created through the subclasses; the base class is not instantiated directly.
    All distributions are immutable after construction (except :attr:`EmpiricalDist.bootstrap`).

    Every distribution can be sampled (:meth:`sample`, in the compiled core with the GIL
    released) and has a :attr:`mean`. Distributions of dimension ``dim`` serve as the errors of
    autoregressive models with ``dim`` variables, as the stage distributions of an
    :class:`~fast_sddp.IndependentProcess` and as random initial states.

    Parameters
    ----------
    inner : object
        The core distribution object (created by the subclass).

    See Also
    --------
    IndependentProcess, AutoregressiveModel

    Examples
    --------
    >>> from fast_sddp import NormalDist
    >>> d = NormalDist(mean=20.0, std=4.0)
    >>> d.dim, d.mean.tolist()
    (1, [20.0])
    >>> d.sample(3, seed=1).shape
    (3, 1)
    """

    def __init__(self, inner):
        self._inner = inner

    @property
    def dim(self):
        """Dimension of the distribution (number of components of a draw), an ``int``."""
        return self._inner.dim

    @property
    def mean(self):
        """Mean vector as a ``numpy.ndarray`` of shape ``(dim,)``."""
        return self._inner.mean()

    def sample(self, sample_size, *, seed=None):
        """Draw independent samples.

        Parameters
        ----------
        sample_size : int
            Number of draws.
        seed : int, optional
            Non-negative seed of the random stream. ``None`` (default) draws a seed from the
            operating system, so repeated calls give different samples; the same seed gives the
            same sample.

        Returns
        -------
        numpy.ndarray
            New float64 array of shape ``(sample_size, dim)``, one draw per row (written directly
            by the compiled core, which releases the GIL).

        Raises
        ------
        ValueError
            If `seed` is negative.

        Examples
        --------
        >>> from fast_sddp import NormalDist
        >>> draws = NormalDist(mean=[0.0, 10.0], std=[1.0, 2.0]).sample(100000, seed=7)
        >>> draws.shape, [round(float(m)) for m in draws.mean(axis=0)]
        ((100000, 2), [0, 10])
        """
        return self._inner.sample(int(sample_size), seed_value(seed))

    @staticmethod
    def combine(*distributions):
        """Concatenation of independent distributions (one argument is returned as it is).

        Parameters
        ----------
        *distributions : ProbabilityDist
            The distributions, or a single sequence of distributions. A draw of the result
            concatenates one independent draw of each, in the given order.

        Returns
        -------
        ProbabilityDist
            A :class:`CombinedDist`, or the single distribution itself.

        Raises
        ------
        ValueError
            If no distribution is given.
        TypeError
            If an argument is not a :class:`ProbabilityDist`.

        See Also
        --------
        MarkovProcess.combine : the same for processes.

        Examples
        --------
        >>> from fast_sddp import NormalDist, ProbabilityDist, UniformDist
        >>> both = ProbabilityDist.combine(NormalDist(mean=0.0, std=1.0),
        ...                                UniformDist(low=0.0, high=1.0))
        >>> both.dim, both.mean.tolist()
        (2, [0.0, 0.5])
        """
        if len(distributions) == 1 and not isinstance(distributions[0], ProbabilityDist):
            distributions = tuple(distributions[0])
        if not distributions:
            raise ValueError("ProbabilityDist.combine needs at least one distribution")
        for d in distributions:
            if not isinstance(d, ProbabilityDist):
                raise TypeError("ProbabilityDist.combine needs ProbabilityDist arguments, got %r" % (d,))
        if len(distributions) == 1:
            return distributions[0]
        return CombinedDist(distributions)

    def __repr__(self):
        return "%s(dim=%d)" % (type(self).__name__, self.dim)


# ---------------------------------------------------------------------- parameter checks
def _plain(value, name, cls):
    """value itself; TypeError for a Seasonal value (a distribution has no seasons)."""
    from .process import Seasonal
    if isinstance(value, Seasonal):
        raise TypeError("%s: %s cannot be Seasonal; a distribution has no seasons (for one distribution per "
                        "season, wrap whole distributions: Seasonal([dist_0, dist_1, ...]))" % (cls, name))
    return value


def _vector(value, name, cls):
    """A number or a vector as a 1-D float64 array (a number gives length 1)."""
    if value is None:
        raise TypeError("%s: %s must be a number or a vector, got None" % (cls, name))
    a = np.array(_plain(value, name, cls), dtype=np.float64)
    if a.ndim == 0:
        a = a.reshape(1)
    if a.ndim != 1:
        raise ValueError("%s: %s must be a number or a vector, got shape %s" % (cls, name, a.shape))
    return a


def _matrix(value, name, cls):
    """A square matrix as a 2-D float64 array (a number is a 1 x 1 matrix)."""
    if value is None:
        raise TypeError("%s: %s must be a matrix, got None" % (cls, name))
    a = np.array(_plain(value, name, cls), dtype=np.float64)
    if a.ndim == 0:
        a = a.reshape(1, 1)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("%s: %s must be a square matrix, got shape %s" % (cls, name, a.shape))
    return a


def _correlation(value, name, cls):
    """A correlation matrix: square, symmetric, unit diagonal, entries in [-1, 1], positive
    semidefinite."""
    r = _matrix(value, name, cls)
    if not (np.allclose(np.diag(r), 1.0, rtol=0.0, atol=1e-9) and np.all(np.abs(r) <= 1.0 + 1e-12)):
        raise ValueError("%s: %s must have a unit diagonal and entries in [-1, 1]" % (cls, name))
    _positive_semidefinite(r, name, cls)
    return r


def _positive_semidefinite(m, name, cls):
    """ValueError unless the square matrix m is symmetric and positive semidefinite (up to rounding)."""
    scale = max(1.0, float(np.max(np.abs(np.diag(m))))) if m.size else 1.0
    if not np.allclose(m, m.T, rtol=0.0, atol=1e-12 * scale):
        raise ValueError("%s: %s must be symmetric" % (cls, name))
    if m.size and np.linalg.eigvalsh(m).min() < -1e-9 * scale:
        raise ValueError("%s: %s must be positive semidefinite" % (cls, name))


def _dimension(cls, vectors, matrices=()):
    """The common dimension of vectors (length 1 broadcasts) and square matrices (None: not given);
    ValueError when they differ, 1 when every vector has length 1 and no matrix is given."""
    sizes = [(name, len(v)) for name, v in vectors if len(v) != 1]
    sizes += [(name, m.shape[0]) for name, m in matrices if m is not None]
    dims = {n for _, n in sizes}
    if len(dims) > 1:
        raise ValueError("%s: the parameters have different dimensions (%s)"
                         % (cls, ", ".join("%s: %d" % s for s in sizes)))
    if 0 in dims:
        raise ValueError("%s: the parameters are empty; the dimension must be at least 1" % cls)
    return dims.pop() if dims else 1


def _broadcast(v, n):
    """A vector of length 1 repeated to length n; other vectors unchanged."""
    return np.full(n, v[0]) if len(v) == 1 and n != 1 else v


def _variances(std, sd):
    """The squares of the standard deviations sd. A number std is squared in Python arithmetic and an
    array elementwise by numpy (the two differ in the last bit for a few values)."""
    if is_numeric(std):
        return np.full(len(sd), float(std) ** 2)
    return sd ** 2


def _normal_parameters(cls, prefix, mean, std, correlation, cov):
    """(mean vector, covariance matrix) from a mean and either standard deviations (with an optional
    correlation matrix) or a covariance matrix; prefix is "" or "log_" for the parameter names."""
    p = prefix
    if (std is None) == (cov is None):
        raise ValueError("%s: give exactly one of %sstd and %scov" % (cls, p, p))
    if cov is not None and correlation is not None:
        raise ValueError("%s: %scorrelation goes with %sstd, not with %scov" % (cls, p, p, p))
    m = _vector(mean, p + "mean", cls)
    if cov is not None:
        c = _matrix(cov, p + "cov", cls)
        _positive_semidefinite(c, p + "cov", cls)
        n = _dimension(cls, [(p + "mean", m)], [(p + "cov", c)])
        return _broadcast(m, n), c
    sd = _vector(std, p + "std", cls)
    if np.any(sd < 0.0):
        raise ValueError("%s: %sstd must be non-negative" % (cls, p))
    r = None if correlation is None else _correlation(correlation, p + "correlation", cls)
    n = _dimension(cls, [(p + "mean", m), (p + "std", sd)], [(p + "correlation", r)])
    m = _broadcast(m, n)
    if r is None:
        return m, np.diag(_broadcast(_variances(std, sd), n))
    sd = _broadcast(sd, n)
    return m, r * np.outer(sd, sd)


class NormalDist(ProbabilityDist):
    """Multivariate normal distribution with mean ``mean`` and covariance ``cov``.

    Give the spread either as standard deviations `std` (with an optional Pearson `correlation`
    matrix; without it the components are independent) or as a covariance matrix `cov`. Draws use
    the Cholesky factor of the covariance, computed once at construction; a component of zero
    variance is its mean in every draw.

    Parameters
    ----------
    mean : float or array_like, default 0.0
        Mean vector; a number is the mean of every component.
    std : float or array_like, optional
        Standard deviations (not variances), non-negative; a number is the standard deviation of
        every component.
    correlation : array_like, optional
        Correlation matrix ``(dim, dim)`` of the components (only with `std`); the covariance is
        ``correlation * outer(std, std)``.
    cov : array_like, optional
        Covariance matrix ``(dim, dim)``, symmetric positive semidefinite (instead of `std`); a
        number is the variance of a one-dimensional distribution.

    Attributes
    ----------
    cov : numpy.ndarray
        The covariance matrix, shape ``(dim, dim)``.

    Raises
    ------
    ValueError
        If not exactly one of `std` and `cov` is given, `correlation` is given with `cov`, the
        dimensions of the parameters differ, a standard deviation is negative or `correlation` is
        not a correlation matrix.
    TypeError
        If a parameter is a :class:`~fast_sddp.Seasonal`.

    See Also
    --------
    LognormalDist : ``exp`` of a normal vector.
    StudentTDist : heavier tails.

    Examples
    --------
    >>> from fast_sddp import NormalDist
    >>> NormalDist(mean=20.0, std=4.0).cov.tolist()                  # variance 16
    [[16.0]]
    >>> # independent components
    >>> NormalDist(mean=[0.0, 1.0], std=[1.0, 3.0]).cov.tolist()
    [[1.0, 0.0], [0.0, 9.0]]
    >>> d = NormalDist(mean=[1.0, 2.0], std=0.5,
    ...                correlation=[[1.0, 0.8], [0.8, 1.0]])
    >>> d.dim, d.mean.tolist(), d.cov.tolist()
    (2, [1.0, 2.0], [[0.25, 0.2], [0.2, 0.25]])
    >>> NormalDist(mean=[0.0, 0.0], cov=[[0.01, 0.01], [0.01, 0.04]]).dim
    2
    """

    def __init__(self, *, mean=0.0, std=None, correlation=None, cov=None):
        mu, self.cov = _normal_parameters("NormalDist", "", mean, std, correlation, cov)
        super().__init__(_fast_sddp.NormalDist(mu, self.cov))


class LognormalDist(ProbabilityDist):
    """Lognormal distribution: ``exp(z)`` componentwise with ``z`` a normal vector.

    The parameters are those of the logarithm ``z``, hence the prefix ``log_``: its mean
    `log_mean`, and either its standard deviations `log_std` (with an optional correlation matrix
    `log_correlation`) or its covariance matrix `log_cov`. :attr:`mean` is the mean of the
    distribution itself, ``exp(log_mean + diag(log_cov) / 2)``, not ``exp(log_mean)``.

    Parameters
    ----------
    log_mean : float or array_like, default 0.0
        Mean of the logarithm; a number applies to every component.
    log_std : float or array_like, optional
        Standard deviations of the logarithm, non-negative.
    log_correlation : array_like, optional
        Correlation matrix of the logarithms (only with `log_std`).
    log_cov : array_like, optional
        Covariance matrix of the logarithm (instead of `log_std`).

    Attributes
    ----------
    log_mean : numpy.ndarray
        Mean of the logarithm, shape ``(dim,)``.
    log_cov : numpy.ndarray
        Covariance matrix of the logarithm, shape ``(dim, dim)``.

    Raises
    ------
    ValueError
        If not exactly one of `log_std` and `log_cov` is given, the dimensions differ or a
        standard deviation is negative.
    TypeError
        If a parameter is a :class:`~fast_sddp.Seasonal`.

    See Also
    --------
    NormalDist
    AutoregressiveModel : the ``"log"`` kind with a normal error has lognormal transitions.

    Examples
    --------
    A multiplicative error with mean 1 and a spread of about 20 %:

    >>> import math
    >>> from fast_sddp import LognormalDist
    >>> e = LognormalDist(log_mean=-0.02, log_std=0.2)
    >>> # exp(-0.02 + 0.2^2 / 2)
    >>> round(float(e.mean[0]), 6)
    1.0
    >>> d = LognormalDist(log_mean=3.0, log_std=0.2)
    >>> round(float(d.mean[0]), 4) == round(math.exp(3.0 + 0.2 ** 2 / 2), 4)
    True
    """

    def __init__(self, *, log_mean=0.0, log_std=None, log_correlation=None, log_cov=None):
        self.log_mean, self.log_cov = _normal_parameters("LognormalDist", "log_", log_mean, log_std,
                                                         log_correlation, log_cov)
        super().__init__(_fast_sddp.LognormalDist(self.log_mean, self.log_cov))

    def underlying_normal(self):
        """The distribution of the logarithm.

        Returns
        -------
        NormalDist
            The normal distribution with mean :attr:`log_mean` and covariance :attr:`log_cov`.

        Examples
        --------
        >>> from fast_sddp import LognormalDist
        >>> LognormalDist(log_mean=0.0, log_std=0.5).underlying_normal().cov.tolist()
        [[0.25]]
        """
        return NormalDist(mean=self.log_mean, cov=self.log_cov)


class UniformDist(ProbabilityDist):
    """Independent uniform components on the intervals ``[low_i, high_i]``.

    Parameters
    ----------
    low : float or array_like
        Lower ends of the intervals; a number applies to every component.
    high : float or array_like
        Upper ends of the intervals; a number applies to every component.

    Attributes
    ----------
    low : numpy.ndarray
        Lower interval ends.
    high : numpy.ndarray
        Upper interval ends.

    Raises
    ------
    ValueError
        If `low` and `high` have different lengths or a lower end exceeds its upper end.

    Examples
    --------
    >>> from fast_sddp import UniformDist
    >>> UniformDist(low=[0.0, 10.0], high=[2.0, 20.0]).mean.tolist()
    [1.0, 15.0]
    >>> UniformDist(low=0.0, high=[1.0, 2.0]).low.tolist()
    [0.0, 0.0]
    """

    def __init__(self, *, low, high):
        lo, hi = _vector(low, "low", "UniformDist"), _vector(high, "high", "UniformDist")
        n = _dimension("UniformDist", [("low", lo), ("high", hi)])
        self.low, self.high = _broadcast(lo, n), _broadcast(hi, n)
        if np.any(self.low > self.high):
            raise ValueError("UniformDist: low must not exceed high")
        super().__init__(_fast_sddp.UniformDist(self.low, self.high))

    @classmethod
    def standard(cls, dim):
        """Uniform distribution on the unit cube ``[0, 1]^dim``.

        Parameters
        ----------
        dim : int
            Dimension.

        Returns
        -------
        UniformDist
        """
        return cls(low=np.zeros(dim), high=np.ones(dim))


class ConstantDist(ProbabilityDist):
    """A point mass.

    Useful as a deterministic error (for example a model without noise in some seasons) or as a
    fixed stage distribution.

    Parameters
    ----------
    values : float or array_like
        The value of every draw.

    Attributes
    ----------
    values : numpy.ndarray
        The constant value.

    Examples
    --------
    >>> from fast_sddp import ConstantDist
    >>> ConstantDist([1.0, 2.0]).sample(2, seed=1).tolist()
    [[1.0, 2.0], [1.0, 2.0]]
    """

    def __init__(self, values):
        self.values = float_array(_plain(values, "values", "ConstantDist"), 1, "values")
        super().__init__(_fast_sddp.ConstantDist(self.values))

    @classmethod
    def zero(cls, dim):
        """Point mass at the origin of dimension `dim`.

        Parameters
        ----------
        dim : int
            Dimension.

        Returns
        -------
        ConstantDist
        """
        return cls(np.zeros(dim))

    @classmethod
    def one(cls, dim):
        """Point mass at the vector of ones of dimension `dim`.

        Parameters
        ----------
        dim : int
            Dimension.

        Returns
        -------
        ConstantDist
        """
        return cls(np.ones(dim))


def _observations(data, cls):
    """data as a non-empty 2-D float64 array (n, dim); a 1-D array is one column."""
    a = np.array(_plain(data, "data", cls), dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError("%s: data must be a non-empty array of shape (n,) or (n, dim)" % cls)
    return a


class EmpiricalDist(ProbabilityDist):
    """The empirical distribution of observed rows: every draw is one row of `data`.

    With ``bootstrap=True`` the rows are drawn with replacement; otherwise the draws cycle through
    the rows in a random order, which is reshuffled after every ``n`` draws.

    Parameters
    ----------
    data : array_like
        Observations of shape ``(n, dim)``, one joint draw per row; a one-dimensional array holds
        ``n`` observations of one variable.
    bootstrap : bool, default True
        Draw rows with replacement (``True``) or without replacement in a random order that is
        reshuffled after every ``n`` draws (``False``).

    Attributes
    ----------
    data : numpy.ndarray
        The observations, shape ``(n, dim)``.

    Raises
    ------
    ValueError
        If `data` is empty or has more than two dimensions.

    See Also
    --------
    GaussianCopula : empirical marginals with a chosen dependence.
    TimeSeriesSample : whole paths instead of single draws.

    Examples
    --------
    Residuals of a fitted model as an error distribution (rows are joint draws):

    >>> from fast_sddp import EmpiricalDist
    >>> e = EmpiricalDist([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], bootstrap=False)
    >>> e.size, e.mean.tolist()
    (3, [2.0, 20.0])
    >>> # without replacement: each row once
    >>> sorted(e.sample(3, seed=1)[:, 0].tolist())
    [1.0, 2.0, 3.0]

    Observed demands as the stage distribution of a stagewise independent process:

    >>> from fast_sddp import IndependentProcess
    >>> demand = IndependentProcess(
    ...     "D", distribution=EmpiricalDist([18.0, 22.0, 25.0, 19.0]),
    ...     initial_state=20.0)
    >>> sorted(set(demand.simulate(200, num_stages=5, seed=1)
    ...            .values[:, 1:, 0].ravel().tolist()))
    [18.0, 19.0, 22.0, 25.0]
    """

    def __init__(self, data, *, bootstrap=True):
        self.data = _observations(data, "EmpiricalDist")
        self._bootstrap = check_bool(bootstrap, "bootstrap")
        super().__init__(_fast_sddp.EmpiricalDist(self.data, self._bootstrap))

    @property
    def size(self):
        """Number of rows of the data, an ``int``."""
        return self.data.shape[0]

    @property
    def bootstrap(self):
        """Whether rows are drawn with replacement (``bool``); assigning rebuilds the distribution."""
        return self._bootstrap

    @bootstrap.setter
    def bootstrap(self, value):
        self._bootstrap = check_bool(value, "bootstrap")
        self._inner = _fast_sddp.EmpiricalDist(self.data, self._bootstrap)


def _degrees_of_freedom(value, n, what):
    """Degrees of freedom: a number (used for all n entries) or a vector of length n."""
    v = _vector(value, "degrees_of_freedom", "StudentTDist")
    if v.size == 1:
        v = np.full(n, float(v[0]))
    if v.size != n:
        raise ValueError("StudentTDist: degrees_of_freedom must be a number or have %d entries (one per %s)"
                         % (n, what))
    if not np.all(v > 0.0):
        raise ValueError("StudentTDist: degrees_of_freedom must be positive")
    return v


class StudentTDist(ProbabilityDist):
    """Student-t distribution ``x = location + B t`` with independent univariate Student-t factors.

    The factors ``t_k`` have one degree-of-freedom value each. ``B`` is given in one of two ways:

    * by `scale` (one value per component) and an optional `correlation` matrix:
      ``B = diag(scale) L`` with ``L`` the Cholesky factor of the correlation matrix (without a
      correlation matrix ``B = diag(scale)``, independent components); one factor per
      component;
    * by `loadings`, the matrix ``B`` itself of shape ``(dim, k)`` (the same orientation as the
      output matrix of a state-space model), with the scales of the factors folded in: ``k``
      factors drive ``dim`` components, column ``j`` holds the effect of factor ``j``.

    With equal degrees of freedom ``nu > 2`` the covariance is ``nu / (nu - 2) B B^T``; the mean
    is `location`.

    Parameters
    ----------
    location : float or array_like, default 0.0
        Location vector (the mean); a number applies to every component.
    scale : float or array_like, optional
        Scale of each component (required without `loadings`, not allowed with it).
    degrees_of_freedom : float or array_like
        Degrees of freedom, positive: one value for all factors, or one per factor (one per
        component without `loadings`, one per column of `loadings` with it).
    correlation : array_like, optional
        Correlation matrix ``(dim, dim)`` of the factors (only with `scale`).
    loadings : array_like, optional
        Loading matrix ``B`` of shape ``(dim, k)`` (instead of `scale` and `correlation`).

    Attributes
    ----------
    location : numpy.ndarray
        The location (and mean) vector.

    Raises
    ------
    ValueError
        If neither or both of `scale` and `loadings` are given, `correlation` is given with
        `loadings`, the shapes do not match, `correlation` is not a correlation matrix or a degree
        of freedom is not positive.

    See Also
    --------
    NormalDist : the limit of infinite degrees of freedom.

    Examples
    --------
    >>> from fast_sddp import StudentTDist
    >>> t = StudentTDist(location=[0.0, 0.0], scale=1.0,
    ...                  correlation=[[1.0, 0.8], [0.8, 1.0]],
    ...                  degrees_of_freedom=[4, 8])
    >>> t.dim, t.mean.tolist(), t.sample(1000, seed=1).shape
    (2, [0.0, 0.0], (1000, 2))
    >>> StudentTDist(location=[0.0, 1.0], scale=[1.0, 2.0],
    ...              degrees_of_freedom=5).mean.tolist()
    [0.0, 1.0]

    One heavy-tailed factor moving three prices together:

    >>> t = StudentTDist(location=0.0, loadings=[[1.0], [1.0], [1.0]],
    ...                  degrees_of_freedom=4)
    >>> draws = t.sample(5, seed=1)
    >>> t.dim, bool((draws[:, 0] == draws[:, 2]).all())
    (3, True)
    """

    def __init__(self, *, location=0.0, scale=None, degrees_of_freedom, correlation=None, loadings=None):
        loc = _vector(location, "location", "StudentTDist")
        if loadings is not None:
            if scale is not None or correlation is not None:
                raise ValueError("StudentTDist: scale and correlation are part of loadings; give either scale "
                                 "(and correlation) or loadings")
            B = np.array(_plain(loadings, "loadings", "StudentTDist"), dtype=np.float64)
            if B.ndim != 2:
                raise ValueError("StudentTDist: loadings must be a matrix of shape (dim, k), got shape %s"
                                 % (B.shape,))
            n = _dimension("StudentTDist", [("location", loc)], [("loadings", B)])
            loc = _broadcast(loc, n)
            df = _degrees_of_freedom(degrees_of_freedom, B.shape[1], "factor (column of loadings)")
            inner = _fast_sddp.StudentTDist(loc, B, df)
        else:
            if scale is None:
                raise ValueError("StudentTDist: give scale (and optionally correlation) or loadings")
            sc = _vector(scale, "scale", "StudentTDist")
            if np.any(sc < 0.0):
                raise ValueError("StudentTDist: scale must be non-negative")
            corr = None if correlation is None else _correlation(correlation, "correlation", "StudentTDist")
            n = _dimension("StudentTDist", [("location", loc), ("scale", sc)], [("correlation", corr)])
            loc, sc = _broadcast(loc, n), _broadcast(sc, n)
            df = _degrees_of_freedom(degrees_of_freedom, n, "component")
            if corr is None:
                inner = _fast_sddp.StudentTDist.diagonal(loc, sc, df)
            else:
                inner = _fast_sddp.StudentTDist.multivariate(loc, sc, corr, df)
        super().__init__(inner)
        self.location = loc


class GaussianCopula(ProbabilityDist):
    """Empirical marginals joined by a Gaussian copula with a given Spearman rank correlation.

    The rank correlation is converted to the Pearson correlation ``2 sin(pi rho / 6)`` of a latent
    normal vector. A draw takes a latent normal vector ``z`` with that correlation and returns, in
    every column ``i``, the sorted value of `data` of rank ``floor(Phi(z_i) n)`` (0-based, at most
    ``n - 1``). Draws therefore only take observed values, each with probability ``1 / n``: the
    marginal of a column is the empirical distribution of that column of `data`, and the mean is
    the mean of the data.

    Parameters
    ----------
    data : array_like
        Observations of shape ``(n, dim)`` (a one-dimensional array is one column).
    rank_correlation : array_like
        Spearman rank correlation matrix ``(dim, dim)``.

    Attributes
    ----------
    data : numpy.ndarray
        The observations, shape ``(n, dim)``.
    rank_correlation : numpy.ndarray
        The rank correlation matrix.

    Raises
    ------
    ValueError
        If `data` is empty or the rank correlation matrix has the wrong shape.

    See Also
    --------
    EmpiricalDist : the joint empirical distribution (rows drawn together).

    Examples
    --------
    >>> import numpy as np
    >>> from fast_sddp import GaussianCopula
    >>> data = np.column_stack([np.arange(10.0), np.arange(10.0) ** 2])
    >>> g = GaussianCopula(data, rank_correlation=[[1.0, 0.5], [0.5, 1.0]])
    >>> g.mean.tolist()
    [4.5, 28.5]
    >>> draws = g.sample(200000, seed=2)
    >>> bool(np.isin(draws[:, 1], data[:, 1]).all())    # observed values only
    True
    >>> (np.bincount(draws[:, 0].astype(int), minlength=10)
    ...  / len(draws)).round(2).tolist()
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    >>> # the mean of the draws
    >>> bool(np.allclose(draws.mean(axis=0), g.mean, atol=0.2))
    True
    """

    def __init__(self, data, *, rank_correlation):
        a = _observations(data, "GaussianCopula")
        corr = _correlation(rank_correlation, "rank_correlation", "GaussianCopula")
        if corr.shape != (a.shape[1], a.shape[1]):
            raise ValueError("GaussianCopula: rank_correlation must be %d x %d" % (a.shape[1], a.shape[1]))
        self.data = a
        self.rank_correlation = corr
        super().__init__(_fast_sddp.GaussianCopula(a, corr))


class CombinedDist(ProbabilityDist):
    """Concatenation of independent distributions (built by ProbabilityDist.combine).

    A draw concatenates one draw of each component, in order, taken from the same random stream.

    Parameters
    ----------
    distributions : sequence of ProbabilityDist
        The components.

    Attributes
    ----------
    distributions : list of ProbabilityDist
        The components.

    See Also
    --------
    ProbabilityDist.combine : the usual way to build it.

    Examples
    --------
    >>> from fast_sddp import CombinedDist, LognormalDist, NormalDist
    >>> c = CombinedDist([NormalDist(mean=20.0, std=4.0),
    ...                   LognormalDist(log_mean=[3.0, 2.0], log_std=0.1)])
    >>> c.dim, len(c.distributions), c.sample(4, seed=1).shape
    (3, 2, (4, 3))
    """

    def __init__(self, distributions):
        self.distributions = list(distributions)
        super().__init__(_fast_sddp.CombinedDist([d._inner for d in self.distributions]))
