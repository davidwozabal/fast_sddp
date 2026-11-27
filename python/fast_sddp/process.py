"""Markov processes: autoregressive models, stagewise independent processes and sample containers.

A Python process is a recipe: the number of stages is fixed only when the process is used
(``simulate(num_stages=...)``, ``Lattice.from_process(process, num_stages=...)``, the optimizer).
Seasonal parameters cycle, so a process can be used for any number of stages, except a
:class:`TimeSeriesSample` whose length is that of its stored paths.

Every process has named state variables (:attr:`~fast_sddp.MarkovProcess.names`). A decision problem
refers to them by name in its random coefficients (``rand("inflow")``), and a lattice built from the
process carries the same names.

Every process is built as ``Class(names, *, ...)``: the names come first, every other argument is
given by keyword, and a word means the same in every class:

* ``initial_state``: the value at stage 0, a number, a vector or a distribution (a random initial
  state); ``initial_output`` for the outputs of a :class:`StateSpaceModel`;
* ``lag_coefficients``: the weights of the earlier values in an :class:`AutoregressiveModel`;
* ``intercept``: the constant term (in logarithms for the kinds ``"log"`` and ``"geometric"``);
* ``error``: the random term of every stage, a :class:`~fast_sddp.ProbabilityDist`;
* ``distribution``: the distribution of every stage of an :class:`IndependentProcess`;
* ``hidden``: the hidden process that drives a :class:`StateSpaceModel`;
* ``kind``: the form of the transition (``"linear"``, ``"log"``, ...);
* :class:`Seasonal` and ``initial_season``: one value per season, and the season of stage 0;
* ``num_stages``: the default number of stages (usually left out).

Stage ``0`` is the initial state (fixed or a draw of an initial distribution). Parameters that change
with the season follow one convention in all processes, described in :class:`Seasonal`.

Sampling runs in the compiled core with the GIL released, and sampled paths are written directly
into the numpy array of the returned :class:`~fast_sddp.TimeSeriesSample`. Processes are the input
of :meth:`Lattice.from_process <fast_sddp.Lattice.from_process>` (the lattice the optimizer trains
on), of ``forward_on_process`` training, and of out-of-sample evaluations with
:meth:`Policy.simulate <fast_sddp.Policy.simulate>` (``process=...``).
"""
import os

import numpy as np

from . import _fast_sddp
from ._util import check_bool, check_choice, check_int, check_string_array, is_numeric, seed_value
from .distribution import ConstantDist, NormalDist, ProbabilityDist

__all__ = ["Seasonal", "State", "MarkovProcess", "AutoregressiveModel", "StateSpaceModel", "IndependentProcess",
           "CombinedProcess", "TimeSeriesSample", "FitReport"]


class Seasonal:
    """One value per season: marks a parameter of a process that changes with the season.

    ``Seasonal([v_0, ..., v_{P-1}])`` holds the values of the seasons ``0, ..., P - 1``; the
    period ``P`` is the number of values. All processes use the same convention:

    * stage ``t`` is in season ``(initial_season + t) % P``, where ``initial_season`` (an argument
      of every process, default 0) is the season of stage 0;
    * the value of season ``s`` produces the values of the stages in season ``s``: an
      :class:`AutoregressiveModel` uses the parameters of the season of stage ``t + 1`` for the
      transition from stage ``t`` to ``t + 1``, a :class:`StateSpaceModel` uses those of the season
      of stage ``t`` for its output at stage ``t``, and an :class:`IndependentProcess` draws stage
      ``t`` from the distribution of the season of stage ``t``. Stage 0 is the initial state; its
      season only fixes where the cycle starts.

    For monthly parameters with season 0 = January and stage 0 in December, ``initial_season=11``:
    stage 1 is in January and uses the January parameters.

    Seasonal values are allowed for these parameters, and anywhere else they raise
    :class:`TypeError`:

    * :class:`AutoregressiveModel`: ``intercept``, ``lag_coefficients`` (the whole value, or the
      weight of one lag in the dict form) and ``error``;
    * :class:`StateSpaceModel`: ``intercept``, ``output_matrix`` and ``error``;
    * :class:`IndependentProcess`: ``distribution``.

    All Seasonal values of one process must have the same length. The other parameters apply in
    every season; without Seasonal values the period is 1 and ``initial_season`` must be 0. A
    parameter that changes more slowly repeats its values: quarterly errors in a monthly model are
    ``Seasonal([e1] * 3 + [e2] * 3 + [e3] * 3 + [e4] * 3)``. Processes combined with
    :meth:`MarkovProcess.combine` keep their own periods.

    Parameters
    ----------
    values : sequence
        One value per season, at least one: numbers, vectors, matrices or distributions, whatever
        the parameter takes. :attr:`values` returns them and :attr:`period` is their number.

    Raises
    ------
    ValueError
        If `values` is empty.
    TypeError
        If `values` is not a sequence (a string, a number or a single distribution) or contains a
        Seasonal.

    Examples
    --------
    An independent process with three seasons; constant distributions show the season of every
    stage, and stage 0 is in season 2:

    >>> from fast_sddp import ConstantDist, IndependentProcess, Seasonal
    >>> seasons = Seasonal([ConstantDist(0.0), ConstantDist(1.0),
    ...                     ConstantDist(2.0)])
    >>> p = IndependentProcess("x", distribution=seasons, initial_state=-1.0,
    ...                        initial_season=2)
    >>> # seasons 2, 0, 1, 2, 0, 1
    >>> p.simulate(1, num_stages=6, seed=1).values[0, :, 0].tolist()
    [-1.0, 0.0, 1.0, 2.0, 0.0, 1.0]
    >>> seasons.period
    3
    """

    def __init__(self, values):
        if isinstance(values, (str, bytes, dict, ProbabilityDist, Seasonal)) or is_numeric(values):
            raise TypeError("Seasonal needs a sequence with one value per season, got %r" % (values,))
        try:
            self._values = list(values)
        except TypeError:
            raise TypeError("Seasonal needs a sequence with one value per season, got %r" % (values,)) from None
        if not self._values:
            raise ValueError("Seasonal needs at least one value")
        if any(isinstance(v, Seasonal) for v in self._values):
            raise TypeError("Seasonal values cannot be Seasonal themselves")

    @property
    def values(self):
        """The values, season 0 first (a new list)."""
        return list(self._values)

    @property
    def period(self):
        """The number of seasons, an ``int``."""
        return len(self._values)

    def __len__(self):
        return len(self._values)

    def __iter__(self):
        return iter(self._values)

    def __repr__(self):
        return "Seasonal(%r)" % (self._values,)


class State:
    """Values of named state variables (a point of a process or a lattice node).

    States are what the policy is evaluated at; wherever a state is expected, a :class:`State`,
    a :class:`~fast_sddp.Node`, a dict ``{name: value}`` or a sequence of values in the order of
    the names can be given. ``state[name]`` is the value of one state variable.

    Parameters
    ----------
    values : array_like
        One value per state variable.
    names : sequence of str
        The state variable names, in the order of `values`.
    stage : int, optional
        The stage the state belongs to.

    Attributes
    ----------
    stage : int or None
        The stage the state belongs to.

    Raises
    ------
    ValueError
        If the numbers of names and values differ.

    See Also
    --------
    Node : a state of a lattice.
    Solution.state : the state a stage problem was solved at.

    Examples
    --------
    >>> from fast_sddp import State
    >>> s = State([20.0, 3.5], ["demand", "price"], stage=1)
    >>> s["price"]
    3.5
    >>> s.to_dict()
    {'demand': 20.0, 'price': 3.5}
    """

    def __init__(self, values, names, *, stage=None):
        self._values = np.array(values, dtype=np.float64).reshape(-1)
        self._names = list(names)
        if len(self._names) != len(self._values):
            raise ValueError("State: %d names for %d values" % (len(self._names), len(self._values)))
        self.stage = stage

    @property
    def values(self):
        """A copy of the values as a ``numpy.ndarray``, in the order of :attr:`names`."""
        return self._values.copy()

    @property
    def names(self):
        """The state variable names (a new list)."""
        return list(self._names)

    def __getitem__(self, name):
        """Value of the state variable `name` (a ``float``); :class:`KeyError` for an unknown name."""
        try:
            return float(self._values[self._names.index(name)])
        except ValueError:
            raise KeyError("The state variable '%s' is unknown." % name) from None

    def to_dict(self):
        """The state as a dict ``{name: value}``.

        Returns
        -------
        dict
        """
        return {n: float(v) for n, v in zip(self._names, self._values)}

    def __len__(self):
        return len(self._values)

    def __str__(self):
        return str([float(v) for v in self._values])

    def __repr__(self):
        return "State(%s)" % ", ".join("%s=%g" % (n, v) for n, v in zip(self._names, self._values))


def state_vector(state, names):
    """State, Node, dict, sequence or ndarray -> float vector in the order of names.

    Parameters
    ----------
    state : State, dict, sequence or numpy.ndarray
        The state. A :class:`State` (or lattice node) and a dict are matched by name; a sequence
        or array is taken in the order of `names`.
    names : sequence of str
        The required order of the state variables.

    Returns
    -------
    numpy.ndarray
        The values, one per name.

    Raises
    ------
    KeyError
        If a dict or state lacks a name.
    ValueError
        If a sequence has the wrong length.
    """
    if isinstance(state, State):
        if state.names == list(names):
            return state._values.copy()
        state = state.to_dict()
    if isinstance(state, dict):
        try:
            return np.array([float(state[n]) for n in names], dtype=np.float64)
        except KeyError as e:
            raise KeyError("state lacks the variable %s" % e) from None
    v = np.array(state, dtype=np.float64).reshape(-1)
    if len(v) != len(names):
        raise ValueError("state has %d values, expected %d (%s)" % (len(v), len(names), ", ".join(names)))
    return v


class MarkovProcess:
    """Base class of all processes: named state variables, sample paths, expectations.

    Subclasses describe a process; the compiled core process for a given number of stages is
    created on first use and cached. Use the subclasses (:class:`AutoregressiveModel`,
    :class:`StateSpaceModel`, :class:`IndependentProcess`, :class:`TimeSeriesSample`,
    :class:`~fast_sddp.Lattice`) or :meth:`combine`.

    Which process to use:

    * :class:`IndependentProcess`: stagewise independent data, for example demand without memory;
    * :class:`AutoregressiveModel`: data with memory and seasonality (inflows, prices); fit it
      to data or give the parameters;
    * :class:`StateSpaceModel`: observed outputs driven by hidden factors (multi-factor price
      models);
    * :class:`TimeSeriesSample`: stored scenarios or historical paths, replayed as a process;
    * :meth:`combine`: independent processes side by side.

    The base class is not instantiated directly.

    Parameters
    ----------
    names : str or sequence of str
        Names of the state variables.
    num_stages : int, optional
        Default number of stages; ``None`` when the process can be used for any number of stages.

    See Also
    --------
    Lattice.from_process : discretise a process into a lattice.
    Policy.simulate : evaluate a policy on a process.

    Examples
    --------
    >>> from fast_sddp import (AutoregressiveModel, IndependentProcess,
    ...                        MarkovProcess, NormalDist)
    >>> price = AutoregressiveModel("price", initial_state=30.0,
    ...                             lag_coefficients=0.8,
    ...                             error=NormalDist(mean=6.0, std=2.0))
    >>> demand = IndependentProcess("demand",
    ...                             distribution=NormalDist(mean=20.0, std=4.0),
    ...                             initial_state=20.0)
    >>> both = MarkovProcess.combine(price, demand)
    >>> both.names, both.dim, both.num_stages
    (['price', 'demand'], 2, None)
    >>> both.simulate(50, num_stages=12, seed=1).values.shape
    (50, 12, 2)
    """

    def __init__(self, names, *, num_stages=None):
        self._names = check_string_array(_no_seasonal(names, "names", type(self).__name__))
        duplicates = sorted({name for name in self._names if self._names.count(name) > 1})
        if duplicates:
            raise ValueError("%s: duplicate state variable name(s) %s" % (type(self).__name__, ", ".join(duplicates)))
        self._num_stages = None if num_stages is None else check_int(num_stages, "num_stages", 1)
        self._cache = {}   # number of stages -> core process

    # ------------------------------------------------------------------ core objects
    def _create(self, num_stages):
        """The core process for the given number of stages (implemented by the subclasses)."""
        raise NotImplementedError

    def _build(self, num_stages=None):
        """The core process for the given number of stages (cached)."""
        if num_stages is None:
            num_stages = self._num_stages
        if num_stages is None:
            raise ValueError("%s: the number of stages must be given" % type(self).__name__)
        num_stages = check_int(num_stages, "num_stages", 1)
        if num_stages not in self._cache:
            self._cache[num_stages] = self._create(num_stages)
        return self._cache[num_stages]

    # ------------------------------------------------------------------ public API
    @property
    def names(self):
        """Names of the state variables (a new list)."""
        return list(self._names)

    @property
    def dim(self):
        """Number of state variables, an ``int``."""
        return len(self._names)

    @property
    def num_stages(self):
        """Default number of stages (None when the process can be used for any number)."""
        return self._num_stages

    @property
    def is_stagewise_independent(self):
        """``True`` when the distribution of every stage does not depend on the earlier stages: an
        :class:`IndependentProcess` or a :class:`CombinedProcess` of such processes. A lattice of
        such a process (:meth:`Lattice.from_process <fast_sddp.Lattice.from_process>`) gives all
        nodes of a stage the same transition probabilities. ``False`` for every other process,
        including an :class:`AutoregressiveModel` with zero coefficients."""
        return False

    def simulate(self, sample_size=100, *, num_stages=None, seed=None):
        """Simulates sample_size paths and returns them as a TimeSeriesSample.

        The paths are sampled in the compiled core (GIL released) with one random stream per
        path, so the result for a seed does not depend on anything else; the values are written
        directly into the array of the returned sample.

        Parameters
        ----------
        sample_size : int, default 100
            Number of paths.
        num_stages : int, optional
            Path length (stage 0 included). Required unless the process has a default number of
            stages (:attr:`num_stages`).
        seed : int, optional
            Non-negative seed; ``None`` draws a seed from the operating system. The same seed
            gives the same paths.

        Returns
        -------
        TimeSeriesSample
            The paths, ``values`` of shape ``(sample_size, num_stages, dim)`` (float64,
            read-only view), state variables in the order of :attr:`names`.

        Raises
        ------
        ValueError
            If the number of stages is unknown, or exceeds the length of a stored sample.

        See Also
        --------
        Policy.simulate_paths : evaluate a policy on these paths (shared by several policies).

        Examples
        --------
        >>> from fast_sddp import AutoregressiveModel, NormalDist
        >>> ar = AutoregressiveModel("D", initial_state=40.0, lag_coefficients=0.9,
        ...                          error=NormalDist(mean=4.0, std=2.0))
        >>> ar.simulate(500, num_stages=10, seed=5).values.shape
        (500, 10, 1)
        """
        proc = self._build(num_stages)
        data = proc.sample_paths(check_int(sample_size, "sample_size", 1), seed_value(seed))
        return TimeSeriesSample._adopt(data, self._names)

    def expected_next(self, stage, state):
        """E[x_{t+1} | x_t = state] or None when the process cannot provide it.

        Conditional expectations are available for linear and geometric autoregressive models,
        for log and multiplicative models with normal errors, for stagewise independent processes, for
        state-space models whose hidden state is part of the state (see
        :attr:`StateSpaceModel.expose_hidden`) and for combinations of these. They are used by
        ``avg()`` coefficients when the policy is evaluated off the lattice.

        Parameters
        ----------
        stage : int
            The current stage ``t``.
        state : State, dict or array_like
            The current state ``x_t``.

        Returns
        -------
        numpy.ndarray or None
            The expected state at stage ``t + 1``, shape ``(dim,)``, or ``None`` when the
            process provides no conditional expectation (for example a
            :class:`TimeSeriesSample`).

        Examples
        --------
        >>> from fast_sddp import AutoregressiveModel, NormalDist
        >>> ar = AutoregressiveModel("D", initial_state=40.0, lag_coefficients=0.9,
        ...                          error=NormalDist(mean=4.0, std=2.0))
        >>> ar.expected_next(0, {"D": 30.0}).tolist()          # 4 + 0.9 * 30
        [31.0]
        """
        proc = self._build(max(stage + 2, self._num_stages or 0))
        return proc.expected_next(int(stage), state_vector(state, self._names))

    def expected_path(self, *, num_stages=None, stage=0, state=None):
        """Expected states of every stage: ``E[x_s]``, or ``E[x_s | x_stage = state]``.

        Without `state` the expectations are unconditional, from the initial state (or its
        distribution); with `state` they are conditional on the state at `stage` and cover the
        stages ``stage .. num_stages - 1`` (the first row is `state` itself). Exact for linear,
        multiplicative and log autoregressive models (a log model with normal errors: ``ln x`` is
        a Gaussian recursion, ``E[x_i] = exp(m_i + C_ii / 2)`` with its mean ``m`` and covariance
        ``C``), geometric ones with lognormal errors, independent processes and combinations of
        these; geometric models with other errors and geometric rows of a state-space model chain
        the one-step expectations (the plug-in approximation ``E[x_{s+1} | x_s = E[x_s]]``). An
        unconditional path of a log model whose initial distribution is not lognormal starts at
        the logarithm of the expected initial state. These are the expectations of the
        :class:`~fast_sddp.Averager` on a process.

        Parameters
        ----------
        num_stages : int, optional
            Number of stages (stage 0 included); required unless the process has a default.
        stage : int, default 0
            The stage of `state` (only with `state`).
        state : State, dict or array_like, optional
            The state at `stage` to condition on.

        Returns
        -------
        numpy.ndarray or None
            Shape ``(num_stages - stage, dim)``, state variables in the order of :attr:`names`;
            ``None`` when the process provides no expectations (for example a
            :class:`TimeSeriesSample` conditioned on a state).

        See Also
        --------
        expected_next : the one-step expectation.

        Examples
        --------
        A log model: the expectation grows by the variance term ``exp(C_ii / 2)``, which the
        chain of one-step expectations misses after the first step:

        >>> from fast_sddp import AutoregressiveModel, NormalDist
        >>> ar = AutoregressiveModel("P", initial_state=1.0, lag_coefficients=1.0,
        ...                          error=NormalDist(std=0.5), kind="log")
        >>> # exp(0.125 * s)
        >>> [round(float(v), 4) for v in ar.expected_path(num_stages=4)[:, 0]]
        [1.0, 1.1331, 1.284, 1.455]
        >>> ar.expected_path(num_stages=4, stage=1, state=[2.0])[:, 0].round(4).tolist()
        [2.0, 2.2663, 2.5681]
        """
        if state is None:
            if stage != 0:
                raise ValueError("stage needs a state to condition on")
            proc = self._build(num_stages)
            out = proc.expected_path(proc.num_stages)
        else:
            stage = check_int(stage, "stage", 0)
            proc = self._build(num_stages)
            n = proc.num_stages - stage - 1
            if n < 0:
                raise ValueError("stage %d is beyond the last stage %d" % (stage, proc.num_stages - 1))
            x = state_vector(state, self._names)
            ahead = proc.expected_ahead(stage, x, n)
            out = None if ahead is None else np.vstack([np.asarray(x, dtype=float)[None, :], ahead])
        return out

    @staticmethod
    def combine(*processes):
        """Combines statistically independent processes into one process whose state is the
        concatenation of their states. State variable names must not overlap. One argument is
        returned as it is. Combining lattices here gives a process that samples them independently;
        :meth:`Lattice.combine <fast_sddp.Lattice.combine>` gives the product lattice.

        Parameters
        ----------
        *processes : MarkovProcess
            The processes, or a single sequence of processes.

        Returns
        -------
        MarkovProcess
            A :class:`CombinedProcess`, or the single process itself.

        Raises
        ------
        ValueError
            If no process is given or two processes share a state variable name.
        TypeError
            If an argument is not a :class:`MarkovProcess`.

        Examples
        --------
        >>> from fast_sddp import (IndependentProcess, LognormalDist, MarkovProcess,
        ...                        NormalDist)
        >>> demand = IndependentProcess(
        ...     "demand", distribution=NormalDist(mean=20.0, std=4.0))
        >>> price = IndependentProcess(
        ...     "price", distribution=LognormalDist(log_mean=3.0, log_std=0.1))
        >>> MarkovProcess.combine(demand, price).names
        ['demand', 'price']
        """
        if len(processes) == 1 and not isinstance(processes[0], MarkovProcess):
            processes = tuple(processes[0])
        if not processes:
            raise ValueError("MarkovProcess.combine needs at least one process")
        if len(processes) == 1:
            return _process(processes[0], "process")
        return CombinedProcess(processes)

    def __repr__(self):
        return "%s(names=%s)" % (type(self).__name__, self._names)


# ---------------------------------------------------------------------- parameter checks
def _process(p, what):
    """p itself if it is a MarkovProcess; TypeError otherwise."""
    if not isinstance(p, MarkovProcess):
        raise TypeError("%s must be a MarkovProcess, got %r" % (what, p))
    return p


def _dist(d, what):
    """d itself if it is a ProbabilityDist; TypeError otherwise."""
    if not isinstance(d, ProbabilityDist):
        hint = "; for one per season use Seasonal([...])" if isinstance(d, (list, tuple)) else ""
        raise TypeError("%s must be a ProbabilityDist, got %r%s" % (what, d, hint))
    return d


# The parameters that take a Seasonal value, per class (Seasonal documents the same list).
_SEASONAL_PARAMETERS = {"AutoregressiveModel": "intercept, lag_coefficients and error",
                        "StateSpaceModel": "intercept, output_matrix and error",
                        "IndependentProcess": "distribution"}


def _no_seasonal(value, name, cls):
    """value itself; TypeError for a Seasonal value."""
    if isinstance(value, Seasonal):
        allowed = _SEASONAL_PARAMETERS.get(cls)
        where = "Seasonal is allowed for %s" % allowed if allowed else "it takes no Seasonal values"
        raise TypeError("%s: %s cannot be Seasonal (%s)" % (cls, name, where))
    return value


def _per_season(value, check):
    """check(value), or a Seasonal of check(v) for every value v of a Seasonal."""
    if isinstance(value, Seasonal):
        return Seasonal([check(v) for v in value])
    return check(value)


def _in_season(value, season):
    """The value of a season: value itself, or its entry for the season if it is a Seasonal."""
    return value._values[season] if isinstance(value, Seasonal) else value


def _period(cls, values):
    """The common length of the Seasonal values among (name, value) pairs, 1 without any; ValueError
    when the lengths differ."""
    lengths = [(name, v.period) for name, v in values if isinstance(v, Seasonal)]
    periods = {n for _, n in lengths}
    if len(periods) > 1:
        raise ValueError("%s: all Seasonal values need the same length (the period), got %s; for a "
                         "coarser parameter repeat its values, for example Seasonal([q1] * 3 + [q2] * 3 "
                         "+ [q3] * 3 + [q4] * 3) for quarterly values in a monthly model"
                         % (cls, ", ".join("%s: %d" % x for x in lengths)))
    return periods.pop() if periods else 1


def _initial_season(value, period, cls):
    """initial_season as an int in [0, period - 1]."""
    _no_seasonal(value, "initial_season", cls)
    s = check_int(value, "initial_season")
    if not 0 <= s < period:
        if period == 1:
            raise ValueError("%s: initial_season must be 0 without Seasonal values (the period is 1), got %d"
                             % (cls, s))
        raise ValueError("%s: initial_season must lie in [0, %d] (the period is %d), got %d"
                         % (cls, period - 1, period, s))
    return s


def _vector_parameter(value, n, name, cls, what="variable"):
    """A number (the value of all n entries) or a vector of length n as a float64 array."""
    if value is None:
        raise TypeError("%s: %s must be a number or a vector, got None" % (cls, name))
    a = np.array(value, dtype=np.float64)
    if a.ndim == 0:
        return np.full(n, float(a))
    if a.ndim != 1 or len(a) != n:
        raise ValueError("%s: %s must be a number or have %d value(s), one per %s, got shape %s; for one value "
                         "per season use Seasonal([...])" % (cls, name, n, what, a.shape))
    return a


def _initial(value, dim, cls, label, required=True):
    """The initial value of a process: a ProbabilityDist of dimension dim, or a float vector of
    length dim (a number is the value of every entry); None when it is not required and not given."""
    if value is None:
        if required:
            raise ValueError("%s: %s is required (values or a ProbabilityDist)" % (cls, label))
        return None
    _no_seasonal(value, label, cls)
    if isinstance(value, ProbabilityDist):
        if value.dim != dim:
            raise ValueError("%s: %s is a distribution of dimension %d, expected %d" % (cls, label, value.dim, dim))
        return value
    v = np.array(value, dtype=np.float64)
    if v.ndim == 0:
        v = np.full(dim, float(v))
    if v.ndim != 1 or len(v) != dim:
        raise ValueError("%s: %s has shape %s, expected a number or %d value(s)" % (cls, label, v.shape, dim))
    return v


def _core_initial(value):
    """(fixed values, core distribution) of an initial value for the core constructors."""
    if isinstance(value, ProbabilityDist):
        return None, value._inner
    return value, None


def _lag_forms(n):
    """The message for a lag_coefficients value of the wrong form (n variables)."""
    one = "a number" if n == 1 else "a %d x %d matrix" % (n, n)
    return ("lag_coefficients: use one weight (%s) for lag 1, {lag: weight} for several lags, or "
            "Seasonal([...]) for one weight per season; for a diagonal matrix use numpy.diag(...)" % one)


def _lag_coefficients(value, n):
    """The lag weights of an autoregressive model of n variables as {lag: weight}, ordered by lag,
    every weight an (n, n) float64 array or a Seasonal of such arrays.

    This is the only place that reads the form of `lag_coefficients`: one weight (a number for
    n == 1, or an n x n matrix) for lag 1, a Seasonal of weights for lag 1, or a dict {lag: weight
    or Seasonal of weights} with integer lags >= 1. Anything else, in particular a plain list of
    numbers or of matrices, is a TypeError.
    """
    def weight(w, what, top):
        def wrong_form():
            if top:
                return TypeError(_lag_forms(n))
            return TypeError("%s: a weight is %s, got %r; for a diagonal matrix use numpy.diag(...)"
                             % (what, "a number" if n == 1 else "a %d x %d matrix" % (n, n), w))
        if isinstance(w, (dict, Seasonal, str)):
            raise wrong_form()
        if is_numeric(w) or (isinstance(w, np.ndarray) and w.ndim == 0):
            if n != 1:
                raise ValueError("%s: a number is the weight of one variable; %d variables need a %d x %d matrix "
                                 "(numpy.diag(...) for a diagonal one)" % (what, n, n, n))
            return np.array([[float(w)]])
        if not isinstance(w, (list, tuple, np.ndarray)):
            raise wrong_form()
        try:
            a = np.array(w, dtype=np.float64)
        except (TypeError, ValueError):
            raise wrong_form() from None
        if a.ndim != 2:
            raise wrong_form()
        if a.shape != (n, n):
            raise ValueError("%s must be a %d x %d matrix (one row and one column per variable), got shape %s"
                             % (what, n, n, a.shape))
        return a

    def seasonal_weight(w, what, top):
        if isinstance(w, Seasonal):
            return Seasonal([weight(v, "%s, season %d" % (what, s), False) for s, v in enumerate(w)])
        return weight(w, what, top)

    if not isinstance(value, dict):
        return {1: seasonal_weight(value, "lag_coefficients", True)}
    if not value:
        raise ValueError("lag_coefficients: the dict needs at least one lag")
    lags = {}
    for lag, w in value.items():
        if not isinstance(lag, (int, np.integer)) or isinstance(lag, (bool, np.bool_)):
            raise TypeError("lag_coefficients: the keys of the dict are lags (integers >= 1), got %r" % (lag,))
        if lag < 1:
            raise ValueError("lag_coefficients: the keys of the dict are lags (integers >= 1), got %d" % lag)
        lags[int(lag)] = seasonal_weight(w, "lag_coefficients[%d]" % lag, False)
    return dict(sorted(lags.items()))


def _ar_initial_state(value, n, p, cls):
    """The initial state of an AR(p) model of n variables: a ProbabilityDist of dimension n (p == 1)
    or n * p, or a float vector of n * p values in the order of the state variables (newest lag
    first)."""
    if value is None:
        raise ValueError("%s: initial_state is required (values or a ProbabilityDist)" % cls)
    _no_seasonal(value, "initial_state", cls)
    if isinstance(value, ProbabilityDist):
        if value.dim != n * p:
            raise ValueError("%s: initial_state is a distribution of dimension %d; the state has %d variable(s) "
                             "(%d variable(s) times %d lag(s))" % (cls, value.dim, n * p, n, p))
        return value
    a = np.array(value, dtype=np.float64)
    if a.ndim == 0:
        return np.full(n * p, float(a))
    if a.ndim == 1 and len(a) == n:
        return np.tile(a, p)
    if a.ndim == 1 and len(a) == n * p:
        return a
    forms = "a number, %d value(s) (one per variable)" % n
    if p > 1:
        forms += (", %d values in the order of the state variables (the names, then their values one lag "
                  "back as name:1, and so on)" % (n * p))
    raise ValueError("%s: initial_state has shape %s; give %s, or a distribution of dimension %d"
                     % (cls, a.shape, forms, n * p))


def _pad_error(dist, extra, fill=0.0):
    """Error distribution of an AR(p) companion form: dist followed by `extra` constant components
    equal to `fill` (0 for additive errors, 1 for multiplicative ones)."""
    if extra == 0:
        return dist
    if isinstance(dist, NormalDist):
        n = dist.dim
        mean = np.concatenate([dist.mean, np.full(extra, fill)])
        cov = np.zeros((n + extra, n + extra))
        cov[:n, :n] = dist.cov
        return NormalDist(mean=mean, cov=cov)
    if isinstance(dist, ConstantDist):
        return ConstantDist(np.concatenate([dist.values, np.full(extra, fill)]))
    raise NotImplementedError("AutoregressiveModel: a model with more than one lag needs a NormalDist or "
                              "ConstantDist error")


class AutoregressiveModel(MarkovProcess):
    """Autoregressive model of one or several variables, with any number of lags and seasons.

    For ``n`` variables ``x`` (the `names`) and ``p`` lags the ``"linear"`` model is

    .. math::

        x_{t+1} = c + W_1 x_t + W_2 x_{t-1} + \\dots + W_p x_{t-p+1} + e_{t+1}

    with the intercept ``c`` (`intercept`), the ``n x n`` weights ``W_k`` of the earlier values
    (`lag_coefficients`) and the error ``e`` (`error`, a distribution of dimension ``n``). The
    other kinds apply the weights to logarithms or multiply by the error (``W x`` stands for the
    sum over the lags, ``o`` for the componentwise product):

    * ``"log"``: ``ln x_{t+1} = c + W ln x + e``, the usual model of positive, skewed data such as
      inflows or prices (lognormal values for a normal error, no negative values);
    * ``"multiplicative"``: ``x_{t+1} = exp(e) o (c + W x)``;
    * ``"geometric"``: ``x_{t+1} = exp(c + W ln x) o e``, where the error is the positive factor
      itself.

    ``"linear"`` can produce negative values when the errors are wide; the stage problems must
    then stay feasible for negative data. For one variable with weight 1 and intercept 0,
    ``"log"`` with the error ``N(m, s^2)``, ``"multiplicative"`` with the same error and
    ``"geometric"`` with the error ``exp(N(m, s^2))`` (a :class:`~fast_sddp.LognormalDist`) are the
    same geometric random walk ``x_{t+1} = x_t exp(e)``; ``m = -s^2 / 2`` makes it a martingale
    (``E[x_{t+1}] = x_t``).

    **Lags.** With ``p > 1`` lags the state keeps the earlier values: its variables are the names
    followed by their lagged copies, lag by lag, ``a, b, a:1, b:1, ..., a:p-1, b:p-1`` (``D, D:1``
    for one variable ``D`` and two lags); ``name:k`` holds the value ``k`` stages back. The copies
    carry no error, so with ``p > 1`` the error must be a :class:`~fast_sddp.NormalDist` or a
    :class:`~fast_sddp.ConstantDist`.

    **Seasons.** `intercept`, `lag_coefficients` (or the weight of one lag) and `error` can be
    :class:`Seasonal`: the transition from stage ``t`` to ``t + 1`` uses the values of the season
    of stage ``t + 1``.

    **Expectations.** Conditional expectations (:meth:`expected_next`, used by ``avg()`` off the
    lattice) are available for ``"linear"`` and ``"geometric"`` models and for ``"log"`` and
    ``"multiplicative"`` models with normal errors; several stages ahead they are exact except for
    ``"geometric"`` models with errors that are not lognormal, whose one-step means are chained.

    Parameters
    ----------
    names : str or sequence of str
        Names of the ``n`` variables (a single string for one variable).
    initial_state : float, array_like or ProbabilityDist
        The state at stage 0: a number (every variable and lag); ``n`` values (one per variable,
        the same for every lag); ``n * p`` values in the order of the state variables (the newest
        values first: ``a, b, a:1, b:1, ...``; for one variable the ``p`` values ``D, D:1, ...``);
        or the distribution of the state (dimension ``n`` for one lag, ``n * p`` in the order of
        the state variables for more). The attribute :attr:`initial_state` has the same form.
    lag_coefficients : float, array_like, Seasonal or dict
        The weights of the earlier values:

        * one weight, for lag 1 (an AR(1) model): a number for one variable, or an ``n x n``
          matrix whose row ``i`` holds the weights in the equation of variable ``i`` (use
          ``numpy.diag(...)`` for a diagonal matrix);
        * ``Seasonal([w_0, ..., w_{P-1}])``: one lag-1 weight per season;
        * a dict ``{lag: weight}`` for several lags, with integer lags ``>= 1`` and every weight
          a number or a matrix as above, or a :class:`Seasonal` of them: ``{1: 0.6, 2: 0.3}`` is
          ``x_{t+1} = 0.6 x_t + 0.3 x_{t-1} + e``. The largest lag is ``p``, and missing lags have
          weight 0 (sparse lags such as ``{1: 0.5, 12: 0.3}`` are allowed).

        A plain list of numbers or of matrices is rejected with a :class:`TypeError`, because it
        could mean lags, seasons or a diagonal matrix.
    error : ProbabilityDist or Seasonal
        The error of every transition, of dimension ``n`` (a distribution of dimension 1 is not
        broadcast to several variables), or one error per season.
    intercept : float, array_like or Seasonal, default 0.0
        The constant ``c``: a number (every variable) or ``n`` values; in logarithms for the kinds
        ``"log"`` and ``"geometric"``.
    kind : {"linear", "log", "multiplicative", "geometric"}, default "linear"
        Form of the transition (case-insensitive), see above. ``"log"`` and ``"geometric"`` need
        positive states.
    initial_season : int, default 0
        The season of stage 0, ``0 <= initial_season < period`` (see :class:`Seasonal`).
    num_stages : int, optional
        Default number of stages.

    Attributes
    ----------
    kind : str
        The transition form, in lower case.
    lag_coefficients : dict
        ``{lag: weight}`` ordered by lag, every weight an ``(n, n)`` array or a :class:`Seasonal`
        of such arrays.
    intercept : numpy.ndarray or Seasonal
        The intercept, shape ``(n,)``, or a :class:`Seasonal` of such vectors.
    error : ProbabilityDist or Seasonal
        The error, as given.
    initial_state : numpy.ndarray or ProbabilityDist
        The fixed initial state (``n * p`` values in the order of :attr:`names`) or its
        distribution.
    num_lags : int
        The number of lags ``p``.
    period : int
        The number of seasons (1 without :class:`Seasonal` values).
    initial_season : int
        The season of stage 0.

    Raises
    ------
    TypeError
        For `lag_coefficients` of an unsupported form, an error that is not a
        :class:`~fast_sddp.ProbabilityDist` or a :class:`Seasonal` value where none is allowed.
    ValueError
        For an unknown kind, a parameter of the wrong shape, :class:`Seasonal` values of different
        lengths or an `initial_season` outside ``[0, period - 1]``.
    NotImplementedError
        For more than one lag with an error that is neither normal nor constant.

    See Also
    --------
    fit_periodic : estimate a seasonal model from data.
    StateSpaceModel : outputs of a hidden autoregressive process.
    Lattice.from_process : the lattice of the model.

    Examples
    --------
    An AR(1) model ``x_{t+1} = 4 + 0.9 x_t + e`` with ``e ~ N(0, 2^2)``, started at 40:

    >>> from fast_sddp import AutoregressiveModel, NormalDist, Seasonal
    >>> ar = AutoregressiveModel("D", initial_state=40.0, lag_coefficients=0.9,
    ...                          intercept=4.0, error=NormalDist(std=2.0))
    >>> ar.expected_next(0, [40.0]).tolist()
    [40.0]

    A geometric random walk ``D_{t+1} = D_t exp(e)`` with ``e ~ N(-0.02, 0.2^2)``, a martingale:

    >>> walk = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=1.0,
    ...                            error=NormalDist(mean=-0.02, std=0.2),
    ...                            kind="log")
    >>> walk.expected_path(num_stages=4)[:, 0].round(6).tolist()
    [20.0, 20.0, 20.0, 20.0]

    An AR(2) model; the state carries the previous value as ``"D:1"``:

    >>> ar2 = AutoregressiveModel("D", initial_state=[40.0, 30.0],
    ...                           lag_coefficients={1: 0.5, 2: 0.3},
    ...                           intercept=4.0, error=NormalDist(std=2.0))
    >>> ar2.names
    ['D', 'D:1']
    >>> # [4 + 0.5*40 + 0.3*30, 40]
    >>> ar2.expected_next(0, [40.0, 30.0]).tolist()
    [33.0, 40.0]

    Two variables with a weight matrix and correlated errors (a VAR(1) model):

    >>> both = AutoregressiveModel(
    ...     ["demand", "price"], initial_state=[100.0, 50.0],
    ...     lag_coefficients=[[0.8, 0.0], [0.1, 0.5]], intercept=[20.0, 25.0],
    ...     error=NormalDist(std=[5.0, 2.0], correlation=[[1.0, 0.3], [0.3, 1.0]]))
    >>> # [20 + 80, 25 + 10 + 25]
    >>> both.expected_next(0, [100.0, 50.0]).tolist()
    [100.0, 60.0]

    Log inflows with two seasons; the intercept and the error change with the season, the weight
    does not:

    >>> inflow = AutoregressiveModel(
    ...     "inflow", initial_state=100.0, lag_coefficients=0.7,
    ...     intercept=Seasonal([0.5, 2.0]),
    ...     error=Seasonal([NormalDist(std=0.1), NormalDist(std=0.2)]),
    ...     kind="log", num_stages=12)
    >>> inflow.period, inflow.simulate(10, seed=1).values.shape
    (2, (10, 12, 1))
    """

    KINDS = ("linear", "log", "multiplicative", "geometric")

    def __init__(self, names, *, initial_state, lag_coefficients, error, intercept=0.0, kind="linear",
                 initial_season=0, num_stages=None):
        cls = "AutoregressiveModel"
        variables = check_string_array(_no_seasonal(names, "names", cls))
        n = len(variables)
        self.kind = check_choice(_no_seasonal(kind, "kind", cls), "kind", self.KINDS)
        self.lag_coefficients = _lag_coefficients(lag_coefficients, n)
        p = self.num_lags = max(self.lag_coefficients)

        def check_error(d):
            d = _dist(d, "%s: error" % cls)
            if d.dim != n:
                raise ValueError("%s: error of dimension %d for %d variable(s); it needs one component per variable"
                                 % (cls, d.dim, n))
            return d

        _per_season(error, check_error)
        self.error = error
        self.intercept = _per_season(intercept, lambda c: _vector_parameter(c, n, "intercept", cls))
        self.period = _period(cls, [("intercept", intercept), ("error", error)]
                              + [("lag_coefficients[%d]" % lag, w) for lag, w in self.lag_coefficients.items()])
        self.initial_season = _initial_season(initial_season, self.period, cls)
        self.initial_state = _ar_initial_state(initial_state, n, p, cls)
        super().__init__(variables + ["%s:%d" % (v, k) for k in range(1, p) for v in variables],
                         num_stages=num_stages)
        # Companion form of every season: the first n rows hold the model, the others shift the lags;
        # the lags carry no error (0, or 1 for the multiplicative error of "geometric").
        N = n * p
        fill = 1.0 if self.kind == "geometric" else 0.0
        self._params = []
        for s in range(self.period):
            A = np.zeros((N, N))
            for lag, w in self.lag_coefficients.items():
                A[:n, (lag - 1) * n:lag * n] = _in_season(w, s)
            for k in range(1, p):
                A[k * n:(k + 1) * n, (k - 1) * n:k * n] = np.eye(n)
            a = np.zeros(N)
            a[:n] = _in_season(self.intercept, s)
            self._params.append((a, A, _pad_error(_in_season(error, s), N - n, fill)))

    def _create(self, num_stages):
        fixed, dist = _core_initial(self.initial_state)
        return _fast_sddp.AutoregressiveModel(
            num_stages, self._names, self.kind, [(a, A, e._inner) for a, A, e in self._params], self.initial_season,
            fixed, dist)

    @classmethod
    def fit_periodic(cls, data, names, *, period=12, kind="log", cross_lags=False, initial_season=0,
                     initial_state=None, num_stages=None):
        """Fits a seasonal AR(1) model with normal errors to observed data, season by season.

        For every season ``s = 0 .. period-1`` the observations ``y_t`` of season ``s`` are
        regressed by ordinary least squares on their predecessor and a constant,

        .. math::

            y_t = a_s + A_s \\, y_{t-1} + e_t, \\qquad e_t \\sim N(0, \\Sigma_s),
            \\qquad t \\text{ in season } s,

        where ``y = ln x`` for ``kind="log"`` and ``y = x`` for ``kind="linear"``: the parameters
        of season ``s`` produce the values of season ``s``, as in every process
        (:class:`Seasonal`). ``A_s`` is diagonal (one univariate regression per series, the
        default) or, with ``cross_lags=True``, a full matrix (one regression of each series on the
        lagged values of all series). ``Sigma_s`` is the sample covariance of the residuals of
        season ``s`` across the series (divisor ``n_s - 1``), so the errors keep the
        contemporaneous correlation of the series. The result is the
        :class:`AutoregressiveModel` of the given kind with ``intercept=Seasonal([a_0, ...])``,
        ``lag_coefficients=Seasonal([A_0, ...])`` and ``error=Seasonal([N(0, Sigma_0), ...])``.

        Parameters
        ----------
        data : array_like
            The observations, in one of two layouts:

            * ``(num_years, period, dim)``: one row per cycle (for example a year of monthly
              values), the seasons in order; the cycles are concatenated in time, so the last
              season of one cycle is the predecessor of season 0 of the next;
            * ``(num_obs, dim)``: one long series whose first row is season 0 (``(num_obs,)``
              is accepted for one series). The length need not be a multiple of `period`.

            ``NaN`` marks a missing value (for example a year missing in a record): a pair
            ``(y_{t-1}, y_t)`` enters the regressions only when every series is observed at both
            times. The other values must be finite, and positive for ``kind="log"``.
        names : str or sequence of str
            State variable names, one per series (``dim`` names), in the column order of `data`.
            A decision problem refers to them in ``rand(name)``.
        period : int, default 12
            Number of seasons (12 for monthly data with an annual cycle).
        kind : {"log", "linear"}, default "log"
            ``"log"``: regression of the logarithms, giving a lognormal process that stays
            positive (inflows, prices); ``"linear"``: regression of the levels (case-insensitive).
        cross_lags : bool, default False
            ``False``: each series depends on its own lag only; ``True``: on the lags of all
            series (``dim`` more coefficients per series and season, which needs more data).
        initial_season : int, default 0
            Season of stage 0 of the fitted process, ``0 <= initial_season < period``: stage ``t``
            is in season ``(initial_season + t) % period``.
        initial_state : array_like or ProbabilityDist, optional
            Initial state (stage 0, in levels, one value per series) or its distribution.
            Default: the mean of the observations of season `initial_season` (missing values
            left out).
        num_stages : int, optional
            Default number of stages of the model.

        Returns
        -------
        AutoregressiveModel
            The fitted model; its attribute ``fit_report`` holds the diagnostics, a
            :class:`FitReport` (coefficients of determination, residuals, fitted values). The
            report is an attribute rather than a second return value so that the method returns a
            process like the constructor.

        Raises
        ------
        ValueError
            If `data` has an unsupported shape or does not match `names` or `period`, contains
            infinite values (or non-positive ones for ``kind="log"``), if `kind` is unknown,
            `initial_season` lies outside ``[0, period - 1]``, or if a season has too few
            observations with a predecessor for the regression (at least the number of
            coefficients plus two).

        See Also
        --------
        FitReport : the diagnostics attached to the result.

        Notes
        -----
        **Estimation.** The regressions of different seasons are independent: season ``s`` uses
        only the pairs ``(y_{t-1}, y_t)`` with ``t`` in season ``s``. With ``n`` years of
        complete cycles every season has ``n`` pairs except season 0, which has ``n - 1`` (the
        first observation has no predecessor); a missing year removes the 13 pairs that involve
        it (two of season 0, one of every other season), and the cycles on either side of it are
        not linked. Least squares is computed with :func:`numpy.linalg.lstsq` on the design
        ``[1, y_{t-1}]``.

        **Coefficients of determination** (:class:`FitReport`). ``r2_log`` and ``r2_level`` are
        pooled over all seasons and series: ``1 - RSS / TSS`` with the total sum of squares taken
        around the mean of each series over all seasons, so the seasonal pattern counts as
        explained variation. ``r2_log`` measures the fit of the regressions in logs (``kind
        "log"`` only). ``r2_level`` compares the one-step-ahead forecast in levels with the
        observations; for ``kind="log"`` the forecast is the lognormal conditional mean
        ``exp(a_s + A_s y_{t-1} + Sigma_s[i, i] / 2)``.

        **Limitations.** An AR(1) model carries information one step back only. Persistence
        beyond the next season (multi-year droughts, for example) is represented only as far as
        the product of the seasonal coefficients carries it; check simulated annual means against
        the data before relying on the model for long horizons.

        Examples
        --------
        Simulate a long path of a known two-season log model and estimate it again:

        >>> from fast_sddp import AutoregressiveModel, NormalDist, Seasonal
        >>> true = AutoregressiveModel(
        ...     "q", initial_state=10.0, lag_coefficients=Seasonal([0.6, 0.8]),
        ...     intercept=Seasonal([1.0, 0.5]),
        ...     error=Seasonal([NormalDist(std=0.1), NormalDist(std=0.2)]), kind="log")
        >>> # (4000, 1), stage 0 in season 0
        >>> path = true.simulate(1, num_stages=4000, seed=3).values[0]
        >>> fit = AutoregressiveModel.fit_periodic(path, "q", period=2)
        >>> [round(float(w[0, 0]), 1) for w in fit.lag_coefficients[1].values]
        [0.6, 0.8]
        >>> # the first observation has no predecessor
        >>> fit.fit_report.num_obs.tolist()
        [1999, 2000]

        Monthly data of several series, one row per year, with a full coefficient matrix. The
        files ``hist_0.csv`` .. ``hist_3.csv`` (SE, S, NE, N; folder ``cases/brazil/data`` of the
        source repository) hold the years 1931-2013 with the columns ``YEAR;JAN;...;DEC``; the year
        1983 is ``NA`` in three of them, which pandas reads as NaN, so the pairs that touch it are
        left out::

            import pandas as pd
            # (83, 12, 4), NaN in 1983 for S, NE, N
            X = np.stack([pd.read_csv("hist_%d.csv" % k, sep=";",
                                      index_col="YEAR").to_numpy()
                          for k in range(4)], axis=-1)
            model = AutoregressiveModel.fit_periodic(X, ["SE", "S", "NE", "N"],
                                                     cross_lags=True)
            # [80, 82, ..., 82]: 13 pairs touch the missing year
            model.fit_report.num_obs.tolist()
            model.fit_report.summary()            # R2 per series
        """
        kind = check_choice(kind, "kind", ("log", "linear"))
        names = check_string_array(names)
        dim = len(names)
        period = check_int(period, "period", 1)
        initial_season = _initial_season(initial_season, period, "AutoregressiveModel.fit_periodic")
        cross_lags = check_bool(cross_lags, "cross_lags")
        X = np.array(data, dtype=np.float64)
        if X.ndim == 3:
            if X.shape[1] != period:
                raise ValueError("fit_periodic: data of shape %s has %d seasons per row, period is %d"
                                 % (X.shape, X.shape[1], period))
            X = X.reshape(-1, X.shape[2])
        elif X.ndim == 1 and dim == 1:
            X = X.reshape(-1, 1)
        elif X.ndim != 2:
            raise ValueError("fit_periodic: data must have shape (num_years, period, dim) or (num_obs, dim), got %s"
                             % (X.shape,))
        if X.shape[1] != dim:
            hint = ""
            if X.ndim == 2 and dim == 1 and X.shape[1] == period:
                hint = ("; for one series with one row per year use data[..., None] (shape (num_years, "
                        "period, 1)) or data.ravel()")
            raise ValueError("fit_periodic: data has %d series, %d names given%s" % (X.shape[1], dim, hint))
        if np.any(np.isinf(X)):
            raise ValueError("fit_periodic: data contains infinite values (NaN marks a missing value)")
        if kind == "log" and not np.all(X[~np.isnan(X)] > 0):
            raise ValueError("fit_periodic: kind 'log' needs positive data")
        Y = np.log(X) if kind == "log" else X
        n = len(Y)
        complete = ~np.isnan(Y).any(axis=1)            # rows in which every series is observed
        num_coef = dim + 1 if cross_lags else 2

        def ols(target, regressors):
            # least squares of target on [1, regressors]; row 0 of the result is the intercept
            design = np.column_stack([np.ones(len(regressors)), regressors])
            return np.linalg.lstsq(design, target, rcond=None)[0]

        a, A, errors, observed, fitted, cov = [], [], [], [], [], []
        for s in range(period):
            src = np.arange((s - 1) % period, n - 1, period)   # the predecessors of the observations of season s
            src = src[complete[src] & complete[src + 1]]       # pairs without a missing value
            if len(src) < num_coef + 2:
                raise ValueError("fit_periodic: season %d has %d observations with a predecessor, at least %d are "
                                 "needed" % (s, len(src), num_coef + 2))
            lag, target = Y[src], Y[src + 1]
            if not cross_lags:
                a_s, A_s = np.zeros(dim), np.zeros((dim, dim))
                for r in range(dim):
                    c = ols(target[:, r], lag[:, r])
                    a_s[r], A_s[r, r] = c[0], c[1]
            else:
                c = ols(target, lag)
                a_s, A_s = c[0].copy(), c[1:].T.copy()   # A_s[i, j]: effect of the lag of series j on series i
            pred = a_s + lag @ A_s.T
            S = np.cov(target - pred, rowvar=False, ddof=1).reshape(dim, dim)
            a.append(a_s)
            A.append(A_s)
            cov.append(S)
            errors.append(NormalDist(mean=np.zeros(dim), cov=S))
            observed.append(target)
            fitted.append(pred)
        if initial_state is None:
            initial_state = np.nanmean(X[initial_season::period], axis=0)
        model = cls(names, initial_state=initial_state, lag_coefficients=Seasonal(A), error=Seasonal(errors),
                    intercept=Seasonal(a), kind=kind, initial_season=initial_season, num_stages=num_stages)
        model.fit_report = FitReport(names=names, kind=kind, cross_lags=cross_lags, period=period, observed=observed,
                                     fitted=fitted, covariances=cov)
        return model


def _r2(observed, predicted):
    """Pooled and per-column 1 - RSS / TSS, TSS around the column means."""
    rss = (observed - predicted) ** 2
    tss = (observed - observed.mean(axis=0)) ** 2
    return 1.0 - rss.sum() / tss.sum(), 1.0 - rss.sum(axis=0) / tss.sum(axis=0)


class FitReport:
    """Diagnostics of :meth:`AutoregressiveModel.fit_periodic`.

    Available as the attribute ``fit_report`` of a fitted model. Season ``m`` is the season of
    the value produced: the arrays of season ``m`` have one row per observation ``y_t`` of season
    ``m`` that has a predecessor in the data (in time order) and one column per series, and its
    parameters are those the model uses to produce the values of season ``m``. "Model scale" means
    logarithms for ``kind="log"`` and levels for ``kind="linear"``.

    Parameters
    ----------
    names : list of str
        Series names.
    kind : str
        ``"log"`` or ``"linear"``.
    cross_lags : bool
        Whether a series depends on the lags of all series (full coefficient matrices).
    period : int
        Number of seasons.
    observed, fitted : list of numpy.ndarray
        Per season ``m``, the observed values ``y_t`` and their fitted values ``a_m + A_m y_{t-1}``
        (model scale).
    covariances : list of numpy.ndarray
        Per season, the residual covariance matrix ``Sigma_m``.

    Attributes
    ----------
    names : list of str
        Series names.
    kind : str
        ``"log"`` or ``"linear"``.
    cross_lags : bool
        Whether a series depends on the lags of all series.
    period : int
        Number of seasons.
    num_obs : numpy.ndarray
        Number of observations with a predecessor per season, shape ``(period,)``.
    observed : list of numpy.ndarray
        Per season, the observed values (model scale), shape ``(num_obs[m], dim)``.
    fitted : list of numpy.ndarray
        Per season, the one-step-ahead fitted values (model scale).
    residuals : list of numpy.ndarray
        Per season, ``observed - fitted`` (model scale).
    covariances : numpy.ndarray
        Residual covariance matrices, shape ``(period, dim, dim)``.
    residual_std : numpy.ndarray
        Residual standard deviations, shape ``(period, dim)``.
    r2_log : float
        Pooled coefficient of determination of the regressions in logs (``nan`` for
        ``kind="linear"``).
    r2_level : float
        Pooled coefficient of determination of the one-step-ahead forecast in levels (for
        ``kind="log"`` the lognormal mean ``exp(fitted + Sigma_m[i, i] / 2)``).
    r2_log_per_series, r2_level_per_series : numpy.ndarray
        The same per series, shape ``(dim,)``.

    Notes
    -----
    The sums of squares are pooled over all seasons; the total sum of squares is taken around
    the mean of each series over all seasons, so that the seasonal pattern counts as explained
    variation. This is the usual way of reporting the fit of periodic models; a coefficient of
    determination per season (around the season's mean) is lower and can be computed from
    :attr:`observed` and :attr:`fitted`.
    """

    def __init__(self, *, names, kind, cross_lags, period, observed, fitted, covariances):
        self.names = list(names)
        self.kind = kind
        self.cross_lags = cross_lags
        self.period = period
        self.observed = list(observed)
        self.fitted = list(fitted)
        self.residuals = [o - f for o, f in zip(self.observed, self.fitted)]
        self.covariances = np.array(covariances)
        self.residual_std = np.sqrt(np.diagonal(self.covariances, axis1=1, axis2=2))
        self.num_obs = np.array([len(o) for o in self.observed])
        obs, pred = np.concatenate(self.observed), np.concatenate(self.fitted)
        if kind == "log":
            half_var = np.concatenate([np.broadcast_to(0.5 * np.diag(S), o.shape)
                                       for S, o in zip(self.covariances, self.observed)])
            self.r2_log, self.r2_log_per_series = _r2(obs, pred)
            self.r2_level, self.r2_level_per_series = _r2(np.exp(obs), np.exp(pred + half_var))
        else:
            self.r2_log, self.r2_log_per_series = float("nan"), np.full(len(self.names), np.nan)
            self.r2_level, self.r2_level_per_series = _r2(obs, pred)
        self.r2_log, self.r2_level = float(self.r2_log), float(self.r2_level)

    def summary(self):
        """Coefficients of determination per series and pooled, as a ``pandas.DataFrame``.

        Returns
        -------
        pandas.DataFrame
            Index: the series names and ``"pooled"``; columns ``r2_log`` and ``r2_level``.
        """
        import pandas as pd
        return pd.DataFrame({"r2_log": list(self.r2_log_per_series) + [self.r2_log],
                             "r2_level": list(self.r2_level_per_series) + [self.r2_level]},
                            index=pd.Index(self.names + ["pooled"], name="series"))

    def __repr__(self):
        return "FitReport(kind=%s, period=%d, series=%s, r2_log=%.4f, r2_level=%.4f)" % (
            self.kind, self.period, self.names, self.r2_log, self.r2_level)


def _output_matrix(value, m, k):
    """The output matrix (m, k) of a state-space model: a matrix, a vector for the single row (m == 1)
    or the single column (k == 1), or a number when m == k == 1."""
    if value is None:
        raise TypeError("StateSpaceModel: output_matrix must be a matrix, got None")
    a = np.array(value, dtype=np.float64)
    if a.ndim == 0 and m == k == 1:
        return a.reshape(1, 1)
    if a.ndim == 1 and m == 1 and len(a) == k:
        return a.reshape(1, k)
    if a.ndim == 1 and k == 1 and len(a) == m:
        return a.reshape(m, 1)
    if a.ndim == 2 and a.shape == (m, k):
        return a
    raise ValueError("StateSpaceModel: output_matrix must have shape (%d, %d) (outputs x hidden variables), got "
                     "shape %s; for one matrix per season use Seasonal([...])" % (m, k, a.shape))


class StateSpaceModel(MarkovProcess):
    """Outputs driven by a hidden process: ``y_t = c + C h_t + e_t`` for ``t >= 1``.

    ``h_t`` is the state of the hidden process (`hidden`, any :class:`MarkovProcess`, dimension
    ``k``), ``C`` the ``m x k`` output matrix, ``c`` the intercept and ``e`` the error (dimension
    ``m``); an output of kind ``"geometric"`` is ``y_{t,i} = exp(c_i + (C h_t)_i) e_{t,i}``
    instead. ``y_0`` is the initial output (fixed or a draw of a distribution). The error does
    not propagate: it is drawn anew at every stage.

    Use a state-space model when the observed quantity (a price) is driven by unobserved factors
    (a short-term and a long-term component): the hidden process carries the dynamics, the output
    equation maps it to the observation. By default the state consists of the outputs only, which
    keeps the lattice small (it only resolves the outputs), but then the process is not Markov in
    its state and conditional expectations are unavailable; with ``expose_hidden=True`` the hidden
    state comes first (hidden names, then output names).

    `intercept`, `output_matrix` and `error` can be :class:`Seasonal`: the output at stage ``t``
    uses the values of the season of stage ``t``. The seasons are counted independently of those
    of the hidden process.

    Parameters
    ----------
    names : str or sequence of str
        Names of the ``m`` outputs.
    hidden : MarkovProcess
        The hidden process (dimension ``k``).
    initial_output : float, array_like or ProbabilityDist
        The outputs at stage 0: a number (every output), ``m`` values, or their distribution.
    output_matrix : float, array_like or Seasonal
        The matrix ``C`` of shape ``(m, k)``; a vector is its single row (``m = 1``) or its single
        column (``k = 1``), and a number is allowed when ``m = k = 1``.
    intercept : float, array_like or Seasonal, default 0.0
        The intercept ``c``: a number (every output) or ``m`` values.
    error : ProbabilityDist or Seasonal, optional
        The error ``e`` (dimension ``m``). Default: no error, that is 0 for a linear output and 1
        for a geometric one.
    kind : str or sequence of str, default "linear"
        ``"linear"`` or ``"geometric"`` (case-insensitive), for all outputs or one per output.
    expose_hidden : bool, default False
        Make the hidden state part of the process state (see :attr:`expose_hidden`).
    initial_season : int, default 0
        The season of stage 0 (see :class:`Seasonal`).
    num_stages : int, optional
        Default number of stages (default: that of the hidden process).

    Attributes
    ----------
    hidden : MarkovProcess
        The hidden process.
    output_names : list of str
        The output names.
    kind : list of str
        ``"linear"`` or ``"geometric"``, one per output.
    output_matrix : numpy.ndarray or Seasonal
        The output matrix, shape ``(m, k)``, or a :class:`Seasonal` of such matrices.
    intercept : numpy.ndarray or Seasonal
        The intercept, shape ``(m,)``, or a :class:`Seasonal` of such vectors.
    error : ProbabilityDist or Seasonal
        The error (the default one when none was given).
    initial_output : numpy.ndarray or ProbabilityDist
        The fixed initial output or its distribution.
    period : int
        The number of seasons (1 without :class:`Seasonal` values).
    initial_season : int
        The season of stage 0.

    Raises
    ------
    ValueError
        For parameters of the wrong shape, an unknown kind, :class:`Seasonal` values of different
        lengths, an `initial_season` outside ``[0, period - 1]``, a missing initial output or
        duplicate state names.
    TypeError
        If `hidden` is not a :class:`MarkovProcess`, an error is not a
        :class:`~fast_sddp.ProbabilityDist` or a :class:`Seasonal` value is given where none is
        allowed.

    See Also
    --------
    AutoregressiveModel : a typical hidden process.

    Examples
    --------
    A two-factor log price model: the price is ``exp(s0 + s1)`` of a hidden AR(1) process.

    >>> import math
    >>> import numpy as np
    >>> from fast_sddp import (AutoregressiveModel, NormalDist, Seasonal,
    ...                        StateSpaceModel)
    >>> factors = AutoregressiveModel(
    ...     ["s0", "s1"], initial_state=[0.0, 3.3],
    ...     lag_coefficients=np.diag([math.exp(-0.5), 1.0]),
    ...     error=NormalDist(std=[0.1, 0.02]))
    >>> price = StateSpaceModel("price", hidden=factors, initial_output=27.0,
    ...                         output_matrix=[1.0, 1.0], kind="geometric")
    >>> price.names
    ['price']
    >>> price.expose_hidden = True         # expose s0 and s1, e.g. for avg()
    >>> price.names
    ['s0', 's1', 'price']

    A price whose sensitivity to a hidden factor alternates between two seasons:

    >>> factor = AutoregressiveModel("s", initial_state=0.0, lag_coefficients=0.9,
    ...                              error=NormalDist(std=0.1))
    >>> seasonal = StateSpaceModel("price", hidden=factor, initial_output=30.0,
    ...                            intercept=30.0,
    ...                            output_matrix=Seasonal([1.0, 2.0]),
    ...                            num_stages=12)
    >>> seasonal.simulate(5, seed=1).values.shape
    (5, 12, 1)
    """

    def __init__(self, names, *, hidden, initial_output, output_matrix, intercept=0.0, error=None, kind="linear",
                 expose_hidden=False, initial_season=0, num_stages=None):
        cls = "StateSpaceModel"
        self.hidden = _process(_no_seasonal(hidden, "hidden", cls), "StateSpaceModel: hidden")
        self.output_names = check_string_array(_no_seasonal(names, "names", cls))
        m, k = len(self.output_names), self.hidden.dim
        _no_seasonal(kind, "kind", cls)
        if not (isinstance(kind, str) or (isinstance(kind, (list, tuple)) and all(isinstance(k, str) for k in kind))):
            raise TypeError('%s: kind must be "linear", "geometric" or a list with one of them per output, got %r'
                            % (cls, kind))
        kinds = [kind] * m if isinstance(kind, str) else list(kind)
        if len(kinds) != m:
            raise ValueError("%s: kind needs one entry per output (%d), got %d" % (cls, m, len(kinds)))
        self.kind = [check_choice(kd, "kind", ("linear", "geometric")) for kd in kinds]
        geometric = [kd == "geometric" for kd in self.kind]
        self.output_matrix = _per_season(output_matrix, lambda C: _output_matrix(C, m, k))
        self.intercept = _per_season(intercept, lambda c: _vector_parameter(c, m, "intercept", cls, "output"))
        if error is None:
            error = ConstantDist([1.0 if g else 0.0 for g in geometric])

        def check_error(d):
            d = _dist(d, "%s: error" % cls)
            if d.dim != m:
                raise ValueError("%s: error of dimension %d for %d output(s)" % (cls, d.dim, m))
            return d

        _per_season(error, check_error)
        self.error = error
        self.period = _period(cls, [("intercept", intercept), ("output_matrix", output_matrix), ("error", error)])
        self.initial_season = _initial_season(initial_season, self.period, cls)
        self.initial_output = _initial(initial_output, m, cls, "initial_output")
        self._params = [(_in_season(self.intercept, s), _in_season(self.output_matrix, s), _in_season(error, s))
                        for s in range(self.period)]
        self._geometric = geometric
        if num_stages is None:
            num_stages = self.hidden.num_stages
        self._expose_hidden = check_bool(_no_seasonal(expose_hidden, "expose_hidden", cls), "expose_hidden")
        super().__init__(self._state_names(), num_stages=num_stages)

    def _state_names(self):
        """State names: the outputs, preceded by the hidden names when the hidden state is exposed."""
        names = self.hidden.names + list(self.output_names) if self._expose_hidden else list(self.output_names)
        seen = set()
        for name in names:
            if name in seen:
                raise ValueError("StateSpaceModel: duplicate state variable %s" % name)
            seen.add(name)
        return names

    def _create(self, num_stages):
        fixed, dist = _core_initial(self.initial_output)
        return _fast_sddp.StateSpaceModel(
            self.hidden._build(num_stages), self.output_names, [(c, C, e._inner) for c, C, e in self._params],
            self._geometric, self._expose_hidden, self.initial_season, fixed, dist)

    @property
    def expose_hidden(self):
        """Whether the hidden process's state variables are part of the state (``bool``, default
        ``False``). Keeping them hidden gives better lattices unless the decision problem needs
        them; exposing them makes expected values (``avg``) available.

        Assigning a new value changes :attr:`names` and discards the cached core processes.
        """
        return self._expose_hidden

    @expose_hidden.setter
    def expose_hidden(self, value):
        self._expose_hidden = check_bool(value, "expose_hidden")
        self._names = self._state_names()
        self._cache.clear()


class CombinedProcess(MarkovProcess):
    """Independent processes side by side (MarkovProcess.combine): the state is the concatenation of
    the component states. Each component samples with its own random stream derived from the path's
    stream; expected values are available when every component provides them.

    Parameters
    ----------
    processes : sequence of MarkovProcess
        The components; their state variable names must be distinct.

    Attributes
    ----------
    processes : list of MarkovProcess
        The components.

    Raises
    ------
    ValueError
        If no process is given or a state variable name occurs twice.
    TypeError
        If a component is not a :class:`MarkovProcess`.

    See Also
    --------
    MarkovProcess.combine : the usual way to build it.

    Examples
    --------
    >>> from fast_sddp import (CombinedProcess, IndependentProcess, LognormalDist,
    ...                        NormalDist)
    >>> both = CombinedProcess([
    ...     IndependentProcess(
    ...         "demand", distribution=NormalDist(mean=20.0, std=4.0),
    ...         initial_state=20.0),
    ...     IndependentProcess(
    ...         "price", distribution=LognormalDist(log_mean=3.0, log_std=0.1),
    ...         initial_state=20.0)])
    >>> both.names, both.simulate(10, num_stages=5, seed=1).values.shape
    (['demand', 'price'], (10, 5, 2))
    """

    def __init__(self, processes):
        self.processes = [_process(p, "process") for p in processes]
        if not self.processes:
            raise ValueError("CombinedProcess: at least one process is required")
        names = []
        for p in self.processes:
            for name in p.names:
                if name in names:
                    raise ValueError("MarkovProcess: duplicate state variable %s" % name)
                names.append(name)
        # Default number of stages: the shortest fixed length among the components (if any).
        fixed = [p.num_stages for p in self.processes if p.num_stages is not None]
        super().__init__(names, num_stages=min(fixed) if fixed else None)

    def _create(self, num_stages):
        return _fast_sddp.CombinedProcess([p._build(num_stages) for p in self.processes])

    @property
    def is_stagewise_independent(self):
        """``True`` when every component is stagewise independent."""
        return all(p.is_stagewise_independent for p in self.processes)


class IndependentProcess(MarkovProcess):
    """Stagewise independent process: every stage ``t >= 1`` is a new draw of `distribution`.

    The values of the stages ``1, 2, ...`` are independent draws, identically distributed for one
    distribution: the distribution describes the values themselves, not the steps of a recursion.
    For values that depend on the previous stage (a random walk, mean reversion) use an
    :class:`AutoregressiveModel`. With ``distribution=Seasonal([...])`` stage ``t`` draws from the
    distribution of its season (see :class:`Seasonal`). Stage 0 is `initial_state`, or a draw of
    the distribution of season `initial_season` when no initial state is given.

    Parameters
    ----------
    names : str or sequence of str
        Names of the state variables, one per component of the distribution. Model coefficients
        refer to them with ``rand(name)``.
    distribution : ProbabilityDist or Seasonal
        The distribution of every stage, or one distribution per season (dimension ``len(names)``
        each).
    initial_state : float, array_like or ProbabilityDist, optional
        Fixed stage-0 state (a number for every variable, or one value per variable), or the
        distribution of the stage-0 state. Default: a draw of the distribution of season
        `initial_season`.
    initial_season : int, default 0
        The season of stage 0 (see :class:`Seasonal`).
    num_stages : int, optional
        Default number of stages. Usually left out: the optimizer and
        :meth:`Lattice.from_process <fast_sddp.Lattice.from_process>` pass the number of stages
        of the decision problem.

    Attributes
    ----------
    distribution : ProbabilityDist or Seasonal
        The stage distribution, or one per season, as given.
    initial_state : numpy.ndarray, ProbabilityDist or None
        The fixed initial state or the initial distribution (``None``: a draw of the distribution
        of season :attr:`initial_season`).
    period : int
        The number of seasons (1 for a single distribution).
    initial_season : int
        The season of stage 0.

    Raises
    ------
    ValueError
        If a distribution has the wrong dimension or `initial_season` lies outside
        ``[0, period - 1]``.
    TypeError
        If a distribution is not a :class:`~fast_sddp.ProbabilityDist` or a :class:`Seasonal`
        value is given where none is allowed.

    Notes
    -----
    Stagewise independence means that the value functions do not depend on the state of the
    process. A lattice of such a process gives all nodes of a stage the same transition
    probabilities, and the optimizer keeps one value function (cut pool) per stage instead of one
    per node (``share_cuts``, the default). Conditional expectations are the stage means.

    Independence is recognised by class (:attr:`is_stagewise_independent`): an
    :class:`AutoregressiveModel` with zero coefficients draws independent values too, but its
    lattice gets transition rows counted per node, and its stages get one cut pool per node.

    Examples
    --------
    >>> from fast_sddp import IndependentProcess, LognormalDist
    >>> demand = IndependentProcess(
    ...     "D", distribution=LognormalDist(log_mean=3.0, log_std=0.2),
    ...     initial_state=20.0)
    >>> paths = demand.simulate(100, num_stages=12, seed=1)
    >>> paths.values.shape, paths.values[:, 0, 0].tolist() == [20.0] * 100
    ((100, 12, 1), True)

    Two seasons that alternate; stage 0 is in season 0 and, without an initial state, a draw of
    its distribution:

    >>> from fast_sddp import ConstantDist, Seasonal
    >>> p = IndependentProcess(
    ...     "D", distribution=Seasonal([ConstantDist(1.0), ConstantDist(2.0)]))
    >>> p.simulate(1, num_stages=4, seed=1).values[0, :, 0].tolist()
    [1.0, 2.0, 1.0, 2.0]
    """

    def __init__(self, names, *, distribution, initial_state=None, initial_season=0, num_stages=None):
        cls = "IndependentProcess"
        super().__init__(names, num_stages=num_stages)

        def check(d):
            d = _dist(d, "%s: distribution" % cls)
            if d.dim != self.dim:
                raise ValueError("%s: distribution of dimension %d for %d name(s)" % (cls, d.dim, self.dim))
            return d

        _per_season(distribution, check)
        self.distribution = distribution
        self.period = _period(cls, [("distribution", distribution)])
        self.initial_season = _initial_season(initial_season, self.period, cls)
        self.initial_state = _initial(initial_state, self.dim, cls, "initial_state", required=False)

    def _create(self, num_stages):
        dists = [_in_season(self.distribution, s) for s in range(self.period)]
        initial = self.initial_state
        if initial is None:
            initial = dists[self.initial_season]
        fixed, dist = _core_initial(initial)
        return _fast_sddp.IndependentProcess(num_stages, self._names, [d._inner for d in dists], self.initial_season,
                                            fixed, dist)

    @property
    def is_stagewise_independent(self):
        """Always ``True``."""
        return True


class TimeSeriesSample(MarkovProcess):
    """Stored sample paths, an array (sample_size, num_stages, dim). As a process it replays its paths
    round-robin (default) or draws them with replacement (bootstrap).

    Simulations of every process return a :class:`TimeSeriesSample`. A sample of historical data
    serves as a process for :meth:`Lattice.from_process <fast_sddp.Lattice.from_process>` and for
    out-of-sample evaluation with :meth:`Policy.simulate_paths <fast_sddp.Policy.simulate_paths>`.
    The round-robin position persists between uses of the same sample.

    Memory: the constructor copies the given data into a C-contiguous float64 array owned by
    the sample; samples returned by simulations own the array the core wrote. :attr:`values` is
    a read-only view of it (no copy), which :meth:`Policy.simulate_paths
    <fast_sddp.Policy.simulate_paths>` reads in place. :meth:`path` returns a copy. As a process it provides no conditional expectations.

    Parameters
    ----------
    data : array_like
        Paths of shape ``(sample_size, num_stages, dim)``; with a single name, shape
        ``(sample_size, num_stages)`` is accepted.
    names : str or sequence of str
        State variable names.
    bootstrap : bool, default False
        Replay the paths drawn with replacement instead of round-robin (see :attr:`bootstrap`).

    Raises
    ------
    ValueError
        If the data do not have the required shape.

    See Also
    --------
    MarkovProcess.simulate : samples of a process.
    Policy.simulate_paths : evaluate a policy on the stored paths.

    Examples
    --------
    >>> import numpy as np
    >>> from fast_sddp import TimeSeriesSample
    >>> tss = TimeSeriesSample(np.arange(24.0).reshape(3, 4, 2), ["a", "b"])
    >>> tss.sample_size, tss.num_stages, tss.dim
    (3, 4, 2)
    >>> float(tss.df.loc[(1, 2), "b"])
    13.0
    """

    def __init__(self, data, names, *, bootstrap=False):
        data = np.array(data, dtype=np.float64)       # the sample owns a copy of the caller's data
        names = check_string_array(names)
        if data.ndim == 2 and len(names) == 1:
            data = data[:, :, None]
        if data.ndim != 3 or data.shape[2] != len(names) or data.shape[0] < 1 or data.shape[1] < 1:
            raise ValueError("TimeSeriesSample: data must have shape (sample_size, num_stages, %d)" % len(names))
        super().__init__(names, num_stages=data.shape[1])
        self._data = data
        self._bootstrap = check_bool(bootstrap, "bootstrap")
        self._index = None

    @classmethod
    def _adopt(cls, data, names):
        """A sample that takes over data, a new C-contiguous float64 array (sample_size, num_stages, dim)
        nobody else holds (sampled paths), without the copy of the constructor."""
        tss = cls.__new__(cls)
        MarkovProcess.__init__(tss, names, num_stages=data.shape[1])
        tss._data = data
        tss._bootstrap = False
        tss._index = None
        return tss

    def _create(self, num_stages):
        if num_stages > self._data.shape[1]:
            raise ValueError("TimeSeriesSample: %d stages requested, the sample has %d" % (num_stages, self._data.shape[1]))
        proc = _fast_sddp.TimeSeriesSample(np.ascontiguousarray(self._data[:, :num_stages]), self._names)
        proc.set_bootstrap(self._bootstrap)
        return proc

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_2d_array(cls, data, names, *, num_stages, sample_size=None):
        """Sample from a two-dimensional array with one row per (path, stage).

        Parameters
        ----------
        data : array_like
            Array of shape ``(sample_size * num_stages, dim)``, path by path (all stages of path 0
            first); a one-dimensional array is one column.
        names : str or sequence of str
            State variable names.
        num_stages : int
            Stages per path.
        sample_size : int, optional
            Number of paths. Default: the number of rows divided by `num_stages`.

        Returns
        -------
        TimeSeriesSample

        Raises
        ------
        ValueError
            If the number of rows is not a multiple of `num_stages`, or not ``num_stages *
            sample_size`` when `sample_size` is given.

        Examples
        --------
        >>> from fast_sddp import TimeSeriesSample
        >>> s = TimeSeriesSample.from_2d_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "x",
        ...                                    num_stages=3)
        >>> s.sample_size, s.values[:, :, 0].tolist()
        (2, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        """
        v = np.array(data, dtype=np.float64)
        if v.ndim == 1:
            v = v[:, None]
        num_stages = check_int(num_stages, "num_stages", 1)
        if sample_size is None:
            if v.shape[0] % num_stages != 0:
                raise ValueError("from_2d_array: %d rows are not a multiple of num_stages = %d"
                                 % (v.shape[0], num_stages))
            sample_size = v.shape[0] // num_stages
        sample_size = check_int(sample_size, "sample_size", 1)
        if v.shape[0] != num_stages * sample_size:
            raise ValueError("from_2d_array: %d rows, expected num_stages * sample_size = %d"
                             % (v.shape[0], num_stages * sample_size))
        return cls(v.reshape(sample_size, num_stages, v.shape[1]), names)

    @classmethod
    def from_df(cls, df):
        """DataFrame with a (path, stage) MultiIndex, one column per state variable.

        Parameters
        ----------
        df : pandas.DataFrame
            The data; every path must have every stage. The stage level becomes the
            :attr:`index`. The frame is sorted by its index first, so paths and stages are
            taken in sort order: use sortable stage labels (numbers or dates, not month names).
            The columns, in their order, are the state variables.

        Returns
        -------
        TimeSeriesSample

        Raises
        ------
        ValueError
            If a path lacks a stage.

        See Also
        --------
        df : the same layout in the other direction.

        Examples
        --------
        >>> import pandas as pd
        >>> from fast_sddp import TimeSeriesSample
        >>> idx = pd.MultiIndex.from_product([[2023, 2024], [1, 2]],
        ...                                  names=["year", "month"])
        >>> df = pd.DataFrame({"inflow": [10.0, 12.0, 9.0, 14.0]}, index=idx)
        >>> s = TimeSeriesSample.from_df(df)
        >>> s.values[:, :, 0].tolist(), list(s.index)
        ([[10.0, 12.0], [9.0, 14.0]], [1, 2])
        """
        df = df.sort_index()
        paths = df.index.get_level_values(0).unique()
        stages = df.index.get_level_values(1).unique()
        if len(df) != len(paths) * len(stages):
            raise ValueError("TimeSeriesSample.from_df: every path must have every stage")
        tss = cls(df.values.reshape(len(paths), len(stages), df.shape[1]), [str(c) for c in df.columns])
        tss._index = stages
        return tss

    @classmethod
    def from_csv(cls, path):
        """CSV with columns path, stage, <name>, ... (any names for the first two columns).

        Parameters
        ----------
        path : str or os.PathLike
            File name; ``.csv`` is appended when the file does not exist without it.

        Returns
        -------
        TimeSeriesSample
            The stage column becomes :attr:`index` (for example dates); rows are sorted by
            path and stage as in :meth:`from_df`.

        Raises
        ------
        ValueError
            If a path lacks a stage.

        See Also
        --------
        to_csv : the layout.
        from_df : the same from a data frame.

        Examples
        --------
        Historical data as one path per year, for an out-of-sample test with
        :meth:`Policy.simulate_paths <fast_sddp.Policy.simulate_paths>`:

        >>> import os, tempfile
        >>> from fast_sddp import TimeSeriesSample
        >>> with tempfile.TemporaryDirectory() as d:
        ...     path = os.path.join(d, "history.csv")
        ...     with open(path, "w") as f:
        ...         for line in ("year,month,inflow", "2023,1,10", "2023,2,12",
        ...                      "2024,1,9", "2024,2,14"):
        ...             print(line, file=f)
        ...     history = TimeSeriesSample.from_csv(path)
        >>> history.values[:, :, 0].tolist(), list(history.index)
        ([[10.0, 12.0], [9.0, 14.0]], [1, 2])
        """
        import pandas as pd
        path = os.fspath(path)
        if not os.path.exists(path) and os.path.exists(path + ".csv"):
            path += ".csv"
        df = pd.read_csv(path)
        df = df.set_index(list(df.columns[:2]))
        df.index.names = ["path", "stage"]
        return cls.from_df(df)

    # ------------------------------------------------------------------ data access
    @property
    def sample_size(self):
        """Number of stored paths, an ``int`` (the first dimension of :attr:`values`)."""
        return self._data.shape[0]

    @property
    def values(self):
        """The paths, a read-only ``numpy.ndarray`` view ``(sample_size, num_stages, dim)`` of the
        sample's data (no copy; use ``.copy()`` for a modifiable array).

        float64, C-contiguous, state variables in the order of :attr:`names`; this is the
        layout :meth:`Policy.simulate_paths <fast_sddp.Policy.simulate_paths>` reads without a
        copy. Writing to it raises :class:`ValueError`.
        """
        v = self._data.view()
        v.flags.writeable = False
        return v

    @property
    def index(self):
        """Stage labels used by :attr:`df` and the plots (default ``RangeIndex(num_stages)``).

        Assign any sequence of ``num_stages`` labels, or use :meth:`set_date_range`.
        """
        import pandas as pd
        return self._index if self._index is not None else pd.RangeIndex(self.num_stages)

    @index.setter
    def index(self, index):
        if len(index) != self.num_stages:
            raise ValueError("index must have %d entries" % self.num_stages)
        self._index = index

    def set_date_range(self, start, *, freq, **kwargs):
        """Label the stages with dates.

        Parameters
        ----------
        start : str or datetime.datetime
            Date of stage 0.
        freq : str
            pandas frequency string (for example ``"MS"`` for month starts).
        **kwargs
            Further arguments of :func:`pandas.date_range`.

        Examples
        --------
        >>> import numpy as np
        >>> from fast_sddp import TimeSeriesSample
        >>> s = TimeSeriesSample(np.ones((2, 3)), "inflow")
        >>> s.set_date_range("2025-01-01", freq="MS")
        >>> [str(d.date()) for d in s.index]
        ['2025-01-01', '2025-02-01', '2025-03-01']
        """
        import pandas as pd
        self._index = pd.date_range(start=start, periods=self.num_stages, freq=freq, **kwargs)

    @property
    def df(self):
        """DataFrame with a (path, stage) MultiIndex and one column per state variable.

        Built on every access from the sample's array (pandas may share the memory instead of
        copying it, so do not modify the frame in place). The stage level holds the labels of
        :attr:`index`. pandas is imported on first use.
        """
        import pandas as pd
        idx = pd.MultiIndex.from_product([range(self.sample_size), self.index], names=["path", "stage"])
        return pd.DataFrame(self._data.reshape(-1, self.dim), index=idx, columns=self._names)

    def to_polars(self):
        """The paths as a ``polars.DataFrame`` (requires the optional package polars).

        Returns
        -------
        polars.DataFrame
            One row per path and stage: ``path``, ``stage`` (the labels of :attr:`index` when
            set, otherwise the stage numbers) and one float column per state variable.
            ``path`` and the stage numbers are Int32, the values Float64 (copied).

        Raises
        ------
        ImportError
            If polars is not installed.

        Examples
        --------
        >>> import numpy as np
        >>> from fast_sddp import TimeSeriesSample
        >>> tss = TimeSeriesSample(np.arange(12.0).reshape(2, 3, 2), ["a", "b"])
        >>> frame = tss.to_polars()
        >>> frame.columns, frame.height
        (['path', 'stage', 'a', 'b'], 6)
        """
        import polars as pl
        N, T = self._data.shape[:2]
        path = pl.Series("path", np.repeat(np.arange(N, dtype=np.int32), T))
        if self._index is None:
            stage = pl.Series("stage", np.tile(np.arange(T, dtype=np.int32), N))
        else:
            stage = pl.Series("stage", list(self._index)).gather(np.tile(np.arange(T, dtype=np.int64), N))
        flat = self._data.reshape(N * T, -1)
        return pl.DataFrame([path, stage] + [pl.Series(n, np.ascontiguousarray(flat[:, k]))
                                               for k, n in enumerate(self._names)])

    def path(self, i):
        """One stored path.

        Parameters
        ----------
        i : int
            Path index.

        Returns
        -------
        numpy.ndarray
            Values of shape ``(num_stages, dim)`` (a copy).

        Examples
        --------
        >>> import numpy as np
        >>> from fast_sddp import TimeSeriesSample
        >>> s = TimeSeriesSample(np.arange(12.0).reshape(2, 3, 2), ["a", "b"])
        >>> s.path(1)[:, s.names.index("b")].tolist()          # variable b along path 1
        [7.0, 9.0, 11.0]
        """
        return self._data[i].copy()

    @property
    def bootstrap(self):
        """Whether the sample replays its paths drawn with replacement (``True``) or round-robin
        (``False``, default); assignable.

        Affects the sample's use as a process (lattice construction, ``forward_on_process``,
        :meth:`Policy.simulate <fast_sddp.Policy.simulate>`), not :meth:`Policy.simulate_paths
        <fast_sddp.Policy.simulate_paths>`, which evaluates every path once.

        Examples
        --------
        >>> import numpy as np
        >>> from fast_sddp import TimeSeriesSample
        >>> history = TimeSeriesSample(np.arange(12.0).reshape(4, 3), "inflow")
        >>> history.bootstrap = True
        >>> history.simulate(10, seed=1).sample_size
        10
        """
        return self._bootstrap

    @bootstrap.setter
    def bootstrap(self, value):
        self._bootstrap = check_bool(value, "bootstrap")
        self._cache.clear()

    def to_csv(self, path):
        """Writes columns path, stage, <names>.

        One row per path and stage, readable by :meth:`from_csv` (the stage column holds the
        labels of :attr:`index`).

        Parameters
        ----------
        path : str or os.PathLike
            File name (used as given).

        See Also
        --------
        from_csv : the inverse.
        """
        df = self.df.reset_index()
        df.to_csv(os.fspath(path), index=False)

    def plot(self, name, *, kind="fanchart", cumsum=False, ax=None, figsize=None, showmeans=True, alpha=None,
             cmap="Blues", color=None, num_quantiles=19, means_color=None, means_linestyle="solid", **kwargs):
        """Plot one state variable over the stages (requires matplotlib).

        Parameters
        ----------
        name : str
            State variable name.
        kind, cumsum, ax, figsize, showmeans, alpha, cmap, color, num_quantiles : optional
            Plot options, as for :meth:`Simulation.plot_stage_objective
            <fast_sddp.Simulation.plot_stage_objective>` (``kind`` is ``"fanchart"``,
            ``"spaghetti"`` or ``"boxplot"``); see also :mod:`fast_sddp.plotting`.
        means_color, means_linestyle : str, optional
            Style of the mean line.
        **kwargs
            Further arguments of the matplotlib function that draws the plot.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.

        Examples
        --------
        Not executed here (needs matplotlib)::

            paths = process.simulate(1000, num_stages=24, seed=1)
            paths.set_date_range("2025-01-01", freq="MS")
            paths.plot("inflow", kind="fanchart")
        """
        from .plotting import _plot
        return _plot(self.index, self._data[:, :, self._names.index(name)], kind=kind, cumsum=cumsum, ax=ax,
                     figsize=figsize, showmeans=showmeans, alpha=alpha, cmap=cmap, color=color,
                     num_quantiles=num_quantiles, means_color=means_color, means_linestyle=means_linestyle,
                     ylabel=name, **kwargs)
