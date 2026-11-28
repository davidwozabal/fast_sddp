"""fast_sddp: stochastic dual dynamic programming on scenario lattices.

The package has three layers, all re-exported here so that ``from fast_sddp import *`` gives the
complete modeling vocabulary:

* modeling (:mod:`fast_sddp.model`): :class:`DecisionProblem`, decision variables, expressions,
  constraints and random coefficients (:func:`rand`, :func:`avg`, :func:`exp`);
* uncertainty (:mod:`fast_sddp.distribution`, :mod:`fast_sddp.process`, :mod:`fast_sddp.lattice`):
  probability distributions, Markov processes and the scenario lattices built from them;
* optimization (:mod:`fast_sddp.optimizer`): :class:`DynamicOptimizer` (SDDP on a lattice), the
  trained :class:`Policy`, its :class:`Solution` objects and :class:`Simulation` results, and
  the benchmarks :class:`Averager` (expected-value problem, rolling-horizon
  :class:`LookaheadPolicy`) and :class:`Clairvoyant` (perfect-foresight bound).

The numerical work (lattice construction, stage LPs, SDDP iterations, simulations) runs in the
compiled extension module ``fast_sddp._fast_sddp``. Its log messages are forwarded to the standard
:mod:`logging` logger named ``"fast_sddp"``. The extension releases the GIL during long
computations and hands results to numpy without copying them; pandas, polars and matplotlib are
imported only by the methods that need them.

The workflow from data to an evaluated policy:

1. a process for the random data, given (:class:`AutoregressiveModel`,
   :class:`IndependentProcess`, ...) or fitted to data;
2. a lattice of it (:meth:`Lattice.from_process`), or let the optimizer build one;
3. the decision problem (:class:`DecisionProblem`) whose random coefficients name the state
   variables of the process;
4. training (:meth:`DynamicOptimizer.solve`);
5. evaluation of :attr:`DynamicOptimizer.policy`: in sample on the lattice, out of sample on the
   process (:meth:`Policy.simulate`) or on historical paths (:meth:`Policy.simulate_paths`);
6. benchmarks that bracket the optimum (:class:`Averager`, :class:`Clairvoyant`).

Examples
--------
An inventory problem with an autoregressive demand, ``D_t = 10 + 0.5 D_{t-1} + e_t``:

>>> from fast_sddp import (AutoregressiveModel, DecisionProblem,
...                        DynamicOptimizer, Lattice, NormalDist, rand)
>>> demand = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=0.5,
...                              intercept=10.0, error=NormalDist(std=3.0))
>>> lattice = Lattice.from_process(demand, num_stages=4, nodes_per_stage=10,
...                                placement_sample_size=5000,
...                                transition_sample_size=5000, seed=1)
>>> m = DecisionProblem("inventory")
>>> stock = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
>>> for t in range(1, 4):
...     I = m.add_variable(t, "I", lb=0, ub=100)
...     buy = m.add_variable(t, "b", lb=0, obj=-0.9)
...     sell = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("D"))
...     balance = I == stock + buy - sell
...     limit = sell <= stock
...     stock = I
>>> opt = DynamicOptimizer(m, demand, lattice=lattice, seed=1,
...                        max_iterations=30)
>>> opt.solve() in ("BOUNDS_CONVERGED", "ITERATION_LIMIT")
True
>>> out_of_sample = opt.policy.simulate(1000, process=demand, seed=2)
>>> out_of_sample.total_objective.shape
(1000,)
"""
import logging as _logging

from . import _fast_sddp
from .distribution import *  # noqa: F401,F403
from .process import *  # noqa: F401,F403
from .lattice import *  # noqa: F401,F403
from .model import *  # noqa: F401,F403
from .optimizer import *  # noqa: F401,F403
from .distribution import __all__ as _d
from .process import __all__ as _p
from .lattice import __all__ as _l
from .model import __all__ as _m
from .optimizer import __all__ as _o

__version__ = "0.1.0"

# A library must not configure logging; the NullHandler suppresses "no handler" warnings until the
# application configures the "fast_sddp" logger (or the root logger).
_logging.getLogger("fast_sddp").addHandler(_logging.NullHandler())


def set_log_level(level):
    """Set the verbosity of the compiled core.

    The core writes its messages (one line per lattice construction phase, the SDDP summary rows
    that ``log_interval`` selects, warnings about numerical trouble) to the Python logger
    ``"fast_sddp"``; this function decides which messages the core produces at all. Which of
    them are shown is then decided by the configuration of the :mod:`logging` module.

    Parameters
    ----------
    level : int
        ``0``: warnings only; ``1``: warnings and information (default); ``2``: also debug
        messages.

    Raises
    ------
    TypeError, ValueError
        If `level` is not convertible to an integer.

    See Also
    --------
    logging.basicConfig : configure what is shown.

    Examples
    --------
    Show the core's information messages, then only its warnings; the last lines restore the
    configuration (the logging module's configuration is global to the process):

    >>> import logging
    >>> import fast_sddp
    >>> root = logging.getLogger()
    >>> saved = root.level, list(root.handlers)
    >>> logging.basicConfig(level=logging.INFO)   # show information messages
    >>> # the core writes warnings only from now on
    >>> fast_sddp.set_log_level(0)
    >>> fast_sddp.set_log_level(1)                 # back to the default
    >>> root.setLevel(saved[0])
    >>> for handler in root.handlers[len(saved[1]):]:
    ...     root.removeHandler(handler)
    """
    _fast_sddp.set_log_level(int(level))


__all__ = sorted(set(_d + _p + _l + _m + _o)) + ["set_log_level"]
