"""Optimizers, policies, solutions and simulations.

``DynamicOptimizer(problem, process, **options)`` runs SDDP on a scenario lattice: the process
itself when it is a :class:`~fast_sddp.Lattice`, otherwise a lattice built from the process (or
given as ``lattice=``). ``solve()`` iterates until a stopping rule fires. ``policy`` evaluates the
trained value functions at arbitrary states and simulates them.

``Averager(problem, process)`` and ``Clairvoyant(problem, process)`` compute the benchmarks that
bracket the optimum without value functions: the expected-value problem and the rolling-horizon
lookahead policy, and the clairvoyant (perfect-foresight) solutions.

Sense convention: every number this module reports (bounds, objectives, value functions, duals,
shadow prices) is in the sense of the decision problem, i.e. rewards for a maximization problem
and costs for a minimization problem. The SDDP bound (``optimistic_bound``) is then an upper bound
(maximization) or a lower bound (minimization) of the optimal value on the lattice.

Objects of this module:

* :class:`DynamicOptimizer`: training (``solve``, ``iterate``), progress (``summary``), value
  functions (``get_value_function``, ``export_value_function``, ``import_value_function``,
  ``save_value_function``, ``load_value_function``);
* :class:`Policy`: the trained policy, solved stage by stage (``get_solution``) or simulated
  (``simulate`` on the lattice or a process, ``simulate_paths`` on given paths);
* :class:`Averager`: the expected-value problem (``solve``) and the rolling-horizon
  :class:`LookaheadPolicy` (``policy``), with the interface of :class:`Policy`;
* :class:`Clairvoyant`: the perfect-foresight solutions of sampled or given paths (``simulate``,
  ``simulate_paths``);
* :class:`Solution`: one stage solution (decisions, duals, shadow prices, resources, stage
  objective);
* :class:`Simulation`: many paths as zero-copy arrays, a pandas or polars frame, and plots;
* :class:`ValueFunction`: the cuts of one lattice node.
"""
import json
import logging
import math
import os
import tempfile
import threading
import warnings
from collections import OrderedDict

import numpy as np

from . import _fast_sddp
from ._util import check_bool, check_choice, check_float, check_int, num_threads_value, seed_value
from .lattice import Lattice, Node
from .model import DecisionProblem
from .process import MarkovProcess, State, TimeSeriesSample, state_vector

__all__ = ["DynamicOptimizer", "Averager", "Clairvoyant", "Policy", "LookaheadPolicy", "Solution", "Simulation",
           "ValueFunction"]

_log = logging.getLogger("fast_sddp")

# Final statuses of a training run (a summary row of a running training has "UNFINISHED").
_TERMINAL = ("BOUNDS_CONVERGED", "TIME_LIMIT", "ITERATION_LIMIT", "INTERRUPTED")

# Option values (lower case; input is accepted in any case).
_CUT_SELECTIONS = ("level1", "dominance", "activity", "off")
_RISK_MEASURES = ("expectation", "nested_cvar", "worst_case")
_FORWARD_PASSES = ("single_path", "all_nodes")
_REPLAY_SELECTIONS = ("cyclic", "random", "recent", "best", "worst")
_CONTROL_VARIATE_CUTS = ("last", "all", "level1")

# lp_options keys -> (attribute of the core options, type)
_LP_OPTIONS = {"initial_cut_rows": ("lp_initial_cut_rows", int), "scaling": ("lp_scaling", bool),
               "primal_tolerance": ("lp_primal_tolerance", float), "dual_tolerance": ("lp_dual_tolerance", float),
               "perturbation": ("lp_perturbation", int), "steepest_edge": ("lp_steepest_edge", bool),
               "scale_cut_rows": ("lp_scale_cut_rows", bool),
               "coefficient_rounding": ("lp_coefficient_rounding", float),
               "artificial_bounds": ("lp_artificial_bounds", bool), "log_level": ("lp_log_level", int),
               "max_simplex_iterations": ("lp_max_simplex_iterations", int)}

# Summary columns after the index "iteration", in the order of the core's rows.
_SUMMARY_COLUMNS = ("optimistic_bound", "policy_value", "std_error", "sample_size", "variance_ratio", "seconds",
                    "num_cuts", "num_archived", "num_solves", "num_replay_solves", "primal_delta", "dual_delta",
                    "fresh_test", "test_value", "test_std_error", "test_sample_size", "test_variance_ratio", "status")
# Columns of convergence_tests after the index "iteration" (keys of the core's test dicts), with their dtypes.
_TEST_COLUMNS = (("trigger", object), ("number", "int64"), ("optimistic_bound", "float64"), ("sample_size", "int64"),
                 ("mean", "float64"), ("std_dev", "float64"), ("level", "float64"), ("half_width", "float64"),
                 ("certified_gap", "float64"), ("variance_ratio", "float64"), ("passed", bool))


def _set_lp_options(core_options, lp_options, allowed, what):
    """Writes the lp_options dict into the core options (values converted with the key's type);
    keys outside allowed give a warning and are ignored."""
    for k, v in dict(lp_options or {}).items():
        if k not in allowed:
            warnings.warn("lp_options: '%s' is not an option of %s and is ignored" % (k, what))
            continue
        attr, typ = allowed[k]
        setattr(core_options, attr, typ(v))


def _run_interruptible(target, on_interrupt, reraise=False):
    """Runs target() in a worker thread; Ctrl-C in the caller calls on_interrupt() and waits for the
    worker. With reraise, KeyboardInterrupt is then raised in the caller (the worker's result or
    error is discarded); otherwise the worker's result is returned (or its error raised).

    The call returns only after the worker has ended, also when Ctrl-C is pressed again while it
    finishes (each further Ctrl-C calls on_interrupt() again): the caller may hold the optimizer's
    lock, which must not be released while the core still runs.

    The end of the worker is an event that the worker sets itself, not Thread.is_alive(): up to
    Python 3.12, a KeyboardInterrupt that interrupts Thread.join() marks the running thread as
    stopped, after which is_alive() returns False although the worker still runs. The whole wait
    is inside the try, so that a Ctrl-C noticed between two waits is handled like one inside them."""
    result = {}
    done = threading.Event()

    def work():
        try:
            result["value"] = target()
        except BaseException as e:   # re-raised on the caller's thread
            result["error"] = e
        finally:
            done.set()

    threading.Thread(target=work, daemon=True).start()
    interrupted = False
    while True:
        try:
            while not done.wait(0.1):
                pass
            break
        except KeyboardInterrupt:
            interrupted = True
            on_interrupt()
    if interrupted and reraise:
        raise KeyboardInterrupt
    if "error" in result:
        raise result["error"]
    return result.get("value")


class DynamicOptimizer:
    """SDDP on a scenario lattice.

    Stochastic dual dynamic programming for a multi-stage :class:`~fast_sddp.DecisionProblem` whose
    random coefficients follow a Markov process discretized by a :class:`~fast_sddp.Lattice`. Every
    lattice node of stages ``0 .. T-2`` carries a piecewise-linear approximation (a set of
    *cuts*) of the expected future objective as a function of the resources (state variables)
    leaving the stage.

    An iteration samples a forward path, solves the stage problems along it to obtain trial
    points (the forward pass), and then adds one cut per node at the trial point of its stage, in
    a backward pass over all nodes of every stage.

    The objective of the stage-0 problem under the current cuts (``optimistic_bound``) is a bound
    on the optimal value: an upper bound for maximization, a lower bound for minimization. The
    objective of the forward paths (``policy_value``) estimates the value of the current policy.

    The typical workflow is: build the problem, build (or let the optimizer build) a lattice,
    construct the optimizer, call :meth:`solve`, and evaluate :attr:`policy` with
    :meth:`Policy.simulate` (in sample, on the lattice), ``Policy.simulate(process=...)``
    (out of sample, on the continuous process) or :meth:`Policy.simulate_paths` (on given paths,
    for example historical data).

    The constructor compiles one LP template per stage and checks all options; it does not
    iterate. Every argument after `process` is optional and keyword-only; an unknown keyword
    raises :class:`TypeError`. Option values such as ``"level1"`` are accepted in any case and
    reported in lower case.

    **Process and lattice.** The optimizer trains on a lattice:

    1. Given a :class:`~fast_sddp.Lattice` as `process`, it trains on that lattice and has no
       process attached (:attr:`process` is ``None``).
    2. Given any other process, it attaches the process (:attr:`process`) and trains on
       `lattice`, or on a lattice it builds from the process.

    The attached process provides the forward paths of `forward_on_process` and the expectations
    of ``avg()`` coefficients at states that are not lattice nodes (simulations on the process,
    :meth:`Policy.get_solution` at arbitrary values). Without it such solves raise
    :class:`RuntimeError`.

    **Sense convention.** Every number the optimizer reports (bounds, objectives, value
    functions, duals, shadow prices) is in the sense of the decision problem: rewards for a
    maximization problem (:attr:`DecisionProblem.maximize` ``True``, the default) and costs for a
    minimization problem.

    Parameters
    ----------
    problem : DecisionProblem
        The problem. Its random coefficients refer to the state variables of the process by name;
        it needs at least one variable.
    process : MarkovProcess or Lattice
        The uncertainty model (see "Process and lattice" above). A :class:`~fast_sddp.Lattice` is
        trained on as it is.

        Any other process is attached. The optimizer trains on `lattice`, or without it on
        ``Lattice.from_process(process, num_stages=T, nodes_per_stage=nodes_per_stage, seed=seed,
        num_threads=num_threads)`` with the default sample sizes (100000 paths per phase). This
        can take seconds to minutes for many nodes.

        The lattice must have at least the ``T`` stages of the problem. A longer lattice is used
        for its first ``T`` stages.
    lattice : Lattice, optional
        The lattice to train on when `process` is not a lattice, for example one built from the
        process with other sample sizes or loaded with :meth:`Lattice.load`. Its state variable
        names must be those of `process`, in the same order. Not allowed when `process` is a
        lattice.
    nodes_per_stage : int or list of int, optional
        Nodes per stage of the lattice that the optimizer builds from `process` (default 100; see
        :meth:`Lattice.from_process`). Not allowed with `lattice` or when `process` is a lattice.
    seed : int, optional
        Seed (``>= 0``) of all random draws (forward paths, convergence checks and, when the
        optimizer builds the lattice, its construction). Without it every optimizer draws a
        random seed once, at construction; :attr:`options` reports the given seed (``None`` when
        none was given).
    num_threads : int, optional
        Threads (``>= 1``) for the backward pass, the all-nodes forward pass, the test paths of
        the convergence check and the lattice construction (default: all cores). With the default
        `per_node_basis`, results do not depend on it. Simulations take their own
        ``num_threads``.
    bound_test : bool, default True
        Whether the stopping rules include the convergence check (``BOUNDS_CONVERGED``, see
        Notes). ``False`` trains without it: no test paths are simulated during training, and a
        run then stops at `max_iterations` or the time limit.
    gap_tolerance : float, default 0.05
        Relative tolerance ``eps >= 0`` of the convergence check: a test passes, and the run
        stops, when the one-sided confidence bound of the policy value at the level of the test
        (`confidence_level`, `bound_test_spending`) lies within ``eps * |v|`` of the bound ``v``
        (see Notes).
    confidence_level : float, default 0.95
        Level ``gamma`` in ``[0.5, 1]`` of the convergence check, in the normal approximation.
        Each test computes a one-sided confidence bound of the policy value: a lower bound of the
        expected objective of a maximization, an upper bound of the expected cost of a
        minimization.

        1. With `bound_test_spending` (the default with the control variate), test ``j``
           computes it at the level ``1 - (1 - gamma) / (j (j + 1))``, so that ``gamma`` holds
           for the run: it stops at a policy whose gap exceeds the tolerance with a probability
           of at most ``1 - gamma``.
        2. Without (the default of the classic check), every test computes it at the level
           ``gamma``, and the fixed test paths keep the error of a run close to that of one test.

        The screen uses ``gamma`` (see Notes).
    min_iterations : int, default 5
        No convergence check before this many iterations (``>= 0``); a value above
        `max_iterations` counts as `max_iterations`.
    max_iterations : int, optional
        Stop with status ``ITERATION_LIMIT`` after this many iterations (default: no limit). A
        hard cap for :meth:`solve`: a :meth:`solve` after ``ITERATION_LIMIT`` runs no further
        iteration (:meth:`iterate` runs the iterations it is given).
    time_limit : float, optional
        Stop with status ``TIME_LIMIT`` once the cumulative training time (passes, bound solves
        and convergence checks) exceeds this many seconds; checked after every iteration, so a
        run can exceed the limit by the duration of one iteration and its check (default: no
        limit).
    window_size : int, default 20
        Number ``w >= 1`` of recent iterations whose forward objectives form the policy estimate
        of a summary row (``policy_value``, ``std_error``) and the window that the convergence
        check screens, and the waiting period after a test.

        The screen runs after every iteration from ``max(w, min_iterations)`` on. A passed screen
        triggers a test on the test paths unless the last test ran fewer than ``w`` iterations
        ago, so the tests are at least ``w`` iterations apart, and `bound_test_spacing` can space
        them further (see Notes).

        A larger ``w`` makes the screen less noisy and the tests fewer, but no test can run before
        iteration ``w``: 20 suits runs of tens to a few hundred iterations, 100 runs of thousands.
    bound_test_initial_sample_size : int, default 1000
        Number (``>= 1``) of test paths of the first batch of a test; every further batch
        doubles the sample.
    bound_test_precision : float, default 0.25
        Factor ``r >= 0`` of the precision of a test: its sample grows until the half-width of
        the confidence bound is at most ``r * gap_tolerance * |v|``, relative to the bound ``v``.

        With the default, a quarter of the tolerance, a policy whose gap is half the tolerance
        passes a test that reaches this precision with a probability of at least the level of the
        test (see Notes).
    bound_test_fail_level : float, default 0.999
        Level in ``[0.5, 1]`` of the one-sided bound with which a test fails at once, before
        its sample is precise enough: when the end of the interval at this level that is better
        for the policy misses the target.

        Every test simulates the same test paths, so an early failure that their first paths
        caused by chance would repeat in every later test, and the run could not stop. A level
        above `confidence_level` makes this rare (see Notes): with 0.999 a test fails at once only
        when the target lies more than 3.09 standard errors beyond the mean.

        Setting it to `confidence_level` without `bound_test_spending` fails at once at the level
        of the pass.
    bound_test_max_sample_size : int, default 100000
        Maximum number (``>= 1``) of test paths per test; the last batch is cut to reach it
        exactly. A test with this many paths decides, also when it is not as precise as
        `bound_test_precision` asks.
    bound_test_schedule : int, default 50
        First iteration ``s_1`` of the scheduled tests that run in addition to the screen
        (``>= 0``; ``0``: no schedule). From iteration ``s_j`` on (``s_(j+1) = 2 s_j``, so 50,
        100, 200, ...) a test is due until any test runs; it runs at the next iteration at which
        a check can run, also when the screen fails (see Notes).
    bound_test_spending : bool, optional
        Whether the convergence check spends its error probability ``1 - confidence_level`` over
        the tests of a run: test ``j = 1, 2, ...`` computes its confidence bound at the level
        ``1 - (1 - confidence_level) / (j (j + 1))``. At the default level these are 97.5 %,
        99.17 % and 99.58 % for the first three tests (quantiles 1.960, 2.394 and 2.638) and
        99.95 % for the tenth (3.317).

        The probabilities ``(1 - confidence_level) / (j (j + 1))`` sum to
        ``1 - confidence_level``, so a run stops at a policy whose gap exceeds the tolerance with
        a probability of at most ``1 - confidence_level``, however many tests it runs and however
        their errors depend on each other (see Notes).

        The later tests need more test paths (their number grows with the square of the
        quantile), which `bound_test_spacing` keeps moderate.

        ``False``: every test at `confidence_level`. Default: ``True`` exactly when the check
        uses the control variate (`control_variate` on lattice paths), whose tests err largely
        independently, and ``False`` for the classic check, whose tests on the fixed test paths
        err together (see Notes). :attr:`options` shows the value in effect.
    bound_test_spacing : float, default 0.1
        Relative spacing ``g >= 0`` (finite) of the tests: after a test at iteration ``l`` the
        next one runs at the earliest at iteration ``(1 + g) l``, rounded up, in addition to the
        waiting period of `window_size` iterations.

        The number of tests then grows with the logarithm of the iterations: with the default
        0.1, a run tests at most 25 times between iterations 1,000 and 10,000
        (``1.1**24 < 10 < 1.1**25``). ``0``: no relative spacing.
    control_variate : bool, optional
        Which convergence check runs (see Notes):

        1. ``True``: the check on the *adjusted* objectives, the objective of a lattice path
           minus a control with expectation zero that removes most of the noise of the
           transitions, built from the tangents of the stage values that the backward pass
           computes anyway (no extra LP solves).

           The adjusted objectives estimate the same policy value, usually with a much smaller
           variance, so a small gap is certified with fewer test paths and earlier.
        2. ``False``: the classic check, the criterion of Shapiro (2011), on the objectives of
           the paths.

        The training is the same with both checks. Default: ``True`` when a convergence check can
        run on lattice paths (`bound_test`, risk neutral,
        ``max(window_size, min_iterations) < max_iterations``, not `forward_on_process`),
        ``False`` otherwise, so that runs without a check do not keep the tangent store.
        :attr:`options` shows the value in effect.
    control_variate_cuts : {"last", "all", "level1"}, default "last"
        The tangents every node stores for `control_variate`:

        1. ``"last"``: those of the last `control_variate_size` iterations (bounded memory and
           cost).
        2. ``"all"``: every tangent. These give the most accurate surrogates as long as no cuts
           are removed. Memory grows with the iterations.
        3. ``"level1"``: the Level 1 dominance rule. The node keeps the incoming states of its
           own trial solves (with ``forward_pass="single_path"`` the trial states of its stage)
           and, at each, the tightest tangent. A tangent that is the tightest at no stored state
           is removed for good.

        ``"level1"`` keeps a subset of the tangents of ``"all"``. At the stored states both give
        the same surrogate while no cuts are removed (``cut_selection="off"``), and under cut
        selection the surrogate of ``"level1"`` can be looser there. Ignored without
        `control_variate`.
    control_variate_size : int, default 20
        Tangents per node (``>= 1``) of ``control_variate_cuts="last"``; ignored otherwise.
    log_interval : int, default 5
        The progress log (logger ``"fast_sddp"``, see :func:`~fast_sddp.set_log_level`) shows
        every `log_interval`-th summary row (``>= 1``), the rows at which a test ran (with a line
        that names its trigger, screen or schedule, its sample size, half-width, certified gap and
        outcome) and the final row; :attr:`summary` has a row for every iteration.
    cut_selection : {"level1", "dominance", "activity", "off"}, default "level1"
        Rule that keeps the stage LPs small by removing cuts. See Notes for the trade-offs.
    max_archived_cuts : int, default 0
        Cuts kept per node in the archive of ``"level1"`` and ``"activity"``: archived cuts are
        out of the LP but can be re-activated. ``0`` frees cuts as soon as they leave the LP,
        ``-1`` keeps all; beyond the limit the cut archived earliest is freed. Ignored by the
        other rules.
    activity_window : int, default 50
        ``"activity"``: number of iterations (``>= 1``) without a binding solve of the node after
        which a cut leaves the LP.
    cut_rejection_threshold : float, default 1e-9
        A new cut is added only if it improves the node's value function at its trial point (raises
        it for a minimization, lowers it for a maximization) by more than this fraction of the size
        of the cut's terms there, ``|intercept| + sum_j |slope_j x_j|`` (``>= 0``; relative, so it
        means the same for objectives of any magnitude; 0 adds every improving cut).
    cut_impact_tolerance : float, default 1e-9
        Cut cleaning: a cut coefficient whose largest effect over the resource's bounds is below
        ``cut_impact_tolerance * max(1, |value at the trial point|)`` is set to zero and the
        intercept moved so that the cut stays valid (lowered for a minimization, raised for a
        maximization). ``0`` disables the rule.
    cut_coef_tolerance : float, default 1e-9
        Cut cleaning: a coefficient below ``cut_coef_tolerance * max(1, largest coefficient)`` is
        dropped in the same way (protects the LP numerics). ``0`` disables the rule.
    replay_interval : int, default 0
        Experience replay (see Notes): every iteration whose number ``1, 2, ...`` is a multiple of
        `replay_interval` (``>= 0``) is a *replay iteration*, whose backward pass also refreshes
        the cuts at a batch of trial points of earlier iterations in every stage. ``0`` switches
        replay off; then the training is exactly the ordinary one.
    replay_batch_size : int or None, default 20
        Trial points per stage in the batch of a replay iteration (``>= 1``). ``None`` replays
        all stored trial points of the stage (the full batch).

        A replay costs ``batch x (nodes per stage) x (stages - 1)`` extra LP solves. A fixed
        batch bounds the cost of a replay iteration. The full batch grows with the stored points,
        per iteration and stage one with ``"single_path"`` and up to one per node with
        ``"all_nodes"``.

        With one point per iteration, ``N`` iterations with ``replay_interval=Z`` cost about
        ``N / (2 Z)`` times the solves of the ordinary training on top of it, with ``m`` points
        up to ``m`` times as much (see Notes).
    replay_selection : {"cyclic", "random", "recent", "best", "worst"}, default "cyclic"
        How the batch of a stage is chosen among its stored trial points (details in Notes):

        1. ``"cyclic"``: in insertion order, oldest first, continuing where the previous replay
           stopped (every point is replayed in turn).
        2. ``"random"``: uniformly without replacement (reproducible with `seed`).
        3. ``"recent"``: the most recent points.
        4. ``"best"`` and ``"worst"``: the points whose most recent cut is closest to and
           farthest below the current value function. They need ``cut_selection="level1"``.
    risk_measure : {"expectation", "nested_cvar", "worst_case"}, default "expectation"
        Risk measure applied in every stage transition (nested); see Notes.
    cvar_alpha : float, optional
        ``"nested_cvar"`` (required there): tail probability ``alpha`` in ``(0, 1]``. Ignored by
        the other risk measures.
    cvar_lambda : float, optional
        ``"nested_cvar"`` (required there): weight ``lambda`` in ``[0, 1]`` of the CVaR;
        ``lambda = 0`` is the expectation, ``lambda = 1`` the pure CVaR.
    discount_factor : float, default 1.0
        Discount factor ``gamma`` in ``[0, 1]``: the objective of stage ``t`` is its stage
        objective plus ``gamma`` times the value function, so the bound and ``policy_value`` are
        discounted sums ``sum_t gamma**t r_t``. Value functions, shadow prices and simulated
        stage objectives are reported undiscounted.
    forward_pass : {"single_path", "all_nodes"}, default "single_path"
        How an iteration chooses its trial points:

        * ``"single_path"``: one forward path; its trial points serve every node of a stage.
        * ``"all_nodes"``: no sampled paths. Every node of the lattice is solved in every
          iteration, stage by stage (the nodes of a stage in parallel). A stage-0 node starts
          from the initial resources. A node of stage ``t >= 1`` starts from the resources
          leaving one of its predecessors, drawn with the posterior probability
          ``P(m | i) = p(m) P(m -> i) / p(i)``.

          Every node thus has a trial point of its own, a state the policy reaches at that node,
          and gets its cut there in the backward pass. The children's cuts it merges were
          computed at the children's own incoming states, so only children that drew this node
          as their predecessor contribute cuts that are tight at its trial point.

          The iteration's forward objective (:attr:`forward_objective`, ``policy_value``) is the
          probability-weighted sum over all nodes, ``sum_t gamma**t sum_i p(t, i) r(t, i)``, an
          unbiased and much less noisy estimate of the policy's value on the lattice than one
          path.

          An iteration costs about two LP solves per node (forward and backward), against ``T``
          forward solves plus one per node for ``"single_path"``. It pays off when nodes have one
          or few predecessors: on a scenario tree it is nested Benders decomposition and
          converges in far fewer iterations and solves than ``"single_path"``.

          On densely connected lattices most merges use cuts computed at other nodes' states,
          and the bound grows more slowly per iteration and per solve than with
          ``"single_path"`` and can stall slightly below the optimum (measurements in the user
          guide). Not with `forward_on_process` (:class:`ValueError`). Results do not depend on
          the number of threads.
    forward_on_process : bool, default False
        Sample the forward paths from the attached process instead of the lattice: the stage
        problems use the sampled values of the random coefficients and the value function of the
        nearest node.

        This trains on the continuous process and makes ``policy_value`` an
        estimate of the policy's value on it (and the convergence check compares the bound with
        that value). Needs a `process` that is not a lattice (:class:`ValueError` otherwise).
    error_dir : str or os.PathLike, optional
        Directory into which a stage LP that cannot be solved is written as an MPS file (see
        :meth:`iterate`); default: the system temporary directory (:func:`tempfile.gettempdir`).
        The directory must exist.
    per_node_basis : bool, default True
        Keep an LP basis per node and warm-start every solve of a node from it, which makes
        results independent of the number of threads and their scheduling. ``False`` warm-starts
        from whatever the thread's LP solved before (less memory, one basis per node less;
        results may vary in the last digits between runs with several threads).
    share_cuts : bool, default True
        One value function (cut pool) for all nodes of a stage whose transition probabilities are
        equal (every stage of a lattice that ``Lattice.from_process`` builds for a stagewise
        independent process, :attr:`MarkovProcess.is_stagewise_independent`): their expected
        cost-to-go functions are the same function.

        The stage's cuts are merged once instead of once per node and stored once (``K`` times
        less cut memory, ``summary["num_cuts"]`` counts them once), and the stage LPs keep their
        cut rows from node to node.

        With the default ``"single_path"`` forward pass the value functions are the same as with
        separate pools. With ``"all_nodes"`` every node of the stage gets the cuts at all of the
        stage's trial points. ``False`` keeps one pool per node.
    lp_options : dict, optional
        Options of the stage LPs; values are converted with the type in parentheses (so pass
        real booleans, ``bool("False")`` is ``True``), unknown keys give a warning and are
        ignored:

        * ``initial_cut_rows`` (int, 32): initial number of cut rows per stage LP (grown as
          needed; not a limit on the number of cuts);
        * ``scaling`` (bool, False): Clp scaling;
        * ``primal_tolerance``, ``dual_tolerance`` (float, 1e-7): Clp feasibility tolerances;
        * ``perturbation`` (int, 100): Clp perturbation setting;
        * ``steepest_edge`` (bool, False): dual steepest-edge pricing instead of Dantzig pricing;
        * ``scale_cut_rows`` (bool, True): each cut row is divided by the power of two at or above
          its largest coefficient (an exact scaling), so that Clp's feasibility tolerance is
          relative to the row's size; cuts with large slopes (risk-averse models) otherwise meet
          round-off at the size of the tolerance;
        * ``coefficient_rounding`` (float, 1e-9): coefficients and incoming state values below
          this in absolute value are written as 0;
        * ``artificial_bounds`` (bool, True): an unbounded stage LP (typical in the first
          iterations, before cuts bound the future value) is re-solved with the resources boxed
          at ``+/-99999``, and a warning is logged; with ``False`` it raises an error;
        * ``max_simplex_iterations`` (int, 0): simplex iteration limit per solve; 0 means
          ``max(10000, 100 * (rows + columns))``;
        * ``log_level`` (int, 0): Clp's own log level.

    Raises
    ------
    TypeError
        If `problem`, `process` or `lattice` has the wrong type, a keyword is unknown, or a
        numeric option has a non-numeric value.
    ValueError
        For values out of range, unknown option values, ``"nested_cvar"`` without `cvar_alpha` and
        `cvar_lambda`, a problem without variables, or ``"best"`` or ``"worst"`` replay (with a
        positive `replay_interval`) under a cut selection other than ``"level1"``.
    ValueError
        For `forward_on_process` without an attached process (a lattice given as `process`) or
        with ``forward_pass="all_nodes"``, a lattice as `process` together with `lattice`,
        `nodes_per_stage` together with a given lattice, or a `lattice` whose state names differ
        from those of `process`.
    RuntimeError
        If the problem cannot be compiled into stage LPs (for example random coefficients whose
        state variable names the lattice does not have).

    Warns
    -----
    UserWarning
        For a non-zero objective constant (it is not part of the optimization), unknown
        `lp_options` keys, and ``control_variate=True`` given with `forward_on_process` (the check
        then uses the raw objectives; the tangents are still stored, for
        :meth:`evaluate_control_variate`).

    See Also
    --------
    DecisionProblem : the model.
    Lattice.from_process : building the lattice explicitly (sample sizes, distance weights).
    Policy : evaluating and simulating the trained policy.
    ValueFunction : the cuts of one node.
    Averager, Clairvoyant : benchmarks that bracket the optimum.

    Notes
    -----
    **Stopping rules.** After every iteration ``k`` the optimizer appends a row to
    :attr:`summary` and checks, in this order:

    1. a stop request (``INTERRUPTED``),
    2. the time limit (``TIME_LIMIT``),
    3. ``k < min_iterations`` (continue),
    4. ``k >= max_iterations`` (``ITERATION_LIMIT``) and,
    5. for risk-neutral problems with `bound_test` on, the convergence check
       (``BOUNDS_CONVERGED``).

    With ``v`` the bound of the row and ``eps`` the `gap_tolerance`, the target of the
    convergence check is ``v - eps * |v|`` for a maximization and ``v + eps * |v|`` for a
    minimization.

    For ``n`` objectives with mean ``m`` and standard deviation ``s``, the half-width
    ``h = z * s / sqrt(n)``, with ``z`` the quantile of a level of the standard normal
    distribution, gives the one-sided confidence bound of their expectation at that level in the
    normal approximation: ``m - h`` for a maximization, ``m + h`` for a minimization.

    The check first screens the forward objectives of the last ``w`` iterations (``w`` is
    `window_size`, no LP solves) at the level `confidence_level`. Unless their confidence bound
    reaches the target or a scheduled test is due (below), training continues.

    Otherwise the current policy is tested on the *test paths* of the run: one fixed sequence of
    lattice paths (paths of the process with `forward_on_process`) that the training never uses.
    Path ``i`` is drawn from a random stream of the seed and ``i`` when a test first needs it, so
    that every test simulates the first ``n`` paths of the same sequence.

    Test ``j`` of the run (``j = 1, 2, ...``) works as follows:

    1. It computes its confidence bound at the level ``gamma_j``: with the control variate
       ``gamma_j = 1 - (1 - confidence_level) / (j (j + 1))``, in the classic check
       ``gamma_j = confidence_level`` (`bound_test_spending`, by default on exactly with the
       control variate).
    2. It starts with `bound_test_initial_sample_size` paths and doubles the sample until ``h``
       (at ``gamma_j``) is at most ``bound_test_precision * eps * |v|`` or
       `bound_test_max_sample_size` paths have been simulated. It then passes, and the run stops,
       if the confidence bound reaches the target.
    3. It fails at once when the other end of the interval at the stricter level
       `bound_test_fail_level` (``m + h_f`` for a maximization, ``m - h_f`` for a minimization,
       with ``h_f`` the half-width at that level) misses the target, and it never passes before
       the sample is precise enough or complete.

    The stricter level matters because the test paths are fixed: an early failure that the first
    paths cause by chance would repeat in every later test, so a policy within the tolerance
    could never pass.

    At the level of the pass this happens to about 1.5 % of the runs whose policy has converged
    on a case whose path objectives spread by 0.6 times the bound (``eps`` = 1 %, 1,000 paths),
    at 0.999 to about 0.01 %.

    If the gap of the policy exceeds the tolerance, test ``j`` passes with a probability of at
    most about ``1 - gamma_j``. With the default precision, a policy at half the tolerance passes
    a test that reaches the precision with a probability of at least ``gamma_j``. A run tests
    several times, and the first test that passes stops it.

    With spending, the probabilities ``1 - gamma_j = (1 - confidence_level) / (j (j + 1))`` sum
    to ``1 - confidence_level`` over all tests, so by the union bound a run stops at a policy
    whose gap exceeds the tolerance with a probability of at most about ``1 - confidence_level``,
    whatever the dependence between its tests.

    The check with the control variate needs this: the tangents of the surrogates are replaced
    between tests, so the adjusted objectives of the same test paths change, and every test draws
    a largely new error. The classic check relies on the fixed test paths instead: their
    objectives change little from test to test, so the tests err together, and a run errs about
    as often as one test at `confidence_level`.

    On the Brazilian case of the benchmarks the objective of a test path changed between two
    tests 20 to 100 iterations apart by 0.01 to 0.03 times the standard deviation of the
    objectives, the adjusted one by 0.85 to 0.88 times (0 would be the same test, 1.41 an
    independent one).

    The later tests of a spending check need more test paths (their number grows with the square
    of the quantile of ``gamma_j``), and the relative spacing `bound_test_spacing` keeps their
    number moderate.

    The tolerance is relative to the bound: for a bound at or near zero the precision cannot be
    reached, every test runs to `bound_test_max_sample_size`, and at ``v = 0`` a test passes only
    if the confidence bound reaches ``v`` itself, so such problems are better stopped by
    `max_iterations` or `time_limit`.

    The check runs at the iterations with ``k >= w``, ``k - k' >= w`` and ``k >= (1 + g) k'``,
    where ``k'`` is the iteration of the last test (0 before the first) and ``g`` the
    `bound_test_spacing`.

    That is, it runs after every iteration from ``max(w, min_iterations)`` on, except in the
    *waiting period* after a test (``w - 1`` iterations, longer once ``g k' > w``), whose screens
    could trigger no test and are skipped.

    A failed screen has no waiting period, so a run can stop at any iteration. The tests are at
    least ``w`` iterations apart, and the first screen after a test sees only iterations after it.

    In addition to the screen, scheduled tests run (`bound_test_schedule`, default 50). From
    iteration ``s_j`` on (50, 100, 200, ...) a test is due until any test runs. So a due test in
    a waiting period runs at its end, and a test triggered by the screen at or after ``s_j``
    satisfies the scheduled one.

    The schedule catches a policy that is good enough while the noisy screen fails. Only tests on
    the test paths can stop a run.

    Every row of :attr:`summary` reports the window, also at a test. The column ``fresh_test``
    shows which iterations ran a test and its trigger, the columns ``test_value``,
    ``test_std_error``, ``test_sample_size`` and ``test_variance_ratio`` the sample of the test,
    and :attr:`convergence_tests` records every test. The complete specification (formulas, what
    the summary rows report) is the section "Stopping rules" of the user guide
    (``docs/source/user_guide/optimizer.rst``).

    To run a fixed number of iterations, set `min_iterations` and `max_iterations` to the same
    value; ``bound_test=False`` switches the convergence check off. The columns
    ``primal_delta`` and ``dual_delta`` of :attr:`summary` are diagnostics, not a stopping
    rule.

    **Control variate.** The objective of a path varies with the outcomes of the random data,
    and this noise does not vanish as the training converges. It decides how many test paths
    the check needs.

    With ``control_variate=True`` the check uses the adjusted objective of a lattice path, its
    objective minus ``sum_t gamma**t C_t``. ``C_t`` is the surrogate of the stage value (the
    tightest stored tangent) of the node the path reaches at stage ``t``, minus its expectation
    over the successors of the previous node, both at the path's incoming resources. At stage 0,
    ``C_0`` is the root value minus the probability-weighted root values.

    The surrogates are fixed before a path is drawn, so every ``C_t`` has expectation zero and
    the adjusted objectives are unbiased estimates of the policy value. Their variance is that of
    the surrogates' errors instead of the spread of the outcomes.

    The control variate is the default wherever a check can run on lattice paths. Both the
    screen and the tests on the test paths then run on the adjusted objectives
    (:attr:`adjusted_forward_objective`), with the same bounds and tolerances. The summary column
    ``variance_ratio`` reports the variance of the adjusted objectives over that of the raw ones
    (``NaN`` where the raw objectives are used).

    The raw objectives remain in use with ``forward_on_process=True`` (process paths have no
    lattice nodes; the default is then ``False``, and an explicit ``True`` gives a warning) and,
    with ``forward_pass="all_nodes"``, in the screen (the forward objective is not the objective
    of a path). The derivation and the three settings of `control_variate_cuts` are in the
    section "The control variate" of the user guide.

    **Cut selection.** Every backward pass adds a cut to every node, so without selection
    the stage LPs grow with the number of iterations.

    The value function of a node is, at every point, its tightest cut there: the highest cut for
    a minimization (the value function is the maximum of the cuts, a convex lower approximation of
    the future cost) and the lowest cut for a maximization (the minimum of the cuts, a concave
    upper approximation of the future reward). "Tightest" below has this meaning in both senses.

    * ``"level1"`` (default): every node keeps the trial points at which it was refined and, for
      each, the cut that is tightest there. A cut stays in the LP while it is the tightest at one
      stored point at least.

      The value function is kept exactly at all trial points. Between them it may become
      slightly less tight (lower for a minimization, higher for a maximization). Gave the best
      policies at equal training time in the benchmarks of this library. Its bookkeeping grows
      with the number of trial points.
    * ``"dominance"``: a new cut removes the cuts that it is at least as tight as at their own
      trial points. Cheap, but a removed cut may have been the tightest elsewhere, so the bound
      can become slightly more optimistic (decrease for a minimization, increase for a
      maximization).
    * ``"activity"``: a cut whose LP row was not binding in any solve of the node during the last
      `activity_window` iterations leaves the LP. Smallest LPs and fastest bound progress, but
      clearly worse policies in the benchmarks.
    * ``"off"``: every cut stays; LPs grow with the number of iterations; the bound is monotone.

    **Risk measures.** The cut of a node combines the cuts of its successors with weights:

    1. ``"expectation"`` uses the transition probabilities.
    2. ``"nested_cvar"`` uses ``(1 - lambda) E + lambda CVaR_alpha``, the convex combination of
       the expectation and the conditional value-at-risk of the worst ``alpha`` fraction of
       outcomes, in every stage.
    3. ``"worst_case"`` puts all weight on the worst successor.

    "Worst" means the lowest reward for a maximization and the highest cost for a minimization.
    With a risk measure other than the expectation the bound is that of the risk-adjusted
    objective and the convergence check is skipped (use `max_iterations` or `time_limit` to
    stop).

    **Experience replay** (batch learning; D. Ávila, A. Papavasiliou and N. Löhndorf, "Batch
    Learning SDDP for Long-Term Hydrothermal Planning", IEEE Transactions on Power Systems
    39(1), 2024, 614-625). In an ordinary iteration the cut of a node at its trial point is built
    from the value functions of the next stage as they are at that moment.

    Early in the training these are poor, so the early cuts of early stages are weak, and an
    ordinary iteration improves them only when a forward path comes close to their trial points
    again. The approximation error of late stages thus propagates backwards.

    A replay iteration revisits trial points of earlier iterations. Going backwards through the
    stages:

    1. every node of stage ``t`` is also solved at every point of the batch of stage ``t - 1``
       (with the value functions of stage ``t`` already refreshed in the same backward pass), and
    2. every node of stage ``t - 1`` merges these solutions into a new cut at each of those
       points, exactly as at the trial point of the iteration (risk measure, cut cleaning,
       `cut_rejection_threshold`, cut selection).

    The stage-0 value functions are refreshed at the batch of stage 0.

    Replay pays off when the bound improves slowly over many stages, typically for long horizons
    with storage (hydro reservoirs). The paper reports tighter gaps in less time on hydro-thermal
    systems with 120 stages, risk-neutral and under nested CVaR.

    *Cost and threads.* A replay iteration adds ``B x K x (T - 1)`` LP solves for a batch of
    ``B`` points per stage, ``K`` nodes per stage and ``T`` stages, i.e. ``B`` times the solves of
    an ordinary backward pass. With ``replay_interval=Z`` the training costs about ``1 + B / Z``
    times as much per iteration (``1 + 20 / Z`` with the default batch).

    The full batch (``replay_batch_size=None``) is not bounded: a stage stores the distinct trial
    points of every iteration, one with ``"single_path"`` and up to ``K`` with ``"all_nodes"``.
    With one point per iteration the replay at iteration ``p`` solves at about ``p`` points per
    stage, and ``N`` iterations cost about ``N / (2 Z)`` times the ordinary training on top of it
    (50 times for ``N = 1000``, ``Z = 10``).

    With ``m`` points per iteration the table and this cost grow up to ``m`` times as fast. The
    full batch suits short runs. With ``"all_nodes"`` use a fixed batch.

    The replay solves of a stage are handed out to the threads as tasks of one node and a few
    points, so a replay iteration keeps many cores busy between the synchronization points of the
    stages (an ordinary backward pass has only ``K`` solves per stage). Every solve starts from
    its node's saved basis, so results stay bit-identical for any number of threads.

    :attr:`num_replay_solves` and the summary column ``num_replay_solves`` count the replay solves
    (``num_solves`` includes them).

    *Selection of the batch.* The candidates of a stage are its stored trial points (a point equal
    to an earlier one counts once), except those equal to a trial point of the current
    iteration, which the ordinary part of the backward pass handles. The rules:

    1. ``"cyclic"`` (default) takes `replay_batch_size` candidates in insertion order, oldest
       first, starting where the previous replay of the stage stopped and wrapping around, so
       every point is refreshed in turn.
    2. ``"random"`` draws them uniformly without replacement from a stream of their own (derived
       from the seed, the iteration and the stage).
    3. ``"recent"`` takes the most recently stored ones.
    4. ``"best"`` and ``"worst"`` rank the points ``x_b`` by
       ``delta_b = sum_i p_i (V_i(x_b) - y_ib)`` over the nodes ``i`` of the stage, where ``p_i``
       is the probability of node ``i``, ``V_i(x_b)`` the value of its value function at ``x_b``
       and ``y_ib`` the value at ``x_b`` of the cut most recently merged for it at ``x_b``
       (recorded whether or not that cut was accepted).

       Nodes without such a cut do not contribute, and a point no node has merged at, such as
       all points after :meth:`load_value_function`, counts as ``delta = +inf``. ``"best"`` replays
       the smallest deltas (cuts that still define the value function at their point),
       ``"worst"`` the largest (cuts that the value function has moved far above), ties by age.
       Both read the values from the bookkeeping of ``"level1"``.

    The paper found its "best" rule ahead early in the training and like the full batch later,
    and its random and "worst" rules behind.

    *Cut selection.* Replayed cuts go through the same rule as every other cut:

    1. Under ``"level1"`` a refreshed cut that is higher at its point takes over that point, and
       the old cut is archived (or deleted) when it is the best nowhere.
    2. ``"dominance"`` deletes the older cut at the same point.
    3. Under ``"activity"`` replay solves count as training solves, so the cuts binding at
       replayed points stay.
    4. ``"off"`` keeps every replayed cut, and the stage LPs grow faster.

    *Persistence and interrupts.* The replay state (the position of the cyclic selection and the
    values behind ``"best"`` and ``"worst"``) is not part of a value-function file: an optimizer
    that loads one starts the cyclic selection at the oldest point and ranks every point as
    unknown. Its replay iterations are those of its own iteration count.

    Ctrl-C during a replay iteration is honored between stages: the remaining stages run without
    replay, so the iteration ends as an ordinary one.

    **Threads, the GIL and reproducibility.** The compiled core releases the GIL while it
    compiles the stage LPs, iterates, solves stage problems, simulates, and reads or writes
    files, so other Python threads keep running. With `seed` set (and the default
    `per_node_basis`), bounds, cuts, summaries and simulated paths are identical for any number
    of threads.

    **Persistence.** :meth:`save_value_function` / :meth:`load_value_function` (binary, exact,
    fast) and :meth:`export_value_function` / :meth:`import_value_function` (JSON text) store
    the trained cuts; save the lattice with :meth:`Lattice.save` alongside, because a value
    function can only be loaded into an optimizer with the same problem and the same lattice.

    Examples
    --------
    An inventory problem: buy ``b`` at 0.9, sell ``s`` at 1.1 up to the random demand, carry the
    inventory ``I`` to the next stage.

    >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
    ...                        IndependentProcess, NormalDist, rand)
    >>> m = DecisionProblem()
    >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
    >>> for t in range(1, 6):
    ...     I = m.add_variable(t, "I", lb=0, ub=100)
    ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
    ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
    ...     c1 = I == I_prev + b - s
    ...     c2 = s <= I_prev
    ...     I_prev = I
    >>> demand = IndependentProcess("demand",
    ...                             distribution=NormalDist(mean=20.0, std=4.0),
    ...                             initial_state=20.0)
    >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=20, seed=7,
    ...                        max_iterations=50)
    >>> opt.solve() in ("BOUNDS_CONVERGED", "ITERATION_LIMIT")
    True
    >>> list(opt.summary.columns)[:3]
    ['optimistic_bound', 'policy_value', 'std_error']

    The bound is an upper bound (maximization); a simulation on the lattice estimates the value
    of the policy:

    >>> sim = opt.policy.simulate(2000, seed=1)
    >>> bool(sim.total_objective.mean() <= opt.optimistic_bound() * 1.05)
    True

    A risk-averse variant with a fixed number of iterations (the convergence check does not
    apply), on the lattice of the first run; given a lattice alone, the optimizer has no process
    attached:

    >>> risky = DynamicOptimizer(m, opt.lattice, risk_measure="nested_cvar",
    ...                          cvar_alpha=0.1, cvar_lambda=0.5,
    ...                          min_iterations=30, max_iterations=30, seed=1)
    >>> risky.solve()
    'ITERATION_LIMIT'
    >>> opt.process is demand, risky.process is None
    (True, True)

    The process together with a given lattice: the optimizer trains on the lattice and keeps the
    process attached, here to sample the forward paths from the process:

    >>> on_process = DynamicOptimizer(m, demand, lattice=opt.lattice,
    ...                               forward_on_process=True,
    ...                               min_iterations=30, max_iterations=30, seed=1)
    >>> on_process.solve()
    'ITERATION_LIMIT'

    Experience replay: every 20th iteration also refreshes the cuts at the 50 stored trial points
    per stage whose cuts lie farthest below the current value function (``"worst"``), the
    setting that tightened the bound in the benchmarks; the replay solves are part of
    ``num_solves``:

    >>> replay = DynamicOptimizer(m, opt.lattice, replay_interval=20,
    ...                           replay_batch_size=50, replay_selection="worst",
    ...                           min_iterations=40, max_iterations=40, seed=1)
    >>> replay.solve()
    'ITERATION_LIMIT'
    >>> bool(0 < replay.num_replay_solves < replay.summary["num_solves"].iloc[-1])
    True

    Options as data, for example to store them with the results and to repeat a run with the
    settings of another:

    >>> import json
    >>> text = json.dumps(risky.options)
    >>> again = DynamicOptimizer(m, opt.lattice, **json.loads(text))
    >>> again.options == risky.options
    True
    """

    def __init__(self, problem, process, *, lattice=None, nodes_per_stage=None, seed=None, num_threads=None,
                 bound_test=True, gap_tolerance=0.05, confidence_level=0.95, min_iterations=5, max_iterations=None,
                 time_limit=None, window_size=20, bound_test_initial_sample_size=1000, bound_test_precision=0.25,
                 bound_test_fail_level=0.999, bound_test_max_sample_size=100000, bound_test_schedule=50,
                 bound_test_spending=None, bound_test_spacing=0.1, control_variate=None, control_variate_cuts="last",
                 control_variate_size=20, log_interval=5, cut_selection="level1", max_archived_cuts=0,
                 activity_window=50, cut_rejection_threshold=1e-9, cut_impact_tolerance=1e-9, cut_coef_tolerance=1e-9,
                 replay_interval=0, replay_batch_size=20, replay_selection="cyclic", risk_measure="expectation",
                 cvar_alpha=None, cvar_lambda=None, discount_factor=1.0, forward_pass="single_path",
                 forward_on_process=False, error_dir=None, per_node_basis=True, share_cuts=True, lp_options=None):
        if not isinstance(problem, DecisionProblem):
            raise TypeError("problem must be a DecisionProblem, got %r" % (problem,))
        if not isinstance(process, MarkovProcess):
            raise TypeError("process must be a MarkovProcess or a Lattice, got %r" % (process,))
        if lattice is not None and not isinstance(lattice, Lattice):
            raise TypeError("lattice must be a Lattice, got %r" % (lattice,))
        self._problem = problem
        T = problem.num_stages
        if T < 1:
            raise ValueError("the decision problem has no variables")
        if not problem._obj_const._is(0.0):
            warnings.warn("the objective constant %s is not part of the optimization" % problem._obj_const)

        # Options. None keeps the core's default (the same value as the default above).
        o = _fast_sddp.SddpOptions()
        if log_interval is not None:
            o.log_interval = check_int(log_interval, "log_interval", 1)
        if bound_test is not None:
            o.bound_test = check_bool(bound_test, "bound_test")
        if gap_tolerance is not None:
            o.gap_tolerance = check_float(gap_tolerance, "gap_tolerance", 0.0)
        if confidence_level is not None:
            o.confidence_level = check_float(confidence_level, "confidence_level", 0.5, 1.0)
        if bound_test_precision is not None:
            o.bound_test_precision = check_float(bound_test_precision, "bound_test_precision", 0.0)
        if bound_test_fail_level is not None:
            o.bound_test_fail_level = check_float(bound_test_fail_level, "bound_test_fail_level", 0.5, 1.0)
        if bound_test_spending is not None:
            o.bound_test_spending = check_bool(bound_test_spending, "bound_test_spending")
        if bound_test_spacing is not None:
            spacing = check_float(bound_test_spacing, "bound_test_spacing", 0.0)
            if not math.isfinite(spacing):
                raise ValueError("bound_test_spacing must be a finite number of at least 0, got %r" % (bound_test_spacing,))
            o.bound_test_spacing = spacing
        if cut_rejection_threshold is not None:
            o.cut_rejection_threshold = check_float(cut_rejection_threshold, "cut_rejection_threshold", 0.0)
        if cut_selection is not None:
            o.cut_selection = check_choice(cut_selection, "cut_selection", _CUT_SELECTIONS)
        if max_archived_cuts is not None:
            o.max_archived_cuts = check_int(max_archived_cuts, "max_archived_cuts", -1)
        if activity_window is not None:
            o.activity_window = check_int(activity_window, "activity_window", 1)
        if cut_impact_tolerance is not None:
            o.cut_impact_tolerance = check_float(cut_impact_tolerance, "cut_impact_tolerance", 0.0)
        if cut_coef_tolerance is not None:
            o.cut_coef_tolerance = check_float(cut_coef_tolerance, "cut_coef_tolerance", 0.0)
        if discount_factor is not None:
            o.discount = check_float(discount_factor, "discount_factor", 0.0, 1.0)
        self._seed = None if seed is None else check_int(seed, "seed", 0)
        o.seed = seed_value(self._seed)   # no seed: a random one, drawn once per optimizer
        if num_threads is not None:
            o.num_threads = num_threads_value(num_threads)
        forward_on_process = False if forward_on_process is None else check_bool(forward_on_process,
                                                                                  "forward_on_process")
        fp = check_choice(forward_pass or "single_path", "forward_pass", _FORWARD_PASSES)
        if fp == "all_nodes" and forward_on_process:
            raise ValueError("forward_pass='all_nodes' solves every lattice node and cannot be combined with "
                             "forward_on_process=True")
        o.forward_pass = fp
        for name, value, low in (("min_iterations", min_iterations, 0), ("max_iterations", max_iterations, 0),
                                 ("window_size", window_size, 1),
                                 ("bound_test_initial_sample_size", bound_test_initial_sample_size, 1),
                                 ("bound_test_max_sample_size", bound_test_max_sample_size, 1),
                                 ("bound_test_schedule", bound_test_schedule, 0)):
            if value is not None:
                setattr(o, name, check_int(value, name, low))
        if time_limit is not None:
            o.time_limit = check_float(time_limit, "time_limit", 0.0)
        if per_node_basis is not None:
            o.per_node_basis = check_bool(per_node_basis, "per_node_basis")
        if share_cuts is not None:
            o.share_cuts = check_bool(share_cuts, "share_cuts")
        explicit_cv = control_variate is not None
        if explicit_cv:
            o.control_variate = check_bool(control_variate, "control_variate")
        if control_variate_cuts is not None:
            o.control_variate_cuts = check_choice(control_variate_cuts, "control_variate_cuts", _CONTROL_VARIATE_CUTS)
        if control_variate_size is not None:
            o.control_variate_size = check_int(control_variate_size, "control_variate_size", 1)
        o.error_dir = tempfile.gettempdir() if error_dir is None else os.fspath(error_dir)

        # risk measure
        rm = check_choice(risk_measure or "expectation", "risk_measure", _RISK_MEASURES)
        o.risk_type = rm
        if rm == "nested_cvar":
            if cvar_alpha is None or cvar_lambda is None:
                raise ValueError("cvar_alpha and cvar_lambda must be set for risk_measure='nested_cvar'")
            o.cvar_alpha = check_float(cvar_alpha, "cvar_alpha", 0.0, 1.0)
            o.cvar_lambda = check_float(cvar_lambda, "cvar_lambda", 0.0, 1.0)
            if o.cvar_alpha <= 0.0:
                raise ValueError("cvar_alpha must be positive")

        _set_lp_options(o, lp_options, _LP_OPTIONS, "the stage LPs")
        self._set_replay(o, replay_interval, replay_batch_size, replay_selection)

        # The lattice to train on, and the attached process (None for a lattice given as process).
        if isinstance(process, Lattice):
            if lattice is not None:
                raise ValueError("process is a Lattice and lattice= is given; pass the process the lattice was built "
                                 "from as process, or the lattice alone")
            if nodes_per_stage is not None:
                raise ValueError("nodes_per_stage applies when the optimizer builds the lattice from a process; "
                                 "process is a Lattice")
            self._lattice, self._process = process, None
        else:
            if lattice is not None:
                if nodes_per_stage is not None:
                    raise ValueError("nodes_per_stage applies when the optimizer builds the lattice from the process; "
                                     "lattice= is given")
                self._lattice = lattice
            else:
                K = 100 if nodes_per_stage is None else nodes_per_stage
                self._lattice = Lattice.from_process(process, num_stages=T, nodes_per_stage=K, seed=self._seed,
                                                     num_threads=num_threads)
            self._process = process
        core_process = None
        if self._process is not None:
            self._check_names(self._process)
            core_process = self._process._build(self._process_stages(self._process, T))
        if forward_on_process:
            if self._process is None:
                raise ValueError("forward_on_process=True needs a process, but process is a Lattice; pass the process "
                                 "the lattice was built from as process and the lattice as lattice=")
            o.forward_on_process = True
            if explicit_cv and o.control_variate:
                warnings.warn("control_variate=True does not change the convergence check with "
                              "forward_on_process=True: the paths come from the process and meet no lattice nodes, so "
                              "the check uses the raw objectives; the tangents are still stored (for "
                              "evaluate_control_variate)")
        if not explicit_cv:
            # The default: the control variate where a convergence check can run on lattice paths, so
            # that runs without a check (bound_test=False, a risk measure, a fixed iteration count) and
            # runs on the process do not keep the tangent store.
            o.control_variate = (o.bound_test and o.risk_type == "expectation" and not o.forward_on_process
                                 and max(o.window_size, o.min_iterations) < o.max_iterations)
        self._options = o
        self._sddp = _fast_sddp.Sddp(problem._inner, self._lattice._inner, o, core_process)
        self._stats = []
        self._tests = []
        self._lock = threading.RLock()
        self._thread = None
        self._error = None

    # --- helpers ---
    @staticmethod
    def _set_replay(o, interval, size, selection):
        """Experience-replay options (see the class docstring); None keeps the core's default, except
        for the batch size, where None means every stored point (the core's 0)."""
        if interval is not None:
            o.replay_interval = check_int(interval, "replay_interval", 0)
        o.replay_batch_size = 0 if size is None else check_int(size, "replay_batch_size", 1)
        if selection is not None:
            o.replay_selection = check_choice(selection, "replay_selection", _REPLAY_SELECTIONS)
        if o.replay_interval > 0 and o.replay_selection in ("best", "worst") and o.cut_selection != "level1":
            raise ValueError("replay_selection=%r ranks the trial points with the bookkeeping of "
                             "cut_selection='level1' (the cut selection is %r)" % (o.replay_selection, o.cut_selection))

    @staticmethod
    def _spending(o):
        """Whether the run's own convergence check spends its error probability over its tests: the
        given `bound_test_spending`, by default exactly when the check uses the control variate
        (`control_variate` on lattice paths, not `forward_on_process`)."""
        if o.bound_test_spending is not None:
            return bool(o.bound_test_spending)
        return bool(o.control_variate and not o.forward_on_process)

    def _check_names(self, process):
        """ValueError unless the process has the lattice's state variable names (same order)."""
        if list(process.names) != list(self._lattice.names):
            raise ValueError("process state names %s differ from the lattice names %s" % (process.names, self._lattice.names))

    @staticmethod
    def _process_stages(process, T):
        """Number of stages to build the core process with (stored samples keep their length)."""
        if isinstance(process, (TimeSeriesSample, Lattice)):
            return process.num_stages
        return max(T, process.num_stages or 0)

    def _resource_labels(self, t):
        """Resource variable names of stage t (name(t=s) when names repeat within the stage)."""
        names = self._sddp.resource_names(t)
        if len(set(names)) == len(names):
            return names
        ids = self._sddp.resource_ids(t)
        return [str(self._problem._vars[i]) for i in ids]

    # --- running ---
    def iterate(self, num_iterations=1):
        """Runs num_iterations SDDP iterations and returns the summary row of the last one.

        Each iteration is a forward pass followed by a backward pass (see the class description).
        After every iteration the stage-0 problems are solved again to obtain the new bound, the
        stopping rules are evaluated (the row's ``status``) and a row is appended to
        :attr:`summary`, so a call adds `num_iterations` rows.

        A final status does not stop :meth:`iterate`: it runs the requested iterations, also
        beyond `max_iterations` or after a final status (`max_iterations` caps :meth:`solve`, not
        explicit ``iterate`` calls). Only a stop request (:meth:`stop`) ends it after the running
        iteration, whose row then has the status ``"INTERRUPTED"``.

        :meth:`solve` runs iterations until a row's status is final. Call :meth:`iterate` directly
        to drive the training yourself, for example to log, checkpoint or evaluate the policy
        between calls. Training is the same either way: the convergence checks do not change it
        (with the default `per_node_basis`).

        The GIL is released during the iterations. A convergence check (see the class Notes) may
        simulate test paths after an iteration.

        When a stage LP cannot be solved, the message of the :class:`RuntimeError` (see Raises)
        names the stage, the node, the status and the file the failing LP was written to,
        ``fast_sddp_error_<status>_stage<t>_node<i>.mps`` in `error_dir` (default: the system
        temporary directory).

        Parameters
        ----------
        num_iterations : int, default 1
            Number of iterations, ``>= 1``.

        Returns
        -------
        dict
            The summary row of the last iteration: ``iteration`` (cumulative iterations, int),
            ``optimistic_bound``, ``policy_value``, ``std_error`` (floats), ``sample_size``
            (int), ``variance_ratio``, ``seconds`` (floats), ``num_cuts``, ``num_archived``,
            ``num_solves``, ``num_replay_solves`` (ints), ``primal_delta``, ``dual_delta``
            (floats, ``NaN`` in the first row), ``fresh_test`` (str), ``test_value``,
            ``test_std_error`` (floats), ``test_sample_size`` (int), ``test_variance_ratio``
            (float; ``NaN`` and ``0`` without a test) and ``status`` (str: ``"UNFINISHED"`` or a
            final status); see :attr:`summary` for their meaning. All values are in the problem's
            sense.

        Raises
        ------
        RuntimeError
            If a stage LP cannot be solved (infeasible, or unbounded with
            ``lp_options={"artificial_bounds": False}``) even after the recovery ladder (a
            re-solve, the dual simplex with steepest-edge pricing, the primal simplex from an
            all-slack basis and a rebuild of the LP), which handles the round-off failures of
            feasible LPs. A model with complete recourse does not raise it.
        TypeError, ValueError
            If `num_iterations` is not an integer ``>= 1``.

        See Also
        --------
        solve : iterate until a stopping rule fires.
        summary : all rows.

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7)
        >>> # 4 x 10 iterations, inspecting the last row
        >>> for _ in range(4):
        ...     row = opt.iterate(10)
        >>> row["iteration"], len(opt.summary)
        (40, 40)
        >>> list(row)[:3]
        ['iteration', 'optimistic_bound', 'policy_value']
        """
        n = check_int(num_iterations, "num_iterations", 1)
        if not self.is_running:
            self._sddp.reset_stop()
        with self._lock:
            row = self._iterate_core(n)
        return dict(row)

    def _iterate_core(self, n):
        """n core iterations; appends their summary rows to self._stats and their tests to
        self._tests (also those of the iterations finished before an error) and returns the last
        row. Adds a modeling hint to
        the error of an unbounded stage LP."""
        try:
            self._sddp.iterate(n)
        except RuntimeError as e:
            if "UNBOUNDED" in str(e):
                hint = ("bound the time-coupling variables (e.g. an upper bound on inventories)"
                        if self._options.lp_artificial_bounds else
                        "bound the time-coupling variables or remove lp_options={'artificial_bounds': False}")
                raise RuntimeError("%s; %s" % (e, hint)) from None
            raise
        finally:
            self._stats.extend(self._sddp.summary(len(self._stats)))
            self._tests.extend(self._sddp.convergence_tests(len(self._tests)))
        return self._stats[-1]

    def _solve_loop(self):
        """One iteration at a time until a row's status is final; returns the status.
        max_iterations is a hard cap: without iterations left the loop returns ITERATION_LIMIT at
        once (no iteration, no summary row)."""
        o = self._options
        with self._lock:
            while True:
                done = self._stats[-1]["iteration"] if self._stats else 0
                if done >= o.max_iterations:
                    return "ITERATION_LIMIT"
                row = self._iterate_core(1)
                if row["status"] in _TERMINAL:
                    return row["status"]

    def solve(self, *, background=False):
        """Iterates until a stopping rule fires and returns the final status. Ctrl-C (or stop() from
        another thread) stops after the running iteration with status INTERRUPTED.
        background=True runs in a background thread and returns immediately (see join(),
        is_running, stop()).

        :meth:`solve` runs one iteration at a time and evaluates the stopping rules after every
        iteration, in the order given in the class Notes (stop request, time limit,
        `min_iterations`, `max_iterations`, convergence check). The training runs in a worker
        thread with the GIL released, so Ctrl-C in the calling thread is noticed within 0.1 s; the
        optimizer then finishes the running iteration, records a summary row with status
        ``INTERRUPTED`` and stays usable.

        Calling :meth:`solve` again continues the training from the current value functions.
        `max_iterations` is a hard cap on the total number of iterations: a `min_iterations` above
        `max_iterations` counts as `max_iterations`, and once `max_iterations` iterations have run,
        :meth:`solve` returns ``"ITERATION_LIMIT"`` at once, without running an iteration or
        adding a summary row. To train further, load the value function into a new optimizer with
        a higher `max_iterations` (:meth:`save_value_function`, :meth:`load_value_function`), or
        call :meth:`iterate`.

        Parameters
        ----------
        background : bool, default False
            Run in a background thread (of this process) and return at once. While it runs,
            :attr:`is_running`, :attr:`status`, :attr:`summary` and :meth:`stop` can be used;
            everything that reads or changes the value functions (:attr:`policy` methods,
            :meth:`optimistic_bound`, :meth:`export_value_function`,
            :meth:`save_value_function`, :meth:`iterate`, ...) waits until the run has ended.
            :meth:`join` waits for the end and re-raises an exception of the run.

        Returns
        -------
        str or None
            The final status (``"BOUNDS_CONVERGED"``, ``"ITERATION_LIMIT"``, ``"TIME_LIMIT"`` or
            ``"INTERRUPTED"``), or ``None`` with ``background=True`` (read :attr:`status` after
            :meth:`join`).

        Raises
        ------
        RuntimeError
            If the optimizer is already running, or a stage LP fails (see :meth:`iterate`).

        See Also
        --------
        iterate : a given number of iterations, whatever their status.
        summary : the progress, one row per iteration.
        stop, join, is_running : control of a background run.

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=30)
        >>> opt.solve() in ("BOUNDS_CONVERGED", "ITERATION_LIMIT")
        True
        >>> opt.status == opt.summary["status"].iloc[-1]
        True

        Training in the background while inspecting the summary (not executed here)::

            opt.solve(background=True)
            while opt.is_running:
                time.sleep(10)
                print(opt.summary.tail(1))
            opt.join()
        """
        if self.is_running:
            raise RuntimeError("the optimizer is already running")
        self._sddp.reset_stop()
        if background:
            self._error = None

            def work():
                try:
                    self._solve_loop()
                except BaseException as e:
                    self._error = e

            self._thread = threading.Thread(target=work, daemon=True)
            self._thread.start()
            return None
        return _run_interruptible(self._solve_loop, self.stop)

    def stop(self):
        """Requests a stop; the running training finishes its current iteration.

        Safe to call from another thread (or from a callback) while :meth:`solve` runs, with or
        without ``background=True``; :meth:`solve` then returns ``"INTERRUPTED"`` and the last
        summary row has that status. The value functions trained so far are kept, and a later
        :meth:`solve` continues from them. Without a running training the call has no lasting
        effect: :meth:`solve` and :meth:`iterate` clear the request when they start.

        See Also
        --------
        solve, join

        Examples
        --------
        Stopping a background training after ten minutes (not executed here)::

            opt.solve(background=True)
            opt.join(timeout=600)
            if opt.is_running:
                opt.stop()
                opt.join()
            print(opt.status)            # INTERRUPTED if it was stopped
        """
        self._sddp.request_stop()

    def join(self, timeout=None):
        """Waits for a solve(background=True) run; Ctrl-C stops it.

        Ctrl-C while waiting requests a stop (:meth:`stop`) and waits until the running iteration
        has finished. Without a background run the call returns at once.

        Parameters
        ----------
        timeout : float, optional
            Maximum waiting time in seconds (default: until the run ends). After a timeout the
            run continues; check :attr:`is_running`.

        Returns
        -------
        None
            Read the final status from :attr:`status`.

        Raises
        ------
        Exception
            The exception that ended the background run, if any (for example the
            :class:`RuntimeError` of a failing stage LP); it is raised once.

        See Also
        --------
        solve, stop, is_running

        Examples
        --------
        See :meth:`stop` and :meth:`solve`.
        """
        if self._thread is None:
            return
        try:
            self._thread.join(timeout)
        except KeyboardInterrupt:
            self.stop()
            self._thread.join()
        if self._error is not None:
            e, self._error = self._error, None
            raise e

    @property
    def is_running(self):
        """Whether a ``solve(background=True)`` run is in progress (``bool``; always ``False`` for
        a training in the foreground)."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def status(self):
        """Status of the last summary row, a ``str`` or ``None``.

        ``"UNFINISHED"`` while training should continue, otherwise the final status of the last
        :meth:`solve` (``"BOUNDS_CONVERGED"``, ``"ITERATION_LIMIT"``, ``"TIME_LIMIT"``,
        ``"INTERRUPTED"``); ``None`` before the first iteration. Readable while a background run
        is in progress.
        """
        return self._stats[-1]["status"] if self._stats else None

    # --- results ---
    @property
    def summary(self):
        """Training progress as a ``pandas.DataFrame``.

        The frame is indexed by iteration: optimistic_bound, policy_value, std_error, sample_size,
        variance_ratio, seconds, num_cuts (active cuts), num_archived (archived cuts), num_solves,
        num_replay_solves, primal_delta, dual_delta, fresh_test, test_value, test_std_error,
        test_sample_size, test_variance_ratio, status.

        One row per iteration, written after it (the stopping rules are checked on every row);
        the index ``iteration`` is the cumulative number of iterations. Columns (all values in the
        problem's sense):

        * ``optimistic_bound`` (float64): the bound, the (discounted) objective of the stage-0
          problem under the current value functions; an upper bound for maximization, a lower
          bound for minimization (of the risk-adjusted objective with a risk measure);
        * ``policy_value``, ``std_error`` (float64), ``sample_size`` (int64): mean, standard
          error and sample size of the window, the forward objectives of the last `window_size`
          iterations (all so far while fewer; see :attr:`forward_objective`), in every row, also
          at a test of the convergence check; with `control_variate`, the adjusted objectives
          where they apply (:attr:`adjusted_forward_objective`). The screen of the convergence
          check compares this estimate with the target (see the class Notes);
        * ``variance_ratio`` (float64): with `control_variate`, the sample variance of the
          adjusted objectives of the window over that of their raw objectives. It is below 1 when
          the control variate reduces the noise, and the number of test paths needed for a given
          precision shrinks by this factor, down to `bound_test_initial_sample_size`.

          ``NaN`` where the window holds raw objectives (without `control_variate`, on the
          process, the window of ``"all_nodes"``), for fewer than two values and for raw
          objectives without spread (a standard deviation of at most ``1e-9`` times the largest
          magnitude of the bound and the values, which is round-off);
        * ``seconds`` (float64): cumulative training time in seconds;
        * ``num_cuts``, ``num_archived`` (int64): active and archived cuts over all value
          functions (a shared one of a stage, `share_cuts`, counted once);
        * ``num_solves`` (int64): LP solves since the start of the training (forward, backward,
          root and test-path solves, including the replay solves);
        * ``num_replay_solves`` (int64): of these, the solves of experience replay (0 without
          replay; see `replay_interval`);
        * ``primal_delta``, ``dual_delta`` (float64): change of the stage-0 decisions and shadow
          prices since the previous row, i.e. the previous iteration (sums of absolute changes
          weighted by the root probabilities; ``NaN`` in the first row); diagnostics of the
          convergence of the first-stage solution, not a stopping rule;
        * ``fresh_test`` (object): ``"NONE"``, or the trigger of the test on the test paths that
          ran after the iteration: ``"SCREEN"`` (a passed screen) or ``"SCHEDULE"`` (a due
          scheduled test, `bound_test_schedule`, while the screen failed);
        * ``test_value``, ``test_std_error`` (float64), ``test_sample_size`` (int64),
          ``test_variance_ratio`` (float64): the sample of that test, the discounted objectives
          of its test paths (with `control_variate` the adjusted ones), also when the test ended
          after its first batch: mean, standard error, size and variance ratio, defined as for the
          window; ``NaN`` and ``0`` in the rows without a test. :attr:`convergence_tests` has the
          complete record of every test;
        * ``status`` (object): ``"UNFINISHED"`` or the final status.

        The frame is built from the recorded rows on every access (a new frame, empty before the
        first iteration) and can be read while a ``solve(background=True)`` run is in progress.
        pandas is imported on first use. The progress lines that the core logs (logger
        ``"fast_sddp"``; every `log_interval`-th row, the rows with a test and the final row)
        show the same quantities under short headers, except ``num_archived`` and
        ``variance_ratio``.

        See Also
        --------
        summary_to_polars : the same table as a polars frame.
        convergence_tests : the tests of the convergence check.
        iterate : returns one row as a dict.

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        min_iterations=20, max_iterations=20)
        >>> opt.solve()
        'ITERATION_LIMIT'
        >>> opt.summary.index.tolist() == list(range(1, 21))
        True
        >>> opt.summary[["num_cuts", "status"]].tail(1).values.tolist() # doctest: +SKIP
        [[22, 'ITERATION_LIMIT']]
        """
        import pandas as pd
        rows = list(self._stats)
        data = [[r[c] for c in _SUMMARY_COLUMNS] for r in rows]
        return pd.DataFrame(data, columns=list(_SUMMARY_COLUMNS),
                            index=pd.Index([r["iteration"] for r in rows], name="iteration"))

    def summary_to_polars(self):
        """:attr:`summary` as a ``polars.DataFrame`` (requires the optional package polars).

        The table is built from the recorded rows (a copy; it does not change with further
        training) and can be read while a ``solve(background=True)`` run is in progress.

        Returns
        -------
        polars.DataFrame
            The columns of :attr:`summary` with ``iteration`` as the first column (Int64); the
            bound, policy value, variance ratio, time and delta columns are Float64, the counts
            Int64 and ``status`` a String column.

        Raises
        ------
        ImportError
            If polars is not installed.

        See Also
        --------
        summary : the pandas version, indexed by ``iteration``.

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=10)
        >>> opt.solve()
        'ITERATION_LIMIT'
        >>> table = opt.summary_to_polars()
        >>> table.columns[:3], table.height
        (['iteration', 'optimistic_bound', 'policy_value'], 10)
        """
        import polars as pl
        rows = list(self._stats)
        cols = {"iteration": [r["iteration"] for r in rows]}
        for key in _SUMMARY_COLUMNS:
            cols[key] = [r[key] for r in rows]
        floats = ("optimistic_bound", "policy_value", "std_error", "variance_ratio", "seconds", "primal_delta",
                  "dual_delta", "test_value", "test_std_error", "test_variance_ratio")
        return pl.DataFrame(cols, schema_overrides={k: pl.Float64 for k in floats})

    @property
    def convergence_tests(self):
        """The tests of the convergence check so far, as a ``pandas.DataFrame``.

        One row per test on the test paths (see the class Notes), indexed by the iteration after
        which it ran: the rows of :attr:`summary` whose ``fresh_test`` is not ``"NONE"``. Empty
        before the first test and without a check. Columns (values in the problem's sense):

        * ``trigger`` (object): ``"SCREEN"`` or ``"SCHEDULE"``, as ``fresh_test`` in
          :attr:`summary`;
        * ``number`` (int64): ``j``, the test's number in the run (1 for the first test);
        * ``optimistic_bound`` (float64): the bound ``v`` after the iteration;
        * ``sample_size`` (int64): the number ``n`` of test paths, the first ``n`` paths of the
          run's sequence;
        * ``mean``, ``std_dev`` (float64): mean ``m`` and standard deviation ``s`` of their
          discounted objectives, with `control_variate` of the adjusted objectives (``std_dev``
          is ``NaN`` for ``n = 1``);
        * ``level`` (float64): the level ``gamma_j`` of the test's confidence bound,
          ``1 - (1 - confidence_level) / (j (j + 1))`` with `bound_test_spending` (by default
          with the control variate), else `confidence_level` (by default in the classic check);
        * ``half_width`` (float64): ``h = z * s / sqrt(n)``, with ``z`` the ``level``-quantile of
          the standard normal distribution (``0`` for ``n = 1`` and for a sample without spread);
        * ``certified_gap`` (float64): the gap that the confidence bound of the test certifies,
          ``(v - (m - h)) / |v|`` for a maximization and ``((m + h) - v) / |v|`` for a
          minimization (``NaN`` for ``v = 0``); a test passes when it is at most
          `gap_tolerance`;
        * ``variance_ratio`` (float64): as ``variance_ratio`` in :attr:`summary`, for the sample
          of the test (``test_variance_ratio`` of its row);
        * ``passed`` (bool): whether the test passed; the status of its row in :attr:`summary`
          is then ``"BOUNDS_CONVERGED"``.

        The frame is built from the recorded tests on every access (a new frame) and can be read
        while a ``solve(background=True)`` run is in progress. pandas is imported on first use.

        See Also
        --------
        summary : the rows of all iterations.
        plot_convergence : the tests with their error bars ``m ± h``.

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7)
        >>> opt.solve()
        'BOUNDS_CONVERGED'
        >>> tests = opt.convergence_tests
        >>> tests.columns.tolist()[:4]
        ['trigger', 'number', 'optimistic_bound', 'sample_size']
        >>> bool(tests["passed"].iloc[-1]), int(tests.index[-1]) == len(opt.summary)
        (True, True)
        """
        import pandas as pd
        rows = list(self._tests)
        frame = pd.DataFrame({c: [r[c] for r in rows] for c, _ in _TEST_COLUMNS}, columns=[c for c, _ in _TEST_COLUMNS],
                             index=pd.Index([r["iteration"] for r in rows], name="iteration", dtype="int64"))
        return frame.astype(dict(_TEST_COLUMNS))

    def plot_convergence(self, *, x="iteration", ax=None, figsize=None, confidence=None, ylim="auto",
                         show_fresh=True, legend=True, bound_color=None, policy_color=None):
        """Plot the bounds and the convergence checks over the training (requires matplotlib).

        Draws the columns of :attr:`summary`, with these legend entries for a maximization (a
        minimization swaps upper and lower):

        * "Upper bound": ``optimistic_bound`` (a blue line).
        * "Lower bound": ``policy_value`` of every row, the mean objective of the last
          `window_size` iterations (the window that the screen checks), a statistical bound of the
          optimum from the other side (an orange line).
        * "Convergence check": the estimates of the tests on the test paths, ``test_value`` of the
          rows whose ``fresh_test`` is not ``"NONE"`` (orange dots with error bars).
        * "Confidence band": ``policy_value ± z * std_error``, from the first full window on, as
          the intervals of the checks are very wide before it, with ``z`` the
          `confidence`-quantile of the standard normal distribution.

          Its ends are one-sided normal confidence bounds at the level `confidence`, by default
          `confidence_level`, the level of the screen, so that the end on the side worse for the
          policy is the bound that the screen compares with the target.

          The error bar of a test is ``± h``, its half-width in :attr:`convergence_tests` at the
          level of the test (column ``level``: with the control variate higher for every later
          test, in the classic check `confidence_level`, see `bound_test_spending`), so that its
          end on the side worse for the policy is the bound that the test compared with the
          target. A given `confidence` draws the bars at that level instead.

          The entry names the level of the band, ``gamma = confidence``.
        * "Tolerance": where a convergence check can run (`bound_test`, no risk measure and
          ``max(window_size, min_iterations)`` below `max_iterations`), the band of width
          ``gap_tolerance * |bound|`` on the policy's side of the bound, the target of the
          convergence check: a check stops the run when the end of its error bar on the side worse
          for the policy lies inside it.

        With a risk measure other than ``"expectation"`` the bound refers to the risk-adjusted
        objective ("Upper bound (risk-adjusted)") while the policy estimate is the mean objective
        ("Policy value"), so the two need not meet. With `control_variate` the estimates use the
        adjusted objectives, and their bands are narrower by the square root of
        ``variance_ratio``. The plot can be drawn while a ``solve(background=True)`` run is in
        progress.

        The bounds, the checks and the bands carry their legend labels, so lines added afterwards
        with a ``label`` join them in a new legend
        (``ax.axhline(v, ls=":", label="reference"); ax.legend(loc="lower right")``).

        Parameters
        ----------
        x : {"iteration", "seconds"}, default "iteration"
            The x axis: the iteration or the cumulative training time (column ``seconds``).
        ax : matplotlib.axes.Axes, optional
            Axes to draw on (default: new axes of a new figure).
        figsize : tuple, optional
            Size of a new figure.
        confidence : float, optional
            Level of the one-sided normal bounds at the ends of the band, in ``(0, 1)`` (default:
            `confidence_level`, 0.95: ``z = 1.645``), the level of the screen. Given, it is also
            the level of the error bars of the tests, which by default show the level of each
            test (column ``level`` of :attr:`convergence_tests`).
        ylim : str, tuple or None, default "auto"
            ``"auto"`` frames the training: with ``K`` the last iteration and ``w`` the
            `window_size`, the y-range covers the bound and the policy estimates of the
            iterations from ``max(w, min(ceil(K / 10) + w, ceil(K / 2)))`` on (from
            ``ceil(K / 2)`` while ``K < w``), with 6 % of their span added below and above.

            ``ceil(K / 10) + w`` is the first iteration whose window of the last ``w`` forward
            objectives lies after the first tenth of the iterations, and the frame covers at least
            the second half of the run. The first bounds, and the estimates whose windows still
            hold the first forward paths, are far off and leave the view.

            The bands and the error bars do not set the range: a band widened by one outlying
            forward path would zoom out, and narrow bands would zoom in on the noise of the
            estimate.

            ``None`` shows all values (matplotlib's limits). A pair sets the limits.
        show_fresh : bool, default True
            Mark the estimates of the convergence checks: a dot with its error bar drawn over it
            in a darker shade, with caps (visible also when the bar is shorter than the dot),
            clipped at the top and the bottom of the axes but not at the sides, so that the dot
            at the last iteration is complete.
        legend : bool or str, default True
            ``True``: a legend above the axes, in one row or, when that is wider than the axes,
            in columns of related entries (the bound and its tolerance, the estimate and its band,
            the checks); a matplotlib location such as ``"lower right"``: a legend inside the axes;
            ``False``: no legend.
        bound_color, policy_color : str, optional
            Colors of the bound and of the policy estimate (a name of
            :func:`fast_sddp.plotting.get_color` or any matplotlib color; default: the blue
            and orange of :mod:`fast_sddp.plotting`).

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on, styled by :func:`fast_sddp.plotting.style_axes`; empty axis
            labels are set (``"iteration"`` or ``"training time (seconds)"``, ``"objective"``).

        Raises
        ------
        ValueError
            Before the first iteration, or for an invalid `x`, `confidence` or `ylim`.
        TypeError
            For a `confidence` that is not a number or a `show_fresh` that is not a bool.

        See Also
        --------
        summary : the plotted table.
        forward_objective : the objective of every forward pass.
        Simulation.plot_stage_objective : plots of simulated paths.
        fast_sddp.plotting.style_axes : the same look for panels drawn by hand.

        Examples
        --------
        Not executed here (needs matplotlib and a display or a file)::

            opt.solve()
            ax = opt.plot_convergence()
            ax.figure.savefig("convergence.pdf", bbox_inches="tight")

            # the training next to the cumulative profit of the policy
            # on 10,000 paths of the process
            import matplotlib.pyplot as plt
            sim = opt.policy.simulate(10000, process=demand, seed=2)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
            opt.plot_convergence(ax=ax1)
            sim.plot_stage_objective(cumsum=True, ax=ax2)
        """
        from .plotting import _plot_convergence
        x = check_choice(x, "x", ("iteration", "seconds"))
        half_widths = None
        if confidence is None:
            confidence = self._options.confidence_level
            # the bars at the level of each test: the half-widths of the tests, row by row
            half_widths = np.array([t["half_width"] for t in self._tests], dtype=float)
        else:
            confidence = check_float(confidence, "confidence", 0.0, 1.0)
            if not 0.0 < confidence < 1.0:
                raise ValueError("confidence must lie strictly between 0 and 1, got %r" % (confidence,))
        if not (isinstance(ylim, str) and ylim == "auto") and ylim is not None:
            if isinstance(ylim, str) or len(ylim) != 2:
                raise ValueError("ylim must be 'auto', None or a pair (bottom, top), got %r" % (ylim,))
        check_bool(show_fresh, "show_fresh")
        o = self._options
        return _plot_convergence(self.summary, window_size=o.window_size, maximize=self._sddp.maximize,
                                 risk_adjusted=self.options["risk_measure"] != "expectation", confidence=confidence,
                                 x=x, ax=ax, figsize=figsize, ylim=ylim, show_fresh=show_fresh, legend=legend,
                                 bound_color=bound_color, policy_color=policy_color,
                                 tolerance=o.gap_tolerance if self._check_can_run() else None,
                                 half_widths=half_widths)

    def _check_can_run(self):
        """Whether a convergence check can run: `bound_test`, no risk measure and iterations left
        after ``max(window_size, min_iterations)`` (not for a fixed iteration count)."""
        o = self._options
        return (o.bound_test and o.risk_type == "expectation"
                and max(o.window_size, o.min_iterations) < o.max_iterations)

    @property
    def policy(self):
        """The :class:`Policy` of the current value functions.

        A new, light-weight :class:`Policy` object on every access; it is a view on the
        optimizer, so it reflects any later training (keep one object and reuse it in loops).
        """
        return Policy(self)

    def optimistic_bound(self):
        """The SDDP bound: the objective of the first-stage problem(s) under the current value
        functions (an upper bound for maximization, a lower bound for minimization).

        Solves the stage-0 problem of every root node with the current cuts (the GIL is
        released) and waits while a background training runs. Equals the ``optimistic_bound``
        of the last summary row (up to rounding in the last digits) when no training happened
        since.

        Before any training the value functions are empty and the result is the optimum of
        stage 0 alone (with artificial bounds where the stage-0 LP is unbounded). "Optimistic"
        because the value functions over-estimate what the future can bring (rewards) or
        under-estimate what it costs (costs), so the bound is never worse than the optimal value
        on the lattice.

        Returns
        -------
        float
            The probability-weighted objective (stage-0 objective plus discounted value
            function) of the stage-0 problems of all root nodes, in the problem's sense; with a
            risk measure it bounds the risk-adjusted objective.

        See Also
        --------
        summary : the bound after every iteration (``optimistic_bound``).
        Policy.simulate : estimates the value of the policy, to compare with the bound.

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=20)
        >>> status = opt.solve()
        >>> bound = opt.optimistic_bound()
        >>> bool(abs(bound - opt.summary["optimistic_bound"].iloc[-1])
        ...      < 1e-9 * abs(bound))
        True
        """
        with self._lock:
            return self._sddp.optimistic_bound()

    @property
    def lattice(self):
        """The scenario :class:`~fast_sddp.Lattice` (the given one, or the one built from the process).

        Save it with :meth:`Lattice.save` next to a value-function file, and pass it to other
        optimizers of the same problem (for example to compare settings on the same lattice).
        """
        return self._lattice

    @property
    def process(self):
        """The attached process (the `process` given to the constructor), or ``None`` when that was
        a :class:`~fast_sddp.Lattice`.

        It provides the forward paths of `forward_on_process` and the expectations of ``avg()``
        coefficients at states that are not lattice nodes. :meth:`Policy.simulate` samples from
        the lattice unless it is given a process (``process=...``), for example this one for an
        out-of-sample evaluation.
        """
        return self._process

    @property
    def problem(self):
        """The :class:`~fast_sddp.DecisionProblem` the optimizer was built for.

        The stage LPs were compiled at construction; changes to the problem afterwards do not
        affect this optimizer.
        """
        return self._problem

    @property
    def forward_objective(self):
        """Objective of every training forward pass (user sense), a ``numpy.ndarray``.

        Each entry is the discounted objective of the forward path of one iteration (the
        probability-weighted sum over the nodes of an all-nodes iteration).

        A new float64 array of shape ``(iterations,)``, oldest first, with one entry per
        iteration (``iterations`` is the ``iteration`` of the last summary row). Objectives of
        the test paths of convergence checks are not included. Useful to plot the learning curve
        of the policy at full resolution. With `control_variate` the convergence check screens
        :attr:`adjusted_forward_objective` instead.
        """
        with self._lock:
            return self._sddp.forward_objective()

    @property
    def adjusted_forward_objective(self):
        """Adjusted objective of every training forward pass (user sense), a ``numpy.ndarray``.

        With `control_variate`, entry ``j`` is the forward objective of iteration ``j`` minus
        the discounted sum of the controls ``C_t`` of its path (see the class Notes): the
        surrogates at the nodes the path visits, at its incoming resources, minus their
        expectations, and at stage 0 the root value minus the probability-weighted root values.

        The surrogates are those stored before the path was drawn (tangents of earlier backward
        passes, root values of the previous iteration's bound), so each entry has the same
        expectation as the forward objective. The first entry equals the forward objective
        (nothing is stored yet, all controls are 0).

        The window of the convergence check and the ``policy_value`` of its rows use these
        values. Where no control applies the entry is the forward objective itself: with
        ``forward_on_process=True`` and with ``forward_pass="all_nodes"``. Without
        `control_variate`, the same values as :attr:`forward_objective`.

        A new float64 array of shape ``(iterations,)``, oldest first; it reads under the lock of
        the optimizer, so it waits while a background training runs an iteration.
        """
        with self._lock:
            return self._sddp.adjusted_forward_objective()

    def evaluate_control_variate(self, sample_size=1000, *, seed=None, tangents=None, exact=False):
        """Diagnostic: evaluates the current policy on lattice paths with the control variate.

        The policy is rolled out along `sample_size` paths of the lattice, drawn with `seed` and
        simulated as the test paths of a convergence check (the training is not changed).

        For every path the result holds the discounted objective ``Y`` and the centered controls
        ``C_t`` of stages ``t >= 1``: the surrogate of the realized node (the tightest of its
        stored tangents, see `control_variate_cuts`) minus its expectation over the successors
        of the previous node, both at the incoming resources of the stage, discounted. Stage 0
        holds the root control ``V_0 - bound``.

        The adjusted objectives ``Y - sum_t C_t`` have the same expectation as ``Y``, the
        expected objective of the policy on the lattice, and a smaller variance when the
        surrogates approximate the stage values well. The convergence check with
        ``control_variate=True`` uses the same controls with all stored tangents (and the root
        values of the last bound). The derivation is in the user guide, section "The control
        variate".

        Parameters
        ----------
        sample_size : int, default 1000
            Number of paths (``>= 1``).
        seed : int, optional
            Seed of the paths; ``None`` draws one at random. The paths of a seed do not depend on
            the number of threads.
        tangents : int, optional
            ``None`` (default): all stored tangents of every node. ``0``: none, so the controls of
            the stages after the first are 0. A positive number: the most recent ones, at most
            the stored ones (``control_variate_cuts="last"`` only, whose store has an order).
            Without `control_variate` no tangents are stored, and ``None`` gives zero controls
            at the stages after the first.
        exact : bool, default False
            Also solve every successor of the path's node at the path's state, for the
            transition noise and the local gaps (one LP per successor: expensive).

        Returns
        -------
        dict
            ``"bound"`` (float, the optimistic bound), ``"objective"`` and ``"root_value"`` (arrays
            of shape ``(sample_size,)``), ``"control"`` (shape ``(sample_size, T)``) and
            ``"adjusted"`` (``objective - control.sum(axis=1)``). With `exact` also
            ``"transition"`` and ``"gap"`` (shape ``(sample_size, T)``; stage 0: ``V_0 - bound``
            and 0), with ``objective = bound + transition.sum(axis=1) + gap.sum(axis=1)``, and
            ``"local_gap"`` (``bound + gap.sum(axis=1)``, the adjusted objective of exact
            controls). All values are in the user's sense.

        Raises
        ------
        ValueError
            If `tangents` is positive without ``control_variate=True`` and
            ``control_variate_cuts="last"``.
        RuntimeError
            While a ``solve(background=True)`` run is in progress.
        """
        n = check_int(sample_size, "sample_size", 1)
        o = self._options
        use = -1 if tangents is None else check_int(tangents, "tangents", 0)
        if use > 0 and not (o.control_variate and o.control_variate_cuts == "last"):
            raise ValueError("tangents=%d (the most recent tangents) needs control_variate=True with "
                             "control_variate_cuts='last'" % use)
        s = seed_value(None if seed is None else check_int(seed, "seed", 0))
        exact = check_bool(exact, "exact")
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("evaluate_control_variate() during a solve(background=True) run")
        with self._lock:
            r = self._sddp.evaluate_control_variate(n, s, use, exact)
        r["adjusted"] = r["objective"] - r["control"].sum(axis=1)
        if exact:
            r["local_gap"] = r["bound"] + r["gap"].sum(axis=1)
        return r

    @property
    def num_replay_solves(self):
        """Number of LP solves made by experience replay so far (``int``; 0 without replay).

        Replay iterations (every `replay_interval`-th iteration) solve every node of a stage at
        every point of the batch of the stage before; these solves are counted here and in the
        ``num_solves`` column of :attr:`summary` (whose ``num_replay_solves`` column holds this
        count at every row). Cumulative since the optimizer was created; readable while a
        ``solve(background=True)`` run is in progress.

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        replay_interval=4, replay_batch_size=3)
        >>> row = opt.iterate(3)               # iterations 1-3: no replay yet
        >>> opt.num_replay_solves
        0
        >>> row = opt.iterate(1)               # iteration 4 replays
        >>> opt.num_replay_solves == row["num_replay_solves"] > 0
        True
        """
        return self._sddp.num_replay_solves()

    def resource_names(self, stage):
        """Names of the time-coupling (resource) variables leaving the stage, in value-function order.

        The resources leaving stage ``t`` are the arguments of the value functions of the stage-
        ``t`` nodes (:class:`ValueFunction`), the keys of :attr:`Solution.shadow_prices` and
        :attr:`Solution.resources`, and the incoming resources of stage ``t + 1``
        (:meth:`Policy.get_solution` with a dict). Names repeat over stages when the model uses
        one name per time-indexed quantity (``"I"`` at every stage).

        Parameters
        ----------
        stage : int
            The stage, ``0 <= stage < num_stages`` of the problem.

        Returns
        -------
        list of str
            Names of the variables of this or earlier stages that appear in constraints of later
            stages; empty for the last stage.

        Raises
        ------
        ValueError
            If the stage is out of range.

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7)
        >>> opt.resource_names(0), opt.resource_names(3)
        (['I'], [])
        """
        return self._sddp.resource_names(check_int(stage, "stage", 0, self._sddp.num_stages - 1))

    @property
    def options(self):
        """The effective options as a ``dict`` keyed by the keyword names of the constructor.

        The values are those in effect after the defaults were applied:

        1. ``num_threads`` is the actual thread count,
        2. the option values are lower-case strings (for example ``cut_selection`` and
           ``risk_measure``),
        3. ``max_iterations`` and ``time_limit`` are ``None`` when unlimited,
        4. ``replay_batch_size`` is ``None`` for the full batch,
        5. ``control_variate`` and ``bound_test_spending`` are the values in effect (by default
           the check spends its error probability exactly when it uses the control variate),
        6. ``seed`` is the given seed (``None`` when none was given), and
        7. ``lp_options`` holds every stage-LP option.

        The arguments that name objects (`problem`, `process`, `lattice`), `nodes_per_stage` and
        `error_dir` are not part of it.

        The dict holds only numbers, strings, booleans, ``None`` and the ``lp_options`` dict, so
        ``json.dumps`` writes it as it is: store it with the results of a run to document it, and
        pass it as keyword arguments (``DynamicOptimizer(problem, process, **options)``) to
        repeat the run's settings. A new dict on every access.

        Examples
        --------
        >>> from fast_sddp import DecisionProblem, DynamicOptimizer, Lattice
        >>> m = DecisionProblem()
        >>> x = m.add_variable(0, "x", lb=0, ub=1, obj=1.0)
        >>> lattice = Lattice.from_arrays("D", values=[[0.0]], transitions=[])
        >>> opt = DynamicOptimizer(m, lattice, cut_selection="DOMINANCE",
        ...                        max_iterations=10)
        >>> o = opt.options
        >>> o["cut_selection"], o["max_iterations"], o["time_limit"], o["seed"]
        ('dominance', 10, None, None)
        >>> again = DynamicOptimizer(m, lattice, **o)
        >>> again.options == o
        True
        """
        o = self._options
        return {
            "discount_factor": o.discount, "num_threads": self._sddp.num_threads,
            "forward_pass": o.forward_pass, "forward_on_process": o.forward_on_process,
            "risk_measure": o.risk_type, "cvar_alpha": o.cvar_alpha, "cvar_lambda": o.cvar_lambda,
            "cut_selection": o.cut_selection, "cut_rejection_threshold": o.cut_rejection_threshold,
            "max_archived_cuts": o.max_archived_cuts, "cut_impact_tolerance": o.cut_impact_tolerance,
            "cut_coef_tolerance": o.cut_coef_tolerance, "activity_window": o.activity_window,
            "replay_interval": o.replay_interval,
            "replay_batch_size": None if o.replay_batch_size == 0 else o.replay_batch_size,
            "replay_selection": o.replay_selection,
            "log_interval": o.log_interval, "min_iterations": o.min_iterations,
            "max_iterations": None if o.max_iterations >= (1 << 30) else o.max_iterations,
            "time_limit": None if math.isinf(o.time_limit) else o.time_limit, "window_size": o.window_size,
            "bound_test": o.bound_test, "gap_tolerance": o.gap_tolerance, "confidence_level": o.confidence_level,
            "bound_test_initial_sample_size": o.bound_test_initial_sample_size,
            "bound_test_precision": o.bound_test_precision, "bound_test_fail_level": o.bound_test_fail_level,
            "bound_test_schedule": o.bound_test_schedule, "bound_test_spending": self._spending(o),
            "bound_test_spacing": o.bound_test_spacing,
            "bound_test_max_sample_size": o.bound_test_max_sample_size, "control_variate": o.control_variate,
            "control_variate_cuts": o.control_variate_cuts, "control_variate_size": o.control_variate_size,
            "per_node_basis": o.per_node_basis, "share_cuts": o.share_cuts, "seed": self._seed,
            "lp_options": {k: getattr(o, attr) for k, (attr, _) in _LP_OPTIONS.items()},
        }

    # --- value functions ---
    def _node_of(self, index):
        """(stage, local index) of a running node index."""
        K = self._lattice.nodes_per_stage
        g = int(index)
        for t, k in enumerate(K):
            if g < k:
                return t, g
            g -= k
        raise ValueError("node index %s out of range" % index)

    def export_value_function(self):
        """The value functions as JSON text.

        A JSON object with one entry per non-leaf node, keyed by the node's running index
        (:attr:`Node.index <fast_sddp.Node.index>`, as a string), holding its active cuts, oldest
        first: ``{node index: [{"objval": value at the anchor, "decision": {resource: anchor
        value}, "gradient": {resource: slope}}, ...]}``.

        A cut is the affine function ``objval + gradient . (x - decision)`` of the resources
        ``x`` leaving the node's stage (names of :meth:`resource_names`). Values are in the
        user's sense (rewards for maximization, costs for minimization) and undiscounted.
        Archived cuts are not exported.

        The key ``"trial_points"`` holds the level-1 state, an object with three keys:

        1. ``"stages"``: ``{stage: {"names": [resource, ...], "points": [[value, ...], ...],
           "stored": [point id, ...]}}``. ``"points"`` is the stage's point table, in id order.
           ``"stored"`` is the point list shared by most nodes of the stage. It is omitted when
           it is the whole table.
        2. ``"nodes"``: ``{node index: [point id, ...]}``, the nodes whose point list differs
           from their stage's.
        3. ``"anchors"``: ``{node index: [point id, ...]}``, the anchor of each exported cut, in
           the same order.

        With cut selection ``"off"`` or ``"dominance"`` the pools keep no point lists, and every
        node is written with its stage's whole point table.

        The export formats all cuts of a stage in one step (seconds for a million cuts) and waits
        while a background training runs. For large value functions the binary files of
        :meth:`save_value_function` are several times smaller and two orders of magnitude faster,
        and they are exact; use JSON for inspection and exchange.

        Returns
        -------
        str
            The JSON text; :meth:`import_value_function` reads it.

        See Also
        --------
        import_value_function : the inverse.
        save_value_function, load_value_function : binary files.
        get_value_function : evaluate the cuts of one node.

        Examples
        --------
        >>> import json
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=20)
        >>> status = opt.solve()
        >>> text = opt.export_value_function()
        >>> sorted(json.loads(text)["0"][0])
        ['decision', 'gradient', 'objval']
        >>> other = DynamicOptimizer(m, opt.lattice)
        >>> other.import_value_function(text)                  # the same bound
        >>> abs(other.optimistic_bound() - opt.optimistic_bound()) < 1e-9
        True
        """
        # The core works in minimization form; sign converts to the user's sense and back.
        sign = -1.0 if self._sddp.maximize else 1.0
        # The text is assembled node by node ('"<node index>": [<cuts>]'), without building the
        # whole document as Python objects first; it equals json.dumps of that document.
        parts = []
        stages, node_points, node_anchors = OrderedDict(), OrderedDict(), OrderedDict()
        # OFF and DOMINANCE pools keep no point lists: every node gets its stage's whole table.
        # The JSON stores the most common point list of a stage once ("stored") and only the
        # nodes whose list differs from it under "nodes".
        keeps_points = self._options.cut_selection in ("level1", "activity")
        with self._lock:
            T = self._sddp.num_stages
            for t in range(T - 1):
                names = self._resource_labels(t)
                K = self._lattice.nodes_per_stage[t]
                pts = self._sddp.points(t)
                if keeps_points:
                    counts, ids = self._sddp.stage_stored_points(t)
                    ids, ends = ids.tolist(), np.cumsum(counts).tolist()
                    lists = [tuple(ids[e - c:e]) for c, e in zip(counts.tolist(), ends)]
                else:
                    lists = [tuple(range(len(pts)))] * K
                counts = {}
                for pl in lists:
                    counts[pl] = counts.get(pl, 0) + 1
                shared = max(counts, key=counts.get) if counts else ()
                entry = OrderedDict([("names", list(names)), ("points", pts.tolist())])
                if list(shared) != list(range(len(pts))):
                    entry["stored"] = list(shared)
                stages[str(t)] = entry
                # All cuts of the stage in one call, formatted in bulk.
                ncuts, anchors, slopes, intercepts, anchor_ids = self._sddp.stage_cuts(t)
                texts = _cut_texts(names, sign * (intercepts + (slopes * anchors).sum(axis=1)), anchors, sign * slopes)
                anchor_ids = anchor_ids.tolist()
                first = self._lattice._inner.global_index(t, 0)
                end = 0
                for i, n in enumerate(ncuts.tolist()):
                    key = str(first + i)
                    begin, end = end, end + n
                    parts.append('"%s": [%s]' % (key, ", ".join(texts[begin:end])))
                    if lists[i] != shared:
                        node_points[key] = list(lists[i])
                    if n:
                        node_anchors[key] = anchor_ids[begin:end]
        tp = OrderedDict([("stages", stages), ("nodes", node_points), ("anchors", node_anchors)])
        parts.append('"trial_points": ' + json.dumps(tp))
        return "{" + ", ".join(parts) + "}"

    def import_value_function(self, value):
        """Replaces value functions by those of JSON text (as :meth:`export_value_function` writes it).

        The value function must come from an optimizer with the same decision problem and
        lattice.

        1. With ``"trial_points"`` (text written by this library) every node is restored: the
           point tables and point lists are rebuilt and the cuts are added through the level-1
           bookkeeping (not cleaned again, not kept active). So the imported value function, its
           active cuts and its values at the stored points equal the exported ones, and further
           training archives and re-activates them like any other cut.
        2. Without ``"trial_points"`` (value functions of other tools): every listed node's cuts
           are replaced, every cut is cleaned (`cut_impact_tolerance`, `cut_coef_tolerance`), its
           anchor becomes a trial point of its node, and it stays active (it is never archived by
           the cut selection). Nodes that are not listed keep their cuts.

        On a stage whose nodes share one value function (`share_cuts`) the stage's first node is
        imported for all of them (an export lists the shared cuts at every node). The import is
        dominated by :func:`json.loads` and waits while a background training runs.

        With ``"trial_points"`` the import clears the surrogates of the control variate as
        :meth:`load_value_function` does. Without them it keeps them (the controls keep
        expectation zero with any surrogates).

        Parameters
        ----------
        value : str, bytes or dict
            The JSON text, or the dict that :func:`json.loads` makes of it.

        Raises
        ------
        ValueError
            For cuts of a node of the last stage, anchors that do not match the cuts, trial-point
            tables of other resources, or node indices out of range.
        KeyError
            For a cut without a value for one of the node's resources.

        See Also
        --------
        export_value_function : the format, and an example.
        load_value_function : the binary counterpart.
        """
        data = json.loads(value) if isinstance(value, (str, bytes)) else value
        if "trial_points" in data:
            self._restore_value_function(data)
            return
        _log.info("value function import without trial points: %d node entries; imported cuts stay active "
                  "(pinned), they are not subject to level-1 selection", len(data))
        sign = -1.0 if self._sddp.maximize else 1.0
        T = self._sddp.num_stages
        with self._lock:
            for key, cuts in data.items():
                t, i = self._node_of(key)
                if t >= T - 1:
                    if cuts:
                        raise ValueError("node %s is a leaf of the decision problem and has no value function" % key)
                    continue
                if i > 0 and self._sddp.shared_pool(t):
                    continue   # the nodes of the stage share node 0's pool (share_cuts)
                names = self._resource_labels(t)
                self._sddp.clear_cuts(t, i)
                for cut in cuts:
                    a = np.array([float(cut["decision"][n]) for n in names])
                    g = sign * np.array([float(cut["gradient"][n]) for n in names])
                    v = sign * float(cut["objval"])
                    self._sddp.add_cut(t, i, a, g, v - float(g @ a))

    def _restore_value_function(self, data):
        """Import with trial points: rebuilds every point table and every pool (see
        import_value_function)."""
        sign = -1.0 if self._sddp.maximize else 1.0
        T = self._sddp.num_stages
        tp = data["trial_points"]
        stages, node_points, node_anchors = tp.get("stages", {}), tp.get("nodes", {}), tp.get("anchors", {})
        K = self._lattice.nodes_per_stage
        # Validate everything before any pool is touched.
        for key, cuts in data.items():
            if key == "trial_points":
                continue
            t, _ = self._node_of(key)
            if t >= T - 1 and cuts:
                raise ValueError("node %s is a leaf of the decision problem and has no value function" % key)
            if cuts and len(node_anchors.get(key, ())) != len(cuts):
                raise ValueError("trial_points: node %s needs one anchor id per cut" % key)
        for key in list(node_points) + list(node_anchors):
            self._node_of(key)
        for key in stages:
            if not 0 <= int(key) < T - 1:
                raise ValueError("trial_points: stage %s has no value function" % key)
        tables = {}
        for t in range(T - 1):
            names = self._resource_labels(t)
            entry = stages.get(str(t), {"names": names, "points": []})
            if list(entry["names"]) != list(names):
                raise ValueError("trial_points: stage %d has resources %s, the model %s" % (t, entry["names"], names))
            pts = np.array(entry["points"], dtype=float).reshape(-1, len(names)) if names else np.zeros((0, 0))
            tables[t] = (names, pts, entry.get("stored"))
        pools = []   # (t, i, point ids, anchor ids, slopes, intercepts)
        for t in range(T - 1):
            names, pts, stored = tables[t]
            shared = list(range(len(pts))) if stored is None else stored
            for i in range(K[t]):
                key = str(self._lattice._inner.global_index(t, i))
                cuts = data.get(key, [])
                n = len(cuts)
                a = np.array([[c["decision"][nm] for nm in names] for c in cuts], dtype=float).reshape(n, -1)
                g = sign * np.array([[c["gradient"][nm] for nm in names] for c in cuts], dtype=float).reshape(n, -1)
                v = sign * np.array([c["objval"] for c in cuts], dtype=float)
                intercepts = v - (g * a).sum(axis=1)     # the export's arithmetic, in reverse
                anchors = np.asarray(node_anchors.get(key, []), dtype=np.int64)
                points = np.asarray(node_points.get(key, shared), dtype=np.int64)
                if n and (anchors.min() < 0 or anchors.max() >= len(pts)
                          or not np.allclose(pts[anchors], a, rtol=1e-12, atol=1e-12)):
                    raise ValueError("trial_points: the anchor ids of node %s do not match the cuts' decisions" % key)
                if len(points) and (points.min() < 0 or points.max() >= len(pts)):
                    raise ValueError("trial_points: node %s refers to a point that is not in its stage table" % key)
                pools.append((t, i, points.astype(np.int32), anchors.astype(np.int32), g, intercepts))
        idle = 0
        with self._lock:
            for t in range(T - 1):
                self._sddp.set_points(t, tables[t][1])
            for t, i, points, anchors, g, intercepts in pools:
                idle += self._sddp.restore_pool(t, i, points, anchors, g, intercepts)
        num_cuts = sum(len(p[5]) for p in pools)
        num_points = sum(len(tables[t][1]) for t in tables)
        _log.info("value function import with trial points: %d cuts, %d trial points; %d cuts are the best at no "
                  "stored point (kept active until demoted)", num_cuts, num_points, idle)

    def save_value_function(self, path, *, include_archive=False):
        """Writes the value functions to a binary file (format "FSDDPVF1") and returns the path.

        The file holds what the JSON export holds (per non-leaf node its active cuts, oldest first,
        the trial-point tables and point lists, the anchor id of every cut) plus the keep flag of
        each cut, with exact intercepts, and with include_archive=True also the archived cuts
        ("level1", "activity" with max_archived_cuts != 0).

        It records the model (stage count, objective sense, resource variables per stage) and the
        lattice (node counts and a hash of the node values and transition probabilities) it
        belongs to, so it can only be loaded into an optimizer with the same model and the same
        lattice (Lattice.save / Lattice.load keep a lattice bit for bit).

        With cut selection "level1" the file also holds the best cut at every stored point, so
        loading needs no recomputation. It also holds the state of the stage LPs that decides
        which of several optimal solutions the simplex method returns: the LP row (slot) of every
        cut, the number of cut rows per stage and the basis of every node.

        A policy loaded from the file therefore makes the same decisions as the saving one, bit
        for bit, for the same paths and thread count.

        The stage LPs of models like the hydro-thermal one are degenerate: on an earlier version
        of that model, without this state about one path in six differed in its decisions. On an
        earlier version of the Brazilian case this added about 11 % to the file.

        Use it to checkpoint a long training, to continue it later or in another process, and to
        evaluate a trained policy without training again. On that version of the Brazilian case
        the file was 3.7 times smaller than the JSON export and written and read more than 100
        times faster.

        The file carries an XXH64 checksum of its content, so any damaged or truncated file is
        rejected when it is loaded. The checksum adds a few milliseconds per save and load. The
        GIL is released while the file is written. The call waits for a running
        ``solve(background=True)`` to end.

        Parameters
        ----------
        path : str or os.PathLike
            File name (used as given; no extension is added). The file is written to
            ``<path>.part`` first and renamed when complete, so an interrupted save never leaves
            a truncated file under `path`.
        include_archive : bool, default False
            Also write the archived cuts (only ``"level1"`` and ``"activity"`` with
            `max_archived_cuts` ``!= 0`` have any), so that a continued training can re-activate
            them.

        Returns
        -------
        str
            The path written.

        Raises
        ------
        RuntimeError
            If the file cannot be written.

        See Also
        --------
        load_value_function : the inverse.
        Lattice.save : store the lattice the file belongs to.
        export_value_function : JSON text instead of a binary file.

        Examples
        --------
        >>> import os, tempfile
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, Lattice, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=20)
        >>> status = opt.solve()
        >>> with tempfile.TemporaryDirectory() as d:
        ...     lattice_file = opt.lattice.save(os.path.join(d, "case.lattice"))
        ...     vf_file = opt.save_value_function(os.path.join(d, "case.vf"))
        ...     # later, possibly in another process:
        ...     opt2 = DynamicOptimizer(m, Lattice.load(lattice_file))
        ...     info = opt2.load_value_function(vf_file)
        >>> opt2.optimistic_bound() == opt.optimistic_bound()   # exact
        True
        >>> info["num_cuts"] > 0
        True
        >>> a = opt.policy.simulate(200, seed=3).stage_objective
        >>> b = opt2.policy.simulate(200, seed=3).stage_objective
        >>> # the same decisions
        >>> bool((a == b).all())
        True
        >>> # continue training
        >>> opt2.iterate(10)["iteration"]
        10
        """
        path = os.fspath(path)
        with self._lock:
            self._sddp.save_value_function(path, bool(include_archive))
        return path

    def load_value_function(self, path):
        """Replaces the value functions by those of a file written by save_value_function.

        Raises RuntimeError when the file belongs to another model or lattice, has another format
        version or is truncated or corrupt. The optimizer is unchanged then.

        Otherwise every node is restored as by the JSON import with trial points (every saved
        active cut is active, the values at all stored points and the bound equal the saved
        optimizer's, exactly), archived cuts in the file are restored as archived ("level1",
        "activity") or skipped ("off", "dominance"), and further training treats the cuts like
        its own.

        Returns a dict with the file's cut selection rule and the numbers of cuts, archived cuts
        and trial points. The GIL is released while the file is read and the pools are rebuilt.

        The file also restores the LP rows of the cuts and the basis of every node, so that a fresh
        optimizer with the same model, lattice and options simulates exactly like the saving one
        (same decisions for the same paths and thread count).

        The loading optimizer may use other options than the saving one (cut selection, risk
        measure, stopping rules, threads). Only the model and the lattice must match. Only files
        of this library's format version are read. The summary and the forward objectives are not
        part of the file: the loaded optimizer starts its own :attr:`summary`, and a continued
        training draws other forward paths than the saving optimizer would have.

        Neither are the surrogates of the control variate (`control_variate`): a load clears
        those that depend on the replaced value functions (the stored tangents of the stages
        ``1 .. T-2`` and the root values; the tangents of the last stage, whose problem has no
        value function, stay), so the controls of these stages are 0 until the next iterations
        store new ones.

        The file and its format do not depend on `control_variate`.

        Parameters
        ----------
        path : str or os.PathLike
            File written by :meth:`save_value_function`.

        Returns
        -------
        dict
            ``cut_selection`` (str, rule of the saving optimizer), ``has_archive`` (bool),
            ``num_cuts``, ``num_archived``, ``num_points`` (ints) and ``num_idle`` (int, restored
            cuts that are the best at no stored point).

        Raises
        ------
        RuntimeError
            If the file does not match this optimizer or cannot be read (see above).

        See Also
        --------
        save_value_function : the inverse.
        Lattice.load : read the lattice the file belongs to.

        Examples
        --------
        The full round trip, including loading into a new optimizer, is the example of
        :meth:`save_value_function`. Loading a checkpoint into an optimizer with other options
        (not executed here)::

            lattice = Lattice.load("case.lattice")
            opt = DynamicOptimizer(problem, lattice, max_iterations=2000,
                                   time_limit=3600, num_threads=16, seed=2)
            # continue the training from the file
            info = opt.load_value_function("case.vf")
            print(info["num_cuts"], opt.optimistic_bound())
            opt.solve()
        """
        with self._lock:
            return self._sddp.load_value_function(os.fspath(path))

    def get_value_function(self, stage, state):
        """Value function of the lattice node nearest to state at the stage.

        The node is the nearest node of the stage in the lattice's (weighted squared Euclidean)
        distance, the same node the policy uses at that state. The returned object is a view: it
        reflects later training.

        Parameters
        ----------
        stage : int
            The stage, ``0 <= stage < num_stages`` of the problem. The nodes of the last stage
            have empty value functions (no future).
        state : State, Node, dict or array_like
            Values of the lattice's state variables (random data, not resources): a
            :class:`~fast_sddp.State` or :class:`~fast_sddp.Node`, a dict by name, or values in the
            order of :attr:`Lattice.names <fast_sddp.MarkovProcess.names>`.

        Returns
        -------
        ValueFunction
            Evaluate it with :meth:`ValueFunction.get_value` and
            :meth:`ValueFunction.get_slope` at resource levels (order of
            :meth:`resource_names`).

        Raises
        ------
        ValueError
            If the stage is beyond the decision problem or the lattice.
        KeyError
            If a dict or state lacks a state variable.

        See Also
        --------
        ValueFunction, resource_names, Lattice.nearest_node

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=20)
        >>> status = opt.solve()
        >>> vf = opt.get_value_function(1, {"demand": 22.0})
        >>> vf.resource_names
        ['I']
        >>> # stock left over is worth something
        >>> bool(vf.get_value([30.0]) > vf.get_value([0.0]))
        True
        """
        node = self._lattice.nearest_node(stage, state)
        if stage >= self._sddp.num_stages:
            raise ValueError("stage %d is beyond the decision problem" % stage)
        return ValueFunction(self, node.stage, node.local_index)


def _cut_texts(names, objvals, decisions, gradients):
    """JSON texts of cuts, one string per cut: '{"objval": v, "decision": {name: x, ...},
    "gradient": {name: g, ...}}', formatted exactly as json.dumps formats the same dict.

    One %-format per cut over a row of floats (``%r`` is Python's float repr, which json.dumps
    uses), so no dict is built per cut.
    """
    if len(objvals) == 0:
        return []
    values = np.column_stack([objvals, decisions, gradients])
    if not np.isfinite(values).all():
        # json.dumps writes NaN and Infinity where %r writes nan and inf: format such cuts as dicts
        return [json.dumps({"objval": float(v), "decision": dict(zip(names, map(float, a))),
                            "gradient": dict(zip(names, map(float, g)))})
                for v, a, g in zip(objvals, decisions, gradients)]
    pairs = ", ".join(json.dumps(nm).replace("%", "%%") + ": %r" for nm in names)
    fmt = '{"objval": %r, "decision": {' + pairs + '}, "gradient": {' + pairs + '}}'
    return [fmt % tuple(row) for row in values.tolist()]


class ValueFunction:
    """Piecewise-linear value function of one node (expected future objective after the stage as
    a function of the resources leaving it; order of resource_names(stage)).

    The value function is the maximum of its cuts in minimization form; for a maximization
    problem it is reported as the minimum of the corresponding (concave) cuts. It is a view on
    the optimizer: it reflects later training.

    The value at a resource level ``x`` approximates the expected objective of the stages after
    the node's stage (risk-adjusted with a risk measure), given the node and the resources ``x``
    leaving its stage. It is not multiplied by the discount factor. The stage problem adds
    ``discount_factor`` times this value.

    For a maximization problem it is an over-estimate (an outer approximation from above), for a
    minimization problem an under-estimate. Obtain instances with
    :meth:`DynamicOptimizer.get_value_function`. The constructor is internal.

    Parameters
    ----------
    optimizer : DynamicOptimizer
        The optimizer.
    stage : int
        The stage.
    local_index : int
        Index of the node within the stage.

    Attributes
    ----------
    stage : int
        The stage.
    resource_names : list of str
        Names of the resources, in the order of the arguments of :meth:`get_value`.

    See Also
    --------
    DynamicOptimizer.get_value_function, DynamicOptimizer.export_value_function
    Solution.shadow_prices : the slope at the resources a stage solution leaves.

    Examples
    --------
    >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
    ...                        IndependentProcess, NormalDist, rand)
    >>> m = DecisionProblem("inventory")
    >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
    >>> for t in range(1, 4):
    ...     I = m.add_variable(t, "I", lb=0, ub=100)
    ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
    ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
    ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
    ...     sold = s <= I_prev
    ...     I_prev = I
    >>> demand = IndependentProcess("demand",
    ...                             distribution=NormalDist(mean=20.0, std=4.0),
    ...                             initial_state=20.0)
    >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
    ...                        max_iterations=20)
    >>> status = opt.solve()
    >>> vf = opt.get_value_function(0, {"demand": 20.0})
    >>> vf.resource_names, vf.size > 0, len(vf) == vf.size
    (['I'], True, True)
    >>> value, slope = vf.get_value([25.0]), vf.get_slope([25.0])
    >>> # the cuts are an upper bound (maximization):
    >>> # the tangent at 25 lies above the function
    >>> bool(vf.get_value([30.0]) <= value + 5.0 * slope[0] + 1e-9)
    True
    """

    def __init__(self, optimizer, stage, local_index):
        self._opt = optimizer
        self.stage = stage
        self._i = local_index
        self.resource_names = optimizer.resource_names(stage)

    @property
    def size(self):
        """Number of active cuts (``int``; archived cuts are not counted); ``len(vf)`` is the same."""
        with self._opt._lock:
            return self._opt._sddp.num_cuts(self.stage, self._i)

    def _tight(self, resources):
        """Value and slope of the highest cut at the resources (minimization form, in which the
        core stores the cuts of both senses; the oldest cut on exact ties), evaluated in the core
        without copying the cuts."""
        x = np.asarray(resources, dtype=float).reshape(-1)
        with self._opt._lock:
            hit = self._opt._sddp.cut_value(self.stage, self._i, x)
        if hit is None:
            return None, None, x
        return hit[0], hit[1], x

    def get_value(self, resources):
        """Value of the approximation at the given resources.

        The cuts are evaluated in the compiled core (no copy of the cuts); cost per call is a few
        microseconds plus the number of cuts.

        Parameters
        ----------
        resources : array_like
            Resource values in the order of :attr:`resource_names` (one value per resource; a
            scalar for a single resource is accepted).

        Returns
        -------
        float
            Expected future objective (user sense, undiscounted); ``0.0`` without cuts.

        See Also
        --------
        get_slope
        """
        v, _, _ = self._tight(resources)
        if v is None:
            return 0.0
        return float(-v if self._opt._sddp.maximize else v)

    def get_slope(self, resources):
        """Gradient of the approximation at the given resources (the slope of the tightest cut).

        At a kink (several cuts tight at the point) it is the slope of one of the tight cuts: the
        one whose computed value is tightest, the oldest on exact ties. This is a supergradient
        (maximization) or subgradient (minimization), but other tight cuts have other slopes, and
        any convex combination of them is a slope of the value function as well.

        Parameters
        ----------
        resources : array_like
            Resource values in the order of :attr:`resource_names`.

        Returns
        -------
        list of float
            One slope per resource (user sense: change of the future reward, or cost, per unit
            of the resource); zeros without cuts.

        See Also
        --------
        get_value
        Solution.shadow_prices : the same slope at the resources of a stage solution.
        """
        _, g, _ = self._tight(resources)
        if g is None:
            return [0.0] * len(self.resource_names)
        return [float(v) for v in (-g if self._opt._sddp.maximize else g)]

    def clear(self):
        """Remove all cuts of the node.

        The node's value function becomes empty (value 0), which changes the policy and the bound
        of the optimizer; further training adds cuts again. On a stage whose nodes share one
        value function (`share_cuts`) this clears it for all of them. Mainly useful in experiments, for
        example to study the effect of one node's value function.
        """
        with self._opt._lock:
            self._opt._sddp.clear_cuts(self.stage, self._i)

    def __len__(self):
        return self.size


class Solution:
    """Solution of one stage problem at one state: decisions, duals, shadow prices, state, stage
    objective.

    Returned by :meth:`Policy.get_solution` and :meth:`Policy.get_first_stage_solution` (and by
    the same methods of :class:`LookaheadPolicy`, where the stage problem is the horizon LP of the
    remaining stages and ``V`` below its deterministic future). All values are in the user's
    sense (rewards for maximization, costs for minimization).

    The core returns the values as arrays; the name-keyed dictionaries are built on first access,
    so that rolling a policy forward stage by stage pays only for what it reads.

    Sign conventions, for a stage problem with objective
    ``stage_objective + discount_factor * V(x)`` (``V`` the value function of the node, ``x``
    the resources leaving the stage):

    * :attr:`duals`: rate of change of :attr:`objective` per unit increase of the right-hand
      side of a named constraint, where the right-hand side is the constant side after all
      variable terms were moved to the left (as ``str(constraint)`` prints it). For a
      maximization a positive dual means that relaxing a ``<=`` row raises the reward; for a
      minimization a negative dual means that it lowers the cost.
    * :attr:`shadow_prices`: slope of ``V`` at ``x`` per resource, the marginal future reward
      (or cost) of one more unit of the resource leaving the stage, not multiplied by the
      discount factor. ``NaN`` while the node's value function has no cuts (before training).

      ``V`` is piecewise linear, and an LP optimum often lies at a kink, where several cuts are
      tight. The shadow price is then the slope of one of them (the cut whose computed value is
      tightest at ``x``, the one in the lowest LP slot on exact ties).

      The marginal value that the LP's duals imply (for example the dual of a balance constraint
      that carries the resource) can lie anywhere between the slopes of the tight cuts, so the
      two can differ at a kink.

    The dictionaries are cached: every access returns the same ``OrderedDict``. A
    :class:`Solution` does not change when the optimizer trains further; solve again for
    updated values.

    Parameters
    ----------
    stage : int
        The stage.
    names : tuple of list of str
        Names of the stage's stored variables, named constraints and resources.
    values : tuple
        The core solution: arrays of decisions, duals, shadow prices and resource values, the
        stage objective and the objective.
    state : State
        The state the problem was solved at.

    Attributes
    ----------
    stage : int
        The stage.
    state : State
        The values of the random data the problem was solved at.
    stage_objective : float
        Immediate objective of the stage (its reward or cost), undiscounted.
    objective : float
        Objective of the stage problem: the stage objective plus the discounted future value.

    See Also
    --------
    Policy.get_solution, Policy.get_first_stage_solution
    Simulation : the same quantities along many paths, as arrays.

    Examples
    --------
    >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
    ...                        IndependentProcess, NormalDist, rand)
    >>> m = DecisionProblem("inventory")
    >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
    >>> for t in range(1, 4):
    ...     I = m.add_variable(t, "I", lb=0, ub=100)
    ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
    ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
    ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
    ...     sold = s <= I_prev
    ...     I_prev = I
    >>> demand = IndependentProcess("demand",
    ...                             distribution=NormalDist(mean=20.0, std=4.0),
    ...                             initial_state=20.0)
    >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
    ...                        max_iterations=20)
    >>> status = opt.solve()
    >>> first = opt.policy.get_first_stage_solution()
    >>> list(first.decisions), list(first.shadow_prices), first.stage
    (['I'], ['I'], 0)
    >>> second = opt.policy.get_solution(1, {"demand": 25.0}, resources=first)
    >>> sorted(second.decisions), sorted(second.duals)
    (['I', 'b', 's'], ['balance'])
    >>> second.decisions["s"]                    # sells the whole demand
    25.0
    >>> future = (opt.get_value_function(1, second.state)
    ...           .get_value(list(second.resources.values())))
    >>> bool(abs(second.objective - second.stage_objective - future) < 1e-6)
    True
    """

    def __init__(self, stage, names, values, state):
        self.stage = stage
        self.state = state
        self._names = names
        decisions, duals, shadow, x_out, self.stage_objective, self.objective = values
        self._values = (decisions, duals, shadow, x_out)
        self._x_out = x_out
        self._dicts = [None] * 4

    def _dict(self, k):
        """Name -> value dictionary k (0 decisions, 1 duals, 2 shadow prices, 3 resources)."""
        if self._dicts[k] is None:
            names = self._names[min(k, 2)]
            self._dicts[k] = OrderedDict(zip(names, self._values[k].tolist()))
        return self._dicts[k]

    @property
    def decisions(self):
        """Variable name -> value for the stored variables of the stage (``OrderedDict``).

        Stored variables are the named ones (or those with ``report=True``) of this
        stage, in creation order; values are floats in the variables' units.
        """
        return self._dict(0)

    @property
    def duals(self):
        """Constraint name -> dual value for the named constraints of the stage (``OrderedDict``).

        Constraints with ``report`` set (named ones) of this stage; the sign convention is given
        in the class description (derivative of :attr:`objective` with respect to the
        right-hand side, user sense).
        """
        return self._dict(1)

    @property
    def shadow_prices(self):
        """Resource name -> marginal value of one more unit of the resource leaving the stage (the
        slope of the value function's tightest cut at the chosen resource levels; at a kink the
        slope of one of the tight cuts, see the class description; ``OrderedDict``).

        Keys are the names of :meth:`DynamicOptimizer.resource_names` of the stage (empty at
        the last stage); values are in objective units per resource unit, user sense,
        undiscounted, ``NaN`` while the node has no cuts.
        """
        return self._dict(2)

    @property
    def resources(self):
        """Resource name -> value leaving the stage (``OrderedDict``); pass the solution to
        :meth:`Policy.get_solution` of the next stage to continue from it.

        The keys are those of :attr:`shadow_prices`. A modified copy of this dict can be passed
        to :meth:`Policy.get_solution` instead of the solution, for example to study the policy
        at other resource levels.
        """
        return self._dict(3)

    def __str__(self):
        lines = ["Solution(stage=%d, stage_objective=%s, objective=%s)" % (self.stage, self.stage_objective,
                                                                      self.objective)]
        for title, d in (("decisions", self.decisions), ("duals", self.duals), ("shadow_prices", self.shadow_prices)):
            if d:
                lines.append("  %s: %s" % (title, ", ".join("%s=%g" % kv for kv in d.items())))
        lines.append("  state: %r" % self.state)
        return "\n".join(lines)

    __repr__ = __str__


def _incoming_resources(stage, resources, names_of):
    """x_in of a stage solve from `resources`: the previous stage's Solution (its array is used as
    it is) or a dict by name (names_of(stage - 1) gives the order); None at stage 0."""
    if stage == 0:
        return None
    if resources is None:
        raise ValueError("stage %d needs the incoming resources (resources=)" % stage)
    if isinstance(resources, Solution) and resources.stage == stage - 1:
        return resources._x_out
    d = resources.resources if isinstance(resources, Solution) else dict(resources)
    names = names_of(stage - 1)
    missing = [n for n in names if n not in d]
    if missing:
        raise KeyError("the incoming resources lack %s" % ", ".join(missing))
    return np.array([float(d[n]) for n in names])


def _paths_array(paths, names):
    """Paths as a float64 array (n, T, dim) in the order of names: a TimeSeriesSample is matched by
    name (columns it has beyond names are ignored), an array (n, T) is accepted for one state
    variable. A C-contiguous float64 array is returned as it is (no copy)."""
    if isinstance(paths, TimeSeriesSample):
        data = paths._data
        if list(paths.names) != list(names):
            missing = [n for n in names if n not in paths.names]
            if missing:
                raise ValueError("the paths lack the state variables %s" % ", ".join(missing))
            data = data[:, :, [paths.names.index(n) for n in names]]
        return np.ascontiguousarray(data, dtype=np.float64)
    data = np.asarray(paths, dtype=np.float64)
    if data.ndim == 2 and len(names) == 1:
        data = data[:, :, None]
    return np.ascontiguousarray(data)


class Policy:
    """The policy defined by the optimizer's current value functions.

    At stage ``t`` and state ``x`` the policy solves the stage problem with the random data of
    ``x`` and the value function of the lattice node nearest to ``x``. Obtain it from
    :attr:`DynamicOptimizer.policy`; it reflects later training of the optimizer.

    The state does not have to be a lattice node, so the policy can be evaluated on the lattice
    (in sample), on the continuous process the lattice was built from, on another process, or on
    observed data (out of sample). The three evaluation methods:

    * :meth:`simulate` without a process: paths of the lattice (in sample; the mean total
      objective is comparable with the bound);
    * :meth:`simulate` with ``process``: paths sampled from a process (out of sample, the honest
      estimate of the policy's value on the real process);
    * :meth:`simulate_paths`: given paths, for example historical data, or the same sampled
      paths for several policies (common random numbers for comparisons).

    :meth:`get_first_stage_solution` and :meth:`get_solution` solve single stage problems, for
    example to implement the policy step by step as data arrive. All values are in the problem's
    sense. The policy object is cheap; its methods wait while the optimizer trains in the
    background.

    Parameters
    ----------
    optimizer : DynamicOptimizer
        The optimizer.

    See Also
    --------
    DynamicOptimizer.policy : how to obtain it.
    Solution, Simulation : the results.

    Examples
    --------
    Training and an in-sample and out-of-sample evaluation:

    >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
    ...                        IndependentProcess, NormalDist, rand)
    >>> m = DecisionProblem("inventory")
    >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
    >>> for t in range(1, 4):
    ...     I = m.add_variable(t, "I", lb=0, ub=100)
    ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
    ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
    ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
    ...     sold = s <= I_prev
    ...     I_prev = I
    >>> demand = IndependentProcess("demand",
    ...                             distribution=NormalDist(mean=20.0, std=4.0),
    ...                             initial_state=20.0)
    >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
    ...                        max_iterations=20)
    >>> status = opt.solve()
    >>> policy = opt.policy
    >>> # lattice paths
    >>> in_sample = policy.simulate(1000, seed=1)
    >>> out_of_sample = policy.simulate(1000, process=demand, seed=1)
    >>> in_sample.stage_objective.shape, out_of_sample.stage_objective.shape
    ((1000, 4), (1000, 4))
    >>> gap = (in_sample.total_objective.mean()
    ...        - out_of_sample.total_objective.mean())

    Implementing the policy along observed demands:

    >>> observed = [20.0, 18.5, 23.0, 21.0]
    >>> sol = policy.get_first_stage_solution()
    >>> for t in range(1, policy.num_stages):
    ...     sol = policy.get_solution(t, {"demand": observed[t]}, resources=sol)
    >>> sol.stage, sol.decisions["s"] <= observed[3]
    (3, True)
    """

    def __init__(self, optimizer):
        self._opt = optimizer
        self._num_stages = optimizer._sddp.num_stages
        self._lattice_core = None
        self._solution_names = {}       # stage -> names of decisions, duals and resources

    def _core(self, process=None):
        """Core policy handle (on the lattice, or on the given core process). The handle on the
        lattice is created once; it reads the optimizer's current value functions at every call."""
        if process is not None:
            return self._opt._sddp.policy(process)
        if self._lattice_core is None:
            self._lattice_core = self._opt._sddp.policy(None)
        return self._lattice_core

    @property
    def num_stages(self):
        """Number of stages ``T`` of the decision problem, an ``int`` (valid stages ``0 .. T-1``)."""
        return self._num_stages

    def get_first_stage_solution(self, state=None):
        """Stage-0 solution at the given state (default: the root node, or the most probable root).

        The here-and-now decision of the multi-stage problem: with the default state, the stage-0
        decisions of :attr:`Solution.decisions` are what the trained policy recommends today.

        Parameters
        ----------
        state : State, Node, dict or array_like, optional
            Values of the state variables at stage 0 (a dict by name, or values in the order of
            the lattice's names).

        Returns
        -------
        Solution
            The stage-0 solution; pass it to :meth:`get_solution` for stage 1.

        See Also
        --------
        get_solution

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=20)
        >>> status = opt.solve()
        >>> first = opt.policy.get_first_stage_solution()
        >>> first.state.to_dict(), round(first.decisions["I"], 1)   # doctest: +SKIP
        ({'demand': 20.0}, 30.2)
        >>> bool(abs(first.objective - opt.optimistic_bound()) < 1e-6)   # one root
        True
        """
        if state is None:
            roots = self._opt.lattice.root_nodes
            state = max(roots, key=lambda n: n.unconditional_probability)
        return self.get_solution(0, state)

    def get_solution(self, stage, state, *, resources=None):
        """Stage problem at a state; `resources` gives the incoming resources: the previous stage's
        Solution or a dict {resource name: value} (ignored at stage 0).

        Parameters
        ----------
        stage : int
            The stage.
        state : State, Node, dict or array_like
            Values of the state variables (random data) at the stage. Coefficients are evaluated
            at these values; the value function is that of the nearest node.
        resources : Solution or dict, optional
            Incoming resources (required for ``stage > 0``): the :class:`Solution` of the
            previous stage, or a dict with the resource values by name (the names of
            :meth:`DynamicOptimizer.resource_names` of the previous stage).

        Returns
        -------
        Solution
            Decisions, duals, shadow prices, resources, stage objective and objective of the
            stage.

        Raises
        ------
        ValueError
            If ``stage > 0`` and no incoming resources are given, or the stage is out of range.
        KeyError
            If the dict lacks a resource, or the state lacks a state variable.
        RuntimeError
            If the stage LP is infeasible at the given state and resources.

        See Also
        --------
        get_first_stage_solution, simulate, simulate_paths

        Notes
        -----
        The solve takes the optimizer's lock and releases the GIL; the Python overhead per call
        is a few microseconds on top of the LP solve. Passing the previous stage's
        :class:`Solution` (rather than a dict) avoids building the resource dictionary.

        Examples
        --------
        Rolling the policy forward along a given path of states:

        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=20)
        >>> status = opt.solve()
        >>> policy = opt.policy
        >>> observed = [20.0, 15.0, 30.0, 22.0]
        >>> sol = policy.get_first_stage_solution()
        >>> for t in range(1, policy.num_stages):
        ...     sol = policy.get_solution(t, {"demand": observed[t]}, resources=sol)
        >>> sol.stage
        3

        Incoming resources given as a dict (what-if analysis):

        >>> policy.get_solution(2, {"demand": 20.0},
        ...                     resources={"I": 0.0}).decisions["s"]
        0.0
        """
        stage = check_int(stage, "stage", 0, self._num_stages - 1)
        lat = self._opt.lattice
        x = state_vector(state, lat.names)
        x_in = _incoming_resources(stage, resources, self._opt._sddp.resource_names)
        names = self._solution_names.get(stage)
        if names is None:
            names = self._solution_names[stage] = self._core().solution_names(stage)
        with self._opt._lock:
            values = self._core().solve(stage, x, x_in)
        return Solution(stage, names, values, State(x, lat.names, stage=stage))

    def _process_for(self, process, T):
        """Core process for simulations off the lattice (None: on the lattice)."""
        if process is None:
            return None
        if not isinstance(process, MarkovProcess):
            raise TypeError("process must be a MarkovProcess")
        self._opt._check_names(process)
        return process._build(DynamicOptimizer._process_stages(process, T))

    def simulate(self, sample_size=100, *, num_stages=None, seed=None, process=None, num_threads=None):
        """Simulates the policy along sample_size paths of the lattice (or of a process).

        Each path starts at stage 0 and applies the policy stage by stage, passing the resources
        on. On the lattice, paths follow the transition probabilities and use the node values;
        with a process, the stage problems use the sampled values (out-of-sample evaluation) and
        the value functions of the nearest nodes.

        On the lattice a path starts at a root node drawn by the root probabilities. With a
        process it starts at the process's initial state (fixed or drawn).

        The mean of :attr:`Simulation.total_objective` on the lattice estimates the value of the
        policy on the lattice, which a converged training brings close to the bound (for an
        undiscounted, risk-neutral problem). On the process it estimates the value on the process,
        which is what the policy achieves in practice if the process is a good model. No cuts are
        added.

        The paths are distributed over the threads with per-path random streams, so with a seed
        the result is identical for any `num_threads` (with the optimizer's default
        ``per_node_basis=True``; without it, repeated simulations agree for the same thread
        count). The GIL is released.

        Ctrl-C stops the simulation: the paths being evaluated are finished, no further path is
        started, and :class:`KeyboardInterrupt` is raised (there is no partial result). The
        optimizer and the policy stay usable.

        Parameters
        ----------
        sample_size : int, default 100
            Number of paths (``>= 1``).
        num_stages : int, optional
            Number of stages to simulate, ``1 <= num_stages <= num_stages`` of the problem
            (default: all stages of the problem).
        seed : int, optional
            Non-negative seed; ``None`` draws one from the operating system. The same seed gives
            the same paths, so two policies of the same lattice (or process) simulated with the
            same seed are compared on the same paths.
        process : MarkovProcess, optional
            Process to sample the paths from, with the same state variable names in the same
            order as the lattice (usually the process the lattice was built from). A
            :class:`~fast_sddp.TimeSeriesSample` replays its stored paths (round-robin, or drawn
            with replacement when its :attr:`~fast_sddp.TimeSeriesSample.bootstrap` property is
            set); use :meth:`simulate_paths` to evaluate every stored path exactly once.
        num_threads : int, optional
            Threads (``>= 1``; default: all cores).

        Returns
        -------
        Simulation
            ``sample_size`` paths of ``num_stages`` stages; arrays of shape
            ``(sample_size, num_stages)``.

        Raises
        ------
        TypeError
            If `process` is not a :class:`~fast_sddp.MarkovProcess`.
        ValueError
            If its state variable names differ from the lattice's, or an argument is out of
            range.
        RuntimeError
            If a stage LP is infeasible at a sampled state.
        KeyboardInterrupt
            On Ctrl-C (or another SIGINT) during the simulation, after the running paths.

        See Also
        --------
        simulate_paths : evaluation on given paths.
        Simulation : the result.

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=20)
        >>> status = opt.solve()
        >>> # in sample (lattice)
        >>> sim = opt.policy.simulate(1000, seed=1)
        >>> sim.sample_size, sim.num_stages
        (1000, 4)
        >>> bound = opt.optimistic_bound()
        >>> bool(abs(sim.total_objective.mean() - bound) < 0.1 * abs(bound))
        True
        >>> oos = opt.policy.simulate(1000, process=demand, seed=1)   # out of sample
        >>> oos.state["demand"].shape
        (1000, 4)
        >>> same = opt.policy.simulate(1000, process=demand, seed=1, num_threads=1)
        >>> # thread-count independent
        >>> bool((same.stage_objective == oos.stage_objective).all())
        True
        """
        n = check_int(sample_size, "sample_size", 1)
        T = self._num_stages if num_stages is None else check_int(num_stages, "num_stages", 1, self._num_stages)
        proc = self._process_for(process, T)
        core = self._core(proc)
        s = seed_value(seed)
        nt = num_threads_value(num_threads)
        with self._opt._lock:
            core.reset_stop()
            sim = _run_interruptible(lambda: core.simulate(n, T, nt, s), core.request_stop, reraise=True)
        return Simulation(sim)

    def simulate_paths(self, paths, *, num_stages=None, num_threads=None):
        """Evaluates the policy along given paths: ndarray (n, T, dim) in lattice name order, or a
        TimeSeriesSample (columns matched by name).

        Used for out-of-sample tests on historical data or on paths shared between several
        policies.

        Every path is evaluated exactly once, in order: path ``i`` of the input is path ``i`` of
        the result. At stage ``t`` the stage problem is solved with the coefficients evaluated at
        the path's values ``paths[i, t]`` and the value function of the nearest lattice node,
        starting from the path's stage-0 values (they need not equal the lattice root).

        No random numbers are drawn, so the result depends only on the paths (and is the same for
        any `num_threads`).

        **Input layout.** The array has shape ``(n, T_paths, dim)``: paths first, then stages,
        then the state variables in the order of the lattice's names (``opt.lattice.names``). A
        C-contiguous float64 array is read in place without a copy (for example
        :attr:`TimeSeriesSample.values <fast_sddp.TimeSeriesSample.values>`, or the result of
        :meth:`MarkovProcess.simulate <fast_sddp.MarkovProcess.simulate>`). Any other dtype or
        memory layout is converted first.

        For a single state variable an array ``(n, T_paths)`` is accepted. To evaluate one
        historical series, pass it as one path: ``(1, T_paths, dim)``. A
        :class:`~fast_sddp.TimeSeriesSample` is matched by name: its columns may be in any order,
        and columns the lattice does not have are ignored.

        The GIL is released. Ctrl-C stops the evaluation after the paths being evaluated and
        raises :class:`KeyboardInterrupt` (no partial result), as in :meth:`simulate`.

        Parameters
        ----------
        paths : numpy.ndarray or TimeSeriesSample
            The paths; with one state variable an array ``(n, T)`` is accepted.
        num_stages : int, optional
            Stages to simulate (default: the shorter of the path length and the problem). Must not
            exceed the path length nor the number of stages of the problem.
        num_threads : int, optional
            Threads (``>= 1``; default: all cores).

        Returns
        -------
        Simulation
            ``n`` paths of ``num_stages`` stages; :attr:`Simulation.state` holds the given path
            values.

        Raises
        ------
        ValueError
            If a :class:`~fast_sddp.TimeSeriesSample` lacks a state variable of the lattice.
        RuntimeError
            If `num_stages` exceeds the path length or the number of stages of the problem, the
            array has the wrong number of state variables, or a stage LP is infeasible.
        KeyboardInterrupt
            On Ctrl-C (or another SIGINT) during the evaluation, after the running paths.

        See Also
        --------
        simulate : sampled paths.
        TimeSeriesSample.from_df, TimeSeriesSample.from_csv : historical data as paths.

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=20)
        >>> status = opt.solve()
        >>> paths = demand.simulate(500, num_stages=4, seed=11)   # shared paths
        >>> sim = opt.policy.simulate_paths(paths)
        >>> bool((sim.state["demand"] == paths.values[:, :, 0]).all())
        True
        >>> # one observed series, (1, T)
        >>> history = [[20.0, 17.0, 26.0, 19.0]]
        >>> one = opt.policy.simulate_paths(history)
        >>> one.sample_size, one.num_stages, one.state["demand"][0].tolist()
        (1, 4, [20.0, 17.0, 26.0, 19.0])
        """
        data = _paths_array(paths, self._opt.lattice.names)
        T = min(data.shape[1], self._num_stages) if num_stages is None else check_int(num_stages, "num_stages", 1)
        core = self._core()
        nt = num_threads_value(num_threads)
        with self._opt._lock:
            core.reset_stop()
            sim = _run_interruptible(lambda: core.simulate_paths(data, T, nt), core.request_stop, reraise=True)
        return Simulation(sim)


class Simulation:
    """Policy simulation: arrays (sample_size x num_stages) of stage objectives, decisions, duals,
    shadow prices and states; ``df`` is the same data as a DataFrame with rows (path, stage) and
    columns (kind, name).

    Returned by :meth:`Policy.simulate` and :meth:`Policy.simulate_paths`, and by the
    benchmarks (:meth:`Averager.solve`, :meth:`LookaheadPolicy.simulate`,
    :meth:`LookaheadPolicy.simulate_paths`, :meth:`Clairvoyant.simulate`,
    :meth:`Clairvoyant.simulate_paths`). The constructor is internal.

    Entries are ``NaN`` where a quantity does not exist at a stage (for example a variable that is
    defined only at some stages, or shadow prices at the last stage). Stage objectives are the
    undiscounted immediate objectives of the stages (user sense: rewards for a maximization, costs
    for a minimization). Duals and shadow prices follow the conventions of :class:`Solution`.

    All values live in one contiguous float64 block of shape ``(quantities, sample_size,
    num_stages)`` written by the compiled core; the arrays of :attr:`stage_objective`,
    :attr:`decisions`, ... are views of it, and :attr:`df` and :meth:`to_polars` (wide form)
    wrap the same memory, so none of them copies the results. Modifying
    an array modifies the simulation.

    The quantities in block order are: the stage objectives, one series per stored decision
    variable name, per named constraint (duals), per resource name (shadow prices) and per state
    variable.

    Every array of shape ``(sample_size, num_stages)`` is a C-contiguous, writeable float64 view
    of one block row. Use ``.copy()`` for an independent array. The block stays alive as long as
    any view of it (an array, the data frame, a polars frame) is referenced.

    Parameters
    ----------
    result : dict
        The core simulation result (block and names).

    Attributes
    ----------
    sample_size : int
        Number of simulated paths.
    num_stages : int
        Number of stages.

    See Also
    --------
    Policy.simulate, Policy.simulate_paths
    fast_sddp.plotting : options of the plot methods.

    Examples
    --------
    >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
    ...                        IndependentProcess, NormalDist, rand)
    >>> m = DecisionProblem("inventory")
    >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
    >>> for t in range(1, 4):
    ...     I = m.add_variable(t, "I", lb=0, ub=100)
    ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
    ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
    ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
    ...     sold = s <= I_prev
    ...     I_prev = I
    >>> demand = IndependentProcess("demand",
    ...                             distribution=NormalDist(mean=20.0, std=4.0),
    ...                             initial_state=20.0)
    >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
    ...                        max_iterations=20)
    >>> status = opt.solve()
    >>> sim = opt.policy.simulate(500, seed=3)
    >>> sim.stage_objective.shape
    (500, 4)
    >>> # mean inventory per stage
    >>> mean_stock = sim.decisions["I"].mean(axis=0)
    >>> list(sim.df.columns.levels[0])
    ['decisions', 'duals', 'shadow_prices', 'stage_objective', 'state']
    >>> # everything of path 0 at stage 2
    >>> row = sim.df.loc[(0, 2)]
    >>> import numpy as np
    >>> # no future after the last stage
    >>> bool(np.isnan(sim.shadow_prices["I"][:, -1]).all())
    True

    Not executed here (polars and matplotlib)::

        # polars DataFrame, one column per quantity
        sim.to_polars()
        sim.plot_decision("I", kind="fanchart")
    """

    #: Kinds of quantities in block order after the stage objectives, with the key of their names
    #: in the core result.
    _KINDS = (("decisions", "decision_names"), ("duals", "dual_names"), ("shadow_prices", "shadow_names"),
              ("state", "state_names"))

    def __init__(self, result):
        self.sample_size = int(result["N"])
        self.num_stages = int(result["T"])
        self._block = result["block"]                       # (quantities, sample_size, num_stages)
        self._columns = [("stage_objective", "stage_objective")]   # (kind, name) of every block row
        self._stage_objective = self._block[0]
        items = {}
        row = 1
        for kind, key in Simulation._KINDS:
            names = list(result[key])
            items[kind] = {n: self._block[row + k] for k, n in enumerate(names)}
            self._columns.extend((kind, n) for n in names)
            row += len(names)
        self._decisions, self._duals = items["decisions"], items["duals"]
        self._shadow, self._state = items["shadow_prices"], items["state"]
        self._index = None
        self._df = None

    @property
    def stage_objective(self):
        """Stage objectives, ``numpy.ndarray`` of shape ``(sample_size, num_stages)``.

        Immediate (undiscounted) objective of every stage of every path in the problem's sense
        (rewards for a maximization, costs for a minimization). A writeable float64 view of the
        simulation's block.
        """
        return self._stage_objective

    @property
    def total_objective(self):
        """Undiscounted sum of the stage objectives per path, an array of shape ``(sample_size,)``.

        A new float64 array on each access. ``total_objective.mean()`` estimates the policy's
        expected objective; for a discounted problem compare
        ``(stage_objective * discount_factor ** numpy.arange(num_stages)).sum(axis=1)`` with the
        bound instead. The standard error is ``total_objective.std(ddof=1) / sqrt(sample_size)``.
        """
        return self._stage_objective.sum(axis=1)

    @property
    def decisions(self):
        """Variable name -> array ``(sample_size, num_stages)`` of the stored variables.

        One entry per stored variable name (named variables, or ``report=True``); a name
        used at several stages fills those stages, ``NaN`` elsewhere. A ``dict`` in the order of
        the block, whose values are writeable float64 views of the block.
        """
        return self._decisions

    @property
    def duals(self):
        """Constraint name -> array ``(sample_size, num_stages)`` of the duals of named constraints.

        Signs as in :attr:`Solution.duals`; ``NaN`` at stages without a constraint of that name.
        Writeable float64 views of the block.
        """
        return self._duals

    @property
    def shadow_prices(self):
        """Resource name -> array ``(sample_size, num_stages)`` of shadow prices (see :class:`Solution`).

        Slope of the value function's tightest cut at the resources leaving the stage
        (undiscounted, user sense, and at a kink the slope of one of the tight cuts, see
        :class:`Solution`). ``NaN`` at the last stage and where a node had no cuts.

        In the results of the benchmarks (:class:`Averager`, :class:`Clairvoyant`), the dual of
        the equation that carries the resource into the next stage of the deterministic LP (the
        same marginal value under that LP's future). Writeable float64 views of the block.
        """
        return self._shadow

    @property
    def state(self):
        """State variable name -> array ``(sample_size, num_stages)`` of the simulated random data.

        The node values (lattice paths), the sampled values (process paths), the given values
        (:meth:`Policy.simulate_paths`) or the expected path (:meth:`Averager.solve`). Writeable
        float64 views of the block.
        """
        return self._state

    @property
    def paths(self):
        """The simulated states as a :class:`~fast_sddp.TimeSeriesSample`.

        A copy of the state arrays, shape ``(sample_size, num_stages, dim)``; use it as a
        process, to evaluate another policy on exactly these paths with
        :meth:`Policy.simulate_paths`, or to plot and export the paths.
        """
        names = list(self._state)
        return TimeSeriesSample(np.stack([self._state[n] for n in names], axis=2), names)

    @property
    def index(self):
        """Stage labels of :attr:`df` and the plots (default ``RangeIndex`` named ``"stage"``).

        Assign a sequence of ``num_stages`` labels (a ``pandas.Index`` keeps its name, which
        becomes the name of the stage level of :attr:`df`), or use :meth:`set_date_range`.
        Assigning resets the cached :attr:`df`; a wrong length raises :class:`ValueError`. The
        labels are also the ``stage`` column of :meth:`to_polars`.
        """
        import pandas as pd
        return self._index if self._index is not None else pd.RangeIndex(self.num_stages, name="stage")

    @index.setter
    def index(self, index):
        if len(index) != self.num_stages:
            raise ValueError("index must have %d entries" % self.num_stages)
        self._index = index
        self._df = None

    def set_date_range(self, start, *, freq, **kwargs):
        """Label the stages with dates (index level ``"datetime"``).

        Sets :attr:`index` to ``pandas.date_range(start, periods=num_stages, freq=freq)``; the
        dates appear in :attr:`df`, :meth:`to_polars` and on the x axis of the plots.

        Parameters
        ----------
        start : str or datetime.datetime
            Date of stage 0.
        freq : str
            pandas frequency string (for example ``"MS"``).
        **kwargs
            Further arguments of :func:`pandas.date_range`.

        Examples
        --------
        ::

            # monthly stages starting in January
            sim.set_date_range("2025-01-01", freq="MS")
            sim.df.xs("2025-03-01", level="datetime")   # all paths in March
        """
        import pandas as pd
        self._index = pd.date_range(start=start, periods=self.num_stages, freq=freq, name="datetime", **kwargs)
        self._df = None

    @property
    def df(self):
        """All results as a ``pandas.DataFrame`` (built once and cached).

        Rows: MultiIndex ``(path, stage)`` (the stage level is named after :attr:`index`).
        Columns: MultiIndex ``(kind, name)`` with kinds ``"stage_objective"`` (name
        ``"stage_objective"``), ``"decisions"``, ``"duals"``, ``"shadow_prices"`` and ``"state"``;
        ``df.decisions`` selects all decisions, ``df.stage_objective`` the stage objectives.

        The frame wraps the simulation's block without copying it (a column of the frame is a row
        of the block); pandas operations that modify the frame in place modify the simulation.

        Shape ``(sample_size * num_stages, quantities)``, all columns float64, rows ordered path
        by path. pandas is imported on first use; the frame is cached and rebuilt only after
        :attr:`index` changes.

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=20)
        >>> status = opt.solve()
        >>> sim = opt.policy.simulate(500, seed=3)
        >>> df = sim.df
        >>> df.shape
        (2000, 7)
        >>> # total objective per path
        >>> df.stage_objective.groupby(level="path").sum().shape
        (500, 1)
        >>> df.decisions.columns.tolist()
        ['I', 'b', 's']
        """
        if self._df is None:
            import pandas as pd
            values = self._block.reshape(len(self._columns), -1).T      # (sample_size * num_stages, quantities), a view
            idx = self.index
            stage_name = idx.name if getattr(idx, "name", None) else "stage"
            rows = pd.MultiIndex.from_product([range(self.sample_size), idx], names=["path", stage_name])
            self._df = pd.DataFrame(values, index=rows, columns=pd.MultiIndex.from_tuples(self._columns), copy=False)
        return self._df

    def to_polars(self, *, long=False, kinds=None):
        """The results as a ``polars.DataFrame`` (requires the optional package polars).

        Parameters
        ----------
        long : bool, default False
            ``False`` (wide form): one row per path and stage with the columns ``path``,
            ``stage`` and one float column per quantity, named ``"stage_objective"`` and
            ``"<kind>.<name>"`` (for example ``"decisions.v_SE"``, ``"shadow_prices.v_SE"``,
            ``"state.inflow_SE"``). The float columns share the simulation's memory where polars
            can take a numpy array without copying (contiguous float64, the case here).

            ``True`` (long or tidy form): one row per path, stage and quantity with the columns
            ``path``, ``stage``, ``kind``, ``name`` (both ``polars.Enum``) and ``value``. Entries
            that do not exist at a stage (``NaN``) are left out. The long form is built by copying.
        kinds : sequence of str, optional
            Quantities to include, a subset of ``"stage_objective"``, ``"decisions"``,
            ``"duals"``, ``"shadow_prices"`` and ``"state"`` (default: all).

        Returns
        -------
        polars.DataFrame
            ``stage`` holds the labels of :attr:`index` when they were set (for example dates),
            otherwise the stage numbers.

            ``path`` and the stage numbers are Int32 columns; the wide form has one Float64
            column per quantity, the long form ``kind`` and ``name`` as ``polars.Enum`` and
            ``value`` as Float64.

        Raises
        ------
        ImportError
            If polars is not installed.
        ValueError
            If `kinds` contains an unknown kind.

        See Also
        --------
        df : the pandas frame (also without a copy).

        Examples
        --------
        >>> from fast_sddp import (DecisionProblem, DynamicOptimizer,
        ...                        IndependentProcess, NormalDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
        >>> for t in range(1, 4):
        ...     I = m.add_variable(t, "I", lb=0, ub=100)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=NormalDist(mean=20.0, std=4.0),
        ...                             initial_state=20.0)
        >>> opt = DynamicOptimizer(m, demand, nodes_per_stage=10, seed=7,
        ...                        max_iterations=20)
        >>> status = opt.solve()
        >>> sim = opt.policy.simulate(500, seed=3)
        >>> import polars as pl
        >>> wide = sim.to_polars()
        >>> wide.columns[:4], wide.height
        (['path', 'stage', 'stage_objective', 'decisions.I'], 2000)
        >>> per_stage = (wide.group_by("stage").agg(pl.col("decisions.I").mean())
        ...              .sort("stage"))
        >>> tidy = sim.to_polars(long=True, kinds=["decisions"])
        >>> tidy.columns
        ['path', 'stage', 'kind', 'name', 'value']
        >>> # s exists at stages 1..3
        >>> tidy.filter(pl.col("name") == "s").height
        1500
        """
        import polars as pl
        all_kinds = ("stage_objective",) + tuple(k for k, _ in Simulation._KINDS)
        wanted = all_kinds if kinds is None else tuple(kinds)
        unknown = [k for k in wanted if k not in all_kinds]
        if unknown:
            raise ValueError("unknown kinds %s (choose from %s)" % (unknown, ", ".join(all_kinds)))
        rows = [r for r, (kind, _) in enumerate(self._columns) if kind in wanted]
        flat = self._block.reshape(len(self._columns), -1)                  # (quantities, sample_size * num_stages)
        N, T = self.sample_size, self.num_stages
        path = np.repeat(np.arange(N, dtype=np.int32), T)
        if self._index is None:
            stage = pl.Series("stage", np.tile(np.arange(T, dtype=np.int32), N))
        else:
            stage = pl.Series("stage", list(self._index)).gather(np.tile(np.arange(T, dtype=np.int64), N))
        if not long:
            cols = [pl.Series("path", path), stage]
            for r in rows:
                kind, name = self._columns[r]
                cols.append(pl.Series(kind if kind == "stage_objective" else "%s.%s" % (kind, name), flat[r]))
            return pl.DataFrame(cols)
        # Long form: the selected block rows one after the other, NaN entries dropped.
        n = N * T
        values = flat[rows].reshape(-1)
        keep = ~np.isnan(values)
        kind_codes = np.repeat(np.array([all_kinds.index(self._columns[r][0]) for r in rows], dtype=np.uint32), n)
        names = list(dict.fromkeys(self._columns[r][1] for r in rows))
        name_codes = np.repeat(np.array([names.index(self._columns[r][1]) for r in rows], dtype=np.uint32), n)
        return pl.DataFrame([
            pl.Series("path", np.tile(path, len(rows))[keep]),
            stage.gather(np.flatnonzero(keep) % n),
            pl.Series("kind", list(all_kinds), dtype=pl.Enum(list(all_kinds))).gather(kind_codes[keep]),
            pl.Series("name", names, dtype=pl.Enum(names)).gather(name_codes[keep]),
            pl.Series("value", values[keep]),
        ])

    def _plot(self, y, **options):
        """Plot of a (sample_size, num_stages) array over the index (see fast_sddp.plotting)."""
        from .plotting import _plot
        return _plot(self.index, y, **options)

    def plot_stage_objective(self, *, kind="fanchart", cumsum=False, ax=None, figsize=None, showmeans=True,
                                   alpha=None, cmap="Blues", color=None, num_quantiles=19, means_color=None,
                                   means_linestyle="solid", **kwargs):
        """Plot the stage objectives (requires matplotlib).

        Draws the ``(sample_size, num_stages)`` matrix of :attr:`stage_objective` against
        :attr:`index`; ``NaN`` entries are ignored and matplotlib is imported on first use. The
        other plot methods take the same options.

        Parameters
        ----------
        kind : {"fanchart", "spaghetti", "boxplot"}, default "fanchart"
            Nested quantile bands, one line per path, or one box per stage.
        cumsum : bool, default False
            Plot the cumulative sums over the stages (for example the cumulative objective).
        ax : matplotlib.axes.Axes, optional
            Axes to draw on (default: new axes of a new figure).
        figsize : tuple, optional
            Size of a new figure.
        showmeans : bool, default True
            Add the mean of every stage as a line.
        alpha : float, optional
            Opacity (default: 0.2 for spaghetti lines, ``min(0.9, 1.5 / bands)`` for the bands of
            a fan chart).
        cmap : str, default "Blues"
            Color map of spaghetti lines when no `color` is given.
        color : str, optional
            A color name of :func:`fast_sddp.plotting.get_color` or any matplotlib color
            (default: the blue :data:`fast_sddp.plotting.BLUE` for fan charts and box plots,
            the color map `cmap` for spaghetti lines).
        num_quantiles : int, default 19
            Number of quantile levels of a fan chart (19: the bands 5-95 %, 10-90 %, ...,
            45-55 %).
        means_color : str, optional
            Color of the mean line (default: the orange :data:`fast_sddp.plotting.ORANGE`).
        means_linestyle : str, default "solid"
            Line style of the mean line.
        **kwargs
            Further arguments of the matplotlib function that draws the plot.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on (new axes of a new figure unless `ax` is given), styled by
            :func:`fast_sddp.plotting.style_axes`; empty axis labels are set (the name of
            :attr:`index` and the plotted quantity).

        Raises
        ------
        ValueError
            For an unknown `kind`.

        See Also
        --------
        plot_decision, plot_dual, plot_shadow_price, plot_state
        fast_sddp.plotting.fanchart, fast_sddp.plotting.spaghetti, fast_sddp.plotting.boxplot

        Examples
        --------
        Not executed here (needs matplotlib and a display or a file)::

            # cumulative per path
            ax = sim.plot_stage_objective(kind="spaghetti", cumsum=True)
            ax.figure.savefig("objective.png")
        """
        return self._plot(self._stage_objective, kind=kind, cumsum=cumsum, ax=ax, figsize=figsize, showmeans=showmeans,
                          alpha=alpha, cmap=cmap, color=color, num_quantiles=num_quantiles,
                          means_color=means_color, means_linestyle=means_linestyle,
                          ylabel="cumulative objective" if cumsum else "stage objective", **kwargs)

    def plot_decision(self, name, *, kind="fanchart", cumsum=False, ax=None, figsize=None, showmeans=True,
                            alpha=None, cmap="Blues", color=None, num_quantiles=19, means_color=None,
                            means_linestyle="solid", **kwargs):
        """Plot one decision variable over the stages (see :meth:`plot_stage_objective`).

        Parameters
        ----------
        name : str
            Name of a stored variable (a key of :attr:`decisions`).
        kind, cumsum, ax, figsize, showmeans, alpha, cmap, color, num_quantiles : optional
            Plot options, as for :meth:`plot_stage_objective`.
        means_color, means_linestyle : str, optional
            Style of the mean line, as for :meth:`plot_stage_objective`.
        **kwargs
            Further arguments of the matplotlib function that draws the plot.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.

        Raises
        ------
        KeyError
            If there is no such name.

        See Also
        --------
        plot_stage_objective
        """
        return self._plot(self._decisions[name], kind=kind, cumsum=cumsum, ax=ax, figsize=figsize, showmeans=showmeans,
                          alpha=alpha, cmap=cmap, color=color, num_quantiles=num_quantiles,
                          means_color=means_color, means_linestyle=means_linestyle,
                          ylabel=name, **kwargs)

    def plot_dual(self, name, *, kind="fanchart", cumsum=False, ax=None, figsize=None, showmeans=True,
                        alpha=None, cmap="Blues", color=None, num_quantiles=19, means_color=None,
                        means_linestyle="solid", **kwargs):
        """Plot the dual value of a named constraint (see :meth:`plot_stage_objective`).

        Parameters
        ----------
        name : str
            Name of a named constraint (a key of :attr:`duals`).
        kind, cumsum, ax, figsize, showmeans, alpha, cmap, color, num_quantiles : optional
            Plot options, as for :meth:`plot_stage_objective`.
        means_color, means_linestyle : str, optional
            Style of the mean line, as for :meth:`plot_stage_objective`.
        **kwargs
            Further arguments of the matplotlib function that draws the plot.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.

        Raises
        ------
        KeyError
            If there is no such name.

        See Also
        --------
        plot_stage_objective
        """
        return self._plot(self._duals[name], kind=kind, cumsum=cumsum, ax=ax, figsize=figsize, showmeans=showmeans,
                          alpha=alpha, cmap=cmap, color=color, num_quantiles=num_quantiles,
                          means_color=means_color, means_linestyle=means_linestyle,
                          ylabel="dual of %s" % name, **kwargs)

    def plot_shadow_price(self, name, *, kind="fanchart", cumsum=False, ax=None, figsize=None, showmeans=True,
                                alpha=None, cmap="Blues", color=None, num_quantiles=19, means_color=None,
                                means_linestyle="solid", **kwargs):
        """Plot the shadow price of a resource (see :meth:`plot_stage_objective`).

        Parameters
        ----------
        name : str
            Name of a resource (a key of :attr:`shadow_prices`).
        kind, cumsum, ax, figsize, showmeans, alpha, cmap, color, num_quantiles : optional
            Plot options, as for :meth:`plot_stage_objective`.
        means_color, means_linestyle : str, optional
            Style of the mean line, as for :meth:`plot_stage_objective`.
        **kwargs
            Further arguments of the matplotlib function that draws the plot.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.

        Raises
        ------
        KeyError
            If there is no such name.

        See Also
        --------
        plot_stage_objective
        """
        return self._plot(self._shadow[name], kind=kind, cumsum=cumsum, ax=ax, figsize=figsize, showmeans=showmeans,
                          alpha=alpha, cmap=cmap, color=color, num_quantiles=num_quantiles,
                          means_color=means_color, means_linestyle=means_linestyle,
                          ylabel="shadow price of %s" % name, **kwargs)

    def plot_state(self, name, *, kind="fanchart", cumsum=False, ax=None, figsize=None, showmeans=True,
                         alpha=None, cmap="Blues", color=None, num_quantiles=19, means_color=None,
                         means_linestyle="solid", **kwargs):
        """Plot a state variable of the simulated paths (see :meth:`plot_stage_objective`).

        Parameters
        ----------
        name : str
            Name of a state variable (a key of :attr:`state`).
        kind, cumsum, ax, figsize, showmeans, alpha, cmap, color, num_quantiles : optional
            Plot options, as for :meth:`plot_stage_objective`.
        means_color, means_linestyle : str, optional
            Style of the mean line, as for :meth:`plot_stage_objective`.
        **kwargs
            Further arguments of the matplotlib function that draws the plot.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.

        Raises
        ------
        KeyError
            If there is no such name.

        See Also
        --------
        plot_stage_objective
        """
        return self._plot(self._state[name], kind=kind, cumsum=cumsum, ax=ax, figsize=figsize, showmeans=showmeans,
                          alpha=alpha, cmap=cmap, color=color, num_quantiles=num_quantiles,
                          means_color=means_color, means_linestyle=means_linestyle,
                          ylabel=name, **kwargs)

    def __repr__(self):
        return "Simulation(sample_size=%d, num_stages=%d)" % (self.sample_size, self.num_stages)


#: lp_options keys of the horizon LPs (the stage-LP keys without initial_cut_rows and artificial_bounds)
_HORIZON_LP_OPTIONS = {k: v for k, v in _LP_OPTIONS.items()
                       if k not in ("initial_cut_rows", "artificial_bounds", "scale_cut_rows")}


class _Horizon:
    """The compiled horizon LPs of a problem and a process or lattice, shared by the benchmarks:
    the core object, its stop flag and the stages the core process was built with."""

    def __init__(self, problem, process, update_expectations, discount_factor, num_threads, lp_options,
                 error_dir):
        if not isinstance(problem, DecisionProblem):
            raise TypeError("problem must be a DecisionProblem, got %r" % (problem,))
        if not isinstance(process, MarkovProcess):
            raise TypeError("process must be a MarkovProcess or a Lattice, got %r" % (process,))
        T = problem.num_stages
        if T < 1:
            raise ValueError("the decision problem has no variables")
        if not problem._obj_const._is(0.0):
            warnings.warn("the objective constant %s is not part of the optimization" % problem._obj_const)
        o = _fast_sddp.HorizonOptions()
        _set_lp_options(o, lp_options, _HORIZON_LP_OPTIONS, "the horizon LPs")
        o.update_expectations = update_expectations
        self.discount = check_float(discount_factor, "discount_factor", 0.0, 1.0)
        if self.discount == 0.0:
            raise ValueError("discount_factor must lie in (0, 1], got 0.0 (the stages after the first of a horizon "
                             "LP would have no weight: their decisions arbitrary, their duals undefined)")
        o.discount = self.discount
        o.num_threads = num_threads_value(num_threads)
        o.error_dir = tempfile.gettempdir() if error_dir is None else os.fspath(error_dir)
        self.problem = problem
        self.process = process
        # Stages the core process is built with (None for a lattice): Policy.simulate builds a
        # process for its own number of stages, and the paths of some processes (a state-space
        # model draws the hidden path first) depend on that number.
        self.built_stages = None
        if isinstance(process, Lattice):
            proc, lat = None, process._inner
        else:
            self.built_stages = DynamicOptimizer._process_stages(process, T)
            proc, lat = process._build(self.built_stages), None
        self.core = _fast_sddp.HorizonSolver(problem._inner, proc, lat, o)
        self.names = list(process.names)
        self.num_stages = T
        self.lock = threading.RLock()

    def run(self, target):
        """Runs a core call that may take long: Ctrl-C stops it and raises KeyboardInterrupt."""
        with self.lock:
            self.core.reset_stop()
            return _run_interruptible(target, self.core.request_stop, reraise=True)

    def paths(self, paths):
        """Given paths as a float64 array (n, T_paths, dim) of at least num_stages stages."""
        data = _paths_array(paths, self.names)
        if data.ndim != 3:
            raise ValueError("paths must be an array (n, T, dim) or a TimeSeriesSample")
        return data


class Averager:
    """Benchmarks that replace the random future by its expectation: the expected-value problem
    (:meth:`~Averager.solve`) and the rolling-horizon lookahead policy (:attr:`~Averager.policy`).

    Both solve deterministic multi-stage LPs ("horizon LPs") in the compiled core, without value
    functions:

    1. The *expected-value* (EV) problem is one LP over all stages with every random coefficient
       evaluated at the expected states, the classical "deterministic" problem of a stochastic
       program.
    2. The *lookahead* policy (rolling horizon, model predictive control) solves at every stage
       of a simulation one LP over the remaining stages, with the observed data of the current
       stage and the future replaced by its expectation, implements the decisions of the current
       stage, and solves again at the next stage.

    They are the natural benchmarks of an SDDP policy: the difference of the simulated values on
    the same paths shows what the stochastic model gains over planning with point forecasts (the
    value of the stochastic solution).

    * :attr:`policy` (a bound): the :class:`LookaheadPolicy` decides at stage ``t`` from the
      observed data of stages ``0 .. t`` only (it is non-anticipative), so its expected cost,
      like that of every implementable policy, is an **upper bound on the optimal expected cost**
      of a minimization (a lower bound on the optimal expected reward of a maximization); its
      simulated mean estimates that bound.
    * :meth:`solve` (a bound only under conditions): the EV value lies below the mean of the
      :class:`Clairvoyant` solutions of a minimization (above it for a maximization),
      ``EV <= clairvoyant mean <= optimum``, when

      1. random coefficients occur only in right-hand sides and bounds,
      2. each of them is an affine function of the state variables (no ``min``, ``max``,
         ``exp``, ``ind`` or products of state variables), and
      3. the expected states are exact (a lattice, or a process whose conditional means are
         affine, see "Expectations").

      The optimal value is then a convex function of the states, and Jensen's inequality
      applies. Otherwise, for example with random objective coefficients or matrix entries, or
      with ``rand.max(rand("d"), 0)`` on a right-hand side, there is no such relation, and the
      EV value is a reference point only.

    For a minimization the benchmarks line up as (the first inequality under the conditions
    above)::

        EV  <=  clairvoyant mean  <=  optimal expected cost
            <=  expected cost of any policy
                (SDDP policy, lookahead policy)

    and an SDDP run adds its optimistic bound (a lower bound) and its simulated policy (an upper
    bound): the optimum lies between ``max(SDDP bound, clairvoyant mean)`` and the cheaper of
    the two simulated policies. For a maximization all inequalities flip.

    **On which uncertainty model.** Every bound refers to the process or lattice it is computed
    on. On a lattice, the EV value and the lookahead policy bracket the optimum of the lattice
    problem, the problem whose bound an SDDP run on that lattice reports. On a process they
    bracket the optimum on the process, against which an SDDP policy is measured with
    ``Policy.simulate(process=...)``.

    Paths are sampled with the streams of :meth:`Policy.simulate`: the same seed gives the same
    paths on the same lattice or process, so the lookahead policy, the clairvoyant solutions and
    an SDDP policy can be compared path by path (paired comparisons have a much smaller standard
    error than independent ones).

    **Expectations.** On a lattice, conditional expectations ``E[x_s | x_t]`` are exact
    (transition probabilities; a state that is not a node uses the nearest node), and the
    expected path of the EV problem consists of the unconditional expectations of every stage.

    For a process, ``E[x_s | x_t]`` is :meth:`MarkovProcess.expected_path` from ``x_t``. It is
    exact

    1. for ``"linear"``, ``"multiplicative"`` and ``"log"`` autoregressive models (``"log"``
       with normal errors: the lognormal moments of the Gaussian recursion of the logarithm),
    2. for ``"geometric"`` ones with lognormal errors,
    3. for independent processes and
    4. for state-space models with linear rows over a linear hidden process.

    It is the plug-in approximation ``E[x_{s+1} | x_s = E[x_s]]`` for ``"geometric"`` models with
    other errors and geometric rows of a state-space model. The EV path is the expected path from
    the initial state.

    Parameters
    ----------
    problem : DecisionProblem
        The problem: continuous variables, linear objective; random coefficients name state
        variables of `process`.
    process : MarkovProcess or Lattice
        Source of the random data: it provides the expectations, and the lookahead policy
        samples its paths from it. Its number of stages must be at least that of the problem.
    update_expectations : bool, default True
        Lookahead policy: ``True`` re-conditions the forecast of the future on the observed
        state at every stage (``E[x_s | x_t]``, model predictive control, the stronger
        benchmark); ``False`` keeps the forecast made at the beginning (the expected path of the
        EV problem) for the future stages. The data of the current stage are always the observed
        ones.
    discount_factor : float, default 1.0
        Discount factor ``gamma`` in ``(0, 1]``: stage ``s`` of an LP that starts at stage ``t``
        is weighted by ``gamma ** (s - t)``. Simulated stage objectives stay undiscounted (compute
        ``(sim.stage_objective * gamma ** numpy.arange(sim.num_stages)).sum(axis=1)`` for
        discounted totals). ``gamma = 0`` is not accepted: the later stages of an LP would have
        no weight, their decisions would be arbitrary and their undiscounted duals undefined.
    num_threads : int, optional
        Threads (``>= 1``) of all runs (default: all cores). Results do not depend on it.
    lp_options : dict, optional
        Options of the horizon LPs, with the keys and types of
        :class:`DynamicOptimizer`'s `lp_options` (``scaling``, ``primal_tolerance``,
        ``dual_tolerance``, ``perturbation``, ``steepest_edge``, ``coefficient_rounding``,
        ``max_simplex_iterations``, ``log_level``); ``initial_cut_rows``, ``artificial_bounds``
        and ``scale_cut_rows`` do not apply and, like unknown keys, give a warning. The defaults
        are those of the stage LPs.
    error_dir : str or os.PathLike, optional
        Directory into which an LP that cannot be solved is written as an MPS file; default: the
        system temporary directory (:func:`tempfile.gettempdir`).

    Raises
    ------
    TypeError
        If `problem` or `process` has the wrong type.
    ValueError
        For a discount factor outside ``(0, 1]``, a problem without variables, or a process
        without conditional expectations (a :class:`TimeSeriesSample`, a
        :class:`StateSpaceModel` without its hidden states, a log or multiplicative
        autoregressive model with a non-normal error); :class:`Clairvoyant` accepts those.
    RuntimeError
        If the problem cannot be compiled, names state variables that `process` does not have,
        or has more stages than it.

    Warns
    -----
    UserWarning
        For a non-zero objective constant and for `lp_options` keys that do not apply.

    See Also
    --------
    LookaheadPolicy : the rolling-horizon policy.
    Clairvoyant : the perfect-foresight bound.
    DynamicOptimizer : SDDP, the stochastic solution these benchmarks bracket.

    Notes
    -----
    **Horizon LPs.** The LP of the stages ``t .. T-1`` places the stage problems of the
    :class:`DynamicOptimizer` side by side: the resources leaving a stage enter the next one
    through linking equations, whose duals are reported as shadow prices.

    A shadow price is the marginal value of one more unit of a resource carried into the next
    stage under the LP's deterministic future, the counterpart of the slope of an SDDP value
    function. At a kink of that future value, it is one of its subgradients. Duals and shadow
    prices are undiscounted, in the units of their stage, and in the problem's sense like those
    of :class:`Solution`.

    One LP per thread serves all paths. Only its random data change between paths. Every solve
    starts from a basis that does not depend on the thread schedule (the optimal basis of the EV
    problem restricted to the remaining stages), so results are identical for any number of
    threads. A failing LP is retried with other simplex variants, then written to `error_dir` and
    reported as :class:`RuntimeError`.

    **Cost.** The lookahead policy solves ``T`` LPs per path, of ``T - t`` stages at stage ``t``
    (about ``T / 2`` times the work of a clairvoyant path), plus ``T`` reference solves once per
    object. The GIL is released during all solves; Ctrl-C stops a run after the paths being
    solved and raises :class:`KeyboardInterrupt`.

    Examples
    --------
    An inventory problem (maximization of the trading margin): stock bought at one stage is sold
    at the next, up to the demand and a storage capacity of 20; kept stock costs 0.05 per stage.
    The demand is autoregressive. On a lattice, an SDDP run on the same lattice fits between the
    benchmarks:

    >>> from fast_sddp import (AutoregressiveModel, Averager, Clairvoyant,
    ...                        DecisionProblem, DynamicOptimizer, Lattice,
    ...                        NormalDist, rand)
    >>> m = DecisionProblem("inventory")
    >>> I_prev = m.add_variable(0, "I", lb=0, ub=20, obj=-0.9)
    >>> for t in range(1, 6):
    ...     I = m.add_variable(t, "I", lb=0, ub=20, obj=-0.05)
    ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
    ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
    ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
    ...     sold = s <= I_prev
    ...     I_prev = I
    >>> demand = AutoregressiveModel("demand", initial_state=20.0,
    ...                              lag_coefficients=0.6,
    ...                              error=NormalDist(mean=8.0, std=2.0))
    >>> lattice = Lattice.from_process(demand, num_stages=6, nodes_per_stage=10,
    ...                                placement_sample_size=5000,
    ...                                transition_sample_size=5000, seed=1)
    >>> averager = Averager(m, lattice)
    >>> ev = averager.solve().total_objective[0]
    >>> lookahead = averager.policy.simulate(2000, seed=1).total_objective.mean()
    >>> clairvoyant = (Clairvoyant(m, lattice).simulate(2000, seed=1)
    ...                .total_objective.mean())
    >>> opt = DynamicOptimizer(m, lattice, seed=1, max_iterations=60)
    >>> status = opt.solve()
    >>> bound = opt.optimistic_bound()
    >>> # the same 2000 paths
    >>> sddp = opt.policy.simulate(2000, seed=1).total_objective.mean()

    Maximization: the clairvoyant mean and the SDDP bound are upper bounds of the optimal expected
    reward, the two simulated policies lower bounds (up to sampling error); with random data in
    bounds only, the EV value lies above the clairvoyant mean:

    >>> upper, lower = min(clairvoyant, bound), max(sddp, lookahead)
    >>> bool(ev >= clairvoyant), bool(lower <= upper), bool(sddp > lookahead)
    (True, True, True)

    The lookahead policy on the continuous process, on given paths (for example historical
    data):

    >>> paths = demand.simulate(100, num_stages=6, seed=3)
    >>> Averager(m, demand).policy.simulate_paths(paths).decisions["s"].shape
    (100, 6)
    """

    def __init__(self, problem, process, *, update_expectations=True, discount_factor=1.0, num_threads=None,
                 lp_options=None, error_dir=None):
        self._update = check_bool(update_expectations, "update_expectations")
        self._h = _Horizon(problem, process, self._update, discount_factor, num_threads, lp_options, error_dir)
        if not self._h.core.has_expectations():
            raise ValueError("Averager needs conditional expectations of the process, which %s does not provide (for "
                             "example a TimeSeriesSample, or a StateSpaceModel without its hidden states); use a "
                             "lattice, or Clairvoyant only" % type(process).__name__)

    @property
    def problem(self):
        """The :class:`~fast_sddp.DecisionProblem` (compiled at construction; later changes do not
        affect this object)."""
        return self._h.problem

    @property
    def process(self):
        """The process or lattice the random data come from."""
        return self._h.process

    @property
    def num_stages(self):
        """Number of stages ``T`` of the decision problem, an ``int``."""
        return self._h.num_stages

    @property
    def discount_factor(self):
        """The discount factor ``gamma`` (``float``)."""
        return self._h.discount

    @property
    def update_expectations(self):
        """Whether the lookahead policy re-conditions its forecasts on the observed state (``bool``)."""
        return self._update

    def solve(self):
        """The expected-value (EV) problem: one deterministic LP over all stages with the random
        coefficients evaluated at the expected states.

        The coefficients of stage ``s`` are evaluated at the expected state ``E[x_s]``: on a
        lattice the probability-weighted mean of the stage's nodes, for a process its expected
        path (:meth:`MarkovProcess.expected_path`). A coefficient that is not affine in the state
        variables (``min``, ``max``, ``exp``, ``ind``, products) is therefore not at its expected
        value: ``max(E[d], 0)`` is not ``E[max(d, 0)]``.

        The LP is solved once. Later calls return a new :class:`Simulation` of the stored
        solution.

        Returns
        -------
        Simulation
            One path (``sample_size == 1``) over all stages: stage objectives (undiscounted;
            their sum, or their discounted sum, is the EV value), decisions, duals, shadow prices
            and the expected path (:attr:`Simulation.state`).

        Raises
        ------
        RuntimeError
            If the EV problem is infeasible or unbounded.

        See Also
        --------
        policy : the rolling-horizon policy built on the same expectations.

        Notes
        -----
        The EV value is a bound only when the random coefficients occur in right-hand sides and
        bounds alone, are affine functions of the state variables, and the expected states are
        exact (a lattice, or a process with affine conditional means such as a ``"linear"`` or
        ``"multiplicative"`` autoregressive model). Then it lies below the clairvoyant mean of a
        minimization (above it for a maximization), see the class description.

        Its first-stage decision is the "deterministic" decision of the problem.

        Examples
        --------
        >>> from fast_sddp import (Averager, Clairvoyant, DecisionProblem,
        ...                        IndependentProcess, UniformDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> # stock bought at stage 0
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=20, obj=-0.9)
        >>> for t in range(1, 4):
        ...     # stock kept, holding cost
        ...     I = m.add_variable(t, "I", lb=0, ub=20, obj=-0.05)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)                   # purchases
        ...     # sales up to the demand
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     # sold from the previous stock
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=UniformDist(low=5.0, high=35.0),
        ...                             initial_state=20.0)
        >>> ev = Averager(m, demand).solve()
        >>> ev.state["demand"][0].tolist()          # the expected demand of every stage
        [20.0, 20.0, 20.0, 20.0]
        >>> ev.decisions["I"][0].tolist()           # stock 20 for each of stages 1 to 3
        [20.0, 20.0, 20.0, 0.0]
        >>> round(float(ev.total_objective[0]), 6)
        10.0

        Random data in bounds only (a maximization): the EV value lies above the clairvoyant mean,
        because a demand above the capacity cannot be served:

        >>> ws = Clairvoyant(m, demand).simulate(2000, seed=2).total_objective.mean()
        >>> bool(ev.total_objective[0] > ws)
        True
        """
        with self._h.lock:
            return Simulation(self._h.core.expected_value())

    @property
    def policy(self):
        """The rolling-horizon :class:`LookaheadPolicy` (a new light-weight object on every access)."""
        return LookaheadPolicy(self)

    def __repr__(self):
        return "Averager(problem=%r, process=%s, update_expectations=%s)" % (
            self._h.problem.name, type(self._h.process).__name__, self._update)


class Clairvoyant:
    """The perfect-foresight (wait-and-see) benchmark: one deterministic LP over all stages per
    path, solved with the whole path known in advance.

    Perfect information can only help, so the expected clairvoyant value is a **lower bound on
    the optimal expected cost** of a minimization (an **upper bound on the optimal expected
    reward** of a maximization) for the uncertainty model the paths come from. With sampled paths
    the mean of :attr:`Simulation.total_objective` estimates it. Its standard error is
    ``total_objective.std(ddof=1) / sqrt(sample_size)``, so the bound holds up to sampling error.

    The clairvoyant solutions are anticipative: there is no policy and no stage-by-stage
    solution. The difference ``SDDP policy cost - clairvoyant mean`` (on the same paths) bounds
    what perfect information could still gain (the expected value of perfect information). The
    class description of :class:`Averager` shows how the benchmarks bracket the optimum together
    with an SDDP run.

    Paths are sampled with the streams of :meth:`Policy.simulate`: the same seed gives the same
    paths as a simulation of a policy (SDDP or lookahead) on the same lattice or process, so
    the results can be compared path by path. Every process is accepted, including a
    :class:`TimeSeriesSample` (which needs no conditional expectations here), as long as the
    problem has no ``avg()`` coefficients.

    Parameters
    ----------
    problem : DecisionProblem
        The problem: continuous variables, linear objective; random coefficients name state
        variables of `process`.
    process : MarkovProcess or Lattice
        Source of the sampled paths. Its number of stages must be at least that of the problem.
    discount_factor : float, default 1.0
        Discount factor ``gamma`` in ``(0, 1]``: stage ``s`` of the LP is weighted by
        ``gamma ** s``. Simulated stage objectives stay undiscounted.
    num_threads : int, optional
        Default threads (``>= 1``) of all runs (default: all cores). Results do not depend on it.
    lp_options : dict, optional
        Options of the horizon LPs, as for :class:`Averager`.
    error_dir : str or os.PathLike, optional
        Directory into which an LP that cannot be solved is written as an MPS file; default: the
        system temporary directory (:func:`tempfile.gettempdir`).

    Raises
    ------
    TypeError
        If `problem` or `process` has the wrong type.
    ValueError
        For a discount factor outside ``(0, 1]`` or a problem without variables.
    RuntimeError
        If the problem cannot be compiled, names state variables that `process` does not have,
        or has more stages than it.

    Warns
    -----
    UserWarning
        For a non-zero objective constant and for `lp_options` keys that do not apply.

    See Also
    --------
    Averager : the expected-value problem and the lookahead policy.
    DynamicOptimizer : SDDP, the stochastic solution these benchmarks bracket.

    Notes
    -----
    The paths are solved in parallel (one LP per thread, only the random data are rewritten
    between paths), every solve starting from the optimal basis of the EV problem (or from the
    all-slack basis when the process has no expectations), so the results do not depend on the
    number of threads.

    One clairvoyant path costs one LP of ``T`` stages. The GIL is released. Ctrl-C stops a run
    after the paths being solved and raises :class:`KeyboardInterrupt`.

    Examples
    --------
    >>> from fast_sddp import (Clairvoyant, DecisionProblem, IndependentProcess,
    ...                        UniformDist, rand)
    >>> m = DecisionProblem("inventory")
    >>> # stock bought at stage 0
    >>> I_prev = m.add_variable(0, "I", lb=0, ub=20, obj=-0.9)
    >>> for t in range(1, 4):
    ...     # stock kept, holding cost
    ...     I = m.add_variable(t, "I", lb=0, ub=20, obj=-0.05)
    ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)                   # purchases
    ...     # sales up to the demand
    ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
    ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
    ...     # sold from the previous stock
    ...     sold = s <= I_prev
    ...     I_prev = I
    >>> demand = IndependentProcess("demand",
    ...                             distribution=UniformDist(low=5.0, high=35.0),
    ...                             initial_state=20.0)
    >>> ws = Clairvoyant(m, demand).simulate(1000, seed=1)
    >>> ws.sample_size, ws.num_stages
    (1000, 4)
    >>> mean = ws.total_objective.mean()
    >>> std_error = ws.total_objective.std(ddof=1) / 1000 ** 0.5
    """

    def __init__(self, problem, process, *, discount_factor=1.0, num_threads=None, lp_options=None,
                 error_dir=None):
        self._h = _Horizon(problem, process, False, discount_factor, num_threads, lp_options, error_dir)

    @property
    def problem(self):
        """The :class:`~fast_sddp.DecisionProblem` (compiled at construction; later changes do not
        affect this object)."""
        return self._h.problem

    @property
    def process(self):
        """The process or lattice the paths come from."""
        return self._h.process

    @property
    def num_stages(self):
        """Number of stages ``T`` of the decision problem, an ``int``."""
        return self._h.num_stages

    @property
    def discount_factor(self):
        """The discount factor ``gamma`` (``float``)."""
        return self._h.discount

    def simulate(self, sample_size=100, *, seed=None, num_threads=None):
        """Perfect-foresight solutions of sample_size sampled paths.

        The paths are sampled from the process or lattice with the streams of
        :meth:`Policy.simulate`, so the same seed gives the same paths as a simulation of a
        policy on the same process or lattice (a :class:`TimeSeriesSample` replays its stored
        paths round-robin, or draws them with replacement when its
        :attr:`~TimeSeriesSample.bootstrap` property is set). Each path's decisions are chosen
        with the whole path known in advance.

        Parameters
        ----------
        sample_size : int, default 100
            Number of paths (``>= 1``).
        seed : int, optional
            Non-negative seed of the sampled paths; ``None`` draws one from the operating system.
        num_threads : int, optional
            Threads (``>= 1``; default: those of the object). Results do not depend on it.

        Returns
        -------
        Simulation
            One path per sampled path over all stages: the stage objectives of the clairvoyant
            decisions (undiscounted, problem's sense), the decisions, the duals of the named
            constraints, the shadow prices of the resources (marginal values in the path's LP,
            ``NaN`` at the last stage) and the path values (:attr:`Simulation.state`).

        Raises
        ------
        ValueError
            If an argument is out of range.
        RuntimeError
            If the LP of a path is infeasible or unbounded (the message names the path and the
            MPS file written to `error_dir`), or if the problem has ``avg()`` coefficients and
            the process provides no conditional expectations (a :class:`TimeSeriesSample`, a
            :class:`StateSpaceModel` without its hidden states).
        KeyboardInterrupt
            On Ctrl-C, after the paths being solved (no partial result).

        See Also
        --------
        simulate_paths : given paths.
        LookaheadPolicy.simulate, Policy.simulate : policies on the same paths (same seed).

        Examples
        --------
        >>> from fast_sddp import (Clairvoyant, DecisionProblem, IndependentProcess,
        ...                        UniformDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> # stock bought at stage 0
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=20, obj=-0.9)
        >>> for t in range(1, 4):
        ...     # stock kept, holding cost
        ...     I = m.add_variable(t, "I", lb=0, ub=20, obj=-0.05)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)                   # purchases
        ...     # sales up to the demand
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     # sold from the previous stock
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=UniformDist(low=5.0, high=35.0),
        ...                             initial_state=20.0)
        >>> ws = Clairvoyant(m, demand).simulate(1000, seed=1)

        With perfect foresight every path sells its whole demand up to the storage capacity:

        >>> import numpy as np
        >>> sales, d = ws.decisions["s"][:, 1:], ws.state["demand"][:, 1:]
        >>> bool(np.allclose(sales, np.minimum(d, 20.0)))
        True
        """
        n = check_int(sample_size, "sample_size", 1)
        s = seed_value(seed)
        nt = num_threads_value(num_threads)
        core = self._h.core
        return Simulation(self._h.run(lambda: core.clairvoyant(n, s, nt)))

    def simulate_paths(self, paths, *, num_threads=None):
        """Perfect-foresight solutions of given paths: ndarray (n, T, dim) in the order of the
        process's state variables, or a TimeSeriesSample (columns matched by name).

        Every path is solved exactly once, in order (path ``i`` of the input is path ``i`` of the
        result), for example historical records: the result is the hindsight-optimal operation of
        every record. Only the first ``num_stages`` stages of the paths are used.

        Parameters
        ----------
        paths : numpy.ndarray or TimeSeriesSample
            Paths of at least ``num_stages`` stages; with one state variable an array ``(n, T)``
            is accepted.
        num_threads : int, optional
            Threads (``>= 1``; default: those of the object).

        Returns
        -------
        Simulation
            ``n`` paths over all stages of the problem, as for :meth:`simulate`.

        Raises
        ------
        ValueError
            If the paths lack a state variable or have fewer stages than the problem.
        RuntimeError
            If the LP of a path is infeasible or unbounded.
        KeyboardInterrupt
            On Ctrl-C, after the paths being solved (no partial result).

        See Also
        --------
        simulate : sampled paths.
        LookaheadPolicy.simulate_paths, Policy.simulate_paths : policies on the same paths.

        Examples
        --------
        >>> from fast_sddp import (Clairvoyant, DecisionProblem, IndependentProcess,
        ...                        UniformDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> # stock bought at stage 0
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=20, obj=-0.9)
        >>> for t in range(1, 4):
        ...     # stock kept, holding cost
        ...     I = m.add_variable(t, "I", lb=0, ub=20, obj=-0.05)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)                   # purchases
        ...     # sales up to the demand
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     # sold from the previous stock
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=UniformDist(low=5.0, high=35.0),
        ...                             initial_state=20.0)
        >>> # observed demands
        >>> history = [[20.0, 17.0, 26.0, 19.0], [20.0, 23.0, 21.0, 8.0]]
        >>> (Clairvoyant(m, demand).simulate_paths(history)
        ...  .total_objective.round(2).tolist())
        [9.25, 8.2]
        """
        data = self._h.paths(paths)
        if data.shape[1] < self._h.num_stages:
            raise ValueError("the paths have %d stages, the problem %d" % (data.shape[1], self._h.num_stages))
        nt = num_threads_value(num_threads)
        core = self._h.core
        return Simulation(self._h.run(lambda: core.clairvoyant_paths(data, nt)))

    def __repr__(self):
        return "Clairvoyant(problem=%r, process=%s)" % (self._h.problem.name, type(self._h.process).__name__)


class LookaheadPolicy:
    """The rolling-horizon (lookahead, model predictive control) policy of an :class:`Averager`.

    At stage ``t`` with observed state ``x_t`` and incoming resources, the policy

    1. solves the deterministic LP of the stages ``t .. T-1`` in which stage ``t`` has the
       observed data and every later stage ``s`` the data of its expected state,
       ``E[x_s | x_t]`` with ``update_expectations=True`` (the default) or the expected path
       from the beginning, ``E[x_s]``, without,
    2. implements the stage-``t`` decisions of that LP,
    3. observes the next state, and
    4. solves again.

    The horizon always ends at the last stage of the problem.

    The policy uses only information available at stage ``t``, so its expected cost is an upper
    bound on the optimal expected cost of a minimization (a lower bound on the optimal expected
    reward of a maximization). :meth:`simulate` estimates it. It is the natural benchmark for an
    SDDP policy: the difference of their simulated values on the same paths shows what the
    stochastic model gains over planning with point forecasts.

    The interface follows :class:`Policy`: :meth:`get_first_stage_solution` and
    :meth:`get_solution` solve one stage, :meth:`simulate` and :meth:`simulate_paths` roll the
    policy along many paths and return a :class:`Simulation`.

    Parameters
    ----------
    averager : Averager
        The averager; obtain the policy from :attr:`Averager.policy`.

    See Also
    --------
    Averager : the benchmarks and how they bracket SDDP results.
    Policy : the SDDP policy with the same interface.

    Notes
    -----
    Every solve of stage ``t`` starts from the optimal basis of the EV problem restricted to the
    stages ``t .. T-1`` (computed once per averager, in parallel, on first use), so
    :meth:`get_solution` rolled along a path gives the same decisions as :meth:`simulate_paths`
    on that path, and simulations do not depend on the number of threads.

    A simulation works stage by stage over all paths. At stage ``t`` each thread holds one LP of
    ``T - t`` stages.

    Examples
    --------
    >>> from fast_sddp import (AutoregressiveModel, Averager, DecisionProblem,
    ...                        NormalDist, rand)
    >>> m = DecisionProblem("inventory")
    >>> I_prev = m.add_variable(0, "I", lb=0, ub=20, obj=-0.9)
    >>> for t in range(1, 6):
    ...     I = m.add_variable(t, "I", lb=0, ub=20, obj=-0.05)
    ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)
    ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
    ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
    ...     sold = s <= I_prev
    ...     I_prev = I
    >>> demand = AutoregressiveModel("demand", initial_state=20.0,
    ...                              lag_coefficients=0.6,
    ...                              error=NormalDist(mean=8.0, std=2.0))
    >>> # re-forecasts every stage
    >>> mpc = Averager(m, demand).policy
    >>> fixed = Averager(m, demand, update_expectations=False).policy
    >>> a = mpc.simulate(2000, seed=4).total_objective
    >>> b = fixed.simulate(2000, seed=4).total_objective          # the same paths
    >>> # updated forecasts pay off with autocorrelated demand
    >>> bool(a.mean() > b.mean())
    True

    One stage at a time, as data arrive:

    >>> sol = mpc.get_first_stage_solution()
    >>> sol.decisions["I"]
    20.0
    >>> sol = mpc.get_solution(1, {"demand": 25.0}, resources=sol)
    >>> # sells its stock of 20, buys 20 for stage 2
    >>> sol.decisions["s"], sol.decisions["b"]
    (20.0, 20.0)
    """

    def __init__(self, averager):
        self._avg = averager
        self._h = averager._h
        self._num_stages = self._h.num_stages
        self._solution_names = {}

    @property
    def num_stages(self):
        """Number of stages ``T`` of the decision problem, an ``int`` (valid stages ``0 .. T-1``)."""
        return self._num_stages

    @property
    def update_expectations(self):
        """Whether forecasts are re-conditioned on the observed state at every stage (``bool``)."""
        return self._avg.update_expectations

    def get_first_stage_solution(self, state=None):
        """Stage-0 solution at the given state (default: the expected initial state).

        Parameters
        ----------
        state : State, Node, dict or array_like, optional
            Values of the state variables at stage 0. Default: on a lattice the most probable
            root node, for a process its expected initial state.

        Returns
        -------
        Solution
            The stage-0 decisions of the horizon LP over all stages; pass it to
            :meth:`get_solution` for stage 1.

        See Also
        --------
        get_solution

        Examples
        --------
        >>> from fast_sddp import (Averager, DecisionProblem, IndependentProcess,
        ...                        UniformDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> # stock bought at stage 0
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=20, obj=-0.9)
        >>> for t in range(1, 4):
        ...     # stock kept, holding cost
        ...     I = m.add_variable(t, "I", lb=0, ub=20, obj=-0.05)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)                   # purchases
        ...     # sales up to the demand
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     # sold from the previous stock
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=UniformDist(low=5.0, high=35.0),
        ...                             initial_state=20.0)
        >>> first = Averager(m, demand).policy.get_first_stage_solution()
        >>> # stock for the expected demand of 20
        >>> first.decisions["I"], round(first.objective, 6)
        (20.0, 10.0)
        """
        if state is None:
            proc = self._h.process
            if isinstance(proc, Lattice):
                state = max(proc.root_nodes, key=lambda n: n.unconditional_probability)
            else:
                state = self._h.core.expected_path()[0]
        return self.get_solution(0, state)

    def get_solution(self, stage, state, *, resources=None):
        """Lookahead decision at a stage: solves the horizon LP of the stages ``stage .. T-1``.

        Stage `stage` has the data of `state`; the later stages have the data of the forecast
        (conditional on `state` with ``update_expectations``, otherwise the expected path from
        the beginning). Only the decisions of stage `stage` are returned.

        Parameters
        ----------
        stage : int
            The stage.
        state : State, Node, dict or array_like
            Values of the state variables at the stage (by name, or in the order of the
            process's names).
        resources : Solution or dict, optional
            Incoming resources (required for ``stage > 0``): the :class:`Solution` of the
            previous stage, or a dict {resource name: value} of the resources leaving the
            previous stage.

        Returns
        -------
        Solution
            Decisions, duals and resources of the stage; :attr:`Solution.stage_objective` is the
            stage's objective, :attr:`Solution.objective` the value of the horizon LP (the stage
            objective plus the discounted deterministic future), and
            :attr:`Solution.shadow_prices` the marginal values of the resources carried into the
            next stage in that LP (``NaN``-free; empty at the last stage).

        Raises
        ------
        ValueError
            If ``stage > 0`` and no incoming resources are given, or the stage is out of range.
        KeyError
            If the dict lacks a resource, or the state lacks a state variable.
        RuntimeError
            If the horizon LP is infeasible or unbounded.

        See Also
        --------
        get_first_stage_solution, simulate, simulate_paths

        Examples
        --------
        >>> from fast_sddp import (Averager, DecisionProblem, IndependentProcess,
        ...                        UniformDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> # stock bought at stage 0
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=20, obj=-0.9)
        >>> for t in range(1, 4):
        ...     # stock kept, holding cost
        ...     I = m.add_variable(t, "I", lb=0, ub=20, obj=-0.05)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)                   # purchases
        ...     # sales up to the demand
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     # sold from the previous stock
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=UniformDist(low=5.0, high=35.0),
        ...                             initial_state=20.0)
        >>> policy = Averager(m, demand).policy
        >>> sol = policy.get_solution(1, {"demand": 15.0}, resources={"I": 20.0})
        >>> # sells 15, restocks to 20
        >>> sol.decisions["s"], sol.decisions["b"], sol.decisions["I"]
        (15.0, 15.0, 20.0)

        One more unit carried into stage 2 saves buying one (0.9) and keeping it (0.05):

        >>> round(sol.shadow_prices["I"], 6)
        0.95
        """
        stage = check_int(stage, "stage", 0, self._num_stages - 1)
        core = self._h.core
        x = state_vector(state, self._h.names)
        x_in = _incoming_resources(stage, resources, core.resource_names)
        names = self._solution_names.get(stage)
        if names is None:
            names = self._solution_names[stage] = core.solution_names(stage)
        with self._h.lock:
            values = core.lookahead_solve(stage, x, x_in)
        return Solution(stage, names, values, State(x, self._h.names, stage=stage))

    def simulate(self, sample_size=100, *, num_stages=None, seed=None, process=None, num_threads=None):
        """Simulates the lookahead policy along sampled paths.

        Paths come from the averager's process or lattice (or from `process`), sampled with the
        streams of :meth:`Policy.simulate`: the same seed gives the same paths as a simulation of
        an SDDP policy, of the clairvoyant solutions (:meth:`Clairvoyant.simulate`) or of another
        lookahead policy on the same process. The forecasts always come from the averager's
        process or lattice.

        The mean of :attr:`Simulation.total_objective` estimates the policy's expected objective,
        an upper bound on the optimal expected cost of a minimization (a lower bound on the
        optimal expected reward of a maximization), up to its standard error
        ``total_objective.std(ddof=1) / sqrt(sample_size)``.

        Parameters
        ----------
        sample_size : int, default 100
            Number of paths (``>= 1``).
        num_stages : int, optional
            Stages to simulate, ``1 <= num_stages <= num_stages`` of the problem (default: all);
            the LPs always plan until the last stage of the problem.
        seed : int, optional
            Non-negative seed; ``None`` draws one from the operating system.
        process : MarkovProcess, optional
            Process to sample the paths from instead (same state variable names in the same
            order), for example the continuous process when the averager works on a lattice.
        num_threads : int, optional
            Threads (``>= 1``; default: those of the averager). Results do not depend on it.

        Returns
        -------
        Simulation
            ``sample_size`` paths of ``num_stages`` stages (stage objectives undiscounted; shadow
            prices as in :meth:`get_solution`).

        Raises
        ------
        TypeError
            If `process` is not a :class:`~fast_sddp.MarkovProcess`.
        ValueError
            If its state variable names differ from the averager's, or an argument is out of
            range.
        RuntimeError
            If a horizon LP is infeasible or unbounded.
        KeyboardInterrupt
            On Ctrl-C, after the paths being solved (no partial result).

        See Also
        --------
        simulate_paths : given paths.
        Clairvoyant.simulate : the perfect-foresight bound on the same paths.

        Notes
        -----
        The simulation proceeds stage by stage over all paths, in parallel; every solve starts
        from the stage's reference basis (see the class notes). The first simulation of an
        averager also solves the ``T - 1`` reference problems. The GIL is released.

        Examples
        --------
        >>> from fast_sddp import (Averager, Clairvoyant, DecisionProblem,
        ...                        IndependentProcess, UniformDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> # stock bought at stage 0
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=20, obj=-0.9)
        >>> for t in range(1, 4):
        ...     # stock kept, holding cost
        ...     I = m.add_variable(t, "I", lb=0, ub=20, obj=-0.05)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)                   # purchases
        ...     # sales up to the demand
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     # sold from the previous stock
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=UniformDist(low=5.0, high=35.0),
        ...                             initial_state=20.0)
        >>> sim = Averager(m, demand).policy.simulate(1000, seed=1)
        >>> sim.stage_objective.shape
        (1000, 4)
        >>> # the same 1000 paths
        >>> ws = Clairvoyant(m, demand).simulate(1000, seed=1)
        >>> # foresight never loses
        >>> bool((ws.total_objective >= sim.total_objective - 1e-9).all())
        True
        """
        n = check_int(sample_size, "sample_size", 1)
        T = self._num_stages if num_stages is None else check_int(num_stages, "num_stages", 1, self._num_stages)
        proc = None
        if process is not None:
            if not isinstance(process, MarkovProcess):
                raise TypeError("process must be a MarkovProcess")
            if list(process.names) != self._h.names:
                raise ValueError("process state names %s differ from %s" % (process.names, self._h.names))
            proc = process._build(DynamicOptimizer._process_stages(process, T))
        elif self._h.built_stages is not None:
            # The paths of Policy.simulate(num_stages=T): a process built for T stages.
            stages = DynamicOptimizer._process_stages(self._h.process, T)
            if stages != self._h.built_stages:
                proc = self._h.process._build(stages)
        s = seed_value(seed)
        nt = num_threads_value(num_threads)
        core = self._h.core
        return Simulation(self._h.run(lambda: core.lookahead_simulate(n, T, nt, s, proc)))

    def simulate_paths(self, paths, *, num_stages=None, num_threads=None):
        """Evaluates the lookahead policy along given paths: ndarray (n, T, dim) in the order of the
        process's state variables, or a TimeSeriesSample (matched by name).

        Every path is evaluated exactly once, in order (path ``i`` is path ``i`` of the result),
        with the layout and conventions of :meth:`Policy.simulate_paths`; a C-contiguous float64
        array of exactly `num_stages` stages is read in place. No random numbers are drawn, so
        the result depends only on the paths.

        Parameters
        ----------
        paths : numpy.ndarray or TimeSeriesSample
            The paths; with one state variable an array ``(n, T)`` is accepted.
        num_stages : int, optional
            Stages to simulate (default: the shorter of the path length and the problem).
        num_threads : int, optional
            Threads (``>= 1``; default: those of the averager).

        Returns
        -------
        Simulation
            ``n`` paths of ``num_stages`` stages; :attr:`Simulation.state` holds the given
            values.

        Raises
        ------
        ValueError
            If a :class:`~fast_sddp.TimeSeriesSample` lacks a state variable.
        RuntimeError
            If `num_stages` exceeds the path length or the problem, the array has the wrong
            number of state variables, or a horizon LP is infeasible.
        KeyboardInterrupt
            On Ctrl-C, after the paths being solved.

        See Also
        --------
        simulate : sampled paths.
        Clairvoyant.simulate_paths : the perfect-foresight solutions of the same paths.

        Examples
        --------
        >>> from fast_sddp import (Averager, DecisionProblem, IndependentProcess,
        ...                        UniformDist, rand)
        >>> m = DecisionProblem("inventory")
        >>> # stock bought at stage 0
        >>> I_prev = m.add_variable(0, "I", lb=0, ub=20, obj=-0.9)
        >>> for t in range(1, 4):
        ...     # stock kept, holding cost
        ...     I = m.add_variable(t, "I", lb=0, ub=20, obj=-0.05)
        ...     b = m.add_variable(t, "b", lb=0, obj=-0.9)                   # purchases
        ...     # sales up to the demand
        ...     s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        ...     balance = m.add_constraint(I == I_prev + b - s, "balance")
        ...     # sold from the previous stock
        ...     sold = s <= I_prev
        ...     I_prev = I
        >>> demand = IndependentProcess("demand",
        ...                             distribution=UniformDist(low=5.0, high=35.0),
        ...                             initial_state=20.0)
        >>> policy = Averager(m, demand).policy
        >>> sim = policy.simulate_paths([[20.0, 17.0, 26.0, 19.0]])
        >>> # sales are limited by the stock of 20
        >>> sim.decisions["s"][0].tolist()
        [nan, 17.0, 20.0, 19.0]
        """
        data = _paths_array(paths, self._h.names)
        T = min(data.shape[1], self._num_stages) if num_stages is None else check_int(num_stages, "num_stages", 1)
        nt = num_threads_value(num_threads)
        core = self._h.core
        return Simulation(self._h.run(lambda: core.lookahead_paths(data, T, nt)))

    def __repr__(self):
        return "LookaheadPolicy(num_stages=%d, update_expectations=%s)" % (self._num_stages, self.update_expectations)
