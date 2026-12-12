Benchmarks and bounds
=====================

.. currentmodule:: fast_sddp

An SDDP run reports a bound and a policy, both for the lattice it was trained on. Three classical
benchmarks of stochastic programming put these numbers into perspective. Two classes compute
them without value functions:

* :class:`Averager` replaces the random future by its expectation:

  * the **expected-value problem** (:meth:`Averager.solve`): one deterministic problem with the
    random coefficients evaluated at the expected states :math:`\Ed[\xi_t]`;
  * the **lookahead policy** (:attr:`Averager.policy`, a :class:`LookaheadPolicy`; rolling
    horizon, model predictive control): at every stage a deterministic problem over the
    remaining stages with the future replaced by its expectation, of which only the current
    decisions are implemented;

* :class:`Clairvoyant` computes the **clairvoyant** (wait-and-see, perfect-foresight) solutions:
  every path solved with the whole path known in advance (:meth:`Clairvoyant.simulate`,
  :meth:`Clairvoyant.simulate_paths`).

Both solve deterministic multi-stage LPs ("horizon LPs") in the compiled core, in parallel over
paths, and return :class:`Simulation` objects like :meth:`Policy.simulate`:

.. code-block:: python

   from fast_sddp import Averager, Clairvoyant

   # or a lattice instead of a process
   averager = Averager(problem, process)
   # one path: the expected-value problem
   ev = averager.solve()
   # the lookahead policy
   mpc = averager.policy.simulate(1000, seed=1)
   # the same 1000 paths, with foresight
   ws = Clairvoyant(problem, process).simulate(1000, seed=1)

   ev.total_objective[0], mpc.total_objective.mean(), ws.total_objective.mean()

Both take the keyword arguments :paramref:`~fast_sddp.Clairvoyant.params.num_threads`, :paramref:`~fast_sddp.Clairvoyant.params.discount_factor` (in ``(0, 1]``),
:paramref:`~fast_sddp.Clairvoyant.params.lp_options` (the options of the stage LPs that apply to an LP over several stages) and
:paramref:`~fast_sddp.Clairvoyant.params.error_dir`; :class:`Averager` also takes :paramref:`~fast_sddp.Averager.params.update_expectations` for the lookahead policy
(below). :class:`Averager` needs conditional expectations of the process and raises
:class:`ValueError` at construction without them; :class:`Clairvoyant` accepts every process,
including a :class:`TimeSeriesSample`.

The three problems
------------------

All three are deterministic linear programs made from the multi-stage problem of :doc:`modeling`,
written here for a maximization as there. For a stage :math:`s`, decisions :math:`x_{s-1}` of the
previous stage and data :math:`\zeta = (\zeta_s, \ldots, \zeta_{T-1})` in place of the random
data, let :math:`P_s(x_{s-1}, \zeta)` be the optimal value of

.. math::

   \begin{array}{lll}
     \underset{x_s, \ldots, x_{T-1}}{\max} & \sum_{t=s}^{T-1} c_t(\zeta_t)^\top x_t & \\[1ex]
     \text{s.t.} & A_t(\zeta_t)\, x_t + B_t(\zeta_t)\, x_{t-1} \sim b_t(\zeta_t),
       & t = s, \ldots, T-1, \\
     & l_t(\zeta_t) \le x_t \le u_t(\zeta_t), & t = s, \ldots, T-1.
   \end{array}

1. The expected-value problem is :math:`P_0` with :math:`\zeta_t = \Ed[\xi_t]`, the expected
   states of the process.
2. The lookahead policy decides at stage :math:`s` after observing :math:`\xi_s`. It solves
   :math:`P_s(x_{s-1}, \zeta)` with :math:`\zeta_s = \xi_s` and
   :math:`\zeta_t = \Ed[\xi_t \mid \xi_s]` for :math:`t > s`, and implements only :math:`x_s`.
   With :paramref:`update_expectations=False <fast_sddp.Averager.params.update_expectations>` it
   uses :math:`\Ed[\xi_t]` instead.
3. The clairvoyant solves :math:`P_0(\cdot, \xi)` on every path :math:`\xi` of the process, with
   the whole path known in advance. The mean of these values over the paths estimates the
   wait-and-see value :math:`\Ed[P_0(\cdot, \xib)]`.

What the numbers bound
----------------------

Write :math:`z^*` for the optimal expected cost of a minimization, that is the expected cost of
the best policy that decides at every stage from the data observed so far. Then

* **clairvoyant mean** :math:`\le z^*`: a clairvoyant decides with more information than any policy, so
  its expected cost cannot be higher. The mean of :attr:`Simulation.total_objective` over sampled
  paths estimates it; its standard error is ``total_objective.std(ddof=1) / sqrt(sample_size)``,
  so the bound holds up to sampling error.
* **expected cost of the lookahead policy** :math:`\ge z^*`: the lookahead policy decides from the
  observed data only, like every implementable policy, so it cannot beat the optimum. Its
  simulated mean estimates it (with the same standard error formula).
* **expected-value problem** :math:`\le` **clairvoyant mean**, *if*

  1. random coefficients occur only in right-hand sides and bounds,
  2. each of them is an affine function of the state variables (no ``min``, ``max``, ``exp``,
     ``ind`` or products of state variables), and
  3. the expected states are exact (a lattice, or a process with affine conditional means, see
     "Expected values" below).

  The optimal value of an LP is a convex function of its right-hand sides and bounds, hence of the
  states, and Jensen's inequality applies.

  The EV problem evaluates every coefficient at the expected state :math:`\Ed[\xi_t]`, which is the
  expected coefficient only for an affine one: with ``rand.max(rand("d"), 1.0)`` on a right-hand
  side, for example, it uses ``max(E[d], 1)`` instead of ``E[max(d, 1)]``, and the EV value can
  exceed the clairvoyant mean of a minimization.

  With random objective coefficients or matrix entries there is no such relation either, and the EV
  value is a reference point, not a bound.

For a maximization every inequality flips: the clairvoyant mean is an upper bound on the optimal
expected reward, the lookahead policy's reward a lower bound, and (under the conditions above)
the EV value lies above the clairvoyant mean.

Bracketing an SDDP policy
-------------------------

Together with the bound and the simulated policy of a :class:`DynamicOptimizer`, the
benchmarks give, for a minimization (for a maximization every inequality flips):

.. math::

   \begin{array}{rcl}
     \text{EV} \le \text{clairvoyant mean} & \le & z^*, \\
     \text{SDDP bound} & \le & z^*, \\
     z^* & \le & \Ed[\text{cost of the SDDP policy}], \\
     z^* & \le & \Ed[\text{cost of the lookahead policy}].
   \end{array}

So :math:`z^*` lies between the larger of the SDDP bound and the clairvoyant mean, and the cheaper
of the two simulated policies. A converged SDDP bound is usually much tighter than the clairvoyant
mean.

The clairvoyant mean is still useful early in a training run, for problems that are expensive to
train, and to measure the **expected value of perfect information** (the SDDP policy's cost minus
the clairvoyant mean: what any forecast could still gain at most).

The lookahead policy is the benchmark the SDDP policy must beat: their difference estimates the
**value of the stochastic solution**, what modeling the uncertainty gains over planning with point
forecasts.

Two rules make these comparisons sound:

* **Compare on the same uncertainty model.** All bounds refer to the process or lattice they are
  computed on. An SDDP bound is a bound for the lattice problem; to bracket it, compute the
  benchmarks on the same lattice. To judge a policy on the real process, simulate the SDDP policy
  with :paramref:`process=process <fast_sddp.Policy.simulate.params.process>` and compute the benchmarks on the process.
* **Use the same paths.** :meth:`Clairvoyant.simulate` and :meth:`LookaheadPolicy.simulate`
  sample with the random streams of :meth:`Policy.simulate`: the same seed on the same lattice or
  process gives the same paths. Differences of paired results have a much smaller standard error
  than differences of independent samples:

.. code-block:: python

   opt = DynamicOptimizer(problem, lattice, seed=1)
   opt.solve()
   sddp = opt.policy.simulate(5000, process=process, seed=7).total_objective
   # the same paths
   mpc = Averager(problem, process).policy.simulate(5000, seed=7).total_objective
   # again the same
   ws = Clairvoyant(problem, process).simulate(5000, seed=7).total_objective

   # a maximization: positive differences favor the first term
   gap = sddp - mpc                    # value of the stochastic solution, per path
   print(gap.mean(), gap.std(ddof=1) / len(gap) ** 0.5)
   # >= 0 on every path: perfect foresight never loses
   evpi = ws - sddp
   print(evpi.mean())

Given paths are evaluated with :meth:`Clairvoyant.simulate_paths` and
:meth:`LookaheadPolicy.simulate_paths`, the counterparts of :meth:`Policy.simulate_paths`: for
historical records, the clairvoyant solution is the hindsight-optimal operation of every record.

The lookahead policy
--------------------

At stage :math:`t`, with observed state :math:`\xi_t` and the resources left by stage :math:`t-1`,
the :class:`LookaheadPolicy` solves the deterministic LP of the stages ``t .. T-1``: stage ``t``
with the observed data, every later stage ``s`` with the data of an expected state. It implements
the stage-:math:`t` decisions, observes :math:`\xi_{t+1}` and solves again.

The planning horizon always ends at the last stage of the problem.
:paramref:`~fast_sddp.Averager.params.update_expectations` of the :class:`Averager` selects the
forecast:

* ``True`` (default): :math:`\Ed[\xi_s \mid \xi_t]`, re-conditioned on the observed state at every stage
  (model predictive control with updated forecasts, the stronger benchmark);
* ``False``: the expected path of the beginning, :math:`\Ed[\xi_s]`, the path of the expected-value
  problem, for every stage (fixed forecasts).

With stagewise independent data both coincide; with autocorrelated data (inflows, prices)
updated forecasts are better. The policy has the interface of :class:`Policy`:

.. code-block:: python

   policy = Averager(problem, process).policy
   # at the expected initial state
   sol = policy.get_first_stage_solution()
   # the next stage, as data arrive
   sol = policy.get_solution(1, {"D": 25.0}, resources=sol)
   sim = policy.simulate(1000, seed=1)                         # sampled paths
   sim = policy.simulate_paths(historical)                     # given paths

:attr:`Solution.objective` of a lookahead solution is the value of the horizon LP (the stage
objective plus the discounted deterministic future). Rolling
:meth:`~LookaheadPolicy.get_solution` along a path gives the decisions of
:meth:`~LookaheadPolicy.simulate_paths` on that path.

Expected values
---------------

On a lattice the conditional expectations :math:`\Ed[\xi_s \mid \xi_t]` are exact: they follow from
the transition probabilities (a state that is not a node uses the nearest node), and the expected
path of the EV problem consists of the probability-weighted means of the stages' nodes.

For a process, :math:`\Ed[\xi_s \mid \xi_t]` is :meth:`MarkovProcess.expected_path` from
:math:`\xi_t` (from the initial state for the EV path). Where the one-step expectation is affine in
the state it chains the one-step expectations :meth:`MarkovProcess.expected_next`, which is exact:

1. ``"linear"`` autoregressive models,
2. ``"multiplicative"`` ones (whose conditional mean
   :math:`\Ed[e^{\varepsilon}] \circ (a + A\, \xi_s)` is affine as well),
3. independent processes and
4. state-space models with linear rows over a linear hidden process.

For a ``"log"`` model with normal errors (and a ``"geometric"`` one with lognormal errors) the
logarithm of the state is a Gaussian recursion, so :math:`\ln \xi_s` given :math:`\xi_t` is normal
with a mean :math:`m_s` and covariance :math:`C_s` that are propagated stage by stage
(:math:`m_{s+1} = a + A m_s + \mu`, :math:`C_{s+1} = A C_s A^\top + \Sigma`), and
:math:`\Ed[\xi_{s,i}] = \exp(m_{s,i} + C_{s,ii} / 2)` exactly.

Chaining the one-step means instead, :math:`\Ed[\xi_{s+1} \mid \xi_s = \Ed[\xi_s]]`, would miss the
variance term at every step (Jensen's inequality again). It remains the approximation for
``"geometric"`` models with other errors and for the geometric rows of a state-space model.

Coefficients ``avg(name, stages_ahead=k)`` take the expectation ``k`` stages ahead: at an
observed state conditional on that state, at a stage of an expected path from the same expected
path.

Processes without conditional expectations, a :class:`TimeSeriesSample` or a
:class:`StateSpaceModel` without its hidden states, support the clairvoyant solutions only, and
only for problems without ``avg()`` coefficients (whose expectations they cannot provide; the
clairvoyant solutions then raise :class:`RuntimeError`); :class:`Averager` raises
:class:`ValueError` for them.

Duals and shadow prices
-----------------------

The horizon LP of the stages ``t .. T-1`` places the stage problems side by side. The resources
leaving a stage enter the next one through linking equations.

Stage ``s`` is weighted by ``discount_factor ** (s - t)`` in the objective, but duals and shadow
prices are reported undiscounted, in the units of their own stage, and in the problem's sense, like
those of an SDDP policy.

The shadow price of a resource at stage ``s`` is the dual of the linking equation that carries it
into stage ``s + 1``: the marginal value of one more unit of the resource under the LP's
deterministic future, the counterpart of the slope of an SDDP value function (``NaN`` at the last
stage). Where the future value has a kink, the dual is one of its subgradients.

Stage objectives in the :class:`Simulation` are undiscounted; for a discounted problem,
``(sim.stage_objective * gamma ** numpy.arange(sim.num_stages)).sum(axis=1)`` gives the
discounted totals.

Performance
-----------

One LP per thread serves all paths: between two paths only the random data are rewritten, and every
solve starts from the optimal basis of the expected-value problem (of its tail from stage ``t`` for
the lookahead LPs of stage ``t``). This makes the results independent of the number of threads and
keeps the solves short.

A clairvoyant path costs one LP over all ``T`` stages. A lookahead path costs ``T`` LPs of ``T - t``
stages, about ``T / 2`` clairvoyant paths, plus ``T`` reference solves once per :class:`Averager`.

On an earlier version of the Brazilian hydro-thermal case of the repository (120 monthly stages, an
LP of about 6 800 columns and 1 600 rows, and with the current data, MSPPy's, about 16 400 columns
and 1 600 rows) on an Apple M1, one LP over all stages took 55 ms from scratch and 14 ms from the
reference basis.

On the same case and machine, 200 clairvoyant paths took 0.8 s with 4 threads, and the lookahead
policy simulated 20 paths (2400 LPs) in 2.2 to 2.4 s with 4 threads. The GIL is released during the
solves, and Ctrl-C stops a run after the paths being solved.
