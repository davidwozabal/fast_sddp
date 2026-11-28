The optimizer
=============

.. currentmodule:: fast_sddp

:class:`DynamicOptimizer` runs SDDP for a decision problem on a lattice:

.. code-block:: python

   # or a lattice instead of a process
   opt = DynamicOptimizer(problem, process, seed=1)
   status = opt.solve()
   print(opt.summary.tail())

The constructor compiles one LP template per stage and checks all options; every option is a
keyword argument, documented in the :class:`API reference <DynamicOptimizer>`, and an unknown
keyword raises :class:`TypeError`. Option values such as :paramref:`cut_selection="level1" <fast_sddp.DynamicOptimizer.params.cut_selection>` are
lower-case strings; they are accepted in any case and reported in lower case. Status strings such
as ``"ITERATION_LIMIT"`` are upper case.

**Process and lattice.** The second argument is the uncertainty model, a process or a
:class:`Lattice`.

1. A lattice is trained on as it is, and no process is attached (:attr:`DynamicOptimizer.process` is
   ``None``).
2. Any other process is attached to the optimizer, which trains on
   :paramref:`lattice=... <fast_sddp.DynamicOptimizer.params.lattice>` when one is given and
   otherwise builds one with
   ``Lattice.from_process(process, num_stages=T, nodes_per_stage=nodes_per_stage, seed=seed)``
   (:paramref:`~fast_sddp.DynamicOptimizer.params.nodes_per_stage` defaults to 100).

The attached process provides the forward paths of
:paramref:`forward_on_process=True <fast_sddp.DynamicOptimizer.params.forward_on_process>` (see
`Forward passes`_) and the conditional expectations of ``avg()`` coefficients at states that are not
lattice nodes, as in simulations on the process. A lattice as the second argument together with
:paramref:`lattice= <fast_sddp.DynamicOptimizer.params.lattice>`, or
:paramref:`~fast_sddp.DynamicOptimizer.params.nodes_per_stage` together with a lattice, raises
:class:`ValueError`.

**Objectives.** Every number the optimizer reports is in the sense of the decision problem: for a
maximization the objectives are rewards, for a minimization they are costs. The names say
*objective* in both cases:

1. The **stage objective** is the immediate objective of one stage.
2. The **total objective** is the undiscounted sum over the stages of a path.
3. The **forward objective** is the discounted objective of the forward pass of a training iteration
   (of its path, or the probability-weighted sum over the nodes of an ``"all_nodes"`` iteration).

Iterations
----------

Each lattice node of stages ``0 .. T-2`` holds a value function: a set of linear functions
(*cuts*) of the resources leaving the stage whose envelope approximates the expected future
objective. One iteration consists of

1. a **forward pass**: sample a path (a sequence of lattice nodes, or of process values) and
   solve the stage problems along it with the current value functions; the resources chosen at
   each stage are the *trial points* of the iteration;
2. a **backward pass** over the stages ``T-1, ..., 1``: for every node of the stage, the solutions
   of its successors are combined into a new cut of its value function at the stage's trial point
   (weighted by the transition probabilities and the risk measure).

   The node is then solved at the trial point of the previous stage, which provides the cut
   information for its predecessors. The nodes of a stage are processed in parallel.

After every iteration the stage-0 problems are solved again; their expected objective is the new
**optimistic bound**.

For a maximization problem the value functions over-estimate the future reward, and the bound
``optimistic_bound`` is an upper bound of the optimal value on the lattice; for a minimization
problem it is a lower bound. Either way it is optimistic: never worse than the optimum. The bound
improves monotonically except for small effects of cut selection (below).

:meth:`DynamicOptimizer.iterate` runs a number of iterations (default 1) and returns the summary
row of the last one; :meth:`DynamicOptimizer.solve` runs iterations until a stopping rule fires.
:attr:`DynamicOptimizer.summary` is a data frame indexed by ``iteration`` with one row per
iteration:

=====================  ====================================================================
``optimistic_bound``   the bound
``policy_value``       mean of the forward objectives (one per iteration) of the last
                       :paramref:`~fast_sddp.DynamicOptimizer.params.window_size` iterations, the *window*, in every row: an estimate of
                       the policy's value (with the control variate, the default, of the
                       adjusted objectives, below)
``std_error``          its standard error; ``sample_size`` is the number of these values
``variance_ratio``     with the control variate: the variance of the adjusted objectives
                       of the window over that of their raw objectives; ``NaN`` where the
                       window holds raw objectives
``seconds``            cumulative training time
``num_cuts``           active cuts (rows in the stage LPs) over all value functions (a stage
                       whose nodes share one, :paramref:`~fast_sddp.DynamicOptimizer.params.share_cuts`, counts it once); ``num_archived``:
                       archived cuts
``num_solves``         LP solves since the start of the training; ``num_replay_solves``: of
                       these, the solves of experience replay (below)
``primal_delta``       change of the stage-0 decisions since the previous iteration (``NaN``
                       in the first row); ``dual_delta``: change of the stage-0 shadow prices;
                       diagnostics, not a stopping rule
``fresh_test``         ``NONE``, or the trigger of the test on the test paths after the
                       iteration: ``SCREEN`` (a passed screen) or ``SCHEDULE`` (a scheduled
                       test, below)
``test_value``         the mean objective of the test paths of that test (with the control
                       variate, of the adjusted objectives); ``test_std_error``,
                       ``test_sample_size`` and ``test_variance_ratio`` as for the window;
                       ``NaN`` and 0 in the rows without a test
``status``             ``UNFINISHED`` or the final status
=====================  ====================================================================

Calling ``solve()`` again continues from the current value functions.
:attr:`DynamicOptimizer.convergence_tests` records every test of the convergence check (below):
its trigger, number, sample size, mean, standard deviation, level, half-width, certified gap and
outcome.

:meth:`DynamicOptimizer.plot_convergence` plots the table (also during a
``solve(background=True)`` run). Its legend entries, for a maximization (a minimization swaps
upper and lower):

* *Upper bound*: ``optimistic_bound``.
* *Lower bound*: ``policy_value`` of every row, the mean objective of the last :paramref:`~fast_sddp.DynamicOptimizer.params.window_size`
  iterations (the window that the screen checks), a statistical bound of the optimum from the
  other side.
  With a risk measure it is the mean objective, not a bound of the risk-adjusted objective: the
  entries are then *Upper bound (risk-adjusted)* and *Policy value*, and the two need not meet.
* *Convergence check*: ``test_value`` of the rows whose ``fresh_test`` is not ``NONE``, the estimate
  of the test paths of every test (also of a test that ended after its first batch), as dots with
  their intervals drawn over them in a darker shade, with caps, so that an interval shorter than the
  dot stays visible.

  Dots and intervals are clipped at the top and the bottom of the axes but not at the sides, so that
  the dot at the last iteration is complete.
* *Confidence band* (γ): ``policy_value ± z * std_error`` from the first full window on. The ends of
  the band are one-sided normal confidence bounds at the level
  γ = :paramref:`~fast_sddp.DynamicOptimizer.plot_convergence.params.confidence` (default
  :paramref:`~fast_sddp.DynamicOptimizer.params.confidence_level`, the level of the screen:
  z = 1.645 for γ = 0.95), so that the end on the side worse for the policy is the bound that the
  screen compares with the target.

  The interval of test :math:`j` is :math:`\bar{x} \pm h_j(x)` of the check below, at the level
  :math:`\gamma_j` of the test (with the control variate higher for every later test, in the classic
  check :math:`\gamma`), so that its end on the side worse for the policy is the bound that the test
  compared with the target. A given
  :paramref:`~fast_sddp.DynamicOptimizer.plot_convergence.params.confidence` draws the intervals of
  the tests at that level instead.
* *Tolerance*: the band of width ``gap_tolerance * |bound|`` below the bound (above it for a
  minimization), drawn where a check can run (:paramref:`~fast_sddp.DynamicOptimizer.params.bound_test`, no risk measure and
  ``max(window_size, min_iterations)`` below :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations`). The screen passes when the
  lower end of the band lies inside it, and a test stops the run when the lower end of its
  interval does.

``x="seconds"`` plots against the training time.
:paramref:`~fast_sddp.DynamicOptimizer.plot_convergence.params.ylim` chooses between the frame of
the training (``"auto"``), all values (``None``) and fixed limits.

With :math:`K` the last iteration and
:math:`w` = :paramref:`~fast_sddp.DynamicOptimizer.params.window_size`, the frame covers the bound
and the policy estimates of the iterations from
:math:`\max(w, \min(\lceil K / 10 \rceil + w, \lceil K / 2 \rceil))` on (from
:math:`\lceil K / 2 \rceil` while :math:`K < w`), with 6 % of their span added below and above.

:math:`\lceil K / 10 \rceil + w` is the first iteration whose window of the last :math:`w` forward
objectives lies after the first tenth of the iterations, and the frame covers at least the second
half of the run. The first bounds, and the estimates whose windows still hold the first forward
paths, are far off and leave the view.

The bands and the intervals do not set the range, so a band widened by one outlying forward path
does not zoom out, and narrow bands do not zoom in on the noise of the estimate. With the control
variate (the default) the estimates and bands come from adjusted objectives, and the bands are
narrower by the square root of ``variance_ratio``.

The plotted lines carry their legend labels: a reference line drawn afterwards with a ``label``
joins them in ``ax.legend()``. The :doc:`../quickstart` shows the plot next to a fan chart of the
cumulative profit of a simulation, and every tutorial uses it for its training:

.. code-block:: python

   import matplotlib.pyplot as plt

   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
   opt.plot_convergence(ax=ax1)
   sim = opt.policy.simulate(sample_size=10000, seed=2)
   sim.plot_stage_objective(cumsum=True, ax=ax2)

Stopping rules
--------------

This section is the complete specification of when training stops; the docstrings, the design
document and the C++ core refer to it.

After every iteration :math:`k` the optimizer appends a *summary row* to
:attr:`~DynamicOptimizer.summary` (the bound, the policy estimate and the counters of the table
above) and checks the rules of Algorithm 1 on it.

``solve()`` repeats iterations until a rule fires. :meth:`~DynamicOptimizer.iterate` runs the
iterations it is given and checks the rules after each of them as well (the rows' ``status``), but
runs all its iterations unless a stop is requested, which ends it after the running iteration.

The log shows every :paramref:`~fast_sddp.DynamicOptimizer.params.log_interval`-th row (default 5),
the rows at which a test of the convergence check ran (with a line that names the trigger, screen or
schedule, the number and the level of the test, the sample size, the half-width, the certified gap
and the outcome), and every row with a final status.

With :math:`K_{\min}` = :paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations` (default 5), :math:`K_{\max}` = :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations`,
:math:`\tau_{\max}` = :paramref:`~fast_sddp.DynamicOptimizer.params.time_limit`, :math:`w` = :paramref:`~fast_sddp.DynamicOptimizer.params.window_size` (default 20), :math:`g` =
:paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_spacing` (default 0.1) and :math:`s_1` = :paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_schedule` (default 50):

.. admonition:: Algorithm 1: training with stopping rules (:meth:`~fast_sddp.DynamicOptimizer.solve`)

   .. math::
      :nowrap:

      \[
      \begin{array}{rl}
      1: & \textbf{if } k \ge K_{\max} \textbf{ then return } \mathtt{ITERATION\_LIMIT} \\
      2: & \textbf{loop} \\
      3: & \quad k \gets k + 1;\ \text{run iteration } k \text{ (forward and backward pass)} \\
      4: & \quad \text{compute the bound } \underline{v}_k \text{ and append summary row } k \\
      5: & \quad \textbf{if } \text{a stop was requested } \textbf{then return } \mathtt{INTERRUPTED} \\
      6: & \quad \textbf{if } \text{training time} > \tau_{\max}
           \textbf{ then return } \mathtt{TIME\_LIMIT} \\
      7: & \quad \textbf{if } k < \min(K_{\min}, K_{\max}) \textbf{ then continue} \\
      8: & \quad \textbf{if } k \ge K_{\max} \textbf{ then return } \mathtt{ITERATION\_LIMIT} \\
      9: & \quad \textbf{if } \mathtt{bound\_test} \textbf{ and } \text{risk neutral}
           \textbf{ and } k \ge w \textbf{ and } k - k' \ge w \\
         & \qquad \textbf{and } (k' = 0 \textbf{ or } k \ge (1 + g)\, k') \textbf{ then} \\
      10: & \qquad \textbf{if } \text{Algorithm 2 at } k \text{ returns converged} \\
          & \qquad\quad \textbf{then return } \mathtt{BOUNDS\_CONVERGED} \\
      11: & \textbf{end loop}
      \end{array}
      \]

   Both :math:`k` and :math:`k'` start at 0 and persist across calls.

:math:`k` (the iterations run so far) and :math:`k'` (the iteration of the last test, set in line 3
of Algorithm 2) belong to the optimizer: they start at 0 and carry over from one ``solve()`` or
``iterate()`` call to the next.

:paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations` is a hard cap for ``solve()``
(line 1). An explicit ``iterate(n)`` runs its iterations also beyond it. Line 7 lets
:paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations` delay every rule except a stop request
and the time limit (a value above :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations`
counts as :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations`).

The training time counts the passes, the bound computations and the convergence checks. Line 8 comes
first, so no check runs at :math:`k = K_{\max}`: with
:paramref:`~fast_sddp.DynamicOptimizer.params.window_size` :math:`\ge`
:paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations` there is no check at all.

**Schedule.** Line 9 runs the convergence check after every iteration from
:math:`k = \max(w, K_{\min})` on: Algorithm 2 screens the window of the last :math:`w` iterations
and, if the screen passes, tests the current policy on the test paths. A failed screen has no
consequence for the schedule: the next iteration screens again, on the window moved by one
iteration.

A test that does not stop the run starts a *waiting period*: the screens of the iterations before
:math:`\max(k' + w, (1 + g) k')` could trigger no test, so they are skipped (they would simulate
nothing and change nothing).

The first screen after a test at iteration :math:`k'` comes at :math:`k' + w` while
:math:`g k' \le w`, and at :math:`(1 + g) k'`, rounded up, once :math:`g k' > w`, on a window that
holds only iterations after the test.

The tests are therefore at least :math:`w` iterations apart, and a run can stop at any iteration
from :math:`\max(w, K_{\min})` on, not only at multiples of :math:`w`. A test that stopped the run
starts the waiting period as well, for a later ``solve()`` or ``iterate()`` call.

The *relative spacing* :math:`g` makes the number of tests grow with the logarithm of the
iterations: with the default :math:`g = 0.1`, a run tests at most 25 times between iterations 1,000
and 10,000 (:math:`1.1^{24} < 10 < 1.1^{25}`), whatever :math:`w`. This matters for the levels of
the tests (below), which rise with their number.
:paramref:`bound_test_spacing=0 <fast_sddp.DynamicOptimizer.params.bound_test_spacing>` switches it
off.

In the comparison :math:`k \ge (1 + g) k'` the core allows a relative slack of :math:`10^{-12}` on
:math:`g k'`, so that a product that is an integer in exact arithmetic but rounds above it
(:math:`1.1 \cdot 100` as 110.00000000000001) allows that iteration.

**The window.** A larger :math:`w` makes the screen less noisy, so fewer screens pass by chance and
fewer tests run, but no test runs before iteration :math:`w`. :math:`w = 20` suits runs of up to a
few hundred iterations, :math:`w = 100` runs of thousands.

Example: on the Brazilian case with 24 stages, the control variate and :math:`\varepsilon = 1\,\%`,
the tests up to the stop simulated a median of 32,000 test paths with :math:`w = 100` and 69,000
with :math:`w = 20` (12 seeds, both with :math:`g = 0.1` and the levels of
:paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_spending`).

**Scheduled tests.** In addition to the screen, tests run on a doubling schedule:
:math:`s_1` = :paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_schedule` and
:math:`s_{j+1} = 2 s_j` (50, 100, 200, 400, ...). From iteration :math:`s_j` on a scheduled test is
*due* until any test runs, triggered by the screen or by the schedule. A test at iteration
:math:`k'` satisfies every :math:`s_j \le k'` (the next one due is the first :math:`s_j > k'`).

At every iteration where line 9 lets the check run, a test runs if the screen passes or a scheduled
test is due. A due test that falls into a waiting period therefore runs at its end, a test triggered
by the screen at or after :math:`s_j` satisfies the scheduled one, and a first check after
:math:`s_j` (a large :paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations`) runs it at once.

The screen, the waiting period, the test paths and the stopping criterion are the same for both
triggers, and only tests can stop a run. The schedule catches a policy that is already good enough
while the noisy screen of the training paths keeps failing. It adds at most
:math:`\log_2(K / s_1) + 1` tests to a run of :math:`K` iterations.
:paramref:`bound_test_schedule=0 <fast_sddp.DynamicOptimizer.params.bound_test_schedule>` switches
it off.

The summary column ``fresh_test``, :attr:`~DynamicOptimizer.convergence_tests` and the log show
every test and its trigger.

The convergence check
~~~~~~~~~~~~~~~~~~~~~

The check is stated for a **minimization**. Let

* :math:`\underline{v}_k` be the bound of row :math:`k`, a lower bound of the optimal expected
  cost on the lattice;
* :math:`y_j` be the forward objective of iteration :math:`j`
  (:attr:`~DynamicOptimizer.forward_objective`: the discounted cost of the iteration's forward
  path, or with :paramref:`forward_pass="all_nodes" <fast_sddp.DynamicOptimizer.params.forward_pass>` the probability-weighted cost of all nodes), and
  :math:`W_k = (y_{k-w+1}, \dots, y_k)` the window of the last :math:`w` of them; with
  :paramref:`control_variate=True <fast_sddp.DynamicOptimizer.params.control_variate>`, :math:`y_j` is the adjusted forward objective where it applies
  (:attr:`~DynamicOptimizer.adjusted_forward_objective`, see "The control variate" below);
* :math:`\varepsilon` = :paramref:`~fast_sddp.DynamicOptimizer.params.gap_tolerance` (0.05), :math:`\gamma` = :paramref:`~fast_sddp.DynamicOptimizer.params.confidence_level` (0.95),
  :math:`\gamma_f` = :paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_fail_level` (0.999), :math:`r` = :paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_precision`
  (0.25), :math:`n_0` = :paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_initial_sample_size` (1000) and :math:`N` =
  :paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_max_sample_size` (100 000);
* :math:`\gamma_j` be the level of test :math:`j` of the run (:math:`j = 1, 2, \dots`, in the
  order of the tests): with spending (:paramref:`bound_test_spending=True <fast_sddp.DynamicOptimizer.params.bound_test_spending>`, the default with the control
  variate)

  .. math::

     \gamma_j = 1 - \frac{1 - \gamma}{j (j + 1)} ,

  97.5 %, 99.17 %, 99.58 % and 99.95 % for :math:`j = 1, 2, 3, 10` at :math:`\gamma = 0.95`, and
  without (:paramref:`bound_test_spending=False <fast_sddp.DynamicOptimizer.params.bound_test_spending>`, the default of the classic check)
  :math:`\gamma_j = \gamma` for every test ("A run tests many times" below says why).

The policy counts as converged when its expected cost is at most the *target*

.. math::

   \theta_k = \underline{v}_k + \varepsilon \, |\underline{v}_k| .

**Confidence bounds.** For a sample :math:`x = (x_1, \dots, x_n)` with the mean :math:`\bar{x}`
and the standard deviation :math:`\hat{\sigma}(x)` (divisor :math:`n - 1`), let :math:`z` be the
:math:`\gamma`-quantile of the standard normal distribution (1.645 for :math:`\gamma = 0.95`, computed to
double precision with algorithm AS 241 of Wichura 1988) and

.. math::

   h(x) = z \, \hat{\sigma}(x) / \sqrt{n}, \qquad L(x) = \bar{x} - h(x), \qquad U(x) = \bar{x} + h(x),

with :math:`h(x) = 0` for :math:`n = 1`. In the normal approximation, :math:`U(x)` is a one-sided
upper confidence bound at the level :math:`\gamma` for the expected cost of the policy that produced
the sample, and :math:`L(x)` a one-sided lower one. The screen uses these.

Test :math:`j` uses :math:`h_j(x)`, :math:`L_j(x)` and :math:`U_j(x)`, the same with :math:`z_j`,
the :math:`\gamma_j`-quantile (1.960, 2.394, 2.638 and 3.317 for :math:`j = 1, 2, 3, 10` with
spending at :math:`\gamma = 0.95`).

With :math:`z_f` the :math:`\gamma_f`-quantile (3.090 for :math:`\gamma_f = 0.999`),
:math:`h_f(x) = z_f \, \hat{\sigma}(x) / \sqrt{n}`, :math:`L_f(x) = \bar{x} - h_f(x)` and
:math:`U_f(x) = \bar{x} + h_f(x)` are the same bounds at the level :math:`\gamma_f`, with which a
test fails at once.

**Test paths.** Every run has one fixed sequence of *test paths*, which the training never uses.
Test path :math:`i = 0, 1, \dots` is drawn from a random stream of its own, derived from the seed of
the run and :math:`i`, when a test first needs it.

A test simulates the current policy on the first :math:`n` test paths, so the sample of a later test
extends that of an earlier one, and a path depends neither on the number of threads nor on the
sample sizes of earlier tests. Nothing is sampled in advance or stored between tests.

.. admonition:: Algorithm 2: convergence check at iteration :math:`k` (minimization)

   .. math::
      :nowrap:

      \[
      \begin{array}{rl}
      1: & \theta_k \gets \underline{v}_k + \varepsilon \, |\underline{v}_k| \\
      2: & \textbf{if } U(W_k) > \theta_k \textbf{ and no scheduled test is due} \\
         & \quad \textbf{then return } \text{not converged} \\
      3: & k' \gets k, \quad x \gets () \\
      4: & \textbf{loop} \\
      5: & \quad b \gets \min\bigl(\max(n_0, |x|),\, N - |x|\bigr) \\
         & \quad \text{simulate the policy on the test paths } |x|, \ldots, |x| + b - 1 \\
         & \quad \text{and append their (adjusted) costs to } x \\
      6: & \quad n \gets |x| \\
      7: & \quad \textbf{if } L_f(x) > \theta_k \textbf{ then return } \text{not converged} \\
      8: & \quad \textbf{if } h_j(x) \le r \, \varepsilon \, |\underline{v}_k|
           \textbf{ or } n \ge N \textbf{ then} \\
      9: & \qquad \textbf{if } U_j(x) \le \theta_k \textbf{ then return } \text{converged} \\
         & \qquad \textbf{else return } \text{not converged} \\
      10: & \textbf{end loop}
      \end{array}
      \]

   Notes on the lines:

   1. Line 2 is the screen. It needs no LP solves.
   2. Line 3 starts a test. The waiting period starts, and the scheduled tests up to :math:`k`
      count as done.
   3. After line 6, the test columns of row :math:`k` of the summary report :math:`\bar{x}`,
      :math:`\hat{\sigma}(x)/\sqrt{n}` and :math:`n`.
   4. Line 7 stops when the policy is clearly worse than the target.
   5. In line 8, :math:`j` is the number of this test in the run.

With :paramref:`control_variate=False <fast_sddp.DynamicOptimizer.params.control_variate>` this is
the classic check, the criterion of Shapiro (2011; see "Background" below).

With the control variate, the default wherever a check can run on lattice paths, the window and the
test paths of line 5 hold adjusted costs, where the control variate applies. The confidence bounds,
the tolerances and the schedule are the same, and by default the levels :math:`\gamma_j` of the
tests rise with :math:`j` ("A run tests many times" below).

**Screening** (line 2) passes if :math:`U(W_k) \le \theta_k`, that is, if

.. math::

   U(W_k) - \underline{v}_k \le \varepsilon \, |\underline{v}_k| .

The bound need not lie inside the interval :math:`[L(W_k), U(W_k)]`: the interval may lie entirely
above the bound, as long as its upper end exceeds the bound by at most
:math:`\varepsilon |\underline{v}_k|` (and an interval below the bound, which only sampling noise
can produce, passes too). The lower end :math:`L(W_k)` plays no role.

The window's paths were simulated with the policies of the last :math:`w` iterations, which are
typically no better than the current one, so the screen tends to be conservative. It costs no LP
solve, and only a passed screen spends simulations.

**Tests** (lines 3 to 10). The sample starts with the first :math:`n_0` test paths and doubles with
every further batch (1000, 2000, 4000, ... paths in total), up to :math:`N`, so a test looks at its
sample at most :math:`\lceil \log_2(N / n_0) \rceil + 1` times (8 with the defaults, the last batch
cut to reach :math:`N`).

The loop ends:

1. as soon as the policy is clearly worse than the target (line 7, at the level :math:`\gamma_f`),
   or
2. once the half-width :math:`h_j(x)` is at most :math:`r \varepsilon |\underline{v}_k|`, a quarter
   of the tolerance with the default :math:`r`, or :math:`N` paths have been simulated (line 8).

A test never passes before line 8 applies.

Every test reports its sample in the test columns of its row (line 6), also a test that ends after
its first batch at line 7, and :attr:`~DynamicOptimizer.convergence_tests` records it: its trigger,
its number :math:`j`, :math:`n`, :math:`\bar{x}`, :math:`\hat{\sigma}(x)`, :math:`\gamma_j`,
:math:`h_j(x)`, the *certified gap* :math:`(U_j(x) - \underline{v}_k) / |\underline{v}_k|` and
whether it passed. A test passes exactly when its certified gap is at most :math:`\varepsilon`.

The test paths are simulated on the lattice, or on the process with
:paramref:`forward_on_process=True <fast_sddp.DynamicOptimizer.params.forward_on_process>`. They add
no cuts. With
:paramref:`forward_on_process=True <fast_sddp.DynamicOptimizer.params.forward_on_process>` the
window and the test paths are costs on the process, while :math:`\underline{v}_k` bounds the lattice
problem, so the check then also absorbs the discretization error.

**What a test certifies.** Let :math:`\mu` be the expected cost of the current policy on the lattice
and :math:`G = (\mu - \underline{v}_k) / |\underline{v}_k|` its gap.

If :math:`G > \varepsilon`, then :math:`\theta_k < \mu`, and test :math:`j` passes only if
:math:`U_j(x) \le \theta_k < \mu`, which in the normal approximation has a probability of at most
about :math:`1 - \gamma_j` (about, since the sample size at which a test decides depends on its
sample).

The precision of line 8 decides how likely a good policy passes. Suppose
:math:`G = \varepsilon / 2`, that is,
:math:`\mu = \underline{v}_k + \varepsilon |\underline{v}_k| / 2`, and the test ends at line 8 with
:math:`h_j(x) \le \varepsilon |\underline{v}_k| / 4`. With probability :math:`\gamma_j`,
:math:`\bar{x} \le \mu + h_j(x)`, and then

.. math::

   U_j(x) \le \mu + 2 h_j(x) \le \underline{v}_k + \tfrac{\varepsilon}{2} |\underline{v}_k|
   + \tfrac{\varepsilon}{2} |\underline{v}_k| = \theta_k ,

so the test passes with a probability of at least :math:`\gamma_j`, and a policy with a smaller gap
with a higher one.

A smaller :math:`r` needs more paths: :math:`h_j(x)` is proportional to :math:`1 / \sqrt{n}`, so
halving :math:`r` needs four times the paths. So does a higher level: the paths that line 8 needs
grow with :math:`z_j^2`, so the tenth test of a run with spending needs
:math:`(3.317 / 1.960)^2 = 2.9` times the paths of the first one.

**Why a test fails at once only at the level** :math:`\gamma_f`. Every test simulates the first
:math:`n` paths of the same sequence.

If the first :math:`n_0` paths happen to make a good policy look worse than it is, a test that
failed at once at line 7 with the level :math:`\gamma` would fail in the same way in every later
test, since the paths stay the same and the policy changes little once it has converged: the sample
would never grow, and the run could not stop.

With :math:`\sigma` the standard deviation of the cost of a path and
:math:`s = \sigma / (\sqrt{n_0} \, |\underline{v}_k|)` the relative standard error of the first
batch, a policy with the gap 0 fails at once with the probability
:math:`\Phi(-(\varepsilon / s + z))` at the level of the pass, and with
:math:`\Phi(-(\varepsilon / s + z_f))` at the level :math:`\gamma_f`, :math:`\Phi` the standard
normal distribution function.

Example: on the gas storage case of the benchmarks, :math:`\sigma` is about 0.59 times the bound, so
:math:`s = 0.59 / \sqrt{1000} = 1.86\,\%` and, for :math:`\varepsilon = 1\,\%`,
:math:`\varepsilon / s = 0.54`: the probability is :math:`\Phi(-2.18) = 1.5\,\%` with
:math:`z = 1.645` and :math:`\Phi(-3.63) = 0.014\,\%` with :math:`z_f = 3.090`.

A test that does not fail at once grows its sample, and the first paths weigh less in a larger
sample. Tests of policies that are clearly worse than the target still fail at once, after the first
batch.

**A run tests many times.** The probabilities above hold for each test, and a run tests until a
test passes. How far the probability that a run stops at a policy with :math:`G > \varepsilon`
exceeds that of one test depends on how much the errors of its tests have in common.

*The classic check relies on the fixed test paths.* Its tests simulate the first :math:`n` paths of
the same sequence, and the cost of a test path changes little from one test to the next.

On the Brazilian case with 24 stages, between two tests 20 to 100 iterations apart, it changes
by 0.01 to 0.03 times the standard deviation of the costs (the standard deviation over the paths of
the change of a path's cost, relative to that of the costs: 0 for the same test,
:math:`\sqrt{2} = 1.41` for independent tests).

The tests then err together: paths that make the policy look better than it is do so in every test,
and paths that do not give no later test a new chance.

A run of the classic check therefore stops at a policy with :math:`G > \varepsilon` with a
probability close to that of one test, about :math:`1 - \gamma`, and every test has the level
:math:`\gamma`
(:paramref:`bound_test_spending=False <fast_sddp.DynamicOptimizer.params.bound_test_spending>`, its
default).

Spending would make the classic check much more expensive: its tests often decide at the cap
:math:`N`, where the half-width :math:`h_j(x)` grows with :math:`z_j`, so a later test passes only
at a smaller estimated gap. On the same case with :math:`\varepsilon = 1\,\%`, the classic check
with spending stopped in none of ten runs within 3,000 iterations.

*The check with the control variate spends.* The tangents of the surrogates are replaced between
tests (those of the last :paramref:`~fast_sddp.DynamicOptimizer.params.control_variate_size`
iterations), so the adjusted cost of the same test path changes from test to test, and every test
draws a largely new error: on the same case the change was 0.85 to 0.88 times the standard deviation
of the adjusted costs.

If the errors of :math:`J` tests of policies with a gap of exactly :math:`\varepsilon` were
independent, at least one of them would pass with the probability :math:`1 - \gamma^J` (64 % for
:math:`\gamma = 0.95` and :math:`J = 20`).

With spending
(:paramref:`bound_test_spending=True <fast_sddp.DynamicOptimizer.params.bound_test_spending>`, the
default with the control variate) the probabilities
:math:`1 - \gamma_j = (1 - \gamma) / (j (j + 1))` of the tests sum to
:math:`(1 - \gamma) \sum_{j \ge 1} (1 / j - 1 / (j + 1)) = 1 - \gamma`.

So by the union bound the probability that any test of a run passes at a policy with
:math:`G > \varepsilon`, and thus that the run stops at such a policy, is at most about
:math:`1 - \gamma`, whatever the dependence between the tests (about, as each test is in the normal
approximation).

The price is a higher level for the later tests, which need more test paths. The small variance of
the adjusted costs makes it affordable, and the relative spacing :math:`g` keeps the number of
tests, and so their levels, moderate.

On the Brazilian case with 24 stages and :math:`\varepsilon = 1\,\%`, an evaluation of the stopped
policies on new paths estimated that 4.4 of 12 runs with the control variate and the level 0.95 for
every test stopped at a policy whose gap exceeded the tolerance (the sum over the runs of the
probability that the gap of its policy exceeds :math:`\varepsilon`).

A check that holds its level for the run allows at most :math:`12 \cdot 0.05 = 0.6` such runs. With
spending the estimate was between 0.2 and 1.0 for every window and spacing that was tried.

:paramref:`bound_test_spending=True <fast_sddp.DynamicOptimizer.params.bound_test_spending>` or ``False`` forces either choice for both checks.

**A bound at or near zero.** The tolerance :math:`\varepsilon |\underline{v}_k|` is relative to the
bound. The closer :math:`\underline{v}_k` lies to zero, the more paths the precision of line 8
needs, until every test runs to :math:`N` paths, which bounds its cost.

For :math:`\underline{v}_k = 0` the target is the bound itself, the precision holds only for a
sample without spread, and the certified gap is undefined (``NaN`` in
:attr:`~DynamicOptimizer.convergence_tests`). A test then passes only if :math:`U(x) \le 0`. A
relative tolerance is not meaningful for such problems: stop them with
:paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations` or
:paramref:`~fast_sddp.DynamicOptimizer.params.time_limit`
(:paramref:`bound_test=False <fast_sddp.DynamicOptimizer.params.bound_test>`).

For a **maximization** everything is mirrored: with the upper bound :math:`\overline{v}_k` of the
optimal expected reward, :math:`\theta_k = \overline{v}_k - \varepsilon |\overline{v}_k|`; the
screen requires :math:`L(W_k) \ge \theta_k`; a test fails at once if :math:`U_f(x) < \theta_k`, is
precise enough when :math:`h(x) \le r \varepsilon |\overline{v}_k|`, and returns converged if
:math:`L(x) \ge \theta_k`; its certified gap is
:math:`(\overline{v}_k - L(x)) / |\overline{v}_k|`.

Every row reports the window, also the row of a test: ``policy_value`` is the mean of :math:`W_k`
(of the iterations so far while :math:`k < w`), with its standard error
:math:`\hat{\sigma}/\sqrt{n}` (:math:`\hat{\sigma}` with the divisor :math:`n - 1`, so NaN for
:math:`n = 1`) and ``sample_size`` :math:`n`.

The row of a test also reports the sample of the test, in ``test_value``, ``test_std_error``,
``test_sample_size`` and ``test_variance_ratio`` (line 6). These columns are ``NaN`` and 0 in the
rows without a test.

The check is skipped when :paramref:`~fast_sddp.DynamicOptimizer.params.risk_measure` is not
``"expectation"`` (also for ``"nested_cvar"`` with
:paramref:`cvar_lambda=0 <fast_sddp.DynamicOptimizer.params.cvar_lambda>`), because the bound then
refers to the risk-adjusted objective, not to the expected objective of the policy.

The convergence checks do not change the training: the test paths use random streams of their own,
the bound computations do not set the warm starts of the training solves, and the test paths record
no cuts and no cut activity. With
:paramref:`per_node_basis=True <fast_sddp.DynamicOptimizer.params.per_node_basis>` (the default) a
run with or without convergence checks follows the same iterations until it stops.

Two exceptions:

1. With :paramref:`per_node_basis=False <fast_sddp.DynamicOptimizer.params.per_node_basis>` every
   solve starts from the basis that the thread's LP last held, which the test paths change
   (round-off differences, which degenerate problems can amplify).
2. With :paramref:`forward_on_process=True <fast_sddp.DynamicOptimizer.params.forward_on_process>`
   on a process that hands out stored values in turn (a :class:`TimeSeriesSample` without
   :paramref:`~fast_sddp.TimeSeriesSample.params.bootstrap`, an :class:`EmpiricalDist` with
   :paramref:`bootstrap=False <fast_sddp.EmpiricalDist.params.bootstrap>`), the test paths take the
   next stored values, so the training paths continue from another position, the test paths of the
   tests differ, and a sample larger than the stored paths repeats them, which makes its confidence
   bound too narrow.

The control variate
~~~~~~~~~~~~~~~~~~~

The costs of the paths vary with the outcomes of the random data. This spread does not vanish
as the training converges, and it decides how many test paths a check needs. With
:paramref:`control_variate=True <fast_sddp.DynamicOptimizer.params.control_variate>` the check subtracts from every path cost a control with expectation
zero that removes most of this spread (an instance of the approximating martingales of Henderson
and Glynn 2002).

*Default.* :paramref:`~fast_sddp.DynamicOptimizer.params.control_variate` defaults to ``True`` where
a convergence check can run on lattice paths:
:paramref:`~fast_sddp.DynamicOptimizer.params.bound_test` on, risk neutral,
:math:`\max(w, K_{\min}) < K_{\max}` and not
:paramref:`~fast_sddp.DynamicOptimizer.params.forward_on_process`.

Elsewhere (:paramref:`bound_test=False <fast_sddp.DynamicOptimizer.params.bound_test>`, a risk
measure, a fixed number of iterations, paths on the process) it defaults to ``False``, so that these
runs do not keep the tangent store and train as before. An explicit value is used as given, and
:attr:`~DynamicOptimizer.options` shows the value in effect.

The description is again for a **minimization**;
for a maximization the library negates the objective, so the same formulas hold for the negated
rewards.

Let a lattice path visit the nodes :math:`i_0, i_1, \dots, i_{T-1}`, let :math:`x_t` be its incoming
resources at stage :math:`t` (the resources leaving stage :math:`t-1`), and let :math:`V_t(x, i)` be
the optimal value of the stage-:math:`t` problem of node :math:`i` at incoming resources :math:`x`
with the node's current value function (the stage cost plus :math:`\gamma` times the value
function).

In iteration :math:`\kappa` the backward pass solves every node :math:`i` of stage :math:`t \ge 1`
at an incoming trial state :math:`\hat{x}^\kappa_{ti}` (with
:paramref:`forward_pass="single_path" <fast_sddp.DynamicOptimizer.params.forward_pass>` the same for
all nodes of the stage). Its objective :math:`v^\kappa_{ti}` and fixing duals :math:`g^\kappa_{ti}`
give the tangent :math:`v^\kappa_{ti} + (g^\kappa_{ti})^\top (x - \hat{x}^\kappa_{ti})`. A node
stores some of its tangents (:paramref:`~fast_sddp.DynamicOptimizer.params.control_variate_cuts`,
below) as the surrogate of its stage value,

.. math::

   h_t(x, i) = \max_{\kappa \in S_{ti}} \bigl( v^\kappa_{ti} + (g^\kappa_{ti})^\top (x - \hat{x}^\kappa_{ti}) \bigr),
   \qquad h_t \equiv 0 \text{ while } S_{ti} = \emptyset .

No extra LP is solved: the tangents are the latest cuts that the parents merge anyway. With
:math:`p_{mj}` the transition probabilities and :math:`q_r` the root probabilities, the controls
are

.. math::

   C_t = h_t(x_t, i_t) - \sum_j p_{i_{t-1} j} \, h_t(x_t, j) \quad (t \ge 1), \qquad
   C_0 = V_0(i_0) - \sum_r q_r V_0(r) ,

where :math:`V_0(r)` are the root values of the last bound computation (:math:`C_0 = 0` for one
root). The **adjusted cost** of the path is

.. math::

   \hat{y} = y - \sum_{t=0}^{T-1} \gamma^t C_t .

*Unbiasedness.* Let the surrogates be fixed before the path is drawn. Given the path up to stage
:math:`t-1`, the incoming resources :math:`x_t` are fixed and the node :math:`i_t` is drawn with the
probabilities :math:`p_{i_{t-1} j}`, so every :math:`C_t` has conditional expectation zero and
:math:`E[\hat{y}] = E[y]`, the value of the policy, for any surrogates.

On the training paths of the screen this holds because the tangents of an iteration are computed in
its backward pass, after its forward pass, and the root values are those of the previous iteration.

The test paths use the tangents and root values of the current iteration, and the training never
uses these paths, so given the policy and the surrogates their adjusted costs are independent and
identically distributed with the mean of the policy, and the test applies to them unchanged.

*Variance.* The control replaces the spread of the successors' values by the spread of the errors
:math:`h_t - V_t` of the surrogates. The part of the variance due to the gaps of the value functions
at the visited states remains. Only the spread of the errors matters, not their level.

A variance ratio :math:`\rho = \mathrm{Var}(\hat{y}) / \mathrm{Var}(y) < 1` reduces the number of
test paths needed for a given precision by the factor :math:`\rho`, down to the first batch of
:math:`n_0` paths, and narrows the interval of the screen by :math:`\sqrt{\rho}`.

The summary column ``variance_ratio`` reports :math:`\rho` of the window and ``test_variance_ratio``
that of the test paths of a test, ``NaN`` for raw samples, for fewer than two values and for raw
costs without spread. A standard deviation of the raw costs of at most :math:`10^{-9}` times the
largest magnitude of the bound and the values counts as no spread: it is round-off.

*The tangents a node stores* (:paramref:`~fast_sddp.DynamicOptimizer.params.control_variate_cuts`), with :math:`K_t` nodes at stage
:math:`t`, :math:`d` incoming resources and :math:`n` iterations:

* ``"last"`` (default): the tangents of the last :math:`m` = :paramref:`~fast_sddp.DynamicOptimizer.params.control_variate_size`
  iterations (default 20). Memory :math:`K_t m (d + 1)` numbers per stage; a control evaluates
  the surrogates of the realized node and of the successors of the previous node, each over
  :math:`m` tangents.
* ``"all"``: every tangent. As long as no cuts are removed (:paramref:`cut_selection="off" <fast_sddp.DynamicOptimizer.params.cut_selection>`), every
  further tangent can only reduce the errors, so this setting gives the most accurate
  surrogates. Memory and evaluation time grow with :math:`n`: :math:`K_t n (d + 1)` numbers per
  stage, about 480 MB for :math:`K_t = 100`, 120 stages, :math:`d = 4` and :math:`n = 1000`.
* ``"level1"``: the Level 1 dominance rule. Every node keeps the incoming states of its own trial
  solves (with
  :paramref:`forward_pass="single_path" <fast_sddp.DynamicOptimizer.params.forward_pass>` the trial
  states of its stage) and, at each, the tangent with the highest value there.

  A new tangent takes over a state where it is higher by more than :math:`10^{-12}` relative, and a
  tangent is removed for good as soon as it is the highest at no stored state.

  The stored tangents are a subset of those of ``"all"``, so the surrogate is never above that of
  ``"all"``. As long as no cuts are removed
  (:paramref:`cut_selection="off" <fast_sddp.DynamicOptimizer.params.cut_selection>`), the two are
  equal at the stored states (within this tolerance): the tangent computed at a state is then at
  least as high there as every earlier one.

  Under cut selection the stage values can fall, so a tangent removed earlier can be the highest at
  a state stored later, and the surrogate can be lower there too.

  A node holds at most one tangent per stored state, plus per state an index pair and a value.
  Adding a tangent costs :math:`O(\text{states} \times d)`, as for the cut selection ``"level1"``.

*Raw costs.* The control needs lattice nodes along a path.

1. With :paramref:`forward_on_process=True <fast_sddp.DynamicOptimizer.params.forward_on_process>`
   the window and the test paths stay raw. The default is then ``False``. An explicit
   :paramref:`control_variate=True <fast_sddp.DynamicOptimizer.params.control_variate>` gives a
   warning at construction, and the nodes store their tangents, for
   :meth:`~DynamicOptimizer.evaluate_control_variate`.
2. With :paramref:`forward_pass="all_nodes" <fast_sddp.DynamicOptimizer.params.forward_pass>` the
   window stays raw (the forward objective is a weighted sum over all nodes, not the cost of a
   path), while the test paths, which are lattice paths, are adjusted.

In the first iteration nothing is stored yet, and the controls are 0. The surrogates are not saved
with the value functions: :meth:`~DynamicOptimizer.load_value_function` clears those that depend on
the replaced value functions.

*Cut selection.* Unbiasedness holds for any surrogates. The bound on the errors in the note, and
the statement that more tangents give smaller errors, need value functions that only increase,
which cut selection violates: under ``"level1"`` (the default), ``"dominance"`` or ``"activity"``
a stored tangent can lie above the current stage value, and the errors and the local gaps have
no fixed sign.

*Training.* The controls draw no random numbers, solve no LP and change no basis and no cut, so
a run with the control variate trains exactly like one without it, with the same seed, until one
of them stops, and both test on the same test paths. Results do not
depend on the number of threads. :meth:`~DynamicOptimizer.evaluate_control_variate` evaluates
the controls on paths of its own, for diagnostics.

Background
~~~~~~~~~~

The check is the statistical stopping criterion of Shapiro (2011, Remarks 1 and 4).

The forward step simulates :math:`M` paths of the current policy. Their costs have the mean
:math:`\tilde{\vartheta}` and the standard deviation :math:`\hat{\sigma}_\vartheta`, and, with
:math:`z_p` the :math:`p`-quantile of the standard normal distribution,
:math:`\tilde{\vartheta} + z_\gamma \hat{\sigma}_\vartheta / \sqrt{M}` is an upper confidence bound
at level about :math:`\gamma` for the expected cost of the policy, hence for the optimal value.

Pereira and Pinto (1991, p. 368) stop as soon as the lower bound :math:`\underline{\vartheta}_k`
enters the two-sided confidence interval of :math:`\tilde{\vartheta}`, that is, once
:math:`\underline{\vartheta}_k > \tilde{\vartheta} - z_{(1 + \gamma)/2} \hat{\sigma}_\vartheta / \sqrt{M}`.
Shapiro points out that this gives no guarantee on the accuracy: the larger the variance and the
confidence, the sooner the procedure stops.

He proposes instead to stop when the difference between the upper confidence bound and the lower
bound is below a prescribed accuracy :math:`\varepsilon`, which suggests with confidence about
:math:`\gamma` that the problem (there the sample average approximation, here the lattice problem)
is solved with accuracy :math:`\varepsilon`.

Algorithm 2 applies this criterion, with the normal approximation, and differs in three points:

1. The accuracy is relative to the bound (:math:`\varepsilon |\underline{v}_k|`).
2. The sample grows until the confidence bound is precise enough (line 8).
3. A screen on the training forward passes decides whether the test paths are simulated at all.

The first batch of :math:`n_0 = 1000` paths keeps the normal approximation adequate also for skewed
costs.

Shapiro (2011, Remark 5) also notes that a minimum of :math:`k` upper bounds, each at level
:math:`\gamma`, holds only at level about :math:`1 - k (1 - \gamma)` (Bonferroni), so that
individual bounds at level :math:`1 - (1 - \gamma)/k` would be needed. The same applies to repeated
tests: a test at the level :math:`\gamma` repeated over many tests gives more chances to stop once
on a lucky sample.

Since the number of tests of a run is not known in advance, the check with the control variate
spends the error probability over an unbounded sequence of tests instead of dividing it by a fixed
:math:`k` (:paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_spending`, the levels
:math:`\gamma_j` above).

The classic check needs no such correction: all tests of a run use the same test paths, on which its
costs change little between tests, so its tests err together ("A run tests many times" above).

Both checks let a test pass only once its sample is precise or :math:`N` paths have been simulated
(line 8 of Algorithm 2), and keep the tests at least :math:`w` iterations and a fraction :math:`g`
of the iterations apart.

The screens after every iteration only decide when a test is worth its simulations: a lucky window
can trigger a test earlier, but the verdict of the test rests on the test paths alone.

Shapiro (2011, Section 5) further remarks that a stabilization of the lower bounds does not mean
that the problem is solved, only that further iterations do not improve the policy much. The library
therefore has no stopping rule based on stalling bounds or decisions.

References:

* S. G. Henderson and P. W. Glynn (2002). Approximating martingales for variance reduction in
  Markov process simulation. *Mathematics of Operations Research* 27(2), 253--271.
  doi:10.1287/moor.27.2.253.329.
* M. V. F. Pereira and L. M. V. G. Pinto (1991). Multi-stage stochastic optimization applied
  to energy planning. *Mathematical Programming* 52, 359--375. doi:10.1007/BF01582895.
* A. Shapiro (2011). Analysis of stochastic dual dynamic programming method. *European Journal
  of Operational Research* 209(1), 63--72. doi:10.1016/j.ejor.2010.08.007.
* M. J. Wichura (1988). Algorithm AS 241: the percentage points of the normal distribution.
  *Journal of the Royal Statistical Society, Series C (Applied Statistics)* 37(3), 477--484.
  doi:10.2307/2347330.

Switching rules off
~~~~~~~~~~~~~~~~~~~

To run a fixed number of iterations, set :paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations` and :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations` to the same
value. :paramref:`bound_test=False <fast_sddp.DynamicOptimizer.params.bound_test>` switches the convergence check off; :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations` and
:paramref:`~fast_sddp.DynamicOptimizer.params.time_limit` then stop the run. These values are part of :attr:`~DynamicOptimizer.options`,
and an optimizer built from saved options inherits them.

Cut selection
-------------

Every backward pass adds a cut to every node, so without selection the stage LPs grow with the
number of iterations. :paramref:`~fast_sddp.DynamicOptimizer.params.cut_selection` decides which
cuts stay in the LPs.

The value function of a node is, at every point, its *tightest* cut there: the highest cut for a
minimization (the maximum of the cuts, a convex lower approximation of the future cost), the lowest
cut for a maximization (the minimum of the cuts, a concave upper approximation of the future
reward).

.. list-table::
   :header-rows: 1
   :widths: 15 50 35

   * - Rule
     - What leaves the LP
     - Trade-off
   * - ``"level1"`` (default)
     - Each node stores its trial points and, per point, the tightest cut there. A cut stays
       while it is the tightest at one stored point at least.
     - Keeps the value function exactly at all trial points. Gave the best policies at equal
       training time in our benchmarks. Bookkeeping costs grow with the number of trial points.
   * - ``"dominance"``
     - A new cut removes the cuts that it is at least as tight as at their own trial points.
     - Cheapest. A removed cut may have been the tightest elsewhere, so the bound can become
       slightly more optimistic (lower for a minimization, higher for a maximization).
   * - ``"activity"``
     - Cuts whose LP row was not binding in any solve of the node for :paramref:`~fast_sddp.DynamicOptimizer.params.activity_window`
       (50) iterations.
     - Smallest LPs and fastest bound progress, but clearly worse policies in our benchmarks.
   * - ``"off"``
     - Nothing.
     - Monotone bound; LPs keep growing.

``"level1"`` and ``"activity"`` can keep removed cuts in an archive (:paramref:`~fast_sddp.DynamicOptimizer.params.max_archived_cuts` per
node; the default 0 frees them at once, -1 keeps all): an archived cut returns to the LP when it
becomes the best cut at a new trial point.

New cuts are added only if they improve the node's value function at their trial point (raise it for
a minimization, lower it for a maximization) by more than
:paramref:`~fast_sddp.DynamicOptimizer.params.cut_rejection_threshold` (1e-9) times the size of the
cut's terms there, ``|intercept| + sum_j |slope_j x_j|``: the precision to which the cut's value is
computed, so the threshold means the same for objectives of any magnitude.

Every cut is **cleaned** before it is added:

1. A coefficient whose largest effect over the bounds of its resource is negligible
   (:paramref:`~fast_sddp.DynamicOptimizer.params.cut_impact_tolerance`, relative to the cut's
   value) or that is tiny next to the other coefficients
   (:paramref:`~fast_sddp.DynamicOptimizer.params.cut_coef_tolerance`, relative to the largest) is
   set to zero.
2. The intercept is moved so that the cleaned cut stays valid (lowered for a minimization, raised
   for a maximization).

This protects the LP numerics. Both tolerances are 1e-9 and 0 disables them.

Risk measures
-------------

The cut of a node combines the cuts of its successors. :paramref:`~fast_sddp.DynamicOptimizer.params.risk_measure` decides the weights:

* ``"expectation"`` (default): the transition probabilities (risk-neutral).
* ``"nested_cvar"``: :math:`(1 - \lambda)\,\mathbb{E} + \lambda\,\mathrm{CVaR}_\alpha`, the
  combination of the expectation and the conditional value-at-risk of the worst :math:`\alpha`
  fraction of outcomes, applied at every stage transition (a nested risk measure). Set
  :paramref:`~fast_sddp.DynamicOptimizer.params.cvar_alpha` (:math:`\alpha`) and :paramref:`~fast_sddp.DynamicOptimizer.params.cvar_lambda` (:math:`\lambda`):

  .. code-block:: python

     opt = DynamicOptimizer(problem, lattice, risk_measure="nested_cvar",
                            cvar_alpha=0.1, cvar_lambda=0.25)
* ``"worst_case"``: all weight on the worst successor.

"Worst" means the lowest reward for a maximization and the highest cost for a minimization.

Forward passes
--------------

:paramref:`forward_pass="single_path" <fast_sddp.DynamicOptimizer.params.forward_pass>` (default) samples one path per iteration and gives its trial
points to all nodes of each stage, so every node gets a new cut in every iteration.

:paramref:`forward_pass="all_nodes" <fast_sddp.DynamicOptimizer.params.forward_pass>` samples no
path: every iteration solves every node of the lattice, stage by stage, the nodes of a stage in
parallel.

A node of stage ``t >= 1`` starts from the resources leaving one of its predecessors, drawn with the
posterior probability :math:`P(m \mid i) = p(m)\,P(m \to i) / p(i)`, so each node gets a trial point
of its own (a state the policy reaches at that node) and a cut there.

The iteration's forward objective is the probability-weighted sum of the stage objectives of all
nodes, an unbiased and much less noisy estimate of the policy's value on the lattice than one path.
An iteration costs about two LP solves per node.

A node merges its children's latest cuts, which were computed at the children's own incoming states.
They are tight at its trial point only for the children that drew it.

The variant therefore suits lattices whose nodes have one or few predecessors: on a scenario tree it
is nested Benders decomposition (a binary tree with 255 nodes and an 8-stage inventory problem: 9
iterations and 4 590 LP solves to the optimum, against 224 iterations and 58 912 solves with
``"single_path"``).

On densely connected lattices it learns more slowly per solve and can stall slightly below the
optimum.

The Brazilian case of the repository without discounting, with 20 nodes per stage (a node has
about 19 predecessors), 50 iterations, 4 threads, forward paths on the lattice
(``cases/brazil/run.py --discount 1 --nodes 20 --iterations 50 --threads 4 --forward lattice`` or
``--forward all-nodes``, ``--sim-paths 1000``; since these runs the case discounts by 0.9906 per
month by default):

===============  =======  ==========  ===========  ==============================
forward pass     seconds  LP solves   bound        policy cost (1000 GPAR paths)
===============  =======  ==========  ===========  ==============================
``single_path``  3.9      125 050     3.06e8       5.72e8
``all_nodes``    5.3      238 100     1.79e8       6.95e8
===============  =======  ==========  ===========  ==============================

(95 single-path iterations, about the same number of solves (237 595), reach the bound 3.28e8
and the policy cost 5.30e8; one run each on a shared 4-vCPU cloud VM, so the seconds are
rough.)
``"all_nodes"`` cannot be combined with :paramref:`~fast_sddp.DynamicOptimizer.params.forward_on_process` (its states are the lattice
nodes); as with ``"single_path"``, its results do not depend on the number of threads.

By default the forward paths are sampled from the lattice. With
:paramref:`forward_on_process=True <fast_sddp.DynamicOptimizer.params.forward_on_process>` they are
sampled from the attached process (the optimizer was given a process, not a lattice): the stage
problems use the sampled values of the random coefficients and the value function of the nearest
lattice node.

The trial points then cover the states of the real process, and ``policy_value`` estimates the
policy's value on the process rather than on the lattice:

.. code-block:: python

   lattice = Lattice.from_process(process, num_stages=T,
                                  nodes_per_stage=100, seed=1)
   opt = DynamicOptimizer(problem, process, lattice=lattice,
                          forward_on_process=True, seed=1)

Experience replay
-----------------

In an ordinary iteration the cut of a node is built from the value functions of the next stage as
they are at that moment. Early in the training these are poor, so the early cuts of the early stages
are weak, and an ordinary iteration improves them only when a forward path happens to come close to
their trial points again.

The approximation error of the late stages propagates backwards and stays in the early cuts.
**Experience replay** (batch learning; D. Ávila, A. Papavasiliou and N. Löhndorf, "Batch Learning
SDDP for Long-Term Hydrothermal Planning", *IEEE Transactions on Power Systems* 39(1), 2024,
614-625) revisits trial points of earlier iterations with the current value functions:

* every :paramref:`~fast_sddp.DynamicOptimizer.params.replay_interval`-th iteration is a **replay iteration**;
* its backward pass chooses, per stage, a **batch** of :paramref:`~fast_sddp.DynamicOptimizer.params.replay_batch_size` stored trial points
  of earlier iterations (the *replay memory* is the stage's table of trial points; a point equal
  to an earlier one counts once, and points equal to the trial point of the current iteration
  are left to the ordinary part of the backward pass);
* going backwards, every node of stage ``t`` is solved at its trial point and at every point of the
  batch of stage ``t - 1``, with the value functions of stage ``t`` already refreshed in the same
  backward pass.

  The nodes of stage ``t - 1`` merge these solutions into new cuts at the batch points, exactly as
  at the trial point (risk measure, cut cleaning, rejection threshold, cut selection). The stage-0
  value functions are refreshed at the batch of stage 0.

.. code-block:: python

   opt = DynamicOptimizer(problem, lattice, replay_interval=5,
                          replay_batch_size=20, replay_selection="cyclic",
                          seed=1)
   opt.solve()
   columns = ["optimistic_bound", "num_solves", "num_replay_solves"]
   print(opt.num_replay_solves, opt.summary[columns].tail())

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - keyword
     - default
     - meaning
   * - :paramref:`~fast_sddp.DynamicOptimizer.params.replay_interval`
     - 0 (off)
     - every iteration whose number is a multiple of it replays
   * - :paramref:`~fast_sddp.DynamicOptimizer.params.replay_batch_size`
     - 20
     - trial points per stage and replay. ``None`` replays all stored points (the full batch,
       see "Cost")
   * - :paramref:`~fast_sddp.DynamicOptimizer.params.replay_selection`
     - ``"cyclic"``
     - how the batch is chosen (below)

Selection rules (:paramref:`~fast_sddp.DynamicOptimizer.params.replay_selection`):

* ``"cyclic"``: in insertion order, oldest first, continuing where the previous replay of the
  stage stopped and wrapping around, so that every stored point is refreshed in turn.
* ``"random"``: uniformly without replacement, from a random stream of its own (reproducible
  with :paramref:`~fast_sddp.DynamicOptimizer.params.seed`, independent of the thread count).
* ``"recent"``: the most recently stored points.
* ``"best"`` and ``"worst"``: the points whose most recent cut is closest to (best) or farthest
  below (worst) the current value function, measured by
  :math:`\delta_b = \sum_i p_i \,(V_i(x_b) - y_{i,b})` over the nodes :math:`i` of the stage
  (:math:`p_i` the node probability, :math:`V_i(x_b)` its value function at the point,
  :math:`y_{i,b}` the value there of the cut most recently merged for it at the point).

  They read these values from the level-1 bookkeeping and need
  :paramref:`cut_selection="level1" <fast_sddp.DynamicOptimizer.params.cut_selection>`. The paper
  found its "best" rule ahead early in the training and like the full batch later.

**Cost.** A replay iteration adds ``batch x (nodes per stage) x (stages - 1)`` LP solves, i.e. the
work of ``batch`` ordinary backward passes. With
:paramref:`replay_interval=Z <fast_sddp.DynamicOptimizer.params.replay_interval>` an iteration costs
on average about ``1 + batch / Z`` ordinary iterations (``1 + 20 / Z`` with the default batch).

The full batch
(:paramref:`replay_batch_size=None <fast_sddp.DynamicOptimizer.params.replay_batch_size>`) has no
such bound: every iteration adds its distinct trial points to the stage's table, one per stage with
``"single_path"`` and up to one per node with ``"all_nodes"``.

With one point per iteration the replay at iteration ``p`` solves at about ``p`` points per stage,
and ``N`` iterations cost about ``N / (2 Z)`` times the ordinary training on top of it (50 times for
``N = 1000`` and ``Z = 10``). With ``m`` points per iteration (up to the nodes per stage) the table
grows up to ``m`` times as fast, and so does this cost.

Use the full batch for short runs, and a fixed batch (the default 20, or a few dozen) otherwise, in
particular with ``"all_nodes"``. Replay pays off when the bound improves slowly over many stages
(long horizons with storage): it spends solves on refreshing the cuts that define the value
functions instead of on new forward paths.

**Parallel work.** An ordinary backward pass has one LP per node and stage between two
synchronization points (a stage must be finished before the previous one starts), so with few nodes
per stage many cores wait at every stage.

A replay iteration solves every node at every batch point of the stage, i.e. ``batch`` times more
independent LPs per stage. They are handed out to the threads as tasks of one node and a few points,
so the threads stay busy until the stage is done.

Results do not depend on the number of threads: every replay solve starts from its node's saved
basis, and the pools are updated in a fixed order.

**Interaction with the other options.** Replayed cuts go through the cut selection like every other
cut:

1. Under ``"level1"`` a refreshed cut takes over its point and the old cut leaves the LP when it is
   the best nowhere.
2. ``"dominance"`` replaces the older cut at the same point.
3. ``"activity"`` counts replay solves as training solves.
4. ``"off"`` keeps every cut, so the LPs grow faster.

Replay works with both forward-pass variants (``"single_path"``, ``"all_nodes"``), forward passes on
the process and all risk measures. Ctrl-C during a replay iteration is honored between stages: the
remaining stages run without replay, so the iteration ends as an ordinary one.

The replay state (the position of the cyclic selection, the values behind ``"best"`` and
``"worst"``) is not saved with the value function: an optimizer that loads a value function starts
the cyclic selection at the oldest point and treats every point as unknown for ``"best"`` and
``"worst"`` (they rank unknown points as :math:`\delta = +\infty`).

Threads and reproducibility
---------------------------

:paramref:`~fast_sddp.DynamicOptimizer.params.num_threads` (default: all cores) sets the threads of
the backward pass, the all-nodes forward pass and the test paths of convergence checks (simulations
take their own :paramref:`~fast_sddp.DynamicOptimizer.params.num_threads`).

With a seed (:paramref:`seed=... <fast_sddp.DynamicOptimizer.params.seed>`) and the default
:paramref:`per_node_basis=True <fast_sddp.DynamicOptimizer.params.per_node_basis>`, every solve of a
node starts from that node's own saved LP basis, so bounds, cuts, summaries and simulations are
bit-identical for any number of threads. Without a seed each run draws a random seed.

:paramref:`per_node_basis=False <fast_sddp.DynamicOptimizer.params.per_node_basis>` saves memory for
very large lattices. Results may then differ between runs with several threads (on the gas storage
benchmark, by up to 6 % in early iterations and by about 2e-6 at the end of 200 iterations).

Long runs
---------

* Ctrl-C during :meth:`~DynamicOptimizer.solve` stops after the running iteration with status
  ``INTERRUPTED``; the optimizer stays usable.
* Ctrl-C during :meth:`Policy.simulate` or :meth:`Policy.simulate_paths` finishes the paths being
  evaluated, starts no further path and raises :class:`KeyboardInterrupt` (there is no partial
  result); the optimizer and the policy stay usable.
* A stage LP that cannot be solved raises :class:`RuntimeError` naming the stage, the node and an
  MPS file of the LP in :paramref:`~fast_sddp.DynamicOptimizer.params.error_dir` (default: the
  system temporary directory). Before that, a recovery ladder retries the solve (re-solve, dual
  simplex with steepest-edge pricing, primal simplex from an all-slack basis, rebuild of the LP).

  It solves the feasible LPs on which the default dual simplex fails for round-off reasons, which
  happens with the large cut slopes of risk-averse value functions. A model with complete recourse
  does not raise the error.
* ``solve(background=True)`` trains in a background thread of the same process;
  :attr:`~DynamicOptimizer.is_running`, :attr:`~DynamicOptimizer.summary` and
  :meth:`~DynamicOptimizer.stop` work while it runs, and :meth:`~DynamicOptimizer.join` waits for
  the end.
* Progress messages go to the ``"fast_sddp"`` logger (``logging.basicConfig(level=logging.INFO)``
  shows them). The core logs every :paramref:`~fast_sddp.DynamicOptimizer.params.log_interval`-th
  summary row (default 5), the rows at which a test of the convergence check ran and the final row.

  It writes one line per row with short headers, so that a line fits in 100 characters: ``iter``
  (``iteration``), ``bound`` (``optimistic_bound``), ``policy`` (``policy_value``), ``std_err``,
  ``n`` (``sample_size``), ``seconds``, ``cuts`` (``num_cuts``), ``solves`` (``num_solves``),
  ``replays`` (``num_replay_solves``, only with experience replay), ``primal`` and ``dual`` (the
  deltas).

  A test follows on a line of its own (its trigger, its number and level, sample size, mean,
  half-width, certified gap and outcome), and so does a final status. The ``policy`` column of the
  row of a test shows the window, as in every row. :attr:`~DynamicOptimizer.summary` has every row.

LP solver options
-----------------

:paramref:`~fast_sddp.DynamicOptimizer.params.lp_options` sets options of the stage LPs (Clp's dual simplex):

==========================  ========  ==========================================================
key                         default   meaning
==========================  ========  ==========================================================
``initial_cut_rows``        32        initial number of cut rows per stage LP (grown as needed;
                                      not a limit on the number of cuts)
``scaling``                 False     Clp scaling
``primal_tolerance``        1e-7      primal feasibility tolerance
``dual_tolerance``          1e-7      dual feasibility tolerance
``perturbation``            100       Clp perturbation setting
``steepest_edge``           False     dual steepest-edge pricing instead of Dantzig pricing
``scale_cut_rows``          True      divide each cut row by the power of two at or above its
                                      largest coefficient (exact), so that the feasibility
                                      tolerance is relative to the row's size
``coefficient_rounding``    1e-9      coefficients and incoming state values below this in
                                      absolute value are written as 0
``artificial_bounds``       True      box unbounded resources at +/-99999 when an LP is
                                      unbounded (with a warning); False raises an error
``max_simplex_iterations``  0         simplex iterations per solve (0: at least 10 000)
``log_level``               0         Clp's own output
==========================  ========  ==========================================================

Options as data
---------------

:attr:`DynamicOptimizer.options` returns the effective options as a dict keyed by the keyword
names (numbers, strings, booleans, ``None`` and the :paramref:`~fast_sddp.DynamicOptimizer.params.lp_options` dict, so ``json.dumps``
writes it as it is). Store it with the results of a run, and pass it as keyword arguments to
repeat the run's settings:

.. code-block:: python

   import json
   with open("run.json", "w") as f:
       json.dump(opt.options, f)
   ...
   with open("run.json") as f:
       again = DynamicOptimizer(problem, lattice, **json.load(f))

Unknown keywords raise :class:`TypeError`.
