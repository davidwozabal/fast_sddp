Quick start
===========

This page solves a complete example: a retailer plans purchases over twelve months under random
demand. The script is ``docs/source/examples/quickstart.py`` in the repository. With :tt:`fast_sddp`
installed (``python3 -m pip install .``), run it from the repository root:

.. code-block:: bash

   python3 docs/source/examples/quickstart.py

The problem
-----------

The months are :math:`t = 0, 1, \ldots, T-1` with :math:`T = 12`. In month 0 the retailer buys
the initial stock. In every month :math:`t \ge 1` the retailer sells part of the stock, buys new
goods and carries the rest into the next month.

.. list-table::
   :header-rows: 1
   :widths: 12 58 12 18

   * - Symbol
     - Meaning
     - Value
     - Name in the code
   * - :math:`p`
     - selling price per unit
     - 1.1
     - ``p``
   * - :math:`c`
     - purchase price per unit
     - 0.9
     - ``c``
   * - :math:`h`
     - holding cost per unit that is carried into a month and not sold in it
     - 0.1
     - ``h``
   * - :math:`\bar I`
     - storage capacity
     - 100
     - :paramref:`ub=100 <fast_sddp.DecisionProblem.add_variable.params.ub>`

The decisions of month :math:`t` are the inventory :math:`I_t` at the end of the month, the
purchases :math:`b_t` and the sales :math:`s_t`, all in units of the good. Month 0 has only
:math:`I_0`. The random demand of month :math:`t` is :math:`D_t`. The retailer maximizes the
expected profit:

.. math::

   \begin{array}{lll}
     \underset{I,\, b,\, s}{\max} & \Ed\Bigl[\, -c\, I_0 + \sum_{t=1}^{T-1}
       \bigl( p\, s_t - c\, b_t - h\, (I_{t-1} - s_t) \bigr) \Bigr] & \\[1ex]
     \text{s.t.} & I_t = I_{t-1} + b_t - s_t, & t = 1, \ldots, T-1, \\
     & s_t \le I_{t-1}, & t = 1, \ldots, T-1, \\
     & s_t \le D_t, & t = 1, \ldots, T-1, \\
     & 0 \le I_t \le \bar I, & t = 0, \ldots, T-1, \\
     & b_t,\, s_t \ge 0, & t = 1, \ldots, T-1, \\
     & (I_t, b_t, s_t) \triangleleft \mathcal{F}_t, & t = 1, \ldots, T-1.
   \end{array}

Here :math:`\mathcal{F}_t` is the information of the demands :math:`D_1, \ldots, D_t` observed up
to month :math:`t`. The last row says that the decisions of month :math:`t` depend only on this
information (nonanticipativity). Stock left at the end of month :math:`T-1` is worth nothing.

The inventory :math:`I_t` couples consecutive months. It is the *state* (resource) whose future
value SDDP learns.

The demand follows a geometric random walk. From :math:`D_0 = 20`,

.. math::

   \ln D_t = \ln D_{t-1} + \varepsilon_t, \qquad
   \varepsilon_t \sim N(-0.02,\, 0.2^2) \text{ independent}.

Every month thus multiplies the demand by the lognormal factor :math:`e^{\varepsilon_t}`. The
step mean :math:`-0.2^2/2` makes the factor's mean 1. The expected demand therefore stays at 20 in
every month, while its spread grows with the horizon. A month of high demand tends to be followed
by another one.

The script
----------

.. literalinclude:: examples/quickstart.py
   :language: python
   :start-at: import logging

Step by step:

1. :class:`~fast_sddp.DecisionProblem` collects the variables and constraints. Each variable belongs to a stage.
   :meth:`add_variable(t, "I", lb=0, ub=100) <fast_sddp.DecisionProblem.add_variable>` creates
   the stage-``t`` copy of ``I`` with :math:`0 \le I_t \le \bar I`. Variables are free by default,
   so :paramref:`lb=0 <fast_sddp.DecisionProblem.add_variable.params.lb>` makes them nonnegative.
2. :attr:`model.obj = ... <fast_sddp.DecisionProblem.obj>` sets the objective. The problem is a maximization by default, so the
   objective is a reward. Each term counts towards the stage objective of the stage of its
   variable.
3. Comparisons between expressions create constraints at once
   (``I[t] == I[t-1] + b[t] - s[t]``). A comparison of a variable with a number, a string or a
   random coefficient sets a bound instead: ``s[t] <= rand("D")`` makes the demand the upper
   bound of the sales.
4. :class:`~fast_sddp.AutoregressiveModel` creates the demand process. Its first argument ``"D"`` is the name of
   the state variable that ``rand("D")`` refers to. The other arguments are given by keyword:

   1. :paramref:`initial_state=20.0 <fast_sddp.AutoregressiveModel.params.initial_state>` is the demand :math:`D_0`.
   2. :paramref:`lag_coefficients=1.0 <fast_sddp.AutoregressiveModel.params.lag_coefficients>` is the weight of :math:`\ln D_{t-1}` in the recursion. A weight of
      1 makes it a random walk. A weight below 1 pulls :math:`\ln D` back to a long-run level
      that the keyword :paramref:`~fast_sddp.AutoregressiveModel.params.intercept` sets (see :doc:`user_guide/uncertainty`).
   3. :paramref:`error=NormalDist(mean=-0.02, std=0.2) <fast_sddp.AutoregressiveModel.params.error>` is the distribution of the step
      :math:`\varepsilon_t`.
   4. :paramref:`kind="log" <fast_sddp.AutoregressiveModel.params.kind>` applies the recursion to :math:`\ln D`. ``"linear"`` would apply it to
      :math:`D` itself, with additive steps.

   The process is Markov: the demand of next month depends on the demand of this month. So the
   lattice's transition probabilities differ from node to node, and so do the value functions.
5. :class:`DynamicOptimizer(model, demand, nodes_per_stage=50) <fast_sddp.DynamicOptimizer>` discretizes the process into a lattice
   with 50 nodes per stage, keeps the process for evaluations away from the lattice nodes and
   prepares the stage LPs. :paramref:`seed=1 <fast_sddp.DynamicOptimizer.params.seed>` fixes the random seed. :paramref:`gap_tolerance=0.01 <fast_sddp.DynamicOptimizer.params.gap_tolerance>` asks for a
   policy within 1 % of the optimistic bound (the default is 5 %).
6. :meth:`~fast_sddp.DynamicOptimizer.solve` iterates until a stopping rule fires.
   :attr:`~fast_sddp.DynamicOptimizer.summary` has a row for every iteration
   with the optimistic bound ``optimistic_bound`` and the estimate ``policy_value`` of the
   policy's value from the forward paths of recent iterations. Since the problem maximizes, the
   optimistic bound is an upper bound of the optimal expected profit on the lattice.
7. :meth:`policy.get_first_stage_solution() <fast_sddp.Policy.get_first_stage_solution>` gives
   the decisions of month 0.
   :meth:`policy.simulate(..., process=demand) <fast_sddp.Policy.simulate>` evaluates the policy out of sample, on fresh paths of
   the demand process (without :paramref:`~fast_sddp.Policy.simulate.params.process` it simulates paths of the lattice). Off the lattice,
   the decisions of a month use the value function of the lattice node nearest to the observed
   demand.

Output
------

The output looks like this (the random draws of a seed are the same on every platform; the
last digits can differ with the platform's floating-point arithmetic):

.. code-block:: text

   status: BOUNDS_CONVERGED
              optimistic_bound  policy_value  std_error  test_value  num_cuts
   iteration
   198               38.600760     38.197462   0.179631         NaN     14576
   199               38.600756     38.184987   0.178806         NaN     14601
   200               38.598963     38.182822   0.178561   38.296596     14591
   initial purchase I(t=0): 21.63
   marginal value of stock carried into month 1: 0.992
   simulated expected profit: 37.90 (bound 38.60)
          state decisions
              D         I      b      s
   stage
   0      20.00     21.63    NaN    NaN
   1      14.36     14.97   7.70  14.36
   2      14.23     15.31  14.57  14.23
   3      17.88     18.82  18.82  15.31
   4      12.69     13.50   7.37  12.69
   5       8.86      8.68   4.04   8.86

How the training stopped
~~~~~~~~~~~~~~~~~~~~~~~~

The training stopped after 200 iterations (a few seconds) at a convergence check. The check has
two parts:

1. The screen. From iteration 20 on (:paramref:`~fast_sddp.DynamicOptimizer.params.window_size`), it takes after every iteration the profits
   of the forward paths of the last 20 iterations. It passes if the lower 95 % confidence bound
   of their mean lies at most 1 % (:paramref:`~fast_sddp.DynamicOptimizer.params.gap_tolerance`) below the optimistic bound.
2. The test. When the screen passes, the check tests the current policy on the *test paths* of
   the run, lattice paths that the training never uses. A test is also due at iterations 50,
   100, 200, ... (:paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_schedule`). After a test at iteration :math:`l` the next one
   comes at least 20 iterations later and not before iteration :math:`1.1\,l`
   (:paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_spacing`).

Test :math:`j` of the run computes the lower confidence bound of the policy's expected profit at the
level :math:`1 - 0.05 / (j (j + 1))`
(:paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_spending`). That is 97.5 % for the first
test, 99.17 % for the second and 99.88 % for the sixth.

The error probabilities of all tests sum to at most 5 %, so 95 % is the level of the run, however
many tests it runs.

A test simulates the first 1000 test paths. It doubles the sample until the half-width of its
confidence bound is at most a quarter of the tolerance (:paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_precision`). It fails at
once when even the upper end of its interval at the level 99.9 % (:paramref:`~fast_sddp.DynamicOptimizer.params.bound_test_fail_level`)
lies more than 1 % below the optimistic bound.

The profits are adjusted by the control variate (:paramref:`~fast_sddp.DynamicOptimizer.params.control_variate`, the default). Every path's
profit is reduced by a control with expectation zero, built from the value functions. This
removes most of the noise of the demand. At the stop, ``variance_ratio`` is 0.0070: the variance
of the adjusted profits is about 140 times smaller than that of the raw ones. So the tests needed
at most 4000 paths.

The run tested six times, always on the same test paths:

1. Iterations 50 and 100, scheduled: both failed at once with their first 1000 paths.
2. Iterations 123, 143 and 166, triggered by the screen: they grew to 2000, 4000 and 4000 paths
   and certified gaps of 1.67 %, 1.36 % and 1.12 %, still above 1 %. Meanwhile the optimistic
   bound came down from 39.80 at iteration 50 to 38.60.
3. Iteration 200, scheduled, the sixth test: it certified a gap of 0.96 % on 4000 paths. The
   lower 99.88 % confidence bound of the policy's expected profit lies 0.96 % below the
   optimistic bound, within the tolerance of 1 %.

:attr:`~fast_sddp.DynamicOptimizer.convergence_tests` lists the tests with their levels, sample
sizes, half-widths and certified gaps.

Every row of :attr:`~fast_sddp.DynamicOptimizer.summary` reports the mean profit of the forward paths of the last 20 iterations
as ``policy_value``, the estimate that the screen checks. The row of a test also reports the mean
profit of its test paths as ``test_value``, with ``test_std_error`` and ``test_sample_size``. The
column ``fresh_test`` names the trigger. These columns are empty in the other rows.

At iteration 200 the lower end of the screen's interval,
:math:`38.183 - 1.645 \times 0.179 = 37.889`, lies below the target
:math:`0.99 \times 38.599 = 38.213`. So the screen failed, and the test ran because it was due.
The mean profit of its 4000 test paths is 38.30 with a standard error of 0.022. Both estimates
are noisy and can lie above the optimistic bound.

The policy out of sample
~~~~~~~~~~~~~~~~~~~~~~~~

The optimistic bound is a bound for the lattice problem. The simulation evaluates the policy out
of sample, on 1000 paths of the demand process (standard error about 0.5). Its profit lies 0.70
below the bound of the lattice. This gap mixes the policy's suboptimality with the
discretization error of the lattice, so on the process it need not have this sign.

The policy is an order-up-to rule whose level moves with the demand. After observing
:math:`D_t`, the retailer carries on average about 7 % more than :math:`D_t` into the next month.
Over the 1000 paths, the correlation of the stock carried out of a month with that month's demand
is at least 0.96 in every month from 1 to 10.

Along the path in the table, the margin varies between -2 and +8 %, because off the lattice the
decisions use the value function of the node nearest to the observed demand.

Before the last month the retailer carries only about 81 % of the demand, since stock left over at
the end has no value. With stagewise independent demand, the level would be the same at every node
of a month.

Plotting the results
--------------------

:meth:`~fast_sddp.DynamicOptimizer.plot_convergence` draws the training progress from
:attr:`~fast_sddp.DynamicOptimizer.summary`. The plot methods of a simulation draw its decisions, states, duals and shadow prices
over the stages. The script ``examples/quickstart_plot.py`` runs the quick start and draws both
next to each other:

.. literalinclude:: examples/quickstart_plot.py
   :language: python
   :start-at: import matplotlib.pyplot as plt
   :end-at: ax2.set_ylabel

After these lines, ``plt.show()`` opens the figure in a window, and
``fig.savefig("quickstart.png")`` writes it to a file. A Jupyter notebook shows it below the cell
without either.

.. image:: _static/quickstart.png
   :alt: Left: the optimistic bound falls and levels off at 38.6 while the mean profit approaches it
         from below, with the convergence checks near the bound. Right: quantile bands of the
         cumulative profit over the twelve months.

The left panel shows the training:

1. The optimistic bound (blue), an upper bound of the optimal expected profit on the lattice
   since the problem maximizes, comes down from far above and levels off at 38.60. The light blue
   band below it is the tolerance of 1 %.
2. The orange line is the mean profit of the forward paths of the last 20 iterations. The light
   orange band around it is its one-sided normal confidence band at the level 95 % of the screen.
3. The six dots with their error bars are the tests on the test paths. The bar of test :math:`j`
   ends at the level :math:`1 - 0.05 / (j (j + 1))`, from 97.5 % for the first test to 99.88 %
   for the sixth.

The first three tests, at iterations 50, 100 and 123, lie entirely below the tolerance band. At
iteration 200 the lower end of the error bar lies inside it, and the run stops.

The y axis (:paramref:`ylim="auto" <fast_sddp.DynamicOptimizer.plot_convergence.params.ylim>`)
frames the iterations from 40 on. Iteration 40 is the first whose window of the last 20 forward
paths lies after the first tenth of the 200 iterations (20 + 20 = 40). The first bounds and
estimates are far off and lie outside the frame.

The right panel is a fan chart of the cumulative profit of the 10,000 paths. Its bands contain
90 %, 80 %, ..., 10 % of the paths (the 5-95 %, 10-90 %, ..., 45-55 % quantile ranges of every
month, darker towards the median), and the line is the mean.

The profit starts at -21.63, which is :math:`-(c + h)\, I_0`. It consists of the purchase of the
initial stock, :math:`-c\, I_0`, and the term :math:`-h\, I_0` of the holding cost of month 1. That
term counts in month 0, since :math:`I_0` is a variable of month 0 (step 2 above).

The mean rises by about 3.6 per month and jumps in the last two months, when the stock is sold and
no longer replaced. Its value after the last month, 38.12, is the expected profit of the policy on
the demand process.

Where to go next
----------------

* :doc:`user_guide/modeling`: variables, constraints, random coefficients and state variables.
* :doc:`user_guide/uncertainty`: distributions, autoregressive and state-space processes, lattices.
* :doc:`user_guide/optimizer`: stopping rules, cut selection, risk measures, forward passes.
* :doc:`user_guide/policies`: solutions, simulations and their data frames.
* :doc:`user_guide/persistence`: saving problems, lattices and value functions.
* :doc:`tutorials/index`: worked studies as Jupyter notebooks, from data to a tested policy
  (hydro-thermal planning, inventory under risk, battery arbitrage, gas storage valuation,
  asset allocation).
