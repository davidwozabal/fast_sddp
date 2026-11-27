Quick start
===========

This page solves a complete example: a retailer plans purchases over twelve months under random
demand. The script is ``docs/source/examples/quickstart.py`` in the repository; run it from the
repository root with

.. code-block:: bash

   PYTHONPATH=python python3 docs/source/examples/quickstart.py

The problem
-----------

Every month ``t = 1, ..., 11`` the retailer

* holds the inventory :math:`I_{t-1}` carried over from the previous month,
* buys :math:`b_t` units at price :math:`c = 0.9`,
* sells :math:`s_t \le \min(I_{t-1}, D_t)` units at price :math:`p = 1.1`, where :math:`D_t` is
  the random demand of the month,
* pays the holding cost :math:`h = 0.1` per unit carried into the month and not sold in it,
  :math:`h (I_{t-1} - s_t)`.

In month 0 the initial stock :math:`I_0` is bought. Demand follows a geometric random walk: from
:math:`D_0 = 20`,

.. math::

   \ln D_t = \ln D_{t-1} + \varepsilon_t, \qquad \varepsilon_t \sim N(-0.02,\, 0.2^2)
   \text{ independent},

so every month multiplies the demand by the lognormal factor :math:`e^{\varepsilon_t}`. The step
mean :math:`-0.2^2/2` makes the factor's mean 1: the expected demand stays at 20 in every month,
while its spread grows with the horizon, and a month of high demand tends to be followed by
another one. The retailer maximises the expected profit

.. math::

   -c I_0 + \sum_{t=1}^{11} \bigl(p s_t - c b_t - h (I_{t-1} - s_t)\bigr)
   \quad\text{s.t.}\quad I_t = I_{t-1} + b_t - s_t,\; 0 \le I_t \le 100.

The inventory :math:`I_t` couples consecutive months: it is the *state* (resource) whose future
value SDDP learns.

The script
----------

.. literalinclude:: examples/quickstart.py
   :language: python
   :start-at: import logging

Step by step:

1. ``DecisionProblem`` collects the variables and constraints. Each variable belongs to a stage;
   ``add_variable(t, "I")`` creates the stage-``t`` copy of ``I``.
2. ``model.obj = ...`` sets the objective (a maximisation by default, so the objective is a
   reward). Each term counts towards the stage objective of the stage of its variable.
3. Comparisons between expressions create constraints at once (``I[t] == I[t-1] + b[t] - s[t]``).
   A comparison of a variable with a number, a string or a random coefficient sets a bound
   instead: ``s[t] <= rand("D")`` makes the demand the upper bound of the sales.
4. ``AutoregressiveModel`` creates the demand process. Its first argument ``"D"`` is the name of
   the state variable that ``rand("D")`` refers to; the other arguments are given by keyword.
   ``initial_state=20.0`` is the demand :math:`D_0`, ``lag_coefficients=1.0`` the weight of
   :math:`\ln D_{t-1}` in the recursion (1 makes it a random walk; a weight below 1 pulls
   :math:`\ln D` back to a long-run level that the keyword ``intercept`` sets, see
   :doc:`user_guide/uncertainty`), ``error=NormalDist(mean=-0.02, std=0.2)`` the distribution of
   the step :math:`\varepsilon_t`, and ``kind="log"`` applies the recursion to :math:`\ln D`
   (``"linear"`` would apply it to :math:`D` itself, with additive steps). The process is Markov:
   the demand of next month depends on the demand of this month, so the lattice's transition
   probabilities differ from node to node, and so do the value functions.
5. ``DynamicOptimizer(model, demand, nodes_per_stage=50)`` discretises the process into a
   lattice with 50 nodes per stage, keeps the process for evaluations away from the lattice
   nodes, and prepares the stage LPs; ``seed=1`` fixes the random seed, and
   ``gap_tolerance=0.01`` asks for a policy within 1 % of the bound (the default is 5 %).
6. ``solve()`` iterates until a stopping rule fires. ``summary`` has a row for every iteration
   with the bound ``optimistic_bound`` (an upper bound of the optimal expected profit on the
   lattice, since the problem maximises) and the estimate ``policy_value`` of the policy's value
   from the forward paths of recent iterations.
7. ``policy.get_first_stage_solution()`` gives the decisions of month 0;
   ``policy.simulate(..., process=demand)`` evaluates the policy out of sample, on fresh paths of
   the demand process (without ``process`` it simulates paths of the lattice). Off the lattice,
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

The training stopped after 200 iterations (a few seconds) at a convergence check. From iteration
20 on (``window_size``), the check screens after every iteration the profits of the forward paths
of the last 20 iterations. If the lower 95 % confidence bound of their mean lies at most 1 %
(``gap_tolerance``) below the bound, it tests the current policy on the *test paths* of the run,
lattice paths that the training never uses. In addition a test is due at iterations 50, 100,
200, ... (``bound_test_schedule``), and after a test at iteration :math:`l` the next one comes at
least 20 iterations later and not before iteration :math:`1.1\,l` (``bound_test_spacing``). Test
:math:`j` of the run computes the lower confidence bound of the policy's expected profit at the
level :math:`1 - 0.05 / (j (j + 1))` (``bound_test_spending``, the default of the check with the
control variate below): 97.5 % for the first test, 99.17 %
for the second, 99.88 % for the sixth. These levels sum the error probabilities of the tests to at
most 5 %, so 95 % is the level of the run, however many tests it runs. A test simulates the first
1000 test paths and doubles the sample until the half-width of its confidence bound is at most a
quarter of the tolerance (``bound_test_precision``). It fails at once when even the upper end of
its interval at the level 99.9 % (``bound_test_fail_level``) lies more than 1 % below the bound.
The profits are adjusted by the control variate (``control_variate``, the default): every path's
profit minus a control with expectation zero, built from the value functions, which removes most
of the noise of the demand (``variance_ratio`` 0.0070 at the stop: the variance of the adjusted
profits is about 140 times smaller than that of the raw ones). So the tests needed at most 4000
paths. The scheduled tests at iterations 50 and 100 failed at once with their first 1000 paths.
The tests that the screen triggered at 123, 143 and 166 grew to 2000, 4000 and 4000 paths and
certified gaps of 1.67 %, 1.36 % and 1.12 %, still above 1 %, while the bound came down from
39.80 at iteration 50 to 38.60. The scheduled test at iteration 200, the sixth, certified a gap of
0.96 % on 4000 paths: the lower 99.88 % confidence bound of the policy's expected profit lies
0.96 % below the bound, within the tolerance of 1 %. The run tested six times, on the same test
paths. :attr:`~fast_sddp.DynamicOptimizer.convergence_tests` lists the tests with their levels,
sample sizes, half-widths and certified gaps. Every row of ``summary`` reports the mean profit of
the forward paths of the last 20 iterations as ``policy_value``, the estimate that the screen
checks. The row of a test also reports the mean profit of its test paths as ``test_value``, with
``test_std_error`` and ``test_sample_size`` (the column ``fresh_test`` names the trigger), and
these columns are empty in the other rows. At iteration 200 the lower end of the screen's interval,
:math:`38.183 - 1.645 \times 0.179 = 37.889`, lies below the target :math:`0.99 \times 38.599 = 38.213`,
so the screen failed, and the test ran because it was due: the mean profit of its 4000 test paths
is 38.30 with a standard error of 0.022. Both are noisy estimates and can lie above the bound.

The bound is a bound for the lattice problem. The simulation evaluates the policy out of sample
on 1000 paths of the demand process (standard error about 0.5); its profit lies 0.70 below the
lattice bound, a gap that mixes the policy's suboptimality with the discretisation error of the
lattice, so on the process it need not have this sign.

The policy is an order-up-to rule whose level moves with the demand: after observing
:math:`D_t` the retailer carries on average about 7 % more than :math:`D_t` into the next month
(over the 1000 paths, the correlation of the stock carried out of a month with that month's
demand is at least 0.96 in every month from 1 to 10). Along the path in the table the margin
varies between -2 and +8 %, because off the lattice the decisions use the value function of the
node nearest to the observed demand. Before the last month the retailer carries only about 81 %
of the demand, since stock left over at the end has no value. With stagewise independent demand the
level would be the same at every node of a month.

Plotting the results
--------------------

:meth:`~fast_sddp.DynamicOptimizer.plot_convergence` draws the training progress from
``summary``; the plot methods of a simulation draw its decisions, states, duals and shadow prices
over the stages. The script ``examples/quickstart_plot.py`` runs the quick start and draws both
next to each other:

.. literalinclude:: examples/quickstart_plot.py
   :language: python
   :start-at: sim = opt.policy.simulate
   :end-at: ax2.set_ylabel

.. image:: _static/quickstart.png
   :alt: Left: the upper bound falls and levels off at 38.5 while the lower bound approaches it
         from below, with the convergence checks near the bound. Right: quantile bands of the
         cumulative profit over the twelve months.

On the left, the upper bound (blue) comes down from far above and levels off at 38.60, and the
light blue band below it is the tolerance of 1 %. The orange line, the lower bound, is the mean
profit of the forward paths of the last 20 iterations, and the light orange band around it is its
confidence band. The six dots with their error bars are the tests on the test paths. The first
three, at iterations 50, 100 and 123, lie entirely below the tolerance band. At iteration 200 the
lower end of the error bar lies inside it, and the run stops. The ends of the band are one-sided
normal confidence bounds at the level γ = 95 % of the screen, and the ends of the bar of test
:math:`j` at its level :math:`1 - 0.05 / (j (j + 1))`, from 97.5 % for the first test to 99.88 %
for the sixth. The y axis (``ylim="auto"``) frames the iterations from 40 on, the first whose
window of the last 20 forward paths lies after the first tenth of the 200 iterations
(20 + 20 = 40): the first bounds and estimates are far off and lie outside it. On the
right, the bands of the fan chart contain 90 %, 80 %, ..., 10 % of the 10,000 paths (the 5-95 %,
10-90 %, ..., 45-55 % quantile ranges of every month, darker towards the median) and the line is
the mean. The profit starts at -21.63, which is -(c + h) I_0: the purchase of the initial stock
(-c I_0) and the term -h I_0 of the holding cost of month 1, which counts in month 0 since I_0 is a
month-0 variable (step 2 above). It rises by about 3.6 per month,
and jumps in the last two months, when the stock is sold and no longer replaced. Its mean after
the last month, 38.12, is the expected profit of the policy on the demand process.

Where to go next
----------------

* :doc:`user_guide/modelling`: variables, constraints, random coefficients and state variables.
* :doc:`user_guide/uncertainty`: distributions, autoregressive and state-space processes, lattices.
* :doc:`user_guide/optimizer`: stopping rules, cut selection, risk measures, forward passes.
* :doc:`user_guide/policies`: solutions, simulations and their data frames.
* :doc:`user_guide/persistence`: saving problems, lattices and value functions.
* :doc:`tutorials/index`: worked studies as Jupyter notebooks, from data to a tested policy
  (hydro-thermal planning, inventory under risk, battery arbitrage, gas storage valuation,
  asset allocation).
