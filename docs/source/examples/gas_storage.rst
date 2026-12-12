Gas storage
===========

The gas storage case is one of the test problems of the paper (Section
4.1). Motivated by Löhndorf and Wozabal (2021), it values a gas storage
facility that trades on the spot market over twelve months. The spot price
follows the two-factor model of Schwartz and Smith (2000) and enters the
objective.

This page documents the case as the benchmarks ran it, with the model, the
price process, the lattice and the risk measures of the benchmark case
``benchmarks/cases/gas.py``. The case shows a random price in the
objective, a :class:`~fast_sddp.StateSpaceModel` whose hidden factors are
part of the state, and a lattice that is placed on these factors alone.

The tutorial :doc:`../tutorials/gas_storage` values a storage with another
price model, in weekly stages, and compares the policy with the intrinsic
and the perfect-foresight values.

Parameters
----------

The stages are :math:`t = 0, \ldots, T-1`, each a month of :math:`\Delta`
days. Stage 0 is the first stage, whose price is known. Volumes are in
units of the capacity of the storage.

.. list-table::
   :header-rows: 1
   :widths: 10 56 10 24

   * - Symbol
     - Meaning
     - Value
     - Name in the code
   * - :math:`T`
     - number of stages
     - 12
     - ``T``
   * - :math:`\Delta`
     - days per stage
     - 30
     - ``DAYS``
   * - :math:`\bar S`
     - capacity of the storage
     - 1
     - ``S_MAX``
   * - :math:`S_{-1}`
     - storage level before stage 0
     - 0
     - ``S_INIT``
   * - :math:`\bar u`
     - largest injection per stage
     - 0.3
     - ``U_MAX``
   * - :math:`\bar w`
     - largest withdrawal per stage
     - 0.3
     - ``W_MAX``
   * - :math:`\ell`
     - share of an injection or a withdrawal that is lost
     - 0.01
     - ``LOSS``
   * - :math:`\delta`
     - bid-ask spread, relative to the spot price
     - 0.02
     - ``SPREAD``

The parameters of the price follow in `Random data`_. The lattice has 100
nodes per stage (``NODES``, see `Lattice`_).

Decision variables
------------------

For every stage :math:`t = 0, \ldots, T-1`:

1. :math:`u_t`: the gas bought and injected (``inject``), at most
   :math:`\bar u`. The storage receives :math:`(1 - \ell)\, u_t`.
2. :math:`w_t`: the gas withdrawn and sold (``withdraw``), at most
   :math:`\bar w`. The storage gives up :math:`(1 + \ell)\, w_t`.
3. :math:`S_t`: the storage level at the end of the stage (``storage``),
   at most :math:`\bar S`.

:meth:`~fast_sddp.DecisionProblem.add_variable` gives every variable the
lower bound
:paramref:`lb=0 <fast_sddp.DecisionProblem.add_variable.params.lb>`. With the spot price :math:`P_t` of stage :math:`t`, the
storage buys at the ask price :math:`(1 + \delta/2)\, P_t` and sells at
the bid price :math:`(1 - \delta/2)\, P_t`.

The level :math:`S_t` links stage :math:`t` with stage :math:`t+1`. It is
the resource state of the problem, and the value functions of the
optimizer are functions of it.

Random data
-----------

The logarithm of the spot price is the sum of two factors: a short-term
factor :math:`\chi_t`, which reverts to 0, and a long-term factor
:math:`\zeta_t`, a random walk with drift. Schwartz and Smith write
:math:`\xi_t` for the latter. For :math:`t = 1, \ldots, T-1`,

.. math::

   \ln P_t = \chi_t + \zeta_t, \qquad
   \chi_t = e^{-\kappa \Delta}\, \chi_{t-1} + \varepsilon^\chi_t, \qquad
   \zeta_t = \zeta_{t-1} + \varepsilon^\zeta_t,

with normal shocks that are independent of each other and over the stages,

.. math::

   \varepsilon^\chi_t \sim N\Bigl(0,\,
     \frac{1 - e^{-2\kappa\Delta}}{2\kappa\Delta}\, \sigma_\chi^2\,
     \Delta\Bigr), \qquad
   \varepsilon^\zeta_t \sim N\bigl(\mu_\zeta \Delta,\,
     \sigma_\zeta^2\, \Delta\bigr).

This is the exact discretization, over :math:`\Delta` days, of the model
in continuous time with the daily parameters of the table below. Schwartz
and Smith allow correlated shocks. Here they are independent.

At stage 0 the factors are :math:`\chi_0` and :math:`\zeta_0`, and the
price is :math:`P_0 = 27`. The code sets :math:`P_0` directly, so it
differs from :math:`e^{\chi_0 + \zeta_0} = 27.79`. From stage 1 on, the
price is :math:`e^{\chi_t + \zeta_t}`.

.. list-table::
   :header-rows: 1
   :widths: 10 56 10 24

   * - Symbol
     - Meaning
     - Value
     - Name in the code
   * - :math:`\kappa`
     - speed of mean reversion of :math:`\chi`, per day
     - 0.117441
     - ``KAPPA``
   * - :math:`\sigma_\chi`
     - volatility of :math:`\chi`, per square root of a day
     - 0.032343
     - ``SIGMA_CHI``
   * - :math:`\mu_\zeta`
     - drift of :math:`\zeta`, per day
     - 0.000124
     - ``MU_ZETA``
   * - :math:`\sigma_\zeta`
     - volatility of :math:`\zeta`, per square root of a day
     - 0.003316
     - ``SIGMA_ZETA``
   * - :math:`\chi_0`
     - short-term factor at stage 0
     - 0.0152
     - ``CHI_0``
   * - :math:`\zeta_0`
     - long-term factor at stage 0
     - 3.3094
     - ``ZETA_0``
   * - :math:`P_0`
     - spot price at stage 0
     - 27
     - ``PRICE_0``

The function ``stage_parameters`` of the script computes the parameters of
a stage of :math:`\Delta = 30` days:

1. :math:`\kappa \Delta = 3.52323` and :math:`e^{-\kappa\Delta} = 0.0295`.
   The short-term factor keeps 3 % of its value from one month to the
   next. Its half-life is :math:`\ln 2 / \kappa = 5.9` days.
2. :math:`\varepsilon^\chi_t` has the variance 0.0044497, the standard
   deviation 0.0667.
3. :math:`\varepsilon^\zeta_t` has the mean
   :math:`\mu_\zeta \Delta = 0.00372` and the variance
   :math:`\sigma_\zeta^2 \Delta = 0.00032988`, the standard deviation
   0.0182.

The factors are an :class:`~fast_sddp.AutoregressiveModel` with the state
variables ``s0`` (:math:`\chi_t`) and ``s1`` (:math:`\zeta_t`). Its
:paramref:`~fast_sddp.AutoregressiveModel.params.lag_coefficients` are the
diagonal matrix with :math:`e^{-\kappa\Delta}` and 1, and its
:paramref:`~fast_sddp.AutoregressiveModel.params.error` is a
:class:`~fast_sddp.NormalDist` with the means and the covariance matrix of
the two shocks.

A :class:`~fast_sddp.StateSpaceModel` computes the price from the factors:
:paramref:`output_matrix=[[1, 1]]
<fast_sddp.StateSpaceModel.params.output_matrix>` with
:paramref:`kind="geometric" <fast_sddp.StateSpaceModel.params.kind>` gives
:math:`P_t = e^{\chi_t + \zeta_t}`, and
:paramref:`initial_output=[PRICE_0]
<fast_sddp.StateSpaceModel.params.initial_output>` gives :math:`P_0`.
With :paramref:`expose_hidden=True
<fast_sddp.StateSpaceModel.params.expose_hidden>`, the factors are part
of the state :math:`(\chi_t, \zeta_t, P_t)`, named ``s0``, ``s1`` and
``price``.

The model uses only the price. The lattice needs the factors, since the
price alone does not determine the distribution of the next price.

Lattice
-------

:meth:`~fast_sddp.Lattice.from_process` builds the lattice of the
benchmarks from the process:

1. :paramref:`nodes_per_stage=100
   <fast_sddp.Lattice.from_process.params.nodes_per_stage>` gives 100
   nodes to each of the stages 1 to 11 and one node to stage 0, at the
   initial state. The lattice has :math:`1 + 11 \cdot 100 = 1{,}101` nodes.
2. Placement of the nodes: along
   :paramref:`placement_sample_size=100_000
   <fast_sddp.Lattice.from_process.params.placement_sample_size>` sample
   paths of the process, the node nearest to the sampled state of a stage
   moves towards it. Nearest means the smallest weighted squared distance
   with :paramref:`distance_weights=[1, 1, 0]
   <fast_sddp.Lattice.from_process.params.distance_weights>`, that is
   :math:`(\chi_t - c_\chi)^2 + (\zeta_t - c_\zeta)^2` for a node with the
   factors :math:`c_\chi` and :math:`c_\zeta`. The price has the weight 0,
   so the factors alone decide which node is nearest.
3. With :paramref:`distance_measure="fourth"
   <fast_sddp.Lattice.from_process.params.distance_measure>`, every
   coordinate of the node, the price included, moves towards the value
   that minimizes the mean fourth power of its differences to the sampled
   values of the node, instead of towards their mean. The price of a node
   is thus a central value of the sampled prices nearest to it.
4. Transition probabilities:
   :paramref:`transition_sample_size=100_000
   <fast_sddp.Lattice.from_process.params.transition_sample_size>` new
   sample paths are mapped to their nearest nodes, and the transitions
   between the nodes of consecutive stages are counted. Every node has
   transition probabilities of its own.
5. :paramref:`seed=1 <fast_sddp.Lattice.from_process.params.seed>` fixes
   the sample paths and thus the lattice, which does not depend on the
   number of threads.

Formulation
-----------

The storage maximizes the expected profit:

.. math::

   \begin{array}{lll}
     \underset{u, w, S}{\max} & \Ed\Bigl[\, \sum_{t=0}^{T-1} P_t\,
       \bigl( (1 - \tfrac{\delta}{2})\, w_t
       - (1 + \tfrac{\delta}{2})\, u_t \bigr) \Bigr] & \\[1ex]
     \text{s.t.} & S_t = S_{t-1} + (1 - \ell)\, u_t - (1 + \ell)\, w_t,
       & t = 0, \ldots, T-1, \\
     & 0 \le u_t \le \bar u, \quad 0 \le w_t \le \bar w,
       & t = 0, \ldots, T-1, \\
     & 0 \le S_t \le \bar S, & t = 0, \ldots, T-1, \\
     & (u_t, w_t, S_t) \triangleleft \mathcal{F}_t, & t = 0, \ldots, T-1,
   \end{array}

with the initial level :math:`S_{-1} = 0`. The last row is
nonanticipativity: the decisions of stage :math:`t` depend only on
:math:`\mathcal{F}_t`, the information observed up to and including stage
:math:`t`, here the factors and prices :math:`(\chi_s, \zeta_s, P_s)`,
:math:`s = 0, \ldots, t`. Stage 0 has no random data, so its decisions are
numbers.

The constraints in words:

1. The level at the end of a stage is the level before it, plus the
   injected gas net of the loss, minus the withdrawn gas and its loss.
2. The injection and the withdrawal of a stage are limited by the rates
   :math:`\bar u` and :math:`\bar w`, the level by the capacity
   :math:`\bar S`.

Gas left in the storage after stage :math:`T-1` has no value.

Risk measures
-------------

The benchmarks solve the case twice:

1. risk neutral, with the expected profit above (the default
   :paramref:`risk_measure="expectation"
   <fast_sddp.DynamicOptimizer.params.risk_measure>`),
2. with the nested risk measure
   :math:`(1-\lambda)\,\Ed + \lambda\, \mathrm{CVaR}_\alpha` with
   :math:`\alpha = 0.1` and :math:`\lambda = 0.5`
   (:paramref:`risk_measure="nested_cvar"
   <fast_sddp.DynamicOptimizer.params.risk_measure>`,
   :paramref:`cvar_alpha=0.1 <fast_sddp.DynamicOptimizer.params.cvar_alpha>`,
   :paramref:`cvar_lambda=0.5
   <fast_sddp.DynamicOptimizer.params.cvar_lambda>`).

The paper uses :math:`\lambda = 0.5` for this case, instead of the
:math:`\lambda = 0.25` of most other cases. With the nested risk measure,
the storage maximizes

.. math::

   \Pi_0 + \rho_1\Bigl[\, \Pi_1 + \rho_2\bigl[\, \Pi_2 + \cdots
     + \rho_{T-1}[\Pi_{T-1}] \cdots \bigr] \Bigr]

subject to the same constraints. Here :math:`\Pi_t = P_t\, \bigl( (1 -
\delta/2)\, w_t - (1 + \delta/2)\, u_t \bigr)`, :math:`t = 0, \ldots,
T-1`, are the profits of the stages. For a random profit :math:`Z`, the
risk measure of stage :math:`t` is

.. math::

   \rho_t[Z] = (1 - \lambda)\, \Ed[Z \mid \mathcal{F}_{t-1}]
     + \lambda\, \mathrm{CVaR}_\alpha[Z \mid \mathcal{F}_{t-1}],
   \qquad t = 1, \ldots, T-1.

The conditional value at risk is that of the lower tail of the profit,

.. math::

   \mathrm{CVaR}_\alpha[Z] = \max_{\eta \in \Rd}
     \Bigl\{ \eta - \frac{1}{\alpha}\, \Ed\bigl[(\eta - Z)^+\bigr] \Bigr\},
   \qquad y^+ = \max(y, 0),

taken over the distribution of :math:`Z` given :math:`\mathcal{F}_{t-1}`.
For a continuous distribution it is the mean of the worst 10 % of the
outcomes (:math:`\alpha = 0.1`). On the lattice, :math:`\rho_t` weights the
successors of a node of stage :math:`t-1` with their transition
probabilities.

With the nested risk measure, the optimistic bound is an upper bound of
the optimal value of the nested risk measure on the lattice, not of the
expected profit.

The script
----------

The script ``docs/source/examples/gas_storage.py`` builds the process, the
lattice and the model of the benchmark case. It trains both variants with
the iterations of the benchmarks and evaluates the two policies.

.. literalinclude:: gas_storage.py
   :language: python
   :start-at: from math import exp, sqrt

Step by step:

1. ``stage_parameters`` computes the parameters of a stage with the same
   operations as ``process_parameters`` of the benchmark case, so that the
   numbers agree bit for bit.
2. ``build_process`` builds the price process and ``build_lattice`` the
   lattice (see `Random data`_ and `Lattice`_).
3. ``build_problem``: a :class:`~fast_sddp.DecisionProblem` maximizes by
   default (:attr:`~fast_sddp.DecisionProblem.maximize`).
   :meth:`~fast_sddp.DecisionProblem.add_variable` creates a variable of a
   stage with the lower bound 0 and the given upper bound, and
   :meth:`~fast_sddp.DecisionProblem.add_constraint` adds the balance of
   the storage. :func:`~fast_sddp.rand` makes the price of the node a
   coefficient of the objective :attr:`~fast_sddp.DecisionProblem.obj`.
4. ``train``: each :class:`~fast_sddp.DynamicOptimizer` has
   :paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations` equal to
   :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations`. So it
   trains exactly 200 or 1,500 iterations, as in the benchmarks, without a
   convergence check. :paramref:`seed=1
   <fast_sddp.DynamicOptimizer.params.seed>` fixes the forward paths of
   the training, and :meth:`~fast_sddp.DynamicOptimizer.solve` trains and
   returns the status.
5. ``main``: :meth:`~fast_sddp.DynamicOptimizer.optimistic_bound` is the
   bound of the trained value functions. :meth:`~fast_sddp.Policy.simulate`
   simulates the policy on 10,000 new paths of the lattice and, with
   :paramref:`process=process <fast_sddp.Policy.simulate.params.process>`,
   on 10,000 new paths of the price process. On the latter, each stage
   problem uses the sampled price and the value function of the nearest
   node.
6. The seed 2 of the simulations gives both policies the same paths.
   :attr:`~fast_sddp.Simulation.total_objective` holds the profit of every
   path.

Running the script
------------------

From the repository root, with :tt:`fast_sddp` installed:

.. code-block:: bash

   python3 -m pip install .
   python3 docs/source/examples/gas_storage.py

The script takes about 15 seconds on an Apple M1, most of them for the
1,500 iterations of the variant with the nested risk measure.

Output
------

.. code-block:: text

   lattice: 12 stages, 1101 nodes
   nodes per stage: [1, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]

   risk neutral, 200 iterations: ITERATION_LIMIT
     optimistic bound                        2.4629
     mean profit, 10,000 new lattice paths   2.4629 (standard error 0.0146)
     mean profit, 10,000 new process paths   2.4135 (standard error 0.0141)
     mean of their lowest 10 %               0.0196

   nested CVaR, 1500 iterations: ITERATION_LIMIT
     optimistic bound                        0.3716
     mean profit, 10,000 new lattice paths   1.5352 (standard error 0.0105)
     mean profit, 10,000 new process paths   1.4941 (standard error 0.0101)
     mean of their lowest 10 %               0.0776

The standard error of a mean profit is the standard deviation of the
10,000 path profits divided by :math:`\sqrt{10{,}000} = 100`. The mean of
the lowest 10 % is the mean of the 1,000 lowest profits on the paths of
the process.

1. The lattice keeps all its nodes, and both trainings stop with the
   status ``ITERATION_LIMIT``, after 200 and 1,500 iterations.
2. In the risk-neutral variant, the optimistic bound 2.4629 is an upper
   bound of the optimal expected profit on the lattice. The mean profit of
   the policy on new lattice paths agrees with it to four digits, well
   within one standard error.
3. On new paths of the process, the policy earns 2.4135, which is 0.0494
   less than on the lattice. The difference is 2.4 standard errors of the
   difference, :math:`\sqrt{0.0146^2 + 0.0141^2} = 0.0203`. The lattice
   approximates the process, and the policy uses the value functions of
   the nearest nodes.
4. With the nested risk measure, the optimistic bound 0.3716 bounds the
   nested risk measure, not the expected profit, and lies far below the
   mean profits. On the same paths of the process, the risk-averse policy
   gives up 0.9194 of mean profit (1.4941 instead of 2.4135). In return,
   the mean of its lowest 10 % of the profits is 0.0776 instead of 0.0196.

In the benchmarks
-----------------

The benchmark case is ``benchmarks/cases/gas.py``. Its functions
``build_problem(lib)``, ``build_process(fs)`` and ``build_lattice(fs)``,
called with the module ``fast_sddp``, contain the code of the script. Its
function ``variants()`` defines two variants:

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Variant
     - Iterations
     - Options of :class:`~fast_sddp.DynamicOptimizer`
   * - ``neutral``
     - 200
     - none (the defaults)
   * - ``cvar``
     - 1,500
     - :paramref:`risk_measure="nested_cvar"
       <fast_sddp.DynamicOptimizer.params.risk_measure>`,
       :paramref:`cvar_alpha=0.1
       <fast_sddp.DynamicOptimizer.params.cvar_alpha>`,
       :paramref:`cvar_lambda=0.5
       <fast_sddp.DynamicOptimizer.params.cvar_lambda>`

The harness in ``benchmarks/harness/`` runs a variant in two steps:

1. ``prepare.py`` builds the lattice with ``build_lattice`` and writes it
   with :meth:`~fast_sddp.Lattice.save`, together with 2,000 paths of the
   lattice (seed 7). The policies of all libraries are evaluated on these
   common paths, those of :tt:`fast_sddp` with
   :meth:`~fast_sddp.Policy.simulate_paths`.
2. ``run.py`` reads the lattice with :meth:`~fast_sddp.Lattice.load`,
   builds the problem with ``build_problem`` and trains with
   :paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations` and
   :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations` equal to
   the iterations of the variant,
   :paramref:`control_variate=False
   <fast_sddp.DynamicOptimizer.params.control_variate>`,
   :paramref:`log_interval=10
   <fast_sddp.DynamicOptimizer.params.log_interval>` and the options of
   the variant. Of these, ``control_variate`` concerns only the
   convergence check and ``log_interval`` only the progress log, so
   neither changes the training.

The paper reports the medians of the runs with the seeds 1, 2 and 3, with
1 and 4 threads (``benchmarks/reproduce/reproduce.sh``). The results do not
depend on the number of threads.

The risk-neutral variant also enters the convergence check of Section 4.4,
with a :paramref:`~fast_sddp.DynamicOptimizer.params.window_size` of 20,
at most 1,000 iterations and the seeds 1 to 10, the ablation study of
Appendix B and the speed-up with threads of Appendix A.

The script repeats the runs with the seed 1. Its lattice is that of the
benchmarks bit for bit, and its optimistic bounds agree bit for bit, in
every iteration, with those of the stored runs in
``benchmarks/results_m1/gas/`` (files ``neutral/fast_t4_time_s1.json``
and ``cvar/fast_t4_time_s1.json``).

References
----------

1. N. Löhndorf and D. Wozabal, "Gas storage valuation in incomplete
   markets", European Journal of Operational Research 288(1), 2021,
   318-330.
2. E. Schwartz and J. E. Smith, "Short-term variations and long-term
   dynamics in commodity prices", Management Science 46(7), 2000,
   893-911.
