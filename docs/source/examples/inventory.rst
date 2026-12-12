Inventory
=========

The inventory case is one of the three smaller test problems of the paper
(Section 4.1): an inventory management problem with stagewise independent
lognormal demand, with 12 stages and 100 nodes per stage. This page
documents the case as the benchmarks ran it, with the model, the demand
process, the lattice and the risk measures of the benchmark case
``benchmarks/cases/getting_started.py``.

A retailer buys a product, stores it and sells it to a random demand. Since
the demand is stagewise independent, all nodes of a stage of the lattice
have the same transition probabilities. The optimizer then keeps one value
function per stage instead of one per node
(:paramref:`~fast_sddp.DynamicOptimizer.params.share_cuts`). The initial
stock of the risk-neutral policy can be checked against the solution of
the newsvendor problem.

Parameters
----------

The stages are :math:`t = 0, \ldots, T-1`. Stage 0 is the first stage,
whose data are known. The demand is random from stage 1 on.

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
   * - :math:`p`
     - sales price per unit
     - 1.1
     - ``P``
   * - :math:`c`
     - purchase cost per unit
     - 0.9
     - ``C``
   * - :math:`h`
     - holding cost per unit of stock that is carried into a stage and not
       sold there
     - 0.1
     - ``H``
   * - :math:`\mu`
     - mean of :math:`\ln D_t`, the logarithm of the demand :math:`D_t` of
       stage :math:`t`
     - 3
     - ``MU``
   * - :math:`\sigma`
     - standard deviation of :math:`\ln D_t`
     - 0.2
     - ``SIGMA``

The lattice has 100 nodes per stage (``NODES``, see `Random data`_).

Decision variables
------------------

All quantities are in units of the product.

1. :math:`I_0`: the initial stock, bought at stage 0 (``I`` at stage 0).
2. :math:`I_t`, :math:`t = 1, \ldots, T-1`: the stock at the end of stage
   :math:`t` (``I``).
3. :math:`b_t`, :math:`t = 1, \ldots, T-1`: the purchases in stage
   :math:`t` (``b``). They can be sold from stage :math:`t+1` on.
4. :math:`s_t`, :math:`t = 1, \ldots, T-1`: the sales in stage :math:`t`
   (``s``).

:meth:`~fast_sddp.DecisionProblem.add_variable` creates every variable
with the lower bound
:paramref:`lb=0 <fast_sddp.DecisionProblem.add_variable.params.lb>` and
no upper bound. The stock :math:`I_t` links
stage :math:`t` with stage :math:`t+1`. It is the resource state of the
problem, and the value functions of the optimizer are functions of it.

Random data
-----------

The demands :math:`D_1, \ldots, D_{T-1}` are independent and lognormal,

.. math::

   \ln D_t \sim N(\mu,\, \sigma^2) = N(3,\, 0.2^2),
   \qquad t = 1, \ldots, T-1,

with the mean :math:`\Ed[D_t] = e^{\mu + \sigma^2/2} = e^{3.02} = 20.49`.

The script models the demand as an :class:`~fast_sddp.IndependentProcess`.
Its :paramref:`~fast_sddp.IndependentProcess.params.distribution` is a
:class:`~fast_sddp.LognormalDist` with
:paramref:`log_mean=MU <fast_sddp.LognormalDist.params.log_mean>` and
:paramref:`log_std=SIGMA <fast_sddp.LognormalDist.params.log_std>`, the
parameters of the logarithm. Its
:paramref:`~fast_sddp.IndependentProcess.params.initial_state`, the demand
of stage 0, is the mean 20.49, which the model does not use.

:meth:`~fast_sddp.Lattice.from_process` builds the lattice of the
benchmarks from the process:

1. :paramref:`nodes_per_stage=100
   <fast_sddp.Lattice.from_process.params.nodes_per_stage>` gives 100
   nodes to each of the stages 1 to 11 and one node to stage 0, at the
   initial state. The lattice has :math:`1 + 11 \cdot 100 = 1{,}101` nodes.
2. Placement of the nodes: along
   :paramref:`placement_sample_size=100_000
   <fast_sddp.Lattice.from_process.params.placement_sample_size>` sample
   paths of the process, the node nearest to the demand of a stage moves
   towards it. This is streaming k-means with the squared distance, the
   default :paramref:`~fast_sddp.Lattice.from_process.params.distance_measure`.
3. Transition probabilities:
   :paramref:`transition_sample_size=100_000
   <fast_sddp.Lattice.from_process.params.transition_sample_size>` new
   sample paths are mapped to their nearest nodes. Since the process is
   stagewise independent, every node of a stage gets the same transition
   probabilities, the shares of these paths at the nodes of the next stage.
4. :paramref:`seed=1 <fast_sddp.Lattice.from_process.params.seed>` fixes
   the sample paths and thus the lattice, which does not depend on the
   number of threads.

Formulation
-----------

The retailer maximizes the expected profit:

.. math::

   \begin{array}{lll}
     \underset{I, b, s}{\max} & \Ed\Bigl[\, -c\, I_0
       + \sum_{t=1}^{T-1} \bigl( p\, s_t - c\, b_t
       - h\, (I_{t-1} - s_t) \bigr) \Bigr] & \\[1ex]
     \text{s.t.} & I_t = I_{t-1} + b_t - s_t, & t = 1, \ldots, T-1, \\
     & s_t \le I_{t-1}, & t = 1, \ldots, T-1, \\
     & s_t \le D_t, & t = 1, \ldots, T-1, \\
     & I_0 \ge 0, \quad I_t,\, b_t,\, s_t \ge 0, & t = 1, \ldots, T-1, \\
     & I_0 \triangleleft \mathcal{F}_0, \quad
       (I_t, b_t, s_t) \triangleleft \mathcal{F}_t, & t = 1, \ldots, T-1.
   \end{array}

The last row is nonanticipativity: the decisions of stage :math:`t` depend
only on :math:`\mathcal{F}_t`, the information observed up to and
including stage :math:`t`, here the demands :math:`D_1, \ldots, D_t`.
Stage 0 has no random data, so :math:`I_0` is a number.

The constraints in words:

1. The stock at the end of a stage is the opening stock plus the purchases
   minus the sales.
2. The retailer sells at most the opening stock :math:`I_{t-1}`, so the
   purchases of a stage are sold in later stages.
3. It sells at most the demand. Demand that is not met is lost.

The holding cost :math:`h\, (I_{t-1} - s_t)` is paid for the opening stock
that is not sold in stage :math:`t`. Stock left at the end of stage
:math:`T-1` is worth nothing and costs no holding cost, so an optimal
solution buys nothing in stage :math:`T-1`.

Risk measures
-------------

The benchmarks solve the case twice:

1. risk neutral, with the expected profit above (the default
   :paramref:`risk_measure="expectation"
   <fast_sddp.DynamicOptimizer.params.risk_measure>`),
2. with the nested risk measure
   :math:`(1-\lambda)\,\Ed + \lambda\, \mathrm{CVaR}_\alpha` with
   :math:`\alpha = 0.1` and :math:`\lambda = 0.25`
   (:paramref:`risk_measure="nested_cvar"
   <fast_sddp.DynamicOptimizer.params.risk_measure>`,
   :paramref:`cvar_alpha=0.1 <fast_sddp.DynamicOptimizer.params.cvar_alpha>`,
   :paramref:`cvar_lambda=0.25
   <fast_sddp.DynamicOptimizer.params.cvar_lambda>`).

With the nested risk measure, the retailer maximizes

.. math::

   \Pi_0 + \rho_1\Bigl[\, \Pi_1 + \rho_2\bigl[\, \Pi_2 + \cdots
     + \rho_{T-1}[\Pi_{T-1}] \cdots \bigr] \Bigr]

subject to the same constraints. Here :math:`\Pi_0 = -c\, I_0` and
:math:`\Pi_t = p\, s_t - c\, b_t - h\, (I_{t-1} - s_t)` are the profits of
the stages. For a random profit :math:`Z`, the risk measure of stage
:math:`t` is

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

:tt:`fast_sddp` counts each term of the objective in the stage of its variable,
so :math:`-h\, I_{t-1}` counts in stage :math:`t-1`. This changes neither
the expected profit nor the nested risk measure, since
:math:`\rho_t[Z + y] = \rho_t[Z] + y` for every :math:`y` that is known at
stage :math:`t-1`, such as :math:`-h\, I_{t-1}`.

With the nested risk measure, the optimistic bound is an upper bound of
the optimal value of the nested risk measure on the lattice, not of the
expected profit.

The script
----------

The script ``docs/source/examples/inventory.py`` builds the model, the
process and the lattice of the benchmark case. It trains both variants
with the iterations of the benchmarks and evaluates the two policies.

.. literalinclude:: inventory.py
   :language: python
   :start-at: import math

Step by step:

1. :class:`~fast_sddp.DecisionProblem` collects the variables and the
   constraints, and :attr:`~fast_sddp.DecisionProblem.maximize` makes it a
   maximization (the default).
   :meth:`~fast_sddp.DecisionProblem.add_variable` creates a variable of a
   stage, and :attr:`~fast_sddp.DecisionProblem.obj` is the objective.
2. Comparing a variable with an expression or with another variable
   creates a constraint. Comparing it with a random value sets a bound:
   with :func:`~fast_sddp.rand`, ``s[t] <= rand("D")`` makes the demand of
   the node the upper bound of :math:`s_t`.
3. Each :class:`~fast_sddp.DynamicOptimizer` has
   :paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations` equal to
   :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations`. So it
   trains exactly 200 or 300 iterations, as in the benchmarks, without a
   convergence check.
   :paramref:`seed=1 <fast_sddp.DynamicOptimizer.params.seed>` fixes the
   forward paths of the training.
4. :meth:`~fast_sddp.DynamicOptimizer.solve` trains and returns the
   status. :meth:`~fast_sddp.DynamicOptimizer.optimistic_bound` is the
   bound of the trained value functions, and
   :meth:`~fast_sddp.Policy.get_first_stage_solution` solves the problem
   of stage 0.
5. :meth:`~fast_sddp.Policy.simulate` with
   :paramref:`process=demand <fast_sddp.Policy.simulate.params.process>`
   simulates the policy on 10,000 new paths of the demand process, not of
   the lattice. Each stage problem uses the sampled demand and the value
   function of the nearest node.
   :attr:`~fast_sddp.Simulation.total_objective` holds the profit of every
   path.

Running the script
------------------

From the repository root, with :tt:`fast_sddp` installed:

.. code-block:: bash

   python3 -m pip install .
   python3 docs/source/examples/inventory.py

The script takes a few seconds.

Output
------

.. code-block:: text

   risk neutral
     status: ITERATION_LIMIT
     iterations: 200
     optimistic bound: 39.3515
     initial stock I_0: 21.8910
     mean profit: 39.3257 (standard error 0.0268)
     mean of the lowest 10 % of the profits: 34.2527
   nested CVaR
     status: ITERATION_LIMIT
     iterations: 300
     optimistic bound: 35.2889
     initial stock I_0: 20.6718
     mean profit: 38.9527 (standard error 0.0214)
     mean of the lowest 10 % of the profits: 34.9019

The mean profit and its standard error are those of the 10,000 path
profits, the standard error being their standard deviation divided by
:math:`\sqrt{10{,}000} = 100`. The mean of the lowest 10 % is the mean of
the 1,000 lowest profits.

1. Both trainings stop with the status ``ITERATION_LIMIT``, after 200 and
   300 iterations.
2. In the risk-neutral variant, the optimistic bound 39.3515 is an upper
   bound of the optimal expected profit on the lattice. The mean profit of
   the policy on the new paths, 39.3257, lies 0.0258 below it, less than
   one standard error. The difference also contains the error of the
   lattice as a model of the demand process.
3. The initial stock 21.8910 is close to the best stock for one stage, the
   solution of the newsvendor problem. A unit short costs the margin
   :math:`p - c = 0.2`, a unit too many the holding cost :math:`h = 0.1`, since
   it is sold later.

   The best stock is the quantile of :math:`D_t` at the level
   :math:`0.2 / (0.2 + 0.1) = 2/3`, :math:`e^{3 + 0.2 \cdot 0.4307} = 21.89`,
   with 0.4307 the 2/3 quantile of :math:`N(0, 1)`.
4. With the nested risk measure, the optimistic bound 35.2889 bounds the
   nested risk measure, not the expected profit, and lies below the mean
   profit 38.9527. The risk-averse retailer starts with less stock,
   20.6718. It gives up 0.3730 of mean profit for a higher mean of the
   lowest 10 % of the profits, 34.9019 instead of 34.2527.

In the benchmarks
-----------------

The benchmark case is ``benchmarks/cases/getting_started.py``. Its
functions ``build_problem(lib)``, ``build_process(fs)`` and
``build_lattice(fs)``, called with the module ``fast_sddp``, contain the
code of the script. Its function ``variants()`` defines three variants:

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Variant
     - Iterations
     - Options of :class:`~fast_sddp.DynamicOptimizer`
   * - ``neutral``
     - 200
     - :paramref:`discount_factor=1.0
       <fast_sddp.DynamicOptimizer.params.discount_factor>`
   * - ``neutral_pernode``
     - 200
     - :paramref:`discount_factor=1.0
       <fast_sddp.DynamicOptimizer.params.discount_factor>`,
       :paramref:`share_cuts=False
       <fast_sddp.DynamicOptimizer.params.share_cuts>`, one cut pool per
       node, for the ablation study of the paper
   * - ``cvar``
     - 300
     - :paramref:`discount_factor=1.0
       <fast_sddp.DynamicOptimizer.params.discount_factor>`,
       :paramref:`risk_measure="nested_cvar"
       <fast_sddp.DynamicOptimizer.params.risk_measure>`,
       :paramref:`cvar_alpha=0.1
       <fast_sddp.DynamicOptimizer.params.cvar_alpha>`,
       :paramref:`cvar_lambda=0.25
       <fast_sddp.DynamicOptimizer.params.cvar_lambda>`

The discount factor 1 is the default. The harness in
``benchmarks/harness/`` runs a variant in two steps:

1. ``prepare.py`` builds the lattice with ``build_lattice`` and writes it
   with :meth:`~fast_sddp.Lattice.save`, together with 2,000 paths of the
   lattice (seed 7). The policies of all libraries are evaluated on these
   paths, those of :tt:`fast_sddp` with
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
depend on the number of threads. The script repeats the runs with the seed
1: its optimistic bounds agree bit for bit, in every iteration, with those
of the stored runs in ``benchmarks/results_m1/getting_started/`` (files
``neutral/fast_t4_time_s1.json`` and ``cvar/fast_t4_time_s1.json``).
