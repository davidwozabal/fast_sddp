Aggregate planning
==================

The aggregate planning case is one of the three smaller test problems of
the paper (Section 4.1), with 12 stages and 100 nodes per stage. The
decision maker chooses a production capacity in the first stage and uses
it to produce a product for a random demand, which follows a geometric
random walk.

This page documents the case as the benchmarks ran it, with the model, the
demand process, the lattice and the risk measures of the benchmark case
``benchmarks/cases/aggregate.py``.

The case shows a decision of the first stage, the capacity, that limits
every later stage. :tt:`fast_sddp` carries it from stage to stage as a resource.
The demand depends on the demand of the previous stage, so every node of
the lattice has transition probabilities and a value function of its own.

Parameters
----------

The stages are :math:`t = 0, \ldots, T-1` (months). Stage 0 is the first
stage, whose data are known. The demand is random from stage 1 on.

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
   * - :math:`c_k`
     - capacity cost per unit of capacity
     - 15
     - ``C_K``
   * - :math:`c_p`
     - production cost per unit
     - 3
     - ``C_P``
   * - :math:`p`
     - sales price per unit
     - 5
     - ``P``
   * - :math:`\sigma`
     - standard deviation of :math:`\ln e_t`, the logarithm of the growth
       factor :math:`e_t` of the demand
     - 0.2
     - ``SIGMA``
   * - :math:`D_0`
     - demand at stage 0
     - 5
     - ``D0``

The lattice has 100 nodes per stage (``NODES``, see `Random data`_).

Decision variables
------------------

All quantities are in units of the product.

1. :math:`C`: the production capacity, chosen at stage 0 (``C``), the
   most that the firm can produce in a stage.
2. :math:`I_0`: the initial stock, produced at stage 0 (``I`` at stage 0).
3. :math:`I_t`, :math:`t = 1, \ldots, T-1`: the stock at the end of stage
   :math:`t`, after the sales (``I``).
4. :math:`x_t`, :math:`t = 1, \ldots, T-1`: the production in stage
   :math:`t` (``x``).
5. :math:`s_t`, :math:`t = 1, \ldots, T-1`: the sales in stage :math:`t`
   (``s``).

:meth:`~fast_sddp.DecisionProblem.add_variable` creates every variable
with the lower bound
:paramref:`lb=0 <fast_sddp.DecisionProblem.add_variable.params.lb>` and
no upper bound. The resource state consists
of the stock :math:`I_t` and the capacity :math:`C`. The capacity belongs
to stage 0, but it appears in the constraint :math:`x_t \le C` of every
later stage. :tt:`fast_sddp` therefore carries it from stage to stage, and the
value functions are functions of :math:`(I_t, C)`.

Random data
-----------

The demand follows a geometric random walk from :math:`D_0 = 5`:

.. math::

   \begin{array}{ll}
     D_t = D_{t-1}\, e_t, & t = 1, \ldots, T-1, \\
     \ln e_t \sim N(-\sigma^2/2,\, \sigma^2) = N(-0.02,\, 0.2^2),
       & t = 1, \ldots, T-1,
   \end{array}

with independent growth factors :math:`e_1, \ldots, e_{T-1}`.

The growth factor has the mean :math:`\Ed[e_t] = e^{-\sigma^2/2 +
\sigma^2/2} = 1`, so :math:`\Ed[D_t \mid D_{t-1}] = D_{t-1}`, and the
expected demand is 5 in every stage. The logarithm of the demand moves by
independent normal steps, :math:`\ln D_t = \ln D_{t-1} + \ln e_t`.

The script models the demand as an :class:`~fast_sddp.AutoregressiveModel`
with :paramref:`kind="geometric"
<fast_sddp.AutoregressiveModel.params.kind>`, the model
:math:`D_t = e^{a + w \ln D_{t-1}}\, e_t` whose error is the factor
:math:`e_t` itself. The default
:paramref:`~fast_sddp.AutoregressiveModel.params.intercept` :math:`a = 0`
and the weight
:paramref:`lag_coefficients=1.0
<fast_sddp.AutoregressiveModel.params.lag_coefficients>` (:math:`w = 1`)
give :math:`D_t = D_{t-1}\, e_t`.

The :paramref:`~fast_sddp.AutoregressiveModel.params.error` is a
:class:`~fast_sddp.LognormalDist` with
:paramref:`log_mean=-SIGMA ** 2 / 2.0
<fast_sddp.LognormalDist.params.log_mean>` and
:paramref:`log_std=SIGMA <fast_sddp.LognormalDist.params.log_std>`, the
parameters of :math:`\ln e_t`. The
:paramref:`initial_state=D0
<fast_sddp.AutoregressiveModel.params.initial_state>` is the demand of
stage 0.

:meth:`~fast_sddp.Lattice.from_process` builds the lattice of the
benchmarks from the process:

1. :paramref:`nodes_per_stage=100
   <fast_sddp.Lattice.from_process.params.nodes_per_stage>` gives 100
   nodes to each of the stages 1 to 11 and one node to stage 0, at
   :math:`D_0 = 5`. The lattice has :math:`1 + 11 \cdot 100 = 1{,}101`
   nodes.
2. Placement of the nodes: along
   :paramref:`placement_sample_size=100_000
   <fast_sddp.Lattice.from_process.params.placement_sample_size>` sample
   paths of the process, the node nearest to the demand of a stage moves
   towards it. This is streaming k-means with the squared distance, the
   default :paramref:`~fast_sddp.Lattice.from_process.params.distance_measure`.
3. Transition probabilities:
   :paramref:`transition_sample_size=100_000
   <fast_sddp.Lattice.from_process.params.transition_sample_size>` new
   sample paths are mapped to their nearest nodes, and the transitions
   between the nodes of consecutive stages are counted. Every node gets
   its own transition probabilities, estimated from the paths through it,
   on average :math:`100{,}000 / 100 = 1{,}000`.
4. :paramref:`seed=1 <fast_sddp.Lattice.from_process.params.seed>` fixes
   the sample paths and thus the lattice, which does not depend on the
   number of threads.

Formulation
-----------

The firm maximizes the expected profit:

.. math::

   \begin{array}{lll}
     \underset{C, I, x, s}{\max} & \Ed\Bigl[\, -c_k\, C - c_p\, I_0
       + \sum_{t=1}^{T-1} \bigl( p\, s_t - c_p\, x_t \bigr) \Bigr] & \\[1ex]
     \text{s.t.} & I_0 \le C, & \\
     & I_t = I_{t-1} - s_t + x_t, & t = 1, \ldots, T-1, \\
     & s_t \le D_t, & t = 1, \ldots, T-1, \\
     & s_t \le I_t, & t = 1, \ldots, T-1, \\
     & x_t \le C, & t = 1, \ldots, T-1, \\
     & C,\, I_0 \ge 0, \quad I_t,\, x_t,\, s_t \ge 0,
       & t = 1, \ldots, T-1, \\
     & (C, I_0) \triangleleft \mathcal{F}_0, \quad
       (I_t, x_t, s_t) \triangleleft \mathcal{F}_t, & t = 1, \ldots, T-1.
   \end{array}

The last row is nonanticipativity: the decisions of stage :math:`t` depend
only on :math:`\mathcal{F}_t`, the information observed up to and
including stage :math:`t`, here the demands :math:`D_1, \ldots, D_t`.
Stage 0 has no random data, so :math:`C` and :math:`I_0` are numbers.

The constraints in words:

1. The initial stock is at most the capacity.
2. The stock at the end of a stage is the opening stock minus the sales
   plus the production.
3. The firm sells at most the demand. Demand that is not met is lost.
4. It sells at most the stock :math:`I_t` that is left after the sales.
   With the balance, :math:`s_t \le I_t` is the same as
   :math:`2\, s_t \le I_{t-1} + x_t`: the firm keeps at least as much stock
   as it sells in the stage. The benchmark case is formulated this way,
   and its docstring says so.
5. It produces at most the capacity in every stage.

Stock left at the end of stage :math:`T-1` is worth nothing.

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

With the nested risk measure, the firm maximizes

.. math::

   \Pi_0 + \rho_1\Bigl[\, \Pi_1 + \rho_2\bigl[\, \Pi_2 + \cdots
     + \rho_{T-1}[\Pi_{T-1}] \cdots \bigr] \Bigr]

subject to the same constraints. Here :math:`\Pi_0 = -c_k\, C - c_p\, I_0`
and :math:`\Pi_t = p\, s_t - c_p\, x_t` are the profits of the stages. For
a random profit :math:`Z`, the risk measure of stage :math:`t` is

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

The script ``docs/source/examples/aggregate_planning.py`` builds the
model, the process and the lattice of the benchmark case. It trains both
variants with the iterations of the benchmarks and evaluates the two
policies.

.. literalinclude:: aggregate_planning.py
   :language: python
   :start-at: import math

Step by step:

1. :class:`~fast_sddp.DecisionProblem` collects the variables and the
   constraints, and :attr:`~fast_sddp.DecisionProblem.maximize` makes it a
   maximization (the default).
   :meth:`~fast_sddp.DecisionProblem.add_variable` creates a variable of a
   stage, with its objective coefficient
   :paramref:`~fast_sddp.DecisionProblem.add_variable.params.obj`.
2. Comparing two variables, or a variable with an expression, creates a
   constraint: ``stock <= cap`` is :math:`I_0 \le C`, and ``x <= cap``
   links stage :math:`t` with the capacity of stage 0. Comparing a
   variable with a random value sets a bound: with
   :func:`~fast_sddp.rand`, ``s <= rand("D")`` makes the demand of the
   node the upper bound of :math:`s_t`.
3. Each :class:`~fast_sddp.DynamicOptimizer` has
   :paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations` equal to
   :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations`. So it
   trains exactly 500 or 800 iterations, as in the benchmarks, without a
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
   function of the node nearest to it.
   :attr:`~fast_sddp.Simulation.total_objective` holds the profit of every
   path.

Running the script
------------------

From the repository root, with :tt:`fast_sddp` installed:

.. code-block:: bash

   python3 -m pip install .
   python3 docs/source/examples/aggregate_planning.py

The script takes about ten seconds.

Output
------

.. code-block:: text

   risk neutral
     status: ITERATION_LIMIT
     iterations: 500
     optimistic bound: 11.4257
     capacity C: 3.3882, initial stock I_0: 3.3882
     mean profit: 11.3174 (standard error 0.0693)
     mean of the lowest 10 % of the profits: -5.9575
   nested CVaR
     status: ITERATION_LIMIT
     iterations: 800
     optimistic bound: 5.8903
     capacity C: 1.8331, initial stock I_0: 1.8331
     mean profit: 7.9821 (standard error 0.0116)
     mean of the lowest 10 % of the profits: 5.6192

The mean profit and its standard error are those of the 10,000 path
profits, the standard error being their standard deviation divided by
:math:`\sqrt{10{,}000} = 100`. The mean of the lowest 10 % is the mean of
the 1,000 lowest profits.

1. Both trainings stop with the status ``ITERATION_LIMIT``, after 500 and
   800 iterations.
2. In the risk-neutral variant, the optimistic bound 11.4257 is an upper
   bound of the optimal expected profit on the lattice. The mean profit of
   the policy on the new paths, 11.3174, lies 0.1083 below it, about 1.6
   standard errors. The difference also contains the error of the lattice
   as a model of the demand process.
3. In both variants :math:`I_0 = C`: the firm produces at full capacity
   at stage 0.
4. With the nested risk measure, the optimistic bound 5.8903 bounds the
   nested risk measure, not the expected profit, and lies below the mean
   profit 7.9821.
5. The risk-averse firm builds a capacity of 1.8331 instead of 3.3882. It
   gives up 3.3353 of mean profit for a mean of the lowest 10 % of the
   profits of 5.6192 instead of :math:`-5.9575`. On its worst 10 % of the
   paths, the risk-neutral firm loses money on average.

In the benchmarks
-----------------

The benchmark case is ``benchmarks/cases/aggregate.py``. Its functions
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
     - 500
     - :paramref:`discount_factor=1.0
       <fast_sddp.DynamicOptimizer.params.discount_factor>`
   * - ``cvar``
     - 800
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
of the stored runs in ``benchmarks/results_m1/aggregate/`` (files
``neutral/fast_t4_time_s1.json`` and ``cvar/fast_t4_time_s1.json``).
