Battery
=======

The battery case is one of the three smaller test problems of the paper
(Section 4.1), with 12 stages and 100 nodes per stage. A battery trades on
a power market in steps of five minutes over a horizon of one hour, with
prices in the objective that follow a linear autoregressive process.

This page documents the case as the benchmarks ran it, with the model, the
price process, the lattice and the risk measures of the benchmark case
``benchmarks/cases/battery.py``.

The case shows random data in the objective only: the constraints are the
same at every node. The price depends on the price of the previous stage,
so every node of the lattice has transition probabilities and a value
function of its own.

Parameters
----------

The stages are :math:`t = 0, \ldots, T-1`, each five minutes long. Stage 0
is the first stage, whose data are known. The price is random from stage 1
on.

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
   * - :math:`q`
     - share of the charged energy that is lost
     - 0.1
     - ``Q``
   * - :math:`K`
     - storage capacity
     - 100
     - ``K``
   * - :math:`C`
     - power capacity, the most energy that is charged or released in a
       stage
     - 25
     - ``C``
   * - :math:`s_{\mathrm{init}}`
     - storage before stage 0
     - 25
     - ``S0``
   * - :math:`\phi`
     - weight of the price of the previous stage
     - 0.9
     - ``PHI``
   * - :math:`\mu`
     - mean of the price shock :math:`\varepsilon_t`
     - 2
     - ``MU``
   * - :math:`\sigma`
     - standard deviation of the price shock :math:`\varepsilon_t`
     - 2
     - ``SIGMA``
   * - :math:`P_0`
     - price at stage 0
     - 20
     - ``P0``

The lattice has 100 nodes per stage (``NODES``, see `Random data`_).

Decision variables
------------------

The battery trades in all twelve stages, in stage 0 at the known price
:math:`P_0`. For :math:`t = 0, \ldots, T-1`:

1. :math:`s_t`: the storage at the end of stage :math:`t` (``storage``).
2. :math:`c_t`: the energy bought and charged in stage :math:`t`
   (``charge``). The share :math:`q` of it is lost, so
   :math:`(1 - q)\, c_t` reaches the storage.
3. :math:`r_t`: the energy released from the storage and sold in stage
   :math:`t` (``release``).

:meth:`~fast_sddp.DecisionProblem.add_variable` creates them with the
lower bound
:paramref:`lb=0.0 <fast_sddp.DecisionProblem.add_variable.params.lb>` and
the upper bound
:paramref:`ub=K <fast_sddp.DecisionProblem.add_variable.params.ub>` or
:paramref:`ub=C <fast_sddp.DecisionProblem.add_variable.params.ub>`. The
storage :math:`s_t` links stage :math:`t` with stage
:math:`t+1`. It is the resource state of the problem, and the value
functions of the optimizer are functions of it.

Random data
-----------

The price follows a linear autoregressive process from :math:`P_0 = 20`:

.. math::

   \begin{array}{ll}
     P_t = \phi\, P_{t-1} + \varepsilon_t, & t = 1, \ldots, T-1, \\
     \varepsilon_t \sim N(\mu,\, \sigma^2) = N(2,\, 2^2),
       & t = 1, \ldots, T-1,
   \end{array}

with independent shocks :math:`\varepsilon_1, \ldots, \varepsilon_{T-1}`.

Since :math:`\mu / (1 - \phi) = 2 / 0.1 = 20 = P_0`, the expected price is
20 in every stage. Given :math:`P_{t-1}`, the expected price
:math:`\Ed[P_t \mid P_{t-1}] = 20 + \phi\, (P_{t-1} - 20)` reverts
towards 20. The standard deviation of :math:`P_t`,
:math:`\sigma \sqrt{(1 - \phi^{2t}) / (1 - \phi^2)}`, grows from 2 at
stage 1 to 4.36 at stage 11.

The script models the price as an :class:`~fast_sddp.AutoregressiveModel`
of the default :paramref:`~fast_sddp.AutoregressiveModel.params.kind`
``"linear"``, with the
:paramref:`initial_state=P0
<fast_sddp.AutoregressiveModel.params.initial_state>` and the weight
:paramref:`lag_coefficients=PHI
<fast_sddp.AutoregressiveModel.params.lag_coefficients>`. The
:paramref:`~fast_sddp.AutoregressiveModel.params.error` is a
:class:`~fast_sddp.NormalDist` with
:paramref:`mean=MU <fast_sddp.NormalDist.params.mean>` and
:paramref:`std=SIGMA <fast_sddp.NormalDist.params.std>`. The
:paramref:`~fast_sddp.AutoregressiveModel.params.intercept` is the default
0, since the mean 2 of the shock is part of the error.

:meth:`~fast_sddp.Lattice.from_process` builds the lattice of the
benchmarks from the process:

1. :paramref:`nodes_per_stage=100
   <fast_sddp.Lattice.from_process.params.nodes_per_stage>` gives 100
   nodes to each of the stages 1 to 11 and one node to stage 0, at
   :math:`P_0 = 20`. The lattice has :math:`1 + 11 \cdot 100 = 1{,}101`
   nodes.
2. Placement of the nodes: along
   :paramref:`placement_sample_size=100_000
   <fast_sddp.Lattice.from_process.params.placement_sample_size>` sample
   paths of the process, the node nearest to the price of a stage moves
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

The battery maximizes the expected profit:

.. math::

   \begin{array}{lll}
     \underset{s, c, r}{\max} & \Ed\Bigl[\, \sum_{t=0}^{T-1}
       P_t\, (r_t - c_t) \Bigr] & \\[1ex]
     \text{s.t.} & s_0 = s_{\mathrm{init}} + (1 - q)\, c_0 - r_0, & \\
     & s_t = s_{t-1} + (1 - q)\, c_t - r_t, & t = 1, \ldots, T-1, \\
     & 0 \le s_t \le K, \quad 0 \le c_t \le C, \quad 0 \le r_t \le C,
       & t = 0, \ldots, T-1, \\
     & (s_t, c_t, r_t) \triangleleft \mathcal{F}_t, & t = 0, \ldots, T-1.
   \end{array}

The last row is nonanticipativity: the decisions of stage :math:`t` depend
only on :math:`\mathcal{F}_t`, the information observed up to and
including stage :math:`t`, here the prices :math:`P_1, \ldots, P_t`.
Stage 0 has no random data, so :math:`s_0`, :math:`c_0` and :math:`r_0`
are numbers.

The constraints in words:

1. The storage at the end of a stage is the storage at its start plus the
   charged energy that is not lost, minus the released energy.
2. The storage lies between 0 and :math:`K`, the energy charged and the
   energy released in a stage between 0 and :math:`C`.

Energy left in the storage at the end of stage :math:`T-1` is worth
nothing.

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

With the nested risk measure, the battery maximizes

.. math::

   \Pi_0 + \rho_1\Bigl[\, \Pi_1 + \rho_2\bigl[\, \Pi_2 + \cdots
     + \rho_{T-1}[\Pi_{T-1}] \cdots \bigr] \Bigr]

subject to the same constraints. Here :math:`\Pi_t = P_t\, (r_t - c_t)`,
:math:`t = 0, \ldots, T-1`, are the profits of the stages. For a random
profit :math:`Z`, the risk measure of stage :math:`t` is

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

The script ``docs/source/examples/battery.py`` builds the model, the
process and the lattice of the benchmark case. It trains both variants
with the iterations of the benchmarks and evaluates the two policies.

.. literalinclude:: battery.py
   :language: python
   :start-at: import math

Step by step:

1. :class:`~fast_sddp.DecisionProblem` collects the variables and the
   constraints, and :attr:`~fast_sddp.DecisionProblem.maximize` makes it a
   maximization (the default).
   :meth:`~fast_sddp.DecisionProblem.add_variable` creates a variable of a
   stage with its bounds.
2. Comparing a variable with an expression creates a constraint, here the
   storage balance. At stage 0, ``previous`` is the number
   :math:`s_{\mathrm{init}}`, later the storage variable of the previous
   stage.
3. ``rand("price")`` (:func:`~fast_sddp.rand`) is the price of the node,
   a random coefficient. ``model.obj += rand("price") * (r - c)`` adds the
   profit of a stage to the objective
   :attr:`~fast_sddp.DecisionProblem.obj`.
4. Each :class:`~fast_sddp.DynamicOptimizer` has
   :paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations` equal to
   :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations`. So it
   trains exactly 300 or 1,000 iterations, as in the benchmarks, without a
   convergence check.
   :paramref:`seed=1 <fast_sddp.DynamicOptimizer.params.seed>` fixes the
   forward paths of the training.
5. :meth:`~fast_sddp.DynamicOptimizer.solve` trains and returns the
   status. :meth:`~fast_sddp.DynamicOptimizer.optimistic_bound` is the
   bound of the trained value functions, and
   :meth:`~fast_sddp.Policy.get_first_stage_solution` solves the problem
   of stage 0.
6. :meth:`~fast_sddp.Policy.simulate` with
   :paramref:`process=price <fast_sddp.Policy.simulate.params.process>`
   simulates the policy on 10,000 new paths of the price process, not of
   the lattice. Each stage problem uses the sampled price and the value
   function of the node nearest to it.
   :attr:`~fast_sddp.Simulation.total_objective` holds the profit of every
   path.

Running the script
------------------

From the repository root, with :tt:`fast_sddp` installed:

.. code-block:: bash

   python3 -m pip install .
   python3 docs/source/examples/battery.py

The script takes about ten seconds.

Output
------

.. code-block:: text

   risk neutral
     status: ITERATION_LIMIT
     iterations: 300
     optimistic bound: 537.8185
     stage 0: charge 0.0000, release 0.0000, storage 25.0000
     mean profit: 536.2249 (standard error 1.4039)
     mean of the lowest 10 % of the profits: 223.1672
   nested CVaR
     status: ITERATION_LIMIT
     iterations: 1000
     optimistic bound: 500.5371
     stage 0: charge 0.0000, release 24.5833, storage 0.4167
     mean profit: 502.4050 (standard error 0.1942)
     mean of the lowest 10 % of the profits: 494.2385

The mean profit and its standard error are those of the 10,000 path
profits, the standard error being their standard deviation divided by
:math:`\sqrt{10{,}000} = 100`. The mean of the lowest 10 % is the mean of
the 1,000 lowest profits.

1. Both trainings stop with the status ``ITERATION_LIMIT``, after 300 and
   1,000 iterations.
2. In the risk-neutral variant, the optimistic bound 537.8185 is an upper
   bound of the optimal expected profit on the lattice. The mean profit of
   the policy on the new paths, 536.2249, lies 1.5936 below it, about 1.1
   standard errors. The difference also contains the error of the lattice
   as a model of the price process.
3. At stage 0, the risk-neutral policy neither charges nor releases. It
   keeps the initial storage of 25 for later stages. The risk-averse
   policy releases 24.5833 and sells it at the known price 20, for a sure
   profit of :math:`20 \cdot 24.5833 = 491.67`.
4. With the nested risk measure, the optimistic bound 500.5371 bounds the
   nested risk measure, not the expected profit, and lies below the mean
   profit 502.4050.
5. The risk-averse policy gives up 33.8199 of mean profit for a mean of
   the lowest 10 % of the profits of 494.2385 instead of 223.1672.

In the benchmarks
-----------------

The benchmark case is ``benchmarks/cases/battery.py``. Its functions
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
     - 300
     - none
   * - ``cvar``
     - 1,000
     - :paramref:`risk_measure="nested_cvar"
       <fast_sddp.DynamicOptimizer.params.risk_measure>`,
       :paramref:`cvar_alpha=0.1
       <fast_sddp.DynamicOptimizer.params.cvar_alpha>`,
       :paramref:`cvar_lambda=0.25
       <fast_sddp.DynamicOptimizer.params.cvar_lambda>`

Both variants use the default
:paramref:`discount_factor=1.0
<fast_sddp.DynamicOptimizer.params.discount_factor>`. The harness in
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
of the stored runs in ``benchmarks/results_m1/battery/`` (files
``neutral/fast_t4_time_s1.json`` and ``cvar/fast_t4_time_s1.json``).
