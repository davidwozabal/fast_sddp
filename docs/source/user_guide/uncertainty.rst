Stochastic processes and lattices
=================================

.. currentmodule:: fast_sddp

The random data of a decision problem are the state variables of a Markov process. Each process
has named state variables (:attr:`MarkovProcess.names`); ``rand(name)`` in the problem refers to
them. The optimizer works on a :class:`Lattice`, a discrete approximation of the process.

Stage ``0`` of a process is its initial state, which is either fixed or a draw of an initial
distribution. A process is a recipe that can be used for any number of stages: the number of
stages is fixed when the process is simulated or discretized (only a :class:`TimeSeriesSample`
has a fixed length).

Distributions
-------------

Distributions (:mod:`fast_sddp.distribution`) are the building blocks of processes. Each class
has a single constructor (``UniformDist.standard``, ``ConstantDist.zero`` and ``one`` are
shortcuts). Every number is a keyword argument (``NormalDist(mean=3.0, std=0.2)``); only
observations (``data``) and the values of a :class:`ConstantDist` are passed by position:

.. list-table::
   :header-rows: 1

   * - Class
     - Description
     - Constructor
   * - :class:`NormalDist`
     - multivariate normal; the spread as standard deviations :paramref:`~fast_sddp.NormalDist.params.std` (with an optional Pearson
       :paramref:`~fast_sddp.NormalDist.params.correlation` matrix) or as a covariance matrix :paramref:`~fast_sddp.NormalDist.params.cov`
     - ``NormalDist(mean, std, correlation, cov)``
   * - :class:`LognormalDist`
     - ``exp`` of a normal; the parameters are those of the logarithm
     - ``LognormalDist(log_mean, log_std, log_correlation, log_cov)``
   * - :class:`UniformDist`
     - independent uniform components on ``[low, high]``
     - ``UniformDist(low, high)``, ``UniformDist.standard(dim)`` (on ``[0, 1]``)
   * - :class:`ConstantDist`
     - a point mass
     - ``ConstantDist(values)``, ``zero(dim)``, ``one(dim)``
   * - :class:`EmpiricalDist`
     - the rows of a sample (a 1-D sample is one variable), drawn with or without replacement
     - ``EmpiricalDist(data, bootstrap)``
   * - :class:`StudentTDist`
     - Student-t components with scales and an optional correlation, or Student-t factors with
       a loading matrix
     - ``StudentTDist(location, scale, degrees_of_freedom, correlation, loadings)``
   * - :class:`GaussianCopula`
     - the empirical marginals of a sample joined by a Gaussian copula with a Spearman rank
       correlation matrix
     - ``GaussianCopula(data, rank_correlation)``
   * - :class:`CombinedDist`
     - independent distributions side by side
     - ``ProbabilityDist.combine(d1, d2, ...)``

A number applies to every component, and the dimension is the common length of the parameters
(1 when all are numbers). A normal distribution takes exactly one of :paramref:`~fast_sddp.NormalDist.params.std` and :paramref:`~fast_sddp.NormalDist.params.cov`:

.. code-block:: python

   d = NormalDist(mean=20.0, std=4.0)                           # one variable
   # two independent components
   d = NormalDist(mean=[0.0, 1.0], std=[1.0, 3.0])
   d = NormalDist(mean=0.0, std=[1.0, 3.0], correlation=[[1.0, 0.5], [0.5, 1.0]])
   # the same covariance
   d = NormalDist(mean=[0.0, 0.0], cov=[[1.0, 1.5], [1.5, 9.0]])
   u = UniformDist(low=0.0, high=[1.0, 2.0])                    # two components
   # one variable, with replacement
   e = EmpiricalDist([3.0, 5.0, 4.0, 6.0])

Every distribution has :attr:`~ProbabilityDist.dim`, :attr:`~ProbabilityDist.mean` and
:meth:`~ProbabilityDist.sample` (``sample(sample_size, seed=...)``). The parameters of a
lognormal distribution are those of the logarithm, so
``LognormalDist(log_mean=3.0, log_std=0.2).mean`` is ``exp(3.02)``, about 20.5;
:meth:`LognormalDist.underlying_normal` returns the normal distribution of the logarithm.

Processes
---------

Every process is built as ``Class(names, ...)``: the names of the state variables come first,
and every other argument is a keyword argument. The keywords mean the same in every class:

* :paramref:`~fast_sddp.AutoregressiveModel.params.initial_state`: the state at stage 0 (:paramref:`~fast_sddp.StateSpaceModel.params.initial_output` for a :class:`StateSpaceModel`);
* :paramref:`~fast_sddp.AutoregressiveModel.params.lag_coefficients`: the weights of the earlier values in an :class:`AutoregressiveModel`;
* :paramref:`~fast_sddp.AutoregressiveModel.params.intercept`: the constant term;
* :paramref:`~fast_sddp.AutoregressiveModel.params.error`: the random term of every stage, a distribution;
* :paramref:`~fast_sddp.IndependentProcess.params.distribution`: the distribution of every stage of an :class:`IndependentProcess`;
* :paramref:`~fast_sddp.StateSpaceModel.params.hidden`: the hidden process of a :class:`StateSpaceModel`;
* :paramref:`~fast_sddp.AutoregressiveModel.params.kind`: the form of the transition (``"linear"``, ``"log"``, ...);
* :class:`Seasonal` and :paramref:`~fast_sddp.IndependentProcess.params.initial_season`: one value per season, and the season of stage 0
  (see *Seasons* below);
* :paramref:`~fast_sddp.StateSpaceModel.params.num_stages`: the default number of stages (usually left out).

Stagewise independent processes
   An :class:`IndependentProcess` draws the values of stages ``1, 2, ...`` independently from
   :paramref:`~fast_sddp.IndependentProcess.params.distribution` (i.i.d.): the distribution describes the values themselves, not the steps
   of a recursion, and the value of one stage says nothing about the next. With
   :paramref:`distribution=Seasonal([...]) <fast_sddp.IndependentProcess.params.distribution>` it cycles through several distributions (for example one per
   month), still independently from stage to stage.

   .. code-block:: python

      # ln D_t ~ N(3, 0.2^2) independently in every stage t >= 1,
      # D_0 is a draw as well
      lognormal = LognormalDist(log_mean=3.0, log_std=0.2)
      demand = IndependentProcess("D", distribution=lognormal)
      # the same with a fixed D_0
      demand = IndependentProcess("D", distribution=lognormal,
                                  initial_state=20.0)

   A lattice of a stagewise independent process gives every node of a stage the same transition
   probabilities, and the optimizer keeps one value function per stage instead of one per node (see
   `Lattices`_). Independence is recognized by class: an :class:`IndependentProcess` or a
   combination of such processes (:attr:`MarkovProcess.is_stagewise_independent`).

   An :class:`AutoregressiveModel` with zero coefficients draws independent values too, but gets
   transition probabilities counted per node and one value function per node. Write it as an
   :class:`IndependentProcess`.

   The random ``D_0`` of the first line does not matter when the problem uses ``rand("D")`` only
   from stage 1 on: the next value does not depend on it, and the lattice's single root node sits
   at the mean of the draws (with the default squared distance).

Initial states
   Every process takes its stage-0 state as :paramref:`~fast_sddp.IndependentProcess.params.initial_state` (a :class:`StateSpaceModel` its
   stage-0 output as :paramref:`~fast_sddp.StateSpaceModel.params.initial_output`): fixed values (a number applies to every variable), or
   a distribution of which stage 0 is a draw.

Autoregressive models
   :class:`AutoregressiveModel` is a vector autoregressive model with any number of lags and
   seasonal parameters. For the ``n`` variables :math:`x` of ``names`` and ``p`` lags the
   ``"linear"`` model is

   .. math::

      x_{t+1} = c + W_1 x_t + W_2 x_{t-1} + \dots + W_p x_{t-p+1} + \varepsilon_{t+1}

   with the intercept :math:`c` (:paramref:`~fast_sddp.AutoregressiveModel.params.intercept`), the ``n x n`` weights :math:`W_k` of the
   earlier values (:paramref:`~fast_sddp.AutoregressiveModel.params.lag_coefficients`) and the error :math:`\varepsilon` (:paramref:`~fast_sddp.AutoregressiveModel.params.error`, the
   innovation), a fresh draw of a distribution of dimension ``n`` at every transition. Four kinds
   of transitions (:paramref:`kind= <fast_sddp.AutoregressiveModel.params.kind>`, in any case; :math:`W x_t` stands for the sum over the lags and
   :math:`\circ` is the componentwise product):

   .. list-table::
      :header-rows: 1

      * - :paramref:`~fast_sddp.AutoregressiveModel.params.kind`
        - Transition
        - Meaning
      * - ``"linear"`` (default)
        - :math:`x_{t+1} = c + W x_t + \varepsilon`
        - additive innovations; can produce negative values
      * - ``"log"``
        - :math:`\ln x_{t+1} = c + W \ln x_t + \varepsilon`
        - the linear model for :math:`\ln x`; with a normal error the innovations
          :math:`e^{\varepsilon}` are multiplicative and lognormal, and the values stay positive
      * - ``"multiplicative"``
        - :math:`x_{t+1} = e^{\varepsilon} \circ (c + W x_t)`
        - a lognormal factor (for a normal error) on the prediction of the linear model
      * - ``"geometric"``
        - :math:`x_{t+1} = \exp(c + W \ln x_t) \circ \varepsilon`
        - the error is the multiplicative factor itself, so it must be positive (for example a
          :class:`LognormalDist`)

   The intercept :math:`c` is in logarithms for ``"log"`` and ``"geometric"``. For one variable with
   weight 1 and intercept 0 the last three kinds give the same *geometric random walk*
   :math:`x_{t+1} = x_t e^{\varepsilon}` (``"geometric"`` with the factor :math:`e^{\varepsilon}` as
   its error). A normal :math:`\varepsilon \sim N(-s^2/2, s^2)` makes it a martingale,
   :math:`E[x_{t+1} \mid x_t] = x_t`.

   A weight :math:`w < 1` makes the model mean-reverting instead, towards the level that the
   intercept sets (for ``"log"`` with a mean-zero error, :math:`\ln x` reverts to
   :math:`c / (1 - w)`).

   The arguments after the names:

   * :paramref:`~fast_sddp.AutoregressiveModel.params.initial_state`: the state at stage 0, a number (every variable and lag), one value per
     variable (the same for every lag), one value per state variable in the order of the state
     variables (``a, b, a:1, b:1, ...``, newest first), or a distribution;
   * :paramref:`~fast_sddp.AutoregressiveModel.params.lag_coefficients`: the weights of the earlier values, in one of three forms:

     - one weight for lag 1 (an AR(1) model): a number for one variable, or an ``n x n`` matrix
       whose row ``i`` holds the weights in the equation of variable ``i`` (use
       ``numpy.diag(...)`` for a diagonal matrix);
     - ``Seasonal([w_0, ..., w_{P-1}])``: one lag-1 weight per season (see *Seasons* below);
     - a dict ``{lag: weight}`` for several lags: ``{1: 0.6, 2: 0.3}`` is
       :math:`x_{t+1} = 0.6\, x_t + 0.3\, x_{t-1} + \varepsilon`; lags that are left out have
       weight 0 (``{1: 0.5, 12: 0.3}``), and a weight may be a :class:`Seasonal` as well.

     A plain list of numbers raises :class:`TypeError`, because it could mean lags, seasons or
     a diagonal matrix;
   * :paramref:`~fast_sddp.AutoregressiveModel.params.error`: a distribution of dimension ``n`` (one of dimension 1 is not repeated for several
     variables), or a :class:`Seasonal` of them;
   * :paramref:`~fast_sddp.AutoregressiveModel.params.intercept` (default 0): a number, one value per variable, or a :class:`Seasonal`;
   * :paramref:`~fast_sddp.AutoregressiveModel.params.kind`, :paramref:`~fast_sddp.AutoregressiveModel.params.initial_season` and :paramref:`~fast_sddp.AutoregressiveModel.params.num_stages`.

   With ``p > 1`` lags the state keeps the earlier values: the state variables are the names
   followed by their lagged copies, lag by lag (``a, b, a:1, b:1, ...`` for two variables,
   ``D, D:1`` for one variable ``D`` and two lags), and ``name:k`` holds the value ``k`` stages
   back. The copies carry no error, so with ``p > 1`` the error must be a :class:`NormalDist` or
   a :class:`ConstantDist`.

   .. code-block:: python

      # geometric random walk ln D' = ln D + e, e ~ N(-0.02, 0.2^2),
      # from D_0 = 20 (the quick start)
      rw = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=1.0,
                               error=NormalDist(mean=-0.02, std=0.2), kind="log")

      # mean reversion in logs: ln D' - 3 = 0.7 (ln D - 3) + e,
      # stationary ln D ~ N(3, 0.2^2)
      s = 0.2 * (1 - 0.7**2) ** 0.5
      mr = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=0.7,
                               intercept=0.3 * 3.0,
                               error=NormalDist(mean=0.0, std=s), kind="log")

      # AR(1) with mean reversion to 40: x' = 4 + 0.9 x + N(0, 2^2)
      ar = AutoregressiveModel("price", initial_state=40.0, lag_coefficients=0.9,
                               intercept=4.0,
                               error=NormalDist(mean=0.0, std=2.0))

      # AR(2) x' = 4 + 0.6 x + 0.3 x_prev + N(0, 2^2):
      # state variables "price" and "price:1"
      ar2 = AutoregressiveModel("price", initial_state=[40.0, 38.0],
                                lag_coefficients={1: 0.6, 2: 0.3}, intercept=4.0,
                                error=NormalDist(mean=0.0, std=2.0))

      # two variables x' = c + W x + e with a diagonal weight matrix
      both = AutoregressiveModel(
          ["demand", "price"], initial_state=[100.0, 50.0],
          lag_coefficients=[[0.8, 0.0], [0.0, 0.5]], intercept=[20.0, 25.0],
          error=NormalDist(mean=[0.0, 0.0], std=[5.0, 2.0]))

      # monthly log model: lists c, W and errors of 12 values each,
      # season 0 = January, stage 0 in January (season 0)
      inflow = AutoregressiveModel("inflow", initial_state=1400.0,
                                   lag_coefficients=Seasonal(W),
                                   intercept=Seasonal(c),
                                   error=Seasonal(errors), kind="log")

   For example ``AutoregressiveModel("inflow", initial_state=600.0, lag_coefficients=0.5,
   intercept=3.2, error=NormalDist(mean=0.0, std=0.3), kind="log")`` is
   :math:`\ln x_{t+1} = 3.2 + 0.5 \ln x_t + \varepsilon` with normal errors, i.e. lognormal
   transitions. In the monthly model the transition from stage 0 (January) to stage 1 uses the
   February values, those of the season of stage 1. :meth:`AutoregressiveModel.fit_periodic`
   estimates the seasonal parameters of such a model from data and returns the model.

State-space models
   :class:`StateSpaceModel` derives observed outputs from a hidden process
   (:paramref:`~fast_sddp.StateSpaceModel.params.hidden`): :math:`y_t = c + C h_t + e_t` for a
   ``"linear"`` output and :math:`y_t = \exp(c + C h_t) \circ e_t` for a ``"geometric"`` one
   (:paramref:`~fast_sddp.StateSpaceModel.params.kind`, one for all outputs or one per output), with

   1. the intercept :paramref:`~fast_sddp.StateSpaceModel.params.intercept`,
   2. the output matrix :paramref:`~fast_sddp.StateSpaceModel.params.output_matrix` (one row per
      output, one column per hidden variable) and
   3. the error :paramref:`~fast_sddp.StateSpaceModel.params.error`, drawn anew at every stage
      (default: none, that is 0 for a linear output and 1 for a geometric one).

   For example a two-factor price model ``price = exp(s0 + s1)``:

   .. code-block:: python

      factors = AutoregressiveModel(
          ["s0", "s1"], initial_state=[0.0, 3.3],
          lag_coefficients=[[0.6, 0.0], [0.0, 1.0]],
          error=NormalDist(mean=[0.0, 0.0], std=[0.1, 0.02]))
      price = StateSpaceModel("price", hidden=factors, initial_output=27.0,
                              output_matrix=[[1.0, 1.0]], kind="geometric")

   By default (:paramref:`expose_hidden=False <fast_sddp.StateSpaceModel.params.expose_hidden>`) the process state is the output only, which gives better
   lattices when the decision problem needs only the output. With :paramref:`expose_hidden=True <fast_sddp.StateSpaceModel.params.expose_hidden>` the
   hidden variables are part of the state (names ``s0, s1, price``); the process is then Markov
   in its state, so conditional expectations (``avg()``) are available. :paramref:`~fast_sddp.StateSpaceModel.params.intercept`,
   :paramref:`~fast_sddp.StateSpaceModel.params.output_matrix` and :paramref:`~fast_sddp.StateSpaceModel.params.error` can be :class:`Seasonal`.

Seasons
   Parameters that change with the season (the month of a monthly model, the hour of a daily
   cycle) are given as :class:`Seasonal` values: ``Seasonal([v_0, ..., v_{P-1}])`` holds one value
   per season, and the period ``P`` is the number of values. Every process follows the same
   convention:

   * stage ``t`` is in season ``(initial_season + t) % P``, where :paramref:`~fast_sddp.StateSpaceModel.params.initial_season` (default 0)
     is the season of stage 0;
   * the values of season ``s`` produce the values of the stages in season ``s``: an
     :class:`AutoregressiveModel` uses the values of the season of stage ``t + 1`` for the
     transition from stage ``t`` to ``t + 1``, a :class:`StateSpaceModel` those of the season of
     stage ``t`` for its output at stage ``t``, and an :class:`IndependentProcess` draws stage
     ``t`` from the distribution of the season of stage ``t``.

   Stage 0 is the initial state; its season only fixes where the cycle starts. For monthly
   values with season 0 = January and stage 0 in December, :paramref:`initial_season=11 <fast_sddp.IndependentProcess.params.initial_season>`: stage 1 is in
   January and uses the January values.

   .. code-block:: python

      # monthly demand, independent from month to month, with a winter peak
      # January to December
      means = [30, 28, 25, 22, 20, 18, 18, 19, 21, 24, 27, 30]
      monthly = Seasonal([NormalDist(mean=m, std=0.1 * m) for m in means])
      demand = IndependentProcess("D", distribution=monthly, initial_state=30.0,
                                  initial_season=11)

   :class:`Seasonal` values are allowed

   1. for the :paramref:`~fast_sddp.AutoregressiveModel.params.intercept`, the
      :paramref:`~fast_sddp.AutoregressiveModel.params.lag_coefficients` (the whole value or the
      weight of one lag) and the :paramref:`~fast_sddp.AutoregressiveModel.params.error` of an
      :class:`AutoregressiveModel`,
   2. for the :paramref:`~fast_sddp.AutoregressiveModel.params.intercept`, the
      :paramref:`~fast_sddp.StateSpaceModel.params.output_matrix` and the
      :paramref:`~fast_sddp.AutoregressiveModel.params.error` of a :class:`StateSpaceModel` and
   3. for the :paramref:`~fast_sddp.IndependentProcess.params.distribution` of an
      :class:`IndependentProcess`.

   Elsewhere they raise :class:`TypeError`. All :class:`Seasonal` values of one process have the
   same length, and the other parameters apply in every season. Without :class:`Seasonal` values the
   period is 1, and :paramref:`~fast_sddp.AutoregressiveModel.params.initial_season` must be 0.

Combinations
   :meth:`MarkovProcess.combine` puts independent processes side by side; the state is the
   concatenation of their states.

Samples and data
   :class:`TimeSeriesSample` holds paths, an array ``(sample_size, num_stages, dim)``. Every
   ``simulate`` call returns one; samples can be built from arrays, data frames and CSV files
   (the constructor, ``from_2d_array``, ``from_df``, ``from_csv``) and used as processes: a
   lattice built from a sample of historical data replays the stored paths, in turn or, with
   :paramref:`bootstrap=True <fast_sddp.TimeSeriesSample.params.bootstrap>` (:attr:`~TimeSeriesSample.bootstrap`), drawn with replacement.

Simulation and seeds
   ``process.simulate(sample_size, num_stages=..., seed=...)`` returns a :class:`TimeSeriesSample`
   (``.values``, ``.df`` with a ``(path, stage)`` index, ``.plot(name)``). A lattice, a policy and
   the benchmarks simulate with the same signature.

   Every function that draws random numbers takes a non-negative
   :paramref:`~fast_sddp.AutoregressiveModel.simulate.params.seed` (a keyword argument). The same
   seed gives the same result, and ``None`` draws a seed from the operating system. The samplers are
   the library's own, so a seed gives the same draws on Linux, macOS and Windows (up to the last
   bits of values computed with ``exp`` or ``log``, which differ slightly between math libraries).

Lattices
--------

A :class:`Lattice` has ``K_t`` nodes at stage ``t``; every node has a value of each state
variable, and consecutive stages are connected by transition probabilities. SDDP keeps one value
function per node (one per stage when all nodes of the stage have the same transition
probabilities, see below), so the node count trades accuracy of the discretization against
training time.

:meth:`Lattice.from_process` builds a lattice from sample paths of a process:

.. code-block:: python

   lattice = Lattice.from_process(inflow, num_stages=120, nodes_per_stage=100,
                                  placement_sample_size=100000,
                                  transition_sample_size=100000, seed=1)

1. The node values start at the values of ``max K_t`` sample paths.
2. :paramref:`~fast_sddp.Lattice.from_process.params.placement_sample_size` paths move the nodes: at every stage of every path, the nearest node moves
   towards the sampled value (streaming k-means with step ``1 / (n + 1)`` after ``n`` updates).
   The result approximately minimizes the expected squared distance between the process and its
   nearest node.
3. :paramref:`~fast_sddp.Lattice.from_process.params.transition_sample_size` fresh paths are mapped to their nearest nodes; the transitions
   between consecutive nodes are counted and normalized to probabilities.
4. Nodes that are never reached are removed.

For a stagewise independent process (:attr:`MarkovProcess.is_stagewise_independent`: an
:class:`IndependentProcess` or a combination of such processes), step 3 gives every node of a stage
the same transition probabilities, the probabilities of the next stage's nodes (the share of the
sampled values nearest to each).

All nodes of a stage then have the same expected future value function, instead of value functions
that differ by the sampling noise of counts per node. The optimizer keeps a single cut pool for the
stage (:paramref:`~fast_sddp.DynamicOptimizer.params.share_cuts`, the default): every node still
solves its LP in the backward pass, but the stage's cuts are merged and stored once instead of once
per node.

Options:

* :paramref:`~fast_sddp.Lattice.from_process.params.nodes_per_stage`:

  1. nodes per stage for stages ``1 .. T-1`` (stage 0 has one node, at the mean of the sampled
     stage-0 states with the default squared distance), or
  2. a list with one count per stage including stage 0 (for a random initial state that matters,
     because stage-0 data use it or the next state depends on it, or to let the counts grow with the
     stage).

  :attr:`Lattice.num_nodes` is the total over all stages.
* :paramref:`~fast_sddp.Lattice.from_process.params.distance_measure`: how a node moves towards
  the sample values assigned to it during the placement. A value is always assigned to the
  nearest node by the weighted squared distance. With ``"squared"`` (default) the node moves to
  the running mean of its values. With ``"fourth"`` it takes Newton steps towards the point that
  minimizes the sum of the fourth powers of the coordinate differences, which weights large
  deviations more.
* :paramref:`~fast_sddp.Lattice.from_process.params.distance_weights`: one weight per state variable; use them when variables have very
  different scales.
* :paramref:`~fast_sddp.Lattice.from_process.params.num_threads` and :paramref:`~fast_sddp.Lattice.from_process.params.seed`: the result depends on the seed, not on the number of threads.

When the optimizer is given a process instead of a lattice (and no :paramref:`lattice= <fast_sddp.DynamicOptimizer.params.lattice>`), it builds its
lattice with ``Lattice.from_process(process, num_stages=T, nodes_per_stage=nodes_per_stage,
seed=seed, num_threads=num_threads)`` and the default sample sizes, and keeps the process for the
evaluations away from the nodes (see :doc:`optimizer`).

Working with a lattice:

* :meth:`Lattice.get_nodes` (:paramref:`~fast_sddp.Lattice.get_nodes.params.stage`), :attr:`Lattice.root_nodes`, :attr:`Lattice.leaf_nodes`
  and :meth:`Lattice.nearest_node` (the node nearest to a state) return :class:`Node` objects
  with their values (``node["inflow"]``), :attr:`~Node.unconditional_probability`,
  :attr:`~Node.successors`, :attr:`~Node.is_root`, :attr:`~Node.is_leaf`,
  :meth:`~Node.get_transition_probability` and :meth:`~Node.expected_state` (:paramref:`~fast_sddp.Node.expected_state.params.stages_ahead`).
* :meth:`Lattice.simulate` samples paths of node values; :meth:`Lattice.plot` shows the node
  values per stage with marker sizes proportional to the probabilities.
* :meth:`Lattice.from_arrays` builds a lattice from given node values and transition matrices.
* :meth:`Lattice.combine` builds the product of lattices of independent processes (below).
* Lattices are saved as binary files, JSON or CSV (see :doc:`persistence`).

:meth:`Lattice.combine` combines lattices of independent processes into one lattice with every
combination of their nodes. With ``K_t`` and ``L_t`` nodes at stage ``t``, the product has
``K_t L_t`` nodes there, and node ``i * L_t + j`` is the pair of node ``i`` of the first lattice and
node ``j`` of the second.

Its values are side by side, its probabilities and transition probabilities are the products of the
components' (per stage the Kronecker product of the transition matrices), and its nearest node is
the pair of the components' nearest nodes.

Use it when the components are discretized separately, for example a few market factors with
:meth:`Lattice.from_process` and the idiosyncratic returns of many assets as drawn nodes with
:meth:`Lattice.from_arrays`:

.. code-block:: python

   market = Lattice.from_process(factors, num_stages=13, nodes_per_stage=10,
                                 seed=1)
   noise = Lattice.from_arrays(noise_names, values=drawn_values,
                               transitions=equal_rows)
   lattice = Lattice.combine(market, noise)          # 100 nodes per stage

The product is stagewise independent (one transition row and one cut pool per stage) if and only
if every component is. Node counts multiply, and the backward pass solves an LP at every node;
above 10,000 nodes per stage a warning says so. :meth:`MarkovProcess.combine` of lattices gives a
process instead, which samples the lattices independently.

Expected values ``avg(name, stages_ahead=k)`` are computed from the lattice's transition
probabilities. Off the lattice (simulations on the process,
:paramref:`~fast_sddp.DynamicOptimizer.params.forward_on_process`), they use the conditional
expectations of the process attached to the optimizer (the process it was given), which exist for
linear and geometric autoregressive models, log and multiplicative models with normal errors,
independent processes, state-space models with exposed hidden states and combinations of these.

Several stages ahead (``k > 1``) they are exact for linear and multiplicative models, log models
with normal errors and geometric models with lognormal errors. For geometric models with other
errors the one-step expectations are chained (a plug-in approximation).
