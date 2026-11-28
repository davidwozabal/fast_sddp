Policies and simulation
=======================

.. currentmodule:: fast_sddp

:attr:`DynamicOptimizer.policy` returns the :class:`Policy` defined by the current value
functions. At stage ``t`` and state ``x`` (values of the random data) the policy solves the
stage problem with the coefficients evaluated at ``x`` and the value function of the lattice node
nearest to ``x``. The state does not have to be a lattice node.

Solutions
---------

.. code-block:: python

   policy = opt.policy
   # stage 0 at the (most probable) root
   first = policy.get_first_stage_solution()
   first.decisions        # {"I": 22.0}: values of the named variables of the stage
   first.duals            # {"load": ...}: duals of the named constraints
   # {"I": 1.002}: marginal value of each resource leaving the stage
   first.shadow_prices
   first.stage_objective  # immediate objective of the stage (here a reward)
   first.objective        # stage objective plus discounted future value

   # stage 1 at a given demand, continuing from the stage-0 resources
   second = policy.get_solution(1, {"D": 25.0}, resources=first)

A :class:`Solution` reports everything in the problem's sense. The shadow price of a resource is
the slope of the value function at the chosen resource level: the expected future reward of one
more unit carried into the next stage.

To roll the policy forward along observed data, pass each stage's solution to the next stage:

.. code-block:: python

   sol = policy.get_first_stage_solution()
   for t in range(1, policy.num_stages):
       sol = policy.get_solution(t, {"D": observed_demand[t]}, resources=sol)

Instead of a solution, the incoming resources can be given as a dict of resource values
(:paramref:`resources={"I": 10.0} <fast_sddp.Policy.get_solution.params.resources>`; :meth:`DynamicOptimizer.resource_names` lists their names).

Simulations
-----------

:meth:`Policy.simulate` runs the policy along sampled paths, all starting at stage 0:

.. code-block:: python

   sim = policy.simulate(1000, seed=1)                     # paths of the lattice
   sim = policy.simulate(1000, process=process, seed=1)    # paths of the process
   sim = policy.simulate_paths(historical)                 # given paths

All arguments after the sample size (:paramref:`~fast_sddp.Policy.simulate.params.num_stages`, :paramref:`~fast_sddp.Policy.simulate.params.seed`, :paramref:`~fast_sddp.Policy.simulate.params.process`, :paramref:`~fast_sddp.Policy.simulate.params.num_threads`)
are keyword-only.

* On the lattice the paths follow the transition probabilities and use the node values.
* With :paramref:`~fast_sddp.Policy.simulate.params.process` the paths are sampled from the continuous process
  (out-of-sample evaluation): the coefficients take the sampled values, the value functions are
  those of the nearest nodes.
* :meth:`Policy.simulate_paths` evaluates given paths, an array ``(n, T, dim)`` in the order of
  the lattice's state variables or a :class:`TimeSeriesSample` (matched by name), for example
  historical data or paths shared by several policies to compare them.

The result is a :class:`Simulation` of :paramref:`~fast_sddp.Policy.simulate.params.sample_size` paths with arrays of shape
``(sample_size, num_stages)``:

==========================  ============================================================
``stage_objective``         immediate objective of every stage (undiscounted)
``total_objective``         sum over the stages per path, shape ``(sample_size,)``
``decisions[name]``         values of a named variable
``duals[name]``             dual values of a named constraint
``shadow_prices[name]``     shadow prices of a resource
``state[name]``             the simulated random data
==========================  ============================================================

Entries are ``NaN`` where a quantity does not exist at a stage, for example a variable defined
only from stage 1 on, or shadow prices at the last stage.

The compiled core writes all of these into one contiguous block of memory, which the arrays
share: a simulation is not copied on its way to Python, and the arrays, the data frame below and
the polars frame look at the same numbers. Modifying an array therefore modifies the simulation;
use ``.copy()`` for a private array.

``total_objective.mean()`` estimates the value of the policy. On the lattice it can be compared with
the bound :meth:`DynamicOptimizer.optimistic_bound` (for a minimization the bound is a lower bound
of the expected cost, for a maximization an upper bound of the expected reward, up to sampling
error).

:doc:`benchmarks` adds the lookahead policy of an :class:`Averager` and the clairvoyant bound of
:class:`Clairvoyant`, simulated on the same paths with the same seed. :attr:`Simulation.paths`
returns the simulated states as a :class:`TimeSeriesSample`, for example to evaluate another policy
with :meth:`Policy.simulate_paths` on exactly these paths.

Data frames and plots
---------------------

:attr:`Simulation.df` has all results in one ``pandas.DataFrame``: rows ``(path, stage)``,
columns ``(kind, name)`` with the kinds ``stage_objective``, ``decisions``, ``duals``,
``shadow_prices`` and ``state``:

.. code-block:: python

   df = sim.df
   df.decisions                          # all decisions
   df.loc[0]                             # path 0, all stages
   df.stage_objective.groupby(level="path").sum()
   df.to_csv("simulation.csv")

The data frame is built on the first access of :paramref:`~fast_sddp.TimeSeriesSample.from_df.params.df` and wraps the simulation's block without
copying it.

With the optional package `polars <https://pola.rs>`_ installed, :meth:`Simulation.to_polars`
returns the results as a ``polars.DataFrame``: in the wide form one row per path and stage with
the columns ``path``, ``stage``, ``stage_objective`` and ``"<kind>.<name>"`` (sharing the
simulation's memory), in the long form (:paramref:`long=True <fast_sddp.Simulation.to_polars.params.long>`) one row per path, stage and quantity with
the columns ``path``, ``stage``, ``kind``, ``name`` and ``value``:

.. code-block:: python

   import polars as pl
   wide = sim.to_polars()
   wide.group_by("stage").agg(pl.col("decisions.I").mean()).sort("stage")
   tidy = sim.to_polars(long=True, kinds=["decisions", "duals"])

:meth:`Lattice.to_polars`, :meth:`TimeSeriesSample.to_polars` and
:meth:`DynamicOptimizer.summary_to_polars` do the same for lattices (nodes or transitions),
sample paths and the training summary. pandas and polars are imported only when one of these
methods is called; ``import fast_sddp`` loads neither.

:meth:`Simulation.set_date_range` labels the stages with dates (``sim.set_date_range("2011-01",
freq="MS")``). The plot methods :meth:`~Simulation.plot_stage_objective`,
:meth:`~Simulation.plot_decision`, :meth:`~Simulation.plot_dual`,
:meth:`~Simulation.plot_shadow_price` and :meth:`~Simulation.plot_state` draw fan charts,
spaghetti plots or box plots over the stages (see :mod:`fast_sddp.plotting`):

.. code-block:: python

   sim.plot_decision("I", kind="fanchart")
   sim.plot_stage_objective(kind="spaghetti", cumsum=True)

They draw on new axes or on the axes given as :paramref:`~fast_sddp.Simulation.plot_decision.params.ax`, label empty axis labels (the name of
:attr:`Simulation.index` and the plotted quantity), show dates on the x axis after
:meth:`~Simulation.set_date_range`, and give the axes a light style
(:func:`fast_sddp.plotting.style_axes`); the default colors are the blue and orange of
:mod:`fast_sddp.plotting`, also used by :meth:`DynamicOptimizer.plot_convergence`.

Value functions
---------------

:meth:`DynamicOptimizer.get_value_function` returns the :class:`ValueFunction` of the node
nearest to a state; :meth:`ValueFunction.get_value` and :meth:`ValueFunction.get_slope`
evaluate it at a resource level (in the order of :attr:`ValueFunction.resource_names`):

.. code-block:: python

   vf = opt.get_value_function(0, {"D": 20.0})
   vf.resource_names         # ["I"]
   # expected objective of stages 1 .. T-1 with 25 units in stock
   vf.get_value([25.0])
   vf.get_slope([25.0])      # its derivative
