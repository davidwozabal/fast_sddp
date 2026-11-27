Modelling decision problems
===========================

.. currentmodule:: fast_sddp

A :class:`DecisionProblem` is a multistage linear program: decision variables are attached to
stages ``t = 0, 1, ..., T-1``, constraints are linear, and every coefficient may depend on random
data. The problem is written once for all stages, usually in a loop over ``t``.

.. code-block:: python

   from fast_sddp import *          # the complete modelling vocabulary

   model = DecisionProblem("hydro")
   model.maximize = False          # minimise costs (the default is to maximise rewards)

Stages and variables
--------------------

:meth:`DecisionProblem.add_variable` creates a variable of one stage:

.. code-block:: python

   level = model.add_variable(t, "level", ub=5200)         # 0 <= level <= 5200
   spill = model.add_variable(t, "spill")                  # 0 <= spill
   thermal = model.add_variable(t, "thermal", obj=40.0)    # cost 40 per unit
   price_hedge = model.add_variable(t, "hedge", free=True) # unbounded

* Bounds default to ``[0, inf)``; ``free=True`` gives ``(-inf, inf)``. Bounds may be numbers,
  random coefficients (``ub=rand("capacity")``) or the name of a random variable as a string
  (``ub="capacity"``).
* ``obj`` is the objective coefficient: a reward per unit for a maximisation problem, a cost per
  unit for a minimisation problem.
* Names must be unique within a stage. The same name at different stages is the normal way to
  write a quantity over time; solutions and simulations report values by name.
* Unnamed variables are called ``x_<k>`` and are not reported in solutions and simulations
  (``report=False``); auxiliary variables can stay unnamed.
* The number of stages of the problem is the latest stage of a variable plus one
  (:attr:`DecisionProblem.num_stages`).
* :meth:`DecisionProblem.add_variables` creates a :class:`DecisionVector` of several variables of
  one stage (from a list of names, or ``prefix="x", size=3`` for the names ``x_0``, ``x_1``,
  ``x_2``), with bounds and costs given per element or broadcast; ``vector.ub = [10, 20, 30]``
  sets them later, and ``vector.sum()`` and ``vector * coefficients`` build expressions.

Variables are continuous and the objective is linear: the stage problems are linear programs.

Expressions and constraints
---------------------------

Arithmetic on variables builds :class:`Expression` objects (linear forms). Comparing two
expressions, or an expression and a variable, creates a :class:`Constraint` and registers it in
the problem immediately; keeping the returned object is optional:

.. code-block:: python

   level == previous_level - release - spill + rand("inflow")   # equality
   release + thermal >= demand                                   # demand is a number
   sum(flows) <= capacity

Comparing a single variable with a number, a string or a :class:`RandomVariable` does not
create a constraint. It sets a bound and returns the variable, so that bounds can be chained:

.. list-table::
   :header-rows: 1

   * - Statement
     - Effect
   * - ``x <= 5``, ``x <= "D"``, ``x <= rand("D")``
     - upper bound
   * - ``x >= 1``, ``-rand("D") <= x``
     - lower bound
   * - ``x == 3``
     - fixes the variable (both bounds)
   * - ``0 <= x <= 5``
     - both bounds
   * - ``x <= y``, ``x <= y + 1``, ``2 * x <= 5``
     - a constraint (the right side contains a variable, or the left side is an expression)

:meth:`DecisionProblem.add_constraint` gives a constraint a name. Named constraints report their
dual values (marginal values of the right-hand side) in solutions and simulations:

.. code-block:: python

   model.add_constraint(release + thermal >= demand, "load")

:attr:`Constraint.sense` is ``"<="``, ``">="`` or ``"=="`` (assignable, also as ``"LEQ"``,
``"GEQ"``, ``"EQ"`` or ``"="``), and :attr:`Constraint.report` (like
:attr:`DecisionVariable.report`) decides whether solutions and simulations report the value.

Large models
------------

Expressions are convenient but cost a few microseconds of Python work per term. For large models
two bulk methods hand whole blocks to the compiled core in one call:

* :meth:`DecisionProblem.add_variables` adds many variables of a stage at once, with one name
  per variable (a list) or a prefix and a number (``prefix="x", size=1000`` gives ``x_0, x_1,
  ...``), and bounds and costs given as one value or one value per variable.
* :meth:`DecisionProblem.add_constraints` adds the rows ``A @ x (sense) rhs`` of a dense
  array or a scipy sparse matrix ``A``; the right-hand sides may be random.

.. code-block:: python

   import numpy as np
   gen = model.add_variables(t, ["hydro", "gas", "coal"], ub=[50.0, 30.0, 20.0], obj=[0.0, 40.0, 25.0])
   A = np.array([[1.0, 1.0, 1.0]])
   model.add_constraints(gen, A, ">=", [rand("demand")], names=["load"])

On the Brazilian case of the repository (120 stages, 15 960 variables and 1 080 rows) the bulk
version built the model in 0.11 s, the expression version in 0.26 s (medians of three builds on
a shared 4-vCPU cloud VM; ``cases/brazil/bench_channels.py``, channels ``model`` and
``model_bulk``).

The objective
-------------

The objective is either given per variable (``obj=...``) or as an expression:

.. code-block:: python

   model.obj = sum(p * s[t] - c * b[t] for t in range(1, T))
   model.obj += -c * I[0]

Assigning :attr:`DecisionProblem.obj` replaces all objective coefficients; ``+=`` adds terms. The
stage objective of stage ``t`` is the sum of the objective terms of the stage-``t`` variables, so
a term like ``-h * I[t-1]`` (a holding cost charged in month ``t`` on the stock of month
``t - 1``) counts towards the stage objective of stage ``t - 1``. Totals over all stages are not
affected.

The objective sense is :attr:`DecisionProblem.maximize` (default ``True``). Everything the
optimizer reports (bounds, objectives, value functions, duals, shadow prices) is in this sense:
rewards for a maximisation, costs for a minimisation.

Random coefficients
-------------------

Random data enter through :class:`RandomVariable` objects, created with ``rand(name)``. The name
is a state variable of the stochastic process (see :doc:`uncertainty`); at stage ``t``,
``rand("D")`` takes the stage-``t`` value of ``D``. A string in an expression is short for
``rand(string)``:

.. code-block:: python

   s[t] <= rand("D")                  # random bound
   model.obj += rand("price") * sell  # random objective coefficient
   2 * rand("D") * x + y >= 10        # random constraint coefficient
   level == previous + rand("inflow") # random right-hand side
   "price" * x                        # same as rand("price") * x

Random variables combine with numbers and each other:

* arithmetic ``+ - * /`` and powers with a numeric exponent (``rand("X") ** 2``);
* :func:`exp` (``exp(rand("log_price"))``) and ``rand.exp(r)``;
* ``rand.max(a, b)``, ``rand.min(a, b)`` (also ``a.max(b)``) and the indicator
  ``rand.ind(a, threshold=c)`` (also ``a.ind(threshold=c)``; 1 if ``a >= c``, otherwise 0, and
  ``c`` defaults to 0);
* ``avg(name, stages_ahead=k)`` (:class:`ExpectedValue`): the conditional expectation of
  ``name`` ``k`` stages ahead (default 1), given the current lattice node, for example a forward
  price ``avg("price", stages_ahead=3)``, printed ``avg(price,+3)``.

A random coefficient is evaluated once per lattice node (and per sampled state when the problem
is solved off the lattice); the stage LP itself stays linear in the decision variables.
:meth:`RandomVariable.get_value` evaluates a coefficient at a state for checking.

State variables and time coupling
---------------------------------

A constraint belongs to the latest stage of its variables. When it also contains variables of
earlier stages, those variables couple the stages: the value chosen at stage ``s`` is fixed when
the stage-``r`` problem is solved. Such variables are the **resources** (state variables) of the
problem:

.. code-block:: python

   previous = initial_level
   for t in range(T):
       level = model.add_variable(t, "level", ub=5200)
       release = model.add_variable(t, "release", ub=990)
       spill = model.add_variable(t, "spill")
       level == previous - release - spill + rand("inflow")
       previous = level

Here ``level(t=t)`` is a resource of stage ``t``: it appears in the balance of stage ``t + 1``.
A variable may also skip stages (a resource of stage ``s`` used in a constraint of stage
``s + 3`` is carried through the stages in between).
:meth:`DynamicOptimizer.resource_names` lists the resources leaving a stage; the value
functions are functions of them, and their marginal values are the *shadow prices* reported by
solutions and simulations.

Bounded resources keep the stage LPs bounded. In the first iterations, before the value
functions bound the future, an LP with an unbounded resource can be unbounded; the optimizer then
boxes such resources at ``+/-99999`` for that solve and logs a warning (``lp_options`` option
``artificial_bounds``). Give resources natural bounds where the model has them.

Inspecting a problem
--------------------

``print(model)`` shows the problem in an LP-like text format with variables written
``name(t=stage)`` and random coefficients written symbolically; :meth:`DecisionProblem.to_lp`
returns the same text (and writes it to a file when given a path), and with a process it
substitutes the values of one sample path:

.. code-block:: text

   Maximize
   obj: - x(t=0) + 3.0 sales(t=1)
   Subject To
   sales(t=1) - x(t=0) <= 0.0
   Bounds
   0.0 <= x(t=0) <= 100.0
   0.0 <= sales(t=1) <= rand(D)
   End

:attr:`DecisionProblem.variables`, :attr:`DecisionProblem.constraints`,
:meth:`DecisionProblem.get_variable` and :meth:`DecisionProblem.get_variables` give access to the
parts of a problem. Problems are saved and loaded as JSON (see :doc:`persistence`).
