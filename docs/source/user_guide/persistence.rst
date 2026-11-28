Persistence
===========

.. currentmodule:: fast_sddp

Problems, samples, lattices and value functions can be written to files. JSON and CSV files are
meant for exchange with other tools and for inspection; binary files are compact, fast and exact.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Object
     - Write
     - Read
   * - decision problem
     - :meth:`DecisionProblem.save` (JSON), :meth:`DecisionProblem.to_dict`
     - :meth:`DecisionProblem.load`, :meth:`DecisionProblem.from_dict`
   * - sample paths
     - :meth:`TimeSeriesSample.to_csv`
     - :meth:`TimeSeriesSample.from_csv`
   * - lattice
     - :meth:`Lattice.save` (binary), :meth:`Lattice.to_json`, :meth:`Lattice.to_csv`
     - :meth:`Lattice.load`, :meth:`Lattice.from_json`, :meth:`Lattice.from_csv`
   * - value functions
     - :meth:`DynamicOptimizer.save_value_function` (binary),
       :meth:`DynamicOptimizer.export_value_function` (JSON text)
     - :meth:`DynamicOptimizer.load_value_function`,
       :meth:`DynamicOptimizer.import_value_function`

Decision problems
-----------------

.. code-block:: python

   path = problem.save("inventory")               # writes inventory.problem.json
   # .problem.json is appended if needed
   problem = DecisionProblem.load("inventory")

The file holds :meth:`DecisionProblem.to_dict`, format version ``"2.0"``: the variables (stage,
name, bounds, objective coefficients, the :paramref:`~fast_sddp.DecisionProblem.add_variable.params.report` flag), the constraints (terms, sense,
right-hand side, name, ``report``) and the objective sense; random coefficients are stored as
expression trees. Data of another format version are rejected with :class:`ValueError`.

Lattices
--------

.. code-block:: python

   lattice.save("case.lattice")                   # binary
   lattice = Lattice.load("case.lattice")         # identical bit for bit

   lattice.to_json("case")                        # case.lattice.json
   lattice = Lattice.from_json("case")
   # case_stages.csv, case_nodes.csv, case_transitions.csv
   lattice.to_csv("case")

The binary format stores the node values and probabilities as raw arrays and reproduces the
lattice exactly. JSON and CSV write decimal text, so the probabilities of a lattice read back
can differ in the last bits; a value function saved with one lattice then no longer matches the
other (see below). Keep a binary copy of every lattice that value functions are trained on.

The JSON file has one entry per node, keyed by the running node index (:attr:`Node.index`):
``{"stage": t, "state": {name: value}, "successors": {index: probability}}``.

Value functions
---------------

Binary files store the complete state of the cut pools: every active cut (and, with
:paramref:`include_archive=True
<fast_sddp.DynamicOptimizer.save_value_function.params.include_archive>`, the archived ones) with
exact coefficients, the trial points and, for ``"level1"``, the best cut at every stored point.

They also store the state of the stage LPs that decides which of several optimal solutions the
simplex method returns (the LP row of every cut and the basis of every node), so that a policy
loaded into a fresh optimizer makes exactly the same decisions as the saving optimizer, bit for bit,
for the same paths and number of threads:

.. code-block:: python

   lattice.save("case.lattice")
   opt.save_value_function("case.vf")

   # later, possibly in another process
   lattice = Lattice.load("case.lattice")
   # or (problem, process, lattice=lattice)
   opt = DynamicOptimizer(problem, lattice, seed=2)
   info = opt.load_value_function("case.vf")     # same bound as before
   opt.solve()                                    # continue training

A value-function file records the model (stage count, objective sense, resources per stage) and a
fingerprint of the lattice (node counts and a hash of node values and transition probabilities).

Loading it into an optimizer with another model or lattice raises :class:`RuntimeError`, as do files
of an unknown format version and truncated or corrupt files. The optimizer is unchanged in that
case. Writing goes through a temporary file ``<path>.part`` that is renamed when complete.

JSON export and import go through :meth:`DynamicOptimizer.export_value_function` and
:meth:`DynamicOptimizer.import_value_function`:

.. code-block:: python

   text = opt.export_value_function()             # JSON text
   other = DynamicOptimizer(problem, opt.lattice)
   # import (text or the parsed dict)
   other.import_value_function(text)

The JSON object maps every non-leaf node (running index) to its active cuts, oldest first, each as
``{"objval": value at the trial point, "decision": {resource: trial point}, "gradient": {resource:
slope}}`` in the problem's sense.

The additional key ``"trial_points"`` holds the trial-point tables and the trial point of every cut.
With it, an import restores the cut pools completely (the active cuts and the values at all stored
trial points equal the exported ones), and further training treats the imported cuts like its own.

JSON files without ``"trial_points"`` (for example written by other tools) are imported cut by cut.
Such cuts stay in the LPs for good.

For large problems the binary format is much smaller and faster: on a 120-stage case with 100
nodes per stage and about half a million cuts the binary file was 3.7 times smaller than the
JSON text and was written and read more than 100 times faster.
