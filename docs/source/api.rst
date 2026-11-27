API reference
=============

Everything below is available directly from the package (``from fast_sddp import ...`` or
``from fast_sddp import *``), except the plotting helpers in :mod:`fast_sddp.plotting`.

.. currentmodule:: fast_sddp

Modelling
---------

Decision problems, variables, expressions, constraints and random coefficients
(:mod:`fast_sddp.model`).

.. autosummary::
   :toctree: generated
   :nosignatures:

   DecisionProblem
   DecisionVariable
   DecisionVector
   Expression
   Constraint
   RandomVariable
   rand
   ExpectedValue
   avg
   exp

Probability distributions
-------------------------

(:mod:`fast_sddp.distribution`)

.. autosummary::
   :toctree: generated
   :nosignatures:

   ProbabilityDist
   NormalDist
   LognormalDist
   UniformDist
   ConstantDist
   EmpiricalDist
   StudentTDist
   GaussianCopula
   CombinedDist

Stochastic processes
--------------------

(:mod:`fast_sddp.process`)

.. autosummary::
   :toctree: generated
   :nosignatures:

   MarkovProcess
   AutoregressiveModel
   StateSpaceModel
   IndependentProcess
   CombinedProcess
   Seasonal
   TimeSeriesSample
   State
   FitReport

Scenario lattices
-----------------

(:mod:`fast_sddp.lattice`)

.. autosummary::
   :toctree: generated
   :nosignatures:

   Lattice
   Node

Optimization, policies and simulation
-------------------------------------

(:mod:`fast_sddp.optimizer`)

.. autosummary::
   :toctree: generated
   :nosignatures:

   DynamicOptimizer
   Policy
   Solution
   Simulation
   ValueFunction

Benchmarks
----------

The expected-value problem and the rolling-horizon lookahead policy (:class:`Averager`), and the
clairvoyant bound (:class:`Clairvoyant`) (:mod:`fast_sddp.optimizer`; user guide:
:doc:`user_guide/benchmarks`).

.. autosummary::
   :toctree: generated
   :nosignatures:

   Averager
   LookaheadPolicy
   Clairvoyant

Logging
-------

.. autosummary::
   :toctree: generated
   :nosignatures:

   set_log_level

Plotting helpers
----------------

.. automodule:: fast_sddp.plotting
   :members:

Module overviews
----------------

.. automodule:: fast_sddp
   :no-members:

.. automodule:: fast_sddp.model
   :no-members:

.. automodule:: fast_sddp.distribution
   :no-members:

.. automodule:: fast_sddp.process
   :no-members:

.. automodule:: fast_sddp.lattice
   :no-members:

.. automodule:: fast_sddp.optimizer
   :no-members:
