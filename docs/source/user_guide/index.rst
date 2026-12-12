User guide
==========

A :tt:`fast_sddp` model has three parts:

1. a :class:`~fast_sddp.DecisionProblem`: decision variables per stage, linear constraints and a
   linear objective, whose coefficients may depend on named random data;
2. a stochastic process for the random data (:class:`~fast_sddp.AutoregressiveModel`,
   :class:`~fast_sddp.IndependentProcess`, ...), discretized into a
   :class:`~fast_sddp.Lattice`;
3. a :class:`~fast_sddp.DynamicOptimizer`, which trains value functions on the lattice and yields
   a :class:`~fast_sddp.Policy`.

The pages below describe each part, and how the benchmarks :class:`~fast_sddp.Averager`
(expected-value problem, lookahead policy) and :class:`~fast_sddp.Clairvoyant` (clairvoyant
bound) bracket the result.

.. toctree::
   :maxdepth: 2

   modeling
   uncertainty
   optimizer
   policies
   benchmarks
   persistence
