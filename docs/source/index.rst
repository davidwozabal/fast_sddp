:tt:`fast_sddp`
===============

:tt:`fast_sddp` solves multi-stage stochastic linear programs with stochastic dual dynamic programming
(SDDP) on scenario lattices (also called Markov-chain SDDP). The random data of the problem follow a
Markov process, for example an autoregressive model of prices or inflows.

The process is discretized into a lattice, and SDDP computes one piecewise-linear value function per
lattice node (one per stage when the process is stagewise independent). The result is a policy that
can be evaluated at any state and simulated on the lattice, on the continuous process or on
historical data.

The paper `fast_sddp: A Fast and Reliable Open-Source SDDP Library for Markovian Stochastic
Programs <https://arxiv.org/abs/2612.08576>`_ describes the design of the library and compares it
with SDDP.jl, MSPPy and StOpt. "The paper" in this documentation refers to it.

The numerical core is written in C++ on the Clp dual simplex solver (linked statically) and runs
multi-threaded with results that do not depend on the number of threads. The Python package
provides the modeling layer:

.. code-block:: python

   from fast_sddp import (AutoregressiveModel, DecisionProblem,
                          DynamicOptimizer, NormalDist, rand)

   model = DecisionProblem()                 # maximization by default
   stock = model.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
   for t in range(1, 12):
       I = model.add_variable(t, "I", lb=0, ub=100)
       buy = model.add_variable(t, "b", lb=0, obj=-0.9)
       # at most the demand D
       sell = model.add_variable(t, "s", lb=0, obj=1.1, ub=rand("D"))
       # inventory balance couples the stages
       I == stock + buy - sell
       sell <= stock
       stock = I

   # demand: geometric random walk ln D_t = ln D_{t-1} + e_t,
   # e_t ~ N(-0.02, 0.2^2), D_0 = 20
   demand = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=1.0,
                                error=NormalDist(mean=-0.02, std=0.2), kind="log")
   opt = DynamicOptimizer(model, demand, nodes_per_stage=50, seed=1,
                          gap_tolerance=0.01)
   opt.solve()
   simulation = opt.policy.simulate(1000, process=demand, seed=2)   # out of sample

.. toctree::
   :maxdepth: 2
   :caption: Contents

   installation
   quickstart
   user_guide/index
   tutorials/index
   examples/index
   api

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
