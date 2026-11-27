Examples
========

.. currentmodule:: fast_sddp

The :doc:`tutorials <tutorials/index>` work through complete studies as Jupyter notebooks, with
their outputs; the examples below point to the tutorial that covers the same ground.

Inventory (newsvendor)
----------------------

The :doc:`quickstart` solves a twelve-month inventory problem whose demand follows a geometric
random walk; the tutorial :doc:`tutorials/inventory_risk` solves an inventory problem with
stagewise independent lognormal demand, risk neutral and under nested CVaR, and checks the
policies against the closed-form solution. The tests in ``tests/python/`` contain
further small models, among them a gas storage problem with a two-factor price model
(``test_process_models.py``; the tutorial :doc:`tutorials/gas_storage` values a gas storage with
a seasonal price model and the benchmarks of :doc:`user_guide/benchmarks`).

The Brazilian hydro-thermal system
----------------------------------

``cases/brazil/`` contains a large application: the long-term operation planning of the
Brazilian interconnected power system as studied by Löhndorf and Shapiro, *Modeling
time-dependent randomness in stochastic dual dynamic programming*, European Journal of
Operational Research 273 (2019) 650-661, Section 5. The tutorial
:doc:`tutorials/hydro_from_data` goes through the same system step by step, with a shorter
horizon: the inflow data, the fitted inflow model, the lattice, training, water values and
out-of-sample tests on the model and on the historical record.

The model
   Four aggregated energy-equivalent reservoirs (south-east, south, north-east, north) and a
   transshipment node, 120 monthly stages starting in a January, minimisation of the expected
   discounted total cost of thermal generation, load shedding, interconnection flows and
   spillage. The cost of stage ``t`` is weighted by ``0.9906 ** t``, MSPPy's monthly discount
   factor (``case.DISCOUNT_FACTOR``). The stage problems carry the undiscounted costs; the
   factor is passed to the optimizer as ``discount_factor``. Each stage has 133 variables and 9
   constraints. The variables are the stored energy (the four resources), hydro generation and
   spillage of every region, the 95 thermal plants one by one (43, 17, 33 and 2 per region),
   each between its minimum (must-run) and its maximum generation, four deficit tiers per region
   and ten interconnections. The constraints are a water balance and a load balance per region
   and the balance of the transshipment node. All inflow enters the water balances as the random
   right-hand sides ``rand("inflow_SE")``, ...; the demand of stage ``t`` is row ``t % 12`` of
   ``demand.csv``.
   The data are the example data of MSPPy (Ding, Ahmed and Shapiro), copied unchanged;
   ``cases/brazil/data/README.md`` documents their provenance, licence and layout. The discount
   factor, the spillage cost 0.001 and the horizon of 120 months are constants of MSPPy's code,
   which the case takes over.

The inflow process
   A periodic autoregressive model of the logarithms of the four inflows with monthly
   parameters, fitted to the inflow record 1931-2013 by
   :meth:`AutoregressiveModel.fit_periodic <fast_sddp.AutoregressiveModel.fit_periodic>` when the
   case is built (``case.build_process``). The year 1983 is missing in three of the four series
   and is left out of the fit. ``fit_gpar.py`` validates the model against the record. MSPPy's
   own fitted model (``exp_mu.csv``, ``gamma.csv``, ``sigma_0.csv`` ... ``sigma_11.csv``) is
   used only by the TS variant (below); :doc:`tutorials/hydro_from_data` compares the two.

The optimisation
   A lattice with 100 nodes per stage built from the process, 1000 iterations with forward
   passes on the continuous process (``forward_on_process=True``), risk-neutral or with nested
   CVaR. The policy is evaluated on 2000 fresh paths of the process and on the 64 historical
   120-month inflow windows that start in a January and have no missing value, those starting
   in the years 1931 to 1973 and 1984 to 2004 (``Policy.simulate_paths``). The bound and the
   costs of the forward paths are discounted. The simulated stage costs are undiscounted, like
   every :attr:`Simulation.stage_objective <fast_sddp.Simulation.stage_objective>`; ``run.py``
   reports the total cost of every path both discounted (comparable with the bound) and
   undiscounted, and the operational statistics (the cost of months 13-24, deficits, storage)
   undiscounted.

The TS variant
   ``run.py --model ts`` solves the case as MSPPy's notebook ``TS.ipynb`` does: MSPPy's fitted
   inflow model enters the stage problems as four inflow states, whose recursion has a random
   coefficient on the incoming inflow, and the remaining noise is stagewise independent (an
   :class:`IndependentProcess <fast_sddp.IndependentProcess>` with one lognormal distribution per
   month). Its lattice has one transition row per stage, so the nodes of a stage share their
   cuts. The variant has not been run yet; ``cases/brazil/README.md``, section 7, describes it.

Running the case
~~~~~~~~~~~~~~~~

From the repository root, with the extension built (``python3 setup.py build_ext --inplace``):

.. code-block:: bash

   python3 cases/brazil/fit_gpar.py      # optional: validate the inflow model (out/gpar_*.png)
   PYTHONPATH=python python3 cases/brazil/run.py --nodes 100 --iterations 1000 --seed 1 --tag final_k100
   PYTHONPATH=python python3 cases/brazil/run.py --nodes 100 --iterations 1000 --seed 1 \
       --risk cvar --alpha 0.1 --lambda 0.05 --tag cvar005
   python3 cases/brazil/figures.py       # figures of the runs tagged final_k100, cvar005 and final_k10

``figures.py`` reads the runs tagged ``final_k100`` and ``cvar005`` and, if it exists, a run
with 10 nodes per stage tagged ``final_k10``; it skips missing runs. ``run.py`` writes the
per-iteration summary, the evaluation results, the lattice, the value function and the timings
to ``cases/brazil/out/py_<tag>_*``. Its main options: ``--nodes`` (nodes per stage),
``--iterations``, ``--seed``, ``--threads``, ``--risk expectation|cvar`` with ``--alpha`` and
``--lambda``, ``--sim-paths`` (evaluation paths), ``--discount`` (the monthly discount factor,
by default the case's 0.9906; ``--discount 1`` gives an undiscounted run), ``--cut-selection``,
``--max-archived-cuts``, ``--activity-window`` and ``--no-vf`` (skip the value-function export);
``run.py --help`` lists all of them. ``figures.py`` uses only runs with the current data files
and the case's discount factor.

The model can also be used interactively; ``case.py`` builds its parts:

.. code-block:: python

   import sys
   sys.path.insert(0, "cases/brazil")
   from case import (DISCOUNT_FACTOR, build_problem, build_process, build_lattice,
                     discounted_total, historical_paths)
   from fast_sddp import DynamicOptimizer

   problem = build_problem()                        # 120 stages, minimisation, undiscounted stage costs
   process = build_process()                        # periodic log-AR(1) of the four inflows
   lattice = build_lattice(process, nodes_per_stage=10)   # a small lattice for a quick run
   opt = DynamicOptimizer(problem, process, lattice=lattice, forward_on_process=True,
                          discount_factor=DISCOUNT_FACTOR,
                          min_iterations=100, max_iterations=100, seed=1)
   opt.solve()
   paths, years = historical_paths()                # (64, 120, 4) historical inflow windows
   sim = opt.policy.simulate_paths(paths)
   print(discounted_total(sim.stage_objective).mean())   # discounted, comparable with opt's bound
   print(sim.total_objective.mean())                     # undiscounted

Results
~~~~~~~

``cases/brazil/report.md`` cites the paper as the origin of the case. The paper reports, with
100 nodes per stage and 1000 iterations, a lower bound of about 2.95e8 and an upper bound of
about 3.50e8 (its Figure 6), without discounting. The case uses MSPPy's data and discounts with
MSPPy's factor, so its bounds and costs are not comparable with the paper's; the report compares
only scale-free quantities, such as relative gaps.

The benchmarks of :doc:`user_guide/benchmarks` on the same process take seconds; they get the
case's discount factor too:

.. code-block:: python

   from fast_sddp import Averager, Clairvoyant

   averager = Averager(problem, process, discount_factor=DISCOUNT_FACTOR)
   ev = discounted_total(averager.solve().stage_objective)[0]           # the expected-value problem
   clairvoyant = Clairvoyant(problem, process, discount_factor=DISCOUNT_FACTOR)
   ws = discounted_total(clairvoyant.simulate(200, seed=1).stage_objective)      # 200 paths
   mpc = discounted_total(averager.policy.simulate(20, seed=1).stage_objective)  # 20 paths

The stage objectives of these simulations are undiscounted as well; ``discounted_total`` weights
the cost of stage ``t`` by ``DISCOUNT_FACTOR ** t`` and sums, which makes the totals comparable
with the bound of a discounted training. The expected-value solution and the clairvoyant mean
are lower bounds on the optimal expected cost, the expected cost of the lookahead policy, which
plans with expected inflows, an upper bound. With the case's discount factor the expected-value
solution costs about 1.64e8 and the clairvoyant mean is about 2.22e8 (standard error about 0.07e8
on 200 paths); the lookahead policy costs about 3.1e8 on 20 paths (standard error 0.3e8), and
3.6e8 with ``update_expectations=False``. Without discounting (``discount_factor=1``, the default
of both classes) the same quantities are about 2.82e8, 3.65e8 (0.11e8), 4.7e8 (0.4e8) and 5.3e8.
An SDDP policy is compared with these benchmarks by simulating it on paths of the same process.
