Portfolio
=========

The portfolio case is one of the two large test problems of the paper
(Section 4.1): the portfolio selection problem of MSPPy's documentation
with an asset universe of 100 stocks. An investor rebalances a portfolio
over 13 weekly stages under proportional transaction costs and maximizes
the risk-adjusted terminal wealth. The returns follow a single-index model
whose market return is an autoregressive process with GARCH errors.

This page documents the case as the benchmarks ran it, with the model, the
return process, the lattice and the risk measure of the benchmark case
``benchmarks/cases/portfolio100_m20_i50.py``. The case shows random returns
in the constraint matrix, a resource state of 101 variables, a process
simulated outside :tt:`fast_sddp`, and a lattice that is the product of two
independent lattices.

The tutorial :doc:`../tutorials/portfolio` treats the same model in depth:
the origin of the data, why one lattice on all random variables fails,
MSPPy's own setting, the effect of the weight of the CVaR and the
out-of-sample analysis of the policies. It uses a lattice with 100 nodes
per stage. The portfolio case of the paper has 1,000.

Parameters
----------

The stages are :math:`t = 0, \ldots, T-1`. Stage 0 is today, the first
stage, whose data are known, and stage :math:`t \ge 1` ends week
:math:`t`.

.. list-table::
   :header-rows: 1
   :widths: 10 56 10 24

   * - Symbol
     - Meaning
     - Value
     - Name in the code
   * - :math:`T`
     - number of stages, today and twelve weeks
     - 13
     - ``T``
   * - :math:`N`
     - number of stocks
     - 100
     - ``len(tickers)``
   * - :math:`f`
     - proportional transaction cost of purchases and sales
     - 0.001
     - ``FEE``
   * - :math:`r_f`
     - risk-free return per week
     - 0.0005
     - ``RF``
   * - :math:`\bar c`
     - initial wealth, in the bank at stage 0
     - 100
     - ``CASH0``

The coefficients of the returns follow in `Random data`_, the lattice in
`Lattice`_.

Decision variables
------------------

For the stages :math:`t = 0, \ldots, T-2` and the stocks :math:`i = 1,
\ldots, N`, in money:

1. :math:`x_{i,t}`: the position in stock :math:`i` after trading
   (``x_<ticker>``, for example ``x_AAPL``).
2. :math:`b_{i,t}`: the purchases of stock :math:`i` (``buy_<ticker>``).
3. :math:`s_{i,t}`: the sales of stock :math:`i` (``sell_<ticker>``).
4. :math:`c_t`: the bank account after trading (``bank``).
5. :math:`W`: the terminal wealth at stage :math:`T-1` (``wealth``).

:meth:`~fast_sddp.DecisionProblem.add_variable` gives every variable the
lower bound
:paramref:`lb=0 <fast_sddp.DecisionProblem.add_variable.params.lb>` and
no upper bound: the investor neither sells short nor borrows.
A position is a value, not a number of shares, so it grows with the gross
return of its stock.

The positions :math:`x_{i,t}` and the bank account :math:`c_t` link stage
:math:`t` with stage :math:`t+1`. They are the resource state of
:math:`N + 1 = 101` variables, and the value functions of the optimizer
are functions of them. The stage problems of the stages 0 to :math:`T-2`
have :math:`3N + 1 = 301` variables and :math:`N + 1 = 101` constraints.

Random data
-----------

The random data of a stage :math:`t \ge 1` are the market return
:math:`r_{M,t}` of week :math:`t` and the idiosyncratic returns
:math:`\varepsilon_{i,t}` of the stocks. The gross return of stock
:math:`i` over week :math:`t` is

.. math::

   \begin{array}{ll}
     R_{i,t} = 1 + r_f + \beta_i\, (r_{M,t} - r_f) + \varepsilon_{i,t},
       & t = 1, \ldots, T-1, \\
     \varepsilon_{i,t} \sim N(\alpha_i,\, \sigma_i^2), &
   \end{array}

with idiosyncratic returns that are independent across the stocks, over
the stages and of the market. The market return is an AR(1) process with
GARCH(1,1) errors,

.. math::

   r_{M,t} = \mu + \phi\, r_{M,t-1} + \varepsilon_{M,t}, \qquad
   \varepsilon_{M,t} = \sigma_{M,t}\, e_t,

   \sigma^2_{M,t} = \omega + \theta_1\, \varepsilon^2_{M,t-1}
     + \theta_2\, \sigma^2_{M,t-1},

for :math:`t = 1, \ldots, T-1`, with independent :math:`e_t \sim N(0,
1)`. As in MSPPy's generator, every path starts at :math:`r_{M,0} =
-0.006`, :math:`\varepsilon_{M,0} = 0` and the unconditional variance
:math:`\sigma^2_{M,0} = \omega / (1 - \theta_1 - \theta_2)`.

The coefficients are those of MSPPy's portfolio example (Ding, Ahmed and
Shapiro 2019). Its data are copied unchanged into ``cases/portfolio/data/``
of the repository, with MSPPy's license and a README on their origin:

1. ``coefficients.csv`` holds :math:`\alpha_i`, :math:`\beta_i` and
   :math:`\sigma_i` (the columns ``alpha``, ``beta`` and ``epsilon``) of
   :math:`N = 100` US stocks, in the alphabetical order of their tickers
   from AAPL to XOM. Over the stocks, :math:`\alpha_i` ranges from
   :math:`-0.0082` to 0.0085 (median 0.0007), :math:`\beta_i` from 0.1758
   to 2.1428 (median 1.0303) and :math:`\sigma_i` from 0.0139 to 0.0529
   (median 0.0241).
2. ``parameters.csv`` holds the parameters of the market return. The
   table below rounds them to five significant digits.

.. list-table::
   :header-rows: 1
   :widths: 10 44 18 28

   * - Symbol
     - Meaning
     - Value
     - Name in the code
   * - :math:`\mu`
     - constant of the market return
     - 0.0034697
     - ``mu`` (row ``Const``)
   * - :math:`\phi`
     - weight of the market return of the previous week
     - :math:`-0.13922`
     - ``phi`` (row ``y[1]``)
   * - :math:`\omega`
     - constant of the variance
     - :math:`3.0398 \cdot 10^{-5}`
     - ``omega`` (row ``omega``)
   * - :math:`\theta_1`
     - weight of the squared shock of the previous week
     - 0.20005
     - ``theta_1`` (row ``alpha[1]``)
   * - :math:`\theta_2`
     - weight of the variance of the previous week
     - 0.69995
     - ``theta_2`` (row ``beta[1]``)
   * - :math:`r_{M,0}`
     - market return of stage 0
     - :math:`-0.006`
     - ``R_M0``

The unconditional variance is :math:`\omega / (1 - \theta_1 - \theta_2) =
3.040 \cdot 10^{-4}`, a standard deviation of 0.0174 per week. Since
:math:`\varepsilon_{M,0} = 0`, the variance of week 1 is
:math:`\sigma^2_{M,1} = \omega + \theta_2\, \sigma^2_{M,0}`, 0.80 times the
unconditional one.

The variance :math:`\sigma^2_{M,t+1} = \omega + \theta_1\,
\varepsilon^2_{M,t} + \theta_2\, \sigma^2_{M,t}` of week :math:`t+1` is
known at stage :math:`t`. With :math:`r_{M,t}`, it determines the
distribution of the next market return. The market state of stage
:math:`t` is therefore the pair :math:`(r_{M,t}, \sigma^2_{M,t+1})`, named
``r_M`` and ``s2``. With the idiosyncratic returns, named
``eps_<ticker>``, the state of the process has 102 variables.

:tt:`fast_sddp` has no GARCH process. The function ``simulate_market`` of the
script simulates the market state with numpy, as MSPPy's generator does,
and the lattice is built from these paths. The idiosyncratic returns need
no process: they are drawn directly as the nodes of a lattice.

Lattice
-------

In the experiment of :doc:`the tutorial <../tutorials/portfolio>`
(section 4), one lattice on all 102 variables keeps only about ten of the
100 nodes per stage it is asked for. The case therefore discretizes the
market state and the idiosyncratic returns separately and combines the two
lattices:

1. The market lattice: :meth:`~fast_sddp.Lattice.from_process` builds it
   from a :class:`~fast_sddp.TimeSeriesSample` of 200,020 paths of the
   market state (``simulate_market``, seed 1), with
   :paramref:`nodes_per_stage=MARKET_NODES
   <fast_sddp.Lattice.from_process.params.nodes_per_stage>`, :math:`K_M =
   20` nodes per stage. The sample hands out its paths in order: 20 for
   the initial nodes,
   :paramref:`placement_sample_size=100_000
   <fast_sddp.Lattice.from_process.params.placement_sample_size>` for the
   placement and :paramref:`transition_sample_size=100_000
   <fast_sddp.Lattice.from_process.params.transition_sample_size>` for the
   transitions, so every path is used once.
2. The nearest node of the market lattice is that of the smallest squared
   distance with the
   :paramref:`~fast_sddp.Lattice.from_process.params.distance_weights`
   :math:`1/v_r` and :math:`1/v_s`, where :math:`v_r` and :math:`v_s` are
   the variances of ``r_M`` and ``s2`` over the stages 1 to 12 of all
   paths. Both variables thus count alike.
   :paramref:`seed=1 <fast_sddp.Lattice.from_process.params.seed>` fixes
   the construction.
3. The idiosyncratic lattice: :meth:`~fast_sddp.Lattice.from_arrays` builds
   it from :math:`N_S = 50` nodes (``NOISE_NODES``) at each of the stages
   1 to 12. Every stage draws 25 vectors :math:`z` of 100 independent
   standard normals (numpy, seed 2) and takes them and their negatives as
   nodes, :math:`\varepsilon_i = \alpha_i \pm \sigma_i z_i`. The pairs give
   every stock its mean :math:`\alpha_i` exactly.
4. Every node of the idiosyncratic lattice follows every node of the
   previous stage with the probability :math:`1/N_S = 0.02`, so the
   lattice is stagewise independent. Stage 0 has one node,
   :math:`\varepsilon_i = \alpha_i`, which the model does not use.
5. The product: :meth:`~fast_sddp.Lattice.combine` pairs every market node
   with every idiosyncratic node. The lattice has :math:`K_M N_S = 1{,}000`
   nodes at each of the stages 1 to 12 and one node at stage 0,
   :math:`12{,}001` nodes in all. The values of a node are those of its
   two components side by side, and its probability and its transition
   probabilities are the products of theirs.

This is the lattice of the paper: the independent product of a lattice of
the market returns and their conditional variance with 20 nodes per stage
and a stagewise independent lattice of sampled idiosyncratic returns with
50 nodes per stage.

Formulation
-----------

The investor maximizes the nested risk measure of the terminal wealth
(see `Risk measures`_):

.. math::

   \begin{array}{lll}
     \underset{x, b, s, c, W}{\max} & \rho_1\Bigl[\, \rho_2\bigl[\, \cdots
       \rho_{T-1}[W] \cdots \bigr] \Bigr] & \\[1ex]
     \text{s.t.} & x_{i,0} = b_{i,0} - s_{i,0}, & i = 1, \ldots, N, \\
     & x_{i,t} = R_{i,t}\, x_{i,t-1} + b_{i,t} - s_{i,t},
       & i = 1, \ldots, N, \\
     & & t = 1, \ldots, T-2, \\
     & c_0 = \bar c - \sum_{i=1}^N \bigl( (1 + f)\, b_{i,0}
       - (1 - f)\, s_{i,0} \bigr), & \\
     & c_t = (1 + r_f)\, c_{t-1} & t = 1, \ldots, T-2, \\
     & \quad - \sum_{i=1}^N \bigl( (1 + f)\, b_{i,t}
       - (1 - f)\, s_{i,t} \bigr), & \\
     & W = \sum_{i=1}^N R_{i,T-1}\, x_{i,T-2} + (1 + r_f)\, c_{T-2}, & \\
     & x_{i,t},\, b_{i,t},\, s_{i,t} \ge 0, & i = 1, \ldots, N, \\
     & & t = 0, \ldots, T-2, \\
     & c_t \ge 0, & t = 0, \ldots, T-2, \\
     & W \ge 0, & \\
     & (x_t, b_t, s_t, c_t) \triangleleft \mathcal{F}_t,
       & t = 0, \ldots, T-2, \\
     & W \triangleleft \mathcal{F}_{T-1}. &
   \end{array}

Here :math:`x_t = (x_{1,t}, \ldots, x_{N,t})`, and :math:`b_t` and
:math:`s_t` likewise. The last two rows are nonanticipativity: the
decisions of stage :math:`t` depend only on :math:`\mathcal{F}_t`, the
information observed up to and including stage :math:`t`, here the market
states and the idiosyncratic returns of the stages 0 to :math:`t`. Stage 0
has no random data, so its decisions are numbers.

The constraints in words:

1. A position after trading at stage :math:`t \ge 1` is the position of
   stage :math:`t-1`, grown by the gross return of week :math:`t`, plus
   the purchases, minus the sales. At stage 0 the investor holds no stocks.
2. The bank account earns :math:`r_f` per week, pays :math:`1 + f` for
   every unit of money spent on stocks and receives :math:`1 - f` for every
   unit sold. At stage 0 it holds the initial wealth :math:`\bar c`.
3. The terminal wealth is the value of the positions after the last week
   plus the bank account.

Sales at stage 0 are part of MSPPy's model. They are zero in every optimal
solution, since buying and selling a stock at stage 0 costs the fee twice.

Risk measures
-------------

The benchmarks solve the case only with the nested risk measure
:math:`(1-\lambda)\,\Ed + \lambda\, \mathrm{CVaR}_\alpha` with
:math:`\alpha = 0.25` and :math:`\lambda = 0.2`
(:paramref:`risk_measure="nested_cvar"
<fast_sddp.DynamicOptimizer.params.risk_measure>`,
:paramref:`cvar_alpha=0.25 <fast_sddp.DynamicOptimizer.params.cvar_alpha>`,
:paramref:`cvar_lambda=0.2 <fast_sddp.DynamicOptimizer.params.cvar_lambda>`).

The paper leaves out the risk-neutral variant, which is trivial: the
risk-neutral investor holds only the stock with the highest expected
return (the tutorial, section 7). MSPPy's example uses :math:`\lambda =
0.5`, with which the investor keeps almost all wealth in the bank (the
tutorial, sections 6 and 7).

The objective of the formulation is the nested risk measure
:math:`\Pi_0 + \rho_1[\Pi_1 + \rho_2[\Pi_2 + \cdots + \rho_{T-1}[\Pi_{T-1}]
\cdots]]` of the profits :math:`\Pi_t` of the stages. Here they are 0 at
the stages 0 to :math:`T-2` and :math:`\Pi_{T-1} = W`. For a random profit
:math:`Z`, the risk measure of stage :math:`t` is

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
For a continuous distribution it is the mean of the worst 25 % of the
outcomes (:math:`\alpha = 0.25`). On the lattice, :math:`\rho_t` weights
the successors of a node of stage :math:`t-1` with their transition
probabilities.

The optimistic bound is an upper bound of the optimal value of the nested
risk measure on the lattice, not of the expected terminal wealth. The
convergence check is not available for a nested risk measure, so the
training runs a fixed number of iterations.

The script
----------

The script ``docs/source/examples/portfolio.py`` builds the market paths,
the lattice and the model of the benchmark case. It trains the policy for
50 iterations and evaluates it on new paths of the process.

.. literalinclude:: portfolio.py
   :language: python
   :start-at: import csv

Step by step:

1. ``DATA`` is the folder ``cases/portfolio/data/`` of the repository,
   which the script finds from its own location, or the folder that the
   environment variable ``FAST_SDDP_PORTFOLIO_DATA`` names. ``read_data``
   reads the two files with the module ``csv``.
2. ``simulate_market`` returns paths of the market state, an array of the
   shape (paths, stages, 2). ``market_lattice`` turns them into a
   :class:`~fast_sddp.TimeSeriesSample` and builds the market lattice,
   ``noise_lattice`` the idiosyncratic lattice and ``build_lattice`` their
   product (see `Lattice`_).
3. ``build_problem``: a :class:`~fast_sddp.DecisionProblem` maximizes by
   default (:attr:`~fast_sddp.DecisionProblem.maximize`). The gross return
   of stock :math:`i` is an expression of the node's market return and
   idiosyncratic return, written with :func:`~fast_sddp.rand`. It is the
   coefficient of the position of the previous stage in the constraint
   that :meth:`~fast_sddp.DecisionProblem.add_constraint` adds.
4. ``train``: the :class:`~fast_sddp.DynamicOptimizer` has
   :paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations` equal to
   :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations`, so it
   trains exactly 50 iterations. :paramref:`seed=1
   <fast_sddp.DynamicOptimizer.params.seed>` fixes the forward paths of
   the training, and :meth:`~fast_sddp.DynamicOptimizer.solve` trains and
   returns the status.
5. ``main``: :meth:`~fast_sddp.Policy.get_first_stage_solution` solves the
   problem of stage 0, and :attr:`~fast_sddp.Solution.decisions` gives the
   portfolio bought there.
6. ``new_paths`` simulates 2,000 new paths of the process: the market state
   with ``simulate_market`` (seed 3) and the idiosyncratic returns from
   :math:`N(\alpha_i, \sigma_i^2)` (seed 4).
   :meth:`~fast_sddp.Policy.simulate_paths` evaluates the policy on them.
   Each stage problem uses the gross returns of the path and the value
   function of the nearest node.
7. :attr:`~fast_sddp.Simulation.total_objective` holds the terminal wealth
   of every path.

Running the script
------------------

From the repository root, with :tt:`fast_sddp` installed:

.. code-block:: bash

   python3 -m pip install .
   python3 docs/source/examples/portfolio.py

The script reads the data from ``cases/portfolio/data/`` of the
repository. To run a copy of it elsewhere, set
``FAST_SDDP_PORTFOLIO_DATA`` to a folder with ``coefficients.csv`` and
``parameters.csv``. It takes about 40 seconds on an Apple M1, almost all
of them for the training, and needs about 1.1 GB of memory.

With ``MARKET_NODES = NOISE_NODES = 10`` instead, the script builds the
lattice with 100 nodes per stage of the tutorial and of the benchmark case
``benchmarks/cases/portfolio100.py``, bit for bit, and trains much faster.

Output
------

.. code-block:: text

   lattice: 13 stages, 102 state variables, 1000 nodes per stage after stage 0
   training: 50 iterations, ITERATION_LIMIT
   optimistic bound: 104.4669
   stage 0: bank 0.00, stocks above 0.01:
     NVDA   31.22
     UNH    30.45
     AMZN   16.51
     BA     11.55
     PYPL    6.69
     NFLX    3.48
   terminal wealth on 2,000 new paths of the process:
     mean 110.11 (standard error 0.18)
     mean of the lowest 25 %: 99.89
     bank only: 100.60

These numbers come from one build of :tt:`fast_sddp` on an Apple M1. Other
builds round differently in the last digits: another compiler, other
optimization flags, another profile of the profile-guided optimization or
another processor. Over 50 iterations these differences grow.

Two other builds on the same computer gave the optimistic bounds 104.4524
and 104.4754, with other positions at stage 0. Each build repeats its own
numbers exactly.

The standard error is the standard deviation of the 2,000 terminal
wealths divided by :math:`\sqrt{2{,}000} = 44.7`. The mean of the lowest
25 % is the mean of the 500 lowest terminal wealths.

1. The training stops with the status ``ITERATION_LIMIT`` after 50
   iterations. The optimistic bound 104.4669 is an upper bound of the
   optimal value of the nested risk measure of the terminal wealth on the
   lattice.
2. At stage 0, the policy invests the whole initial wealth in six stocks.
   The positions sum to :math:`99.90 = 100 / (1 + f)`, since the fee is
   paid from the bank account.
3. On the new paths, the terminal wealth has the mean 110.11. The mean of
   its lowest 25 %, 99.89, lies below the :math:`100\, (1 + r_f)^{12} =
   100.60` of the bank account alone.
4. These numbers describe the distribution of the terminal wealth. The
   value of the policy under the nested risk measure cannot be estimated
   by averaging over paths, so the bound has no simulated counterpart
   here.

In the benchmarks
-----------------

The benchmark case is ``benchmarks/cases/portfolio100_m20_i50.py``. It
takes ``build_problem(lib)``, the simulation of the market and
``variants()`` from ``benchmarks/cases/portfolio100.py``, the case with
:math:`10 \times 10 = 100` nodes per stage. Its ``build_lattice(fs)``, from
``benchmarks/cases/portfolio100_nodes.py``, builds the product with
:math:`K_M = 20` and :math:`N_S = 50`. Called with the module
``fast_sddp``, these functions contain the code of the script.

The function ``variants()`` defines one variant:

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Variant
     - Iterations
     - Options of :class:`~fast_sddp.DynamicOptimizer`
   * - ``cvar``
     - 300
     - :paramref:`risk_measure="nested_cvar"
       <fast_sddp.DynamicOptimizer.params.risk_measure>`,
       :paramref:`cvar_alpha=0.25
       <fast_sddp.DynamicOptimizer.params.cvar_alpha>`,
       :paramref:`cvar_lambda=0.2
       <fast_sddp.DynamicOptimizer.params.cvar_lambda>`

The harness in ``benchmarks/harness/`` runs it in two steps:

1. ``prepare.py`` builds the lattice with ``build_lattice`` and writes it
   with :meth:`~fast_sddp.Lattice.save`, together with 2,000 paths of the
   lattice (seed 7) for the evaluation of the policies.
2. ``run.py`` reads the lattice with :meth:`~fast_sddp.Lattice.load`,
   builds the problem with ``build_problem`` and trains with
   :paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations` and
   :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations` equal to
   the iterations,
   :paramref:`control_variate=False
   <fast_sddp.DynamicOptimizer.params.control_variate>`,
   :paramref:`log_interval=10
   <fast_sddp.DynamicOptimizer.params.log_interval>` and the options of
   the variant. Neither ``control_variate`` nor ``log_interval`` changes
   the training.

The paper's runs of this case replace the 300 iterations of the variant
(``benchmarks/reproduce/reproduce.sh``):

1. 100 iterations (``ITERS=100``) for the training times and the memory of
   Appendix A, with the seeds 1, 2 and 3 and with 1 and 4 threads, without
   an evaluation of the policy.
2. One hour of training (``TIME_LIMIT=3600``, a
   :paramref:`~fast_sddp.DynamicOptimizer.params.time_limit` without an
   iteration limit) with the seed 1 and four threads, for the bounds after
   the same wall time in Section 4.3. Its policy is evaluated on the 2,000
   lattice paths of ``prepare.py``.

The 300 iterations of ``variants()`` belong to the case with 100 nodes per
stage, the row "Portfolio, 100 nodes" of the table of Appendix A. SDDP.jl
and MSPPy train on the same lattice, with the gross returns evaluated at
every node.

The script repeats the training with the seed 1. With the build of the
benchmarks, its lattice is that of the benchmarks bit for bit, and the
optimistic bounds of its 50 iterations agree bit for bit with the first 50
of the stored run
``benchmarks/results_m1/portfolio100_m20_i50/cvar/fast_t4_fix100_s1.json``.
That run reaches the bound 104.2080 after 100 iterations, and the run of
one hour (``fast_t4_nodes_s1.json``) reaches 104.0286 after 1,061
iterations.

References
----------

1. L. Ding, S. Ahmed and A. Shapiro, "A Python package for multi-stage
   stochastic programming", Optimization Online, 2019. MSPPy:
   https://github.com/lingquant/msppy.
