The Brazilian hydro-thermal system
==================================

The largest test problem of the paper is the long-term operational planning of the Brazilian
interconnected power system of Shapiro et al. (2013), with the data of MSPPy (Ding, Ahmed and
Shapiro, 2019). Four aggregated reservoirs and 95 thermal plants cover the demand of four
regions over 120 monthly stages. The logarithms of the four correlated inflows follow a
periodic autoregressive process, as in Löhndorf and Shapiro (2019).

The paper solves four versions of the problem (section `The versions of the benchmarks`_):

1. Brazil 120: 120 stages and a lattice with 50 nodes per stage, risk neutral and with the
   nested risk measure.
2. Brazil 24: 24 stages and a lattice with 20 nodes per stage, risk neutral and with the nested
   risk measure.
3. Brazil 120 with 10 to 1,000 nodes per stage, risk neutral (appendix of the paper).
4. Brazil SA100: 120 stages on the Markov chain with 100 nodes per stage that MSPPy publishes,
   risk neutral.

The model is in ``cases/brazil/case.py`` of the repository, and the versions of the benchmarks
are in ``benchmarks/cases/``. The tutorial :doc:`../tutorials/hydro_from_data` works through the
same system step by step, from the inflow data to tests of the policy on the historical record.

Sets and data
-------------

The data are the example data of MSPPy, copied unchanged into ``cases/brazil/data/``. The
README of that folder gives their provenance, license and file layout. Energies are in MWm, the
average power in MW over a month, and costs are per MWm. The discount factor, the cost of
spillage and the horizon of 120 months are constants of MSPPy's code, which the case takes
over.

The problem has the following sets and indices:

1. the regions :math:`r \in \mathcal{R} = \{\mathrm{SE}, \mathrm{S}, \mathrm{NE},
   \mathrm{N}\}` (south-east, south, north-east and north), each with an aggregated reservoir,
   thermal plants and a demand,
2. the transshipment node IM (Imperatriz), which has no storage, generation or demand, and the
   five locations :math:`n, n' \in \mathcal{N} = \mathcal{R} \cup \{\mathrm{IM}\}` of the
   network,
3. the interconnections :math:`(n, n') \in \mathcal{A} \subset \mathcal{N} \times
   \mathcal{N}`, ten ordered pairs on which energy flows from :math:`n` to :math:`n'`,
4. the locations :math:`\mathcal{I}_n = \{n' \in \mathcal{N} : (n', n) \in \mathcal{A}\}` that
   deliver to location :math:`n`, and the locations :math:`\mathcal{O}_n = \{n' \in \mathcal{N}
   : (n, n') \in \mathcal{A}\}` that :math:`n` delivers to,
5. the thermal plants :math:`j \in \mathcal{J}_r` of region :math:`r`, numbered from 0 as in
   the data: 43 in SE, 17 in S, 33 in NE and 2 in N, 95 in all,
6. the deficit tiers :math:`k = 1, \ldots, 4`,
7. the stages :math:`t = 0, \ldots, T-1`, one per month. Stage :math:`t` falls in the calendar
   month :math:`m(t) = t \bmod 12`, where month 0 is January, so stage 0 is a January.

Some data come in one file per region, ``thermal_<i>.csv`` and ``hist_<i>.csv`` with
``i = 0, 1, 2, 3`` for SE, S, NE and N. The table lists the parameters with their names in the
code, where ``DATA`` is the dictionary of arrays that ``case.load_data`` reads from the files.

.. list-table:: Parameters
   :header-rows: 1
   :widths: 16 44 18 22

   * - Symbol
     - Meaning
     - Value
     - Name in the code
   * - :math:`T`
     - number of stages
     - 120 (Brazil 24: 24)
     - ``NUM_STAGES``, ``num_stages``
   * - :math:`\gamma`
     - monthly discount factor (MSPPy's)
     - 0.9906
     - ``DISCOUNT_FACTOR``
   * - :math:`\bar v_r`
     - storage capacity of region :math:`r` (MWm)
     - table of the regions
     - ``DATA["storage_ub"]``
   * - :math:`v_{r,-1}`
     - stored energy of region :math:`r` before stage 0 (MWm)
     - table of the regions
     - ``DATA["storage_initial"]``
   * - :math:`\bar h_r`
     - hydro generation capacity of region :math:`r` (MWm)
     - table of the regions
     - ``DATA["hydro_ub"]``
   * - :math:`\underline g_{rj}`, :math:`\bar g_{rj}`
     - minimal (must-run) and maximal generation of plant :math:`j` (MWm)
     - columns ``LB`` and ``UB`` of ``thermal_<i>.csv``
     - ``DATA["thermal"][i]``
   * - :math:`c_{rj}`
     - cost of plant :math:`j` per MWm
     - column ``OBJ`` of ``thermal_<i>.csv``
     - ``DATA["thermal"][i]``
   * - :math:`d_{rm}`
     - demand of region :math:`r` in month :math:`m` (MWm)
     - table of the demand
     - ``DATA["demand"]``
   * - :math:`\delta_k`
     - depth of deficit tier :math:`k`, a share of the demand
     - table of the deficit tiers
     - ``DATA["deficit_depth"]``
   * - :math:`c^{\mathrm{def}}_k`
     - cost of deficit tier :math:`k` per MWm
     - table of the deficit tiers
     - ``DATA["deficit_cost"]``
   * - :math:`\bar f_{nn'}`
     - capacity of interconnection :math:`(n, n')` (MWm)
     - table of the interconnections
     - ``DATA["arcs"]``
   * - :math:`c^{\mathrm{ex}}_{nn'}`
     - cost of the exchange on :math:`(n, n')` per MWm
     - table of the interconnections
     - ``DATA["arcs"]``
   * - :math:`c^{\mathrm{sp}}`
     - cost of spillage per MWm
     - 0.001
     - ``SPILL_COST``

The regions (``hydro.csv`` and ``thermal_<i>.csv``):

.. list-table:: The regions
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Quantity
     - SE
     - S
     - NE
     - N
   * - storage capacity :math:`\bar v_r`
     - 200,717.6
     - 19,617.2
     - 51,806.1
     - 12,744.9
   * - initial storage :math:`v_{r,-1}`
     - 59,419.3
     - 5,874.9
     - 12,859.2
     - 5,271.5
   * - hydro generation capacity :math:`\bar h_r`
     - 45,414.3
     - 13,081.5
     - 9,900.9
     - 7,629.9
   * - inflow of stage 0, :math:`\xi_{r0}`
     - 55,899.54
     - 7,237.84
     - 14,156.98
     - 10,551.62
   * - thermal plants :math:`|\mathcal{J}_r|`
     - 43
     - 17
     - 33
     - 2
   * - plants with a must-run level, :math:`\underline g_{rj} > 0`
     - 10
     - 10
     - 3
     - 0
   * - thermal capacity :math:`\sum_{j} \bar g_{rj}`
     - 13,774
     - 3,630
     - 4,098
     - 332
   * - must-run generation :math:`\sum_{j} \underline g_{rj}`
     - 2,739.64
     - 886.24
     - 572.5
     - 0
   * - lowest and highest thermal cost :math:`c_{rj}`
     - 0.01, 1,047.38
     - 50.47, 780.00
     - 70.16, 834.35
     - 329.56, 329.56

The demand :math:`d_{rm}` (``demand.csv``) is the same every year:

.. list-table:: The demand in MWm
   :header-rows: 1
   :widths: 20 20 20 20 20

   * - Month :math:`m`
     - SE
     - S
     - NE
     - N
   * - 0 (January)
     - 45,515
     - 11,692
     - 10,811
     - 6,507
   * - 1 (February)
     - 46,611
     - 11,933
     - 10,683
     - 6,564
   * - 2 (March)
     - 47,134
     - 12,005
     - 10,727
     - 6,506
   * - 3 (April)
     - 46,429
     - 11,478
     - 10,589
     - 6,556
   * - 4 (May)
     - 45,622
     - 11,145
     - 10,389
     - 6,645
   * - 5 (June)
     - 45,366
     - 11,146
     - 10,129
     - 6,669
   * - 6 (July)
     - 45,477
     - 11,055
     - 10,157
     - 6,627
   * - 7 (August)
     - 46,149
     - 11,051
     - 10,372
     - 6,772
   * - 8 (September)
     - 46,336
     - 10,917
     - 10,675
     - 6,843
   * - 9 (October)
     - 46,551
     - 11,015
     - 10,934
     - 6,815
   * - 10 (November)
     - 46,035
     - 11,156
     - 11,004
     - 6,871
   * - 11 (December)
     - 45,234
     - 11,297
     - 10,914
     - 6,701

Unmet demand is a deficit in four tiers (``deficit.csv``). Tier :math:`k` covers up to the
share :math:`\delta_k` of the month's demand, and the four shares add up to the whole demand:

.. list-table:: The deficit tiers
   :header-rows: 1
   :widths: 15 25 30 30

   * - Tier :math:`k`
     - Depth :math:`\delta_k`
     - Part of the demand
     - Cost :math:`c^{\mathrm{def}}_k` per MWm
   * - 1
     - 0.05
     - 0 to 5 %
     - 1,142.80
   * - 2
     - 0.05
     - 5 to 10 %
     - 2,465.40
   * - 3
     - 0.10
     - 10 to 20 %
     - 5,152.46
   * - 4
     - 0.80
     - 20 to 100 %
     - 5,845.54

The interconnections are the ten ordered pairs with a positive capacity in ``exchange.csv``,
with the costs of ``exchange_cost.csv``. The capacity 99,999 of N to IM is MSPPy's "no limit",
which the case keeps as the capacity.

.. list-table:: The interconnections
   :header-rows: 1
   :widths: 25 25 25 25

   * - From :math:`n`
     - To :math:`n'`
     - Capacity :math:`\bar f_{nn'}`
     - Cost :math:`c^{\mathrm{ex}}_{nn'}`
   * - SE
     - S
     - 7,379
     - 0.001
   * - SE
     - NE
     - 1,000
     - 0.001
   * - SE
     - IM
     - 4,000
     - 0.0005
   * - S
     - SE
     - 5,625
     - 0.001
   * - NE
     - SE
     - 600
     - 0.001
   * - NE
     - IM
     - 2,236
     - 0.0005
   * - N
     - IM
     - 99,999
     - 0.0005
   * - IM
     - SE
     - 3,154
     - 0.0005
   * - IM
     - NE
     - 3,951
     - 0.0005
   * - IM
     - N
     - 3,053
     - 0.0005

Decision variables and costs
----------------------------

Every stage has the same 133 decision variables. Their bounds and costs per MWm are:

.. list-table:: The decision variables of stage :math:`t`
   :header-rows: 1
   :widths: 10 32 20 10 18 10

   * - Symbol
     - Meaning (MWm)
     - Bounds
     - Cost
     - Name in the code
     - Number
   * - :math:`v_{rt}`
     - stored energy of region :math:`r` at the end of stage :math:`t`
     - :math:`[0, \bar v_r]`
     - 0
     - ``v_<r>``
     - 4
   * - :math:`h_{rt}`
     - hydro generation
     - :math:`[0, \bar h_r]`
     - 0
     - ``gh_<r>``
     - 4
   * - :math:`s_{rt}`
     - spillage
     - :math:`[0, \infty)`
     - :math:`c^{\mathrm{sp}}`
     - ``sp_<r>``
     - 4
   * - :math:`g_{rjt}`
     - generation of thermal plant :math:`j`
     - :math:`[\underline g_{rj}, \bar g_{rj}]`
     - :math:`c_{rj}`
     - ``gt_<r>_<j>``
     - 95
   * - :math:`u_{rkt}`
     - deficit of tier :math:`k`
     - :math:`[0, \delta_k\, d_{r,m(t)}]`
     - :math:`c^{\mathrm{def}}_k`
     - ``df_<r>_<k>``
     - 16
   * - :math:`f_{nn't}`
     - exchange from :math:`n` to :math:`n'`
     - :math:`[0, \bar f_{nn'}]`
     - :math:`c^{\mathrm{ex}}_{nn'}`
     - ``f_<n>_<n'>``
     - 10

The vector :math:`x_t = (v_t, h_t, s_t, g_t, u_t, f_t) \in \Rd^{133}` collects the decisions of
stage :math:`t`, where :math:`v_t = (v_{rt})_{r \in \mathcal{R}}` and the other parts are
formed alike. The stored energy :math:`v_t` is the resource state, which links stage :math:`t`
to stage :math:`t+1`. The cost of stage :math:`t` is

.. math::

   C_t = {} & \sum_{r \in \mathcal{R}} \Bigl(
     \sum_{j \in \mathcal{J}_r} c_{rj}\, g_{rjt}
     + \sum_{k=1}^{4} c^{\mathrm{def}}_k\, u_{rkt}
     + c^{\mathrm{sp}}\, s_{rt} \Bigr) \\
     & + \sum_{(n, n') \in \mathcal{A}} c^{\mathrm{ex}}_{nn'}\, f_{nn't}.

The random data are the inflows :math:`\xi_{rt}` (MWm), the natural energy inflow of region
:math:`r` in stage :math:`t`, with :math:`\xi_t = (\xi_{rt})_{r \in \mathcal{R}}`. The inflow of
stage 0 is fixed (table of the regions), and all inflow enters the reservoir. In the code the
inflow of SE is the random coefficient :func:`rand("inflow_SE") <fast_sddp.rand>`, the state
variable of the inflow process with that name, and likewise for the other regions.

The multi-stage problem
-----------------------

The problem minimizes the expected discounted cost over the :math:`T` stages:

.. math::
   :label: brazil-multistage

   \begin{array}{lll}
     \underset{v, h, s, g, u, f}{\min}
       & \Ed\Bigl[\, \sum_{t=0}^{T-1} \gamma^t\, C_t \Bigr] & \\[1ex]
     \text{s.t.} & v_{rt} + h_{rt} + s_{rt} = v_{r,t-1} + \xi_{rt},
       & r \in \mathcal{R}, \\
     & h_{rt} + \sum_{j \in \mathcal{J}_r} g_{rjt}
       + \sum_{k=1}^{4} u_{rkt} & \\
     & \quad + \sum_{n \in \mathcal{I}_r} f_{nrt}
       - \sum_{n \in \mathcal{O}_r} f_{rnt} = d_{r,m(t)},
       & r \in \mathcal{R}, \\
     & \sum_{n \in \mathcal{I}_{\mathrm{IM}}} f_{n,\mathrm{IM},t}
       - \sum_{n \in \mathcal{O}_{\mathrm{IM}}} f_{\mathrm{IM},n,t} = 0,
       & \\
     & 0 \le v_{rt} \le \bar v_r, \quad 0 \le h_{rt} \le \bar h_r,
       \quad s_{rt} \ge 0, & r \in \mathcal{R}, \\
     & \underline g_{rj} \le g_{rjt} \le \bar g_{rj},
       & r \in \mathcal{R},\ j \in \mathcal{J}_r, \\
     & 0 \le u_{rkt} \le \delta_k\, d_{r,m(t)},
       & r \in \mathcal{R},\ k = 1, \ldots, 4, \\
     & 0 \le f_{nn't} \le \bar f_{nn'},
       & (n, n') \in \mathcal{A}, \\
     & x_t \triangleleft \mathcal{F}_t, & t = 0, \ldots, T-1.
   \end{array}

Every row holds for all stages :math:`t = 0, \ldots, T-1`. The rows are, in this order:

1. the water balance: the stored energy at the end of a stage is the stored energy before it
   plus the inflow, less hydro generation and spillage,
2. the load balance (two rows): hydro and thermal generation, deficit and the net import from
   the interconnections cover the demand,
3. the balance of the transshipment node IM, which passes energy on and keeps none,
4. the bounds of the variables,
5. nonanticipativity.

The last row requires that the decisions :math:`x_t` of stage :math:`t` depend only on the
information :math:`\mathcal{F}_t`, the inflows :math:`\xi_0, \ldots, \xi_t` observed up to and
including stage :math:`t`, and not on later inflows. In stage 0 the inflow :math:`\xi_0` is
known and the stored energy :math:`v_{r,-1}` is the initial storage, so the first decisions are
deterministic.

**Discounting.** The cost of stage :math:`t` has the weight :math:`\gamma^t`, which is 0.893 at
stage 12, 0.567 at stage 60 and 0.325 at stage 119. The 120 weights add up to
:math:`(1 - \gamma^{120}) / (1 - \gamma) = 72.13`.

The stage problems of the code carry the undiscounted costs :math:`C_t`, and the discount factor is
an option of the optimizer,
:paramref:`discount_factor=DISCOUNT_FACTOR <fast_sddp.DynamicOptimizer.params.discount_factor>`. The
optimistic bound and the costs of the forward paths are discounted.

The library reports simulated stage costs undiscounted
(:attr:`~fast_sddp.Simulation.stage_objective`). The function ``case.discounted_total`` weights
them with :math:`\gamma^t` and adds them up, which makes them comparable with the optimistic
bound.

**Nested risk measure.** The risk-averse variants replace the expected discounted cost in
:eq:`brazil-multistage` by the nested objective

.. math::
   :label: brazil-nested

   C_0 + \gamma\, \rho_1\Bigl[\, C_1 + \gamma\, \rho_2\bigl[\, C_2 + \cdots
     + \gamma\, \rho_{T-1}[\, C_{T-1}\,] \cdots \bigr] \Bigr],

where :math:`\rho_t` is the risk measure :math:`(1-\lambda)\,\Ed + \lambda\,
\mathrm{CVaR}_\alpha` of the paper, applied to a cost :math:`Z` given the information
:math:`\mathcal{F}_{t-1}` of the stage before:

.. math::

   \rho_t[Z] = (1-\lambda)\, \Ed[Z \mid \mathcal{F}_{t-1}]
     + \lambda\, \mathrm{CVaR}_\alpha[Z \mid \mathcal{F}_{t-1}].

The conditional value-at-risk :math:`\mathrm{CVaR}_\alpha` of a cost :math:`Z` is the mean of
its highest outcomes of probability :math:`\alpha`, the upper tail of the costs. It equals
:math:`\min_{\eta \in \Rd} \{ \eta + \Ed[(Z - \eta)^+] / \alpha \}`, where :math:`(y)^+ =
\max(y, 0)`. The benchmarks use :math:`\alpha = 0.1` and :math:`\lambda = 0.25`, and
:math:`\lambda = 0` gives the risk-neutral problem :eq:`brazil-multistage`.

The stage problems
------------------

:tt:`fast_sddp` solves :eq:`brazil-multistage`, or its variant with :eq:`brazil-nested`, for inflows
that follow a lattice, a Markov chain with :math:`K_t` nodes in stage :math:`t`
(:math:`K_0 = 1`). Node :math:`i` of stage :math:`t` has the
inflow vector :math:`\xi_{t,i} \in \Rd^4`, and :math:`p_{t+1,ii'}` is the probability that node
:math:`i' = 1, \ldots, K_{t+1}` of stage :math:`t+1` follows it.

The value function :math:`V_{t,i}(v_{t-1})` is the optimal value of the problem from stage
:math:`t` on, discounted to stage :math:`t`, at node :math:`i` with the stored energy
:math:`v_{t-1}`. It solves the stage problem

.. math::
   :label: brazil-stage

   V_{t,i}(v_{t-1}) = \left\{ \begin{array}{ll}
     \underset{x_t}{\min} & C_t + \gamma\, \mathcal{Q}_{t,i}(v_t) \\[1ex]
     \text{s.t.} & x_t \in \mathcal{X}_t(v_{t-1}, \xi_{t,i}),
   \end{array} \right.

for :math:`t = 0, \ldots, T-1` and :math:`i = 1, \ldots, K_t`. The feasible set
:math:`\mathcal{X}_t(v_{t-1}, \xi_t)` holds the :math:`x_t \in \Rd^{133}` that satisfy the rows
of :eq:`brazil-multistage` for stage :math:`t`. These rows are the 9 constraints of the stage,
four water balances, four load balances and the balance at IM, and the bounds of its 133
variables.

The cost-to-go :math:`\mathcal{Q}_{t,i}` is zero in the last stage, :math:`t = T-1`. Before it,
the risk-neutral variant takes the expectation over the successors,

.. math::

   \mathcal{Q}_{t,i}(v_t) = \sum_{i'=1}^{K_{t+1}} p_{t+1,ii'}\, V_{t+1,i'}(v_t),

and the variant with the nested risk measure :eq:`brazil-nested`

.. math::

   \mathcal{Q}_{t,i}(v_t) = {} & (1-\lambda)
     \sum_{i'=1}^{K_{t+1}} p_{t+1,ii'}\, V_{t+1,i'}(v_t) \\
     & + \lambda \min_{\eta \in \Rd} \Bigl\{ \eta + \frac{1}{\alpha}
     \sum_{i'=1}^{K_{t+1}} p_{t+1,ii'}
     \bigl( V_{t+1,i'}(v_t) - \eta \bigr)^+ \Bigr\}.

The optimal value of the problem on the lattice is :math:`V_{0,1}(v_{-1})`.
:class:`~fast_sddp.DynamicOptimizer` approximates every :math:`\mathcal{Q}_{t,i}` from below by
cuts. The optimal value of the stage-0 problem under the cuts is the optimistic bound, here a
lower bound of :math:`V_{0,1}(v_{-1})`, since the problem is a minimization. In the
risk-neutral variant, the mean discounted cost of the policy on simulated paths is the
pessimistic bound.

Every stage problem is feasible for every stored energy :math:`v_{t-1} \ge 0` and inflow
:math:`\xi_t \ge 0`. The spillage is unbounded, the deficit tiers cover the whole demand
(:math:`\delta_1 + \cdots + \delta_4 = 1`), and the must-run generation of every region is
below its lowest monthly demand. Over the 120 stages, the problem has 15,960 variables and 1,080
constraints.

The inflow process
------------------

The logarithms of the inflows follow the periodic autoregressive model of Löhndorf and Shapiro
(2019):

.. math::
   :label: brazil-inflow

   \ln \xi_t = a_{m(t)} + A_{m(t)} \ln \xi_{t-1} + \varepsilon_t, \quad
   \varepsilon_t \sim N(0, \Sigma_{m(t)}), \quad t = 1, \ldots, T-1.

The logarithm is taken componentwise, and the errors :math:`\varepsilon_1, \ldots,
\varepsilon_{T-1}` are independent. Every calendar month :math:`m = 0, \ldots, 11` has its own
parameters, which produce the inflow of month :math:`m` from that of the month before:

1. the intercept :math:`a_m \in \Rd^4`,
2. the diagonal matrix :math:`A_m \in \Rd^{4 \times 4}` of the lag coefficients, so the inflow
   of a region depends on its own inflow of the month before,
3. the covariance matrix :math:`\Sigma_m \in \Rd^{4 \times 4}` of the errors, which correlates
   the inflows of the four regions within a month.

The inflow :math:`\xi_0` of stage 0 is fixed at the January means of the record without the
year 1983 (``hydro.csv``, table of the regions).

``case.build_process`` fits the model with :meth:`~fast_sddp.AutoregressiveModel.fit_periodic`
(:paramref:`period=12 <fast_sddp.AutoregressiveModel.fit_periodic.params.period>`,
:paramref:`kind="log" <fast_sddp.AutoregressiveModel.fit_periodic.params.kind>`,
:paramref:`cross_lags=False <fast_sddp.AutoregressiveModel.fit_periodic.params.cross_lags>`).
The fit has four steps:

1. The record is the monthly inflow of the four regions in the 83 years from 1931 to 2013
   (``hist_0.csv`` to ``hist_3.csv``), concatenated in time. The year 1983 is missing in S, NE
   and N.
2. For every month :math:`m`, ordinary least squares regresses the logarithm of the inflow of
   month :math:`m` of each region on a constant and the logarithm of its inflow of the month
   before, January on the December of the year before. The four regressions give
   :math:`a_m` and the diagonal of :math:`A_m`.
3. :math:`\Sigma_m` is the sample covariance of the residuals of month :math:`m` across the four
   regions, with the divisor :math:`n_m - 1`, where :math:`n_m` is the number of pairs of month
   :math:`m`.
4. A pair of consecutive months enters the regressions only if all four inflows are observed in
   both months. The 13 pairs from December 1982 to January 1984 drop out, so January has
   :math:`n_0 = 80` pairs and every other month 82, which are 982 of the 995 pairs of the
   record.

The fitted lag coefficients lie between 0.45 and 1.03. The pooled coefficients of determination
of the one-step forecasts are 0.806 for the logarithms and 0.786 for the inflows
(:attr:`~fast_sddp.FitReport.r2_log`, :attr:`~fast_sddp.FitReport.r2_level`). Section 2 of the
tutorial :doc:`../tutorials/hydro_from_data` shows the fitted parameters month by month and
checks simulated inflows against the record, as does the script ``cases/brazil/fit_gpar.py``.

MSPPy's own fitted inflow model (``exp_mu.csv``, ``gamma.csv``, ``sigma_0.csv`` to
``sigma_11.csv``) is used only by the TS variant of the case (``cases/brazil/README.md``,
section 7) and in the comparison of the tutorial.

The lattice
-----------

``case.build_lattice`` discretizes the process into a lattice with
:meth:`~fast_sddp.Lattice.from_process`, with :math:`K` nodes per stage
(:paramref:`~fast_sddp.Lattice.from_process.params.nodes_per_stage`), :math:`N` paths
in each of the two sampling phases
(:paramref:`~fast_sddp.Lattice.from_process.params.placement_sample_size` and
:paramref:`~fast_sddp.Lattice.from_process.params.transition_sample_size`), the squared
Euclidean distance (:paramref:`distance_measure="squared"
<fast_sddp.Lattice.from_process.params.distance_measure>`) and a
:paramref:`~fast_sddp.Lattice.from_process.params.seed`. The construction has four steps:

1. Stage 0 has one node, at the fixed inflow :math:`\xi_0`. Every later stage starts with
   :math:`K` nodes at the inflows of sampled paths.
2. Placement: for each of :math:`N` sampled paths of the process and each stage, the node
   nearest to the sampled inflow vector moves towards it (streaming k-means). The distance is the
   squared Euclidean distance of the inflows in MWm, with the same weight for the four regions.
3. Transitions: :math:`N` further paths are mapped to their nearest nodes at every stage. The
   probability :math:`p_{t+1,ii'}` is the share of the paths at node :math:`i` of stage
   :math:`t` that are at node :math:`i'` in stage :math:`t+1`.
4. Nodes that cannot be reached or have no successor are dropped.

The lattice depends on the seed but not on the number of threads. ``case.build_lattice`` has
the defaults :math:`K = 100` and :math:`N = 100{,}000`, the settings of Löhndorf and Shapiro
(2019). The benchmarks use :math:`N = 30{,}000` and seed 1.

The versions of the benchmarks
------------------------------

The modules ``brazil_small.py``, ``brazil50.py`` and ``brazil_sa100.py`` in
``benchmarks/cases/`` define the versions of the benchmarks: the problem, the lattice and the
variants. The function ``with_nodes`` of ``brazil50.py`` makes the versions of Brazil 120 with
other numbers of nodes per stage. The harness in ``benchmarks/harness/`` builds and solves them
(``benchmarks/README.md``).

All versions solve the problem of ``case.build_problem`` with :math:`T` stages and differ only
in the lattice:

.. list-table:: The versions
   :header-rows: 1
   :widths: 20 24 8 12 12 24

   * - Version
     - Case
     - :math:`T`
     - :math:`K`
     - Nodes
     - Variants (iterations)
   * - Brazil 24
     - ``brazil_small``
     - 24
     - 20
     - 461
     - ``neutral`` (600), ``cvar`` (600)
   * - Brazil 120
     - ``brazil50``
     - 120
     - 50
     - 5,951
     - ``neutral`` (300), ``cvar`` (200)
   * - Brazil 120 with :math:`K` nodes
     - ``brazil50_k<K>``, ``brazil_k1000``
     - 120
     - 10 to 1,000
     - 1,191 to 118,973
     - as Brazil 120
   * - Brazil SA100
     - ``brazil_sa100``
     - 120
     - 100
     - 11,901
     - ``neutral`` (100)

**The lattices of Brazil 24 and Brazil 120.** ``case.build_lattice`` builds them from the
fitted process of ``case.build_process`` with :math:`T` stages, :math:`K` nodes per stage,
:math:`N = 30{,}000` paths per phase and seed 1. A lattice has :math:`1 + (T-1) K` nodes,
except where step 4 of the construction drops nodes.

The harness names the version of Brazil 120 with :math:`K` nodes per stage ``brazil50_k<K>`` or
``brazil_k<K>`` (``harness/common.py``, ``load_case``), and the runs of the paper with 1,000
nodes per stage use ``brazil_k1000``:

.. list-table:: Brazil 120 with :math:`K` nodes per stage
   :header-rows: 1
   :widths: 20 40 40

   * - :math:`K`
     - Case
     - Nodes
   * - 10
     - ``brazil50_k10``
     - 1,191
   * - 20
     - ``brazil50_k20``
     - 2,381
   * - 50
     - ``brazil50`` (Brazil 120)
     - 5,951
   * - 100
     - ``brazil50_k100``
     - 11,901
   * - 200
     - ``brazil50_k200``
     - 23,800
   * - 500
     - ``brazil50_k500``
     - 59,499
   * - 1,000
     - ``brazil_k1000``
     - 118,973

With 200, 500 and 1,000 nodes per stage, step 4 drops 1, 2 and 28 nodes.

**The lattice of Brazil SA100.** Its nodes and transition probabilities are MSPPy's Markov chain
SA100, which MSPPy fitted by stochastic approximation. ``harness/fetch_sa100.sh`` fetches its
240 files from MSPPy's repository (commit ``bdb10ef7``, folder
``doc/source/examples/hydro_thermal/data/SA100``) into ``benchmarks/data/msppy_sa100/``.
:meth:`~fast_sddp.Lattice.from_arrays` makes the lattice:

1. the nodes of stage :math:`t` (:paramref:`~fast_sddp.Lattice.from_arrays.params.values`) are
   the rows of ``Markov_states_<t>.csv``, the inflows of SE, S, NE and N. Stage 0 has one node,
   the inflow of stage 0 of the table of the regions, and every later stage has 100,
2. the transition probabilities from stage :math:`t` to stage :math:`t+1`
   (:paramref:`~fast_sddp.Lattice.from_arrays.params.transitions`) are the rows of
   ``transition_matrix_<t+1>.csv``.

The inflows of Brazil SA100 are therefore those of MSPPy's chain, not those of the process
:eq:`brazil-inflow`.

**The options of the variants.** The harness (``harness/run.py``) trains every version as
follows:

1. Every variant discounts with :paramref:`discount_factor=0.9906
   <fast_sddp.DynamicOptimizer.params.discount_factor>`.
2. The variants ``cvar`` add the nested risk measure with :paramref:`risk_measure="nested_cvar"
   <fast_sddp.DynamicOptimizer.params.risk_measure>`, :paramref:`cvar_alpha=0.1
   <fast_sddp.DynamicOptimizer.params.cvar_alpha>` and :paramref:`cvar_lambda=0.25
   <fast_sddp.DynamicOptimizer.params.cvar_lambda>`.
3. The training runs exactly the iterations of the table, with
   :paramref:`~fast_sddp.DynamicOptimizer.params.min_iterations` and
   :paramref:`~fast_sddp.DynamicOptimizer.params.max_iterations` both set to them (the
   environment variable ``ITERS`` overrides them).
4. The forward paths are sampled on the lattice, which the harness passes as the process. The
   harness also sets the :paramref:`~fast_sddp.DynamicOptimizer.params.num_threads` of its
   command line (four in most runs of the paper), the
   :paramref:`~fast_sddp.DynamicOptimizer.params.log_interval` of the variant,
   :paramref:`control_variate=False <fast_sddp.DynamicOptimizer.params.control_variate>` and
   the :paramref:`~fast_sddp.DynamicOptimizer.params.seed` of the environment variable
   ``SEED``. It leaves the other options at the defaults of the library.
5. After the training, the harness simulates the policy on 2,000 paths of the lattice (seed 7),
   the same paths for every library. The mean discounted cost on these paths is the pessimistic
   bound. For the variants ``cvar`` the optimistic bound is that of the nested objective
   :eq:`brazil-nested`, which this mean does not estimate.

**The experiments of the paper.** ``benchmarks/reproduce/README.md`` lists every run with its
seeds and settings. In short:

1. The training times for a fixed number of iterations use the iterations of the table, except
   on Brazil SA100, which trains 300 iterations there.
2. The comparisons at equal wall time train for up to 5 minutes (Brazil 24), 20 minutes (Brazil
   120) and one hour (Brazil SA100), with a
   :paramref:`~fast_sddp.DynamicOptimizer.params.time_limit`.
3. The scaling in the appendix trains Brazil 120 with 10 to 500 nodes per stage for 100
   iterations, risk neutral, with seed 1 and four threads. With 1,000 nodes per stage it trains
   for one hour.
4. The comparison of the convergence checks trains the risk-neutral Brazil 24, Brazil 120 and
   Brazil 120 with 1,000 nodes per stage with a window of
   :paramref:`window_size=100 <fast_sddp.DynamicOptimizer.params.window_size>` iterations and
   the tolerances (:paramref:`~fast_sddp.DynamicOptimizer.params.gap_tolerance`) 5 % and 1 %,
   with 1,000 nodes per stage 5 % only.

The code
--------

``cases/brazil/case.py`` reads the data (``load_data``, ``load_history``) and builds the
problem, the inflow process and the lattice. Its constants:

.. literalinclude:: ../../../cases/brazil/case.py
   :language: python
   :start-at: REGIONS = [
   :end-at: DISCOUNT_FACTOR = 0.9906

``build_problem(num_stages)`` returns ``_build_problem(num_stages, ts=False)``, which writes the
stage problems of :eq:`brazil-multistage` stage by stage (its docstring is left out here):

.. literalinclude:: ../../../cases/brazil/case.py
   :language: python
   :pyobject: _build_problem
   :lines: 1,4-

Notes on the code:

1. ``DATA`` holds the data in the order SE, S, NE, N, and ``DATA["arcs"]`` lists the ten
   interconnections as (from, to, capacity, cost), with indices into ``NODES``.
2. :meth:`~fast_sddp.DecisionProblem.add_variable` creates the variables with the bounds of the
   table and their costs (:paramref:`~fast_sddp.DecisionProblem.add_variable.params.obj`). A
   variable without a lower bound in the table gets
   :paramref:`lb=0 <fast_sddp.DecisionProblem.add_variable.params.lb>`, one without an upper bound
   keeps the default :paramref:`~fast_sddp.DecisionProblem.add_variable.params.ub` of infinity. Setting
   :attr:`~fast_sddp.DecisionProblem.maximize` to ``False`` makes the problem a minimization.
3. The water balance of stage 0 has the initial storage on its right-hand side. Later stages
   subtract the stored energy ``v_prev`` of the stage before, which makes ``v_<r>`` the state
   variables.
4. :meth:`~fast_sddp.DecisionProblem.add_constraint` adds the rows ``water_<r>``,
   ``load_<r>`` and ``transship_IM``. The demand is row ``t % 12`` of ``demand.csv``.
5. The branches with ``ts`` belong to the TS variant of the case, MSPPy's formulation with the
   inflows as further state variables (``run.py --model ts``, ``cases/brazil/README.md``,
   section 7). The benchmarks do not use it.
6. The loop variables of the code are named the other way round than the indices of the
   formulas: ``k`` numbers the thermal plants and ``j`` the deficit tiers.
7. The code creates the variables, rows and terms in a fixed order, since the results of Clp
   depend on the order in the last digits.

The inflow process and the lattice (docstrings left out):

.. literalinclude:: ../../../cases/brazil/case.py
   :language: python
   :pyobject: build_process
   :lines: 1,8-

.. literalinclude:: ../../../cases/brazil/case.py
   :language: python
   :pyobject: build_lattice
   :lines: 1-3,6-

Brazil 120 as the benchmarks train it, risk neutral with seed 1, in a Python session started in
``cases/brazil/`` of the repository (``case.py`` imports :tt:`fast_sddp` from ``python/`` of the
repository, so the package has to be installed editable, see `Running the case`_):

.. code-block:: python

   from case import (DISCOUNT_FACTOR, build_lattice, build_problem,
                     build_process, discounted_total, historical_paths)
   from fast_sddp import DynamicOptimizer

   T, K = 120, 50                                 # Brazil 120
   problem = build_problem(num_stages=T)          # undiscounted stage costs
   process = build_process(num_stages=T)          # the fitted inflow process
   lattice = build_lattice(process, nodes_per_stage=K, seed=1, num_stages=T,
                           lattice_paths=30000)
   opt = DynamicOptimizer(problem, process, lattice=lattice,
                          discount_factor=DISCOUNT_FACTOR,
                          max_iterations=300, bound_test=False, seed=1)
   opt.solve()
   print(opt.status, opt.optimistic_bound())      # discounted, a lower bound

   # the policy on 2,000 new paths of the fitted process
   sim = opt.policy.simulate(2000, process=process, seed=1001)
   print(discounted_total(sim.stage_objective).mean())

   # the policy on the 64 historical inflow windows of 120 months
   paths, years = historical_paths(num_stages=T)
   hist = opt.policy.simulate_paths(paths)
   print(discounted_total(hist.stage_objective).mean())

The optimizer trains on the lattice and keeps the process
(:paramref:`~fast_sddp.DynamicOptimizer.params.lattice`), so that
:meth:`~fast_sddp.Policy.simulate` can simulate the policy
(:attr:`~fast_sddp.DynamicOptimizer.policy`) on new paths of the process. Without the
convergence check (:paramref:`bound_test=False <fast_sddp.DynamicOptimizer.params.bound_test>`),
:meth:`~fast_sddp.DynamicOptimizer.solve` runs exactly :paramref:`max_iterations=300
<fast_sddp.DynamicOptimizer.params.max_iterations>` iterations and ends with the
:attr:`~fast_sddp.DynamicOptimizer.status` ``ITERATION_LIMIT``.

The check does not change the training, so :meth:`~fast_sddp.DynamicOptimizer.optimistic_bound`
returns the optimistic bound of the benchmark run with seed 1, 2.291e8 after 300 iterations.
The policy then costs 3.044e8 on the 2,000 new paths of the fitted process and 4.274e8 on the
historical windows (:meth:`~fast_sddp.Policy.simulate_paths`), both discounted means.

Both evaluations are out of sample, since the policy was trained on the lattice. On the 2,000
lattice paths of the benchmarks, the benchmark run with seed 1 reports 2.545e8 for the same
policy.

The variant with the nested risk measure adds :paramref:`risk_measure="nested_cvar"
<fast_sddp.DynamicOptimizer.params.risk_measure>`, :paramref:`cvar_alpha=0.1
<fast_sddp.DynamicOptimizer.params.cvar_alpha>` and :paramref:`cvar_lambda=0.25
<fast_sddp.DynamicOptimizer.params.cvar_lambda>` and trains 200 iterations.

Running the case
----------------

``cases/brazil/run.py`` trains and evaluates the case. ``case.py`` imports :tt:`fast_sddp` from
``python/`` of the repository, so the compiled extension must be there. The editable install of
:doc:`../installation` puts it there. From the repository root:

.. code-block:: bash

   python3 -m pip install -e .
   python3 cases/brazil/run.py --nodes 100 --iterations 1000 --seed 1 \
       --tag main

The defaults of ``run.py`` follow Löhndorf and Shapiro (2019), not the benchmarks: 100 nodes per
stage, 100,000 paths per phase of the lattice construction, forward paths sampled from the
fitted process (:paramref:`forward_on_process=True
<fast_sddp.DynamicOptimizer.params.forward_on_process>`) and :math:`\lambda = 0.05` for the
nested risk measure. These commands train Brazil 120 and Brazil 24 as the benchmark runs with
seed 1 do, with the same optimistic bounds up to differences in the last digits:

.. code-block:: bash

   python3 cases/brazil/run.py --nodes 50 \
       --lattice-paths 30000 --forward lattice --iterations 300 \
       --seed 1 --tag brazil120
   python3 cases/brazil/run.py --nodes 50 \
       --lattice-paths 30000 --forward lattice --iterations 200 \
       --risk cvar --alpha 0.1 --lambda 0.25 --seed 1 --tag brazil120_cvar
   python3 cases/brazil/run.py --stages 24 --nodes 20 \
       --lattice-paths 30000 --forward lattice --iterations 600 \
       --seed 1 --tag brazil24

The seed of ``run.py`` is that of the lattice and of the optimizer. The main options
(``run.py --help`` lists all of them):

.. list-table:: Options of ``run.py``
   :header-rows: 1
   :widths: 34 46 20

   * - Option
     - Meaning
     - Default
   * - ``--nodes``
     - nodes per stage :math:`K`
     - 100
   * - ``--stages``
     - number of stages :math:`T`
     - 120
   * - ``--lattice-paths``
     - paths :math:`N` per phase of the lattice construction
     - 100,000
   * - ``--iterations``
     - number of iterations, all of which run
     - 1,000
   * - ``--seed``
     - seed of the lattice and the optimizer
     - 1
   * - ``--threads``
     - threads (0: all cores)
     - 0
   * - ``--forward``
     - forward paths sampled from the ``process`` or the ``lattice``, or ``all-nodes``
       (:paramref:`forward_pass="all_nodes"
       <fast_sddp.DynamicOptimizer.params.forward_pass>`)
     - ``process``
   * - ``--risk``, ``--alpha``, ``--lambda``
     - ``expectation`` or ``cvar``, and :math:`\alpha` and :math:`\lambda` of the nested
       risk measure
     - ``expectation``, 0.1, 0.05
   * - ``--discount``
     - monthly discount factor (1 for an undiscounted run)
     - 0.9906
   * - ``--sim-paths``
     - new paths of the process in the evaluation
     - 2,000
   * - ``--no-eval``
     - skip the evaluation
     - off
   * - ``--model``
     - ``mc``, this page, or ``ts``, the TS variant
     - ``mc``
   * - ``--tag``, ``--out``
     - name and folder of the output files
     - ``main``, ``cases/brazil/out``

After the training, ``run.py`` evaluates the policy in two ways:

1. on ``--sim-paths`` new paths of the fitted process, with the seed of ``run.py`` plus 1,000
   (:meth:`~fast_sddp.Policy.simulate`),
2. on the windows of ``--stages`` months of the inflow record that start in a January and have
   no missing value, from the initial storage (``case.historical_paths``,
   :meth:`~fast_sddp.Policy.simulate_paths`). For 120 months these are the 64 windows that
   start in 1931 to 1973 and 1984 to 2004.

It reports the total costs discounted, comparable with the optimistic bound, and undiscounted.
The output files in ``--out`` are ``py_<tag>_summary.csv`` (the optimistic bound and the cost of
the forward path of every iteration, both discounted), ``py_<tag>_eval.npz`` (the evaluation),
``py_<tag>_lattice.bin`` and ``py_<tag>_vf.bin`` (lattice and value functions) and
``py_<tag>_timing.json`` (times, memory, summary statistics and options).

The versions of the benchmarks run with the harness, from ``benchmarks/`` of the repository.
``$FAST_PYTHON`` is a Python with the dependencies of :tt:`fast_sddp`, and the harness imports
:tt:`fast_sddp` from ``python/`` of the repository (``benchmarks/README.md``):

.. code-block:: bash

   cd benchmarks
   $FAST_PYTHON harness/prepare.py brazil50
   SEED=1 $FAST_PYTHON harness/run.py fast brazil50 neutral 4 mytag

``harness/prepare.py`` writes the lattice and the 2,000 evaluation paths to ``data/``, and
``harness/run.py`` trains the variant ``neutral`` with four threads and writes
``results/brazil50/neutral/fast_t4_mytag.json``. The other cases are ``brazil_small``,
``brazil50_k<K>``, ``brazil_k1000`` and ``brazil_sa100``, which needs ``harness/fetch_sa100.sh``
first, and the other variant is ``cvar``.

References
----------

1. L. Ding, S. Ahmed and A. Shapiro, "A Python package for multi-stage stochastic programming",
   Optimization Online, 2019. MSPPy: https://github.com/lingquant/msppy.
2. N. Löhndorf and A. Shapiro, "Modeling time-dependent randomness in stochastic dual dynamic
   programming", European Journal of Operational Research 273, 2019, 650-661.
3. A. Shapiro, W. Tekaya, J. P. da Costa and M. P. Soares, "Risk neutral and risk averse
   stochastic dual dynamic programming method", European Journal of Operational Research
   224(2), 2013, 375-391.
