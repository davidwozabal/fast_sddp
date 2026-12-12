# Brazilian hydro-thermal planning case (MC-SDDP with the GPAR inflow model; TS variant)

The documentation specifies the problem in full:

1. [The Brazilian hydro-thermal system](https://davidwozabal.github.io/fast_sddp/examples/brazil.html) gives the mathematical
   formulation, the inflow process, the lattices and the versions that the paper solves
   (Brazil 120, Brazil 24 and Brazil SA100).
2. The tutorial [From inflow data to a tested policy](https://davidwozabal.github.io/fast_sddp/tutorials/hydro_from_data.html)
   works through the same system step by step, from the inflow data to tests of the policy on
   the historical record.

This file describes the case as the code of this folder implements it. [../README.md](../README.md)
lists the formulation pages of all test problems of the paper.

The case is MSPPy's hydro-thermal example: the data are the example data of MSPPy, copied
unchanged, and the system model (section 3) is MSPPy's formulation of that example, with MSPPy's
monthly discount factor 0.9906. The example originates from Shapiro, Tekaya, da Costa and Soares
(2013; citation in section 1). The inflow
model (section 2) and the lattice and optimizer settings (section 5) follow Löhndorf and
Shapiro, "Modeling time-dependent randomness in stochastic dual dynamic programming", European
Journal of Operational Research 273 (2019) 650-661, Section 5.
The papers solve the undiscounted problem;
`report.md` (section 7) compares only scale-free quantities with them: the relative gaps, the
effect of K on the gap and the months of minimum and maximum SE storage. The inflow model is not
MSPPy's: the case fits the GPAR of the 2019 paper to `hist_0..3.csv`. MSPPy's examples use the
historical years as stage-wise independent scenarios, the time-series model of the 2013 paper
with their own fitted parameters, or pre-computed Markov chains (`SA50`, `SA100`, `RSA50`,
`RSA100`, `SAA50`). The fitted parameters (`exp_mu.csv`, `gamma.csv`, `sigma_0..11.csv`) are in
`data/`; the MC model of the case does not use them, the TS variant (section 7, MSPPy's
`TS.ipynb`, not run yet) does, and the hydro tutorial
(`docs/source/tutorials/hydro_from_data.ipynb`) compares that model with the fitted GPAR. The
Markov chains and MSPPy's `mu.csv` and `sigma.csv` (monthly means and standard deviations of the
log inflows, recomputable from `hist_0..3.csv`, read by no MSPPy example) are not copied.
Nothing is calibrated to the papers. `report.md` has the results.

Files: `case.py` (data, model, inflow process, lattice, historical windows; the same for the TS
variant), `fit_gpar.py` (validation of the inflow model), `run.py` (training and evaluation, the
only driver), `figures.py` (the figures of `report.md`), `bench_channels.py` (time and memory of the
Python-C++ channels), `data/` (the data, with their own
README).

## 1. Data

The case's data are in `data/`, copied unchanged from the example data of MSPPy, the multi-stage
stochastic programming package of Lingquan Ding, Shabbir Ahmed and Alexander Shapiro
(<https://github.com/lingquant/msppy>, folder `doc/source/examples/hydro_thermal/data`, commit
`bdb10ef7`, BSD 3-clause license in `data/LICENSE-MSPPy`). `data/README.md` gives the file
layout and the checksums. Citations:

* L. Ding, S. Ahmed and A. Shapiro, "A Python package for multi-stage stochastic programming",
  Optimization Online, 2019 (MSPPy and its examples);
* A. Shapiro, W. Tekaya, J. P. da Costa and M. P. Soares, "Risk neutral and risk averse
  Stochastic Dual Dynamic Programming method", European Journal of Operational Research 224(2)
  (2013) 375-391. MSPPy's documentation states that its example originates from this paper,
  whose inflow data were provided by the Brazilian system operator ONS.

Regions in data order: 0 = SE (Southeast), 1 = S (South), 2 = NE (Northeast), 3 = N (North), and
the transshipment node 4 = IM (Imperatriz). (MSPPy's prose lists "SE, S, N and NE"; the storage
capacities and interconnections match Tables 7 and 2 of the 2013 paper only in the order above.)
Energies in MWm (average MW over a month), costs in R$ per MWm.

* `hydro.csv`: storage capacity and initial storage, the inflow of the first stage, hydro
  generation capacity, per region.
* `demand.csv`: demand per calendar month (January to December) and region; the same twelve
  values every year.
* `thermal_0..3.csv`: 95 thermal plants (43 SE, 17 S, 33 NE, 2 N), each with a minimal
  generation `LB` (must-run level, positive for 23 plants), a capacity `UB` and a cost `OBJ`.
* `deficit.csv`: four deficit tiers (depth as a share of the demand, cost).
* `exchange.csv`, `exchange_cost.csv`: 5 x 5 capacities and costs of the exchange from region
  (row) to region (column).
* `hist_0..3.csv`: monthly natural energy inflow of each region, 1931-2013 (83 years). The year
  1983 is missing (`NA`) in S, NE and N; SE has it.
* `exp_mu.csv`, `gamma.csv`, `sigma_0..11.csv`: MSPPy's fitted inflow model (per calendar month
  and region `exp_mu` and `gamma`, the 4 x 4 error covariance of each month; formula in
  `data/README.md`). Used only by the TS variant (section 7); the hydro tutorial compares it with
  the fitted GPAR.

Three constants of the model are not in the files but in the code of MSPPy's examples. The case
takes them over (`case.py`): the monthly discount factor 0.9906 (`DISCOUNT_FACTOR`; MSPPy's
`MSLP(..., discount=0.9906)`), the spillage cost 0.001 per MWm (`SPILL_COST`) and the horizon of
120 months (`NUM_STAGES`).

## 2. Inflow model (GPAR, eq. 4.1 of the 2019 paper)

`ln b_{t+1} = a_m + A_m ln b_t + eps_{t+1}`, `eps_{t+1} ~ N(0, Sigma_m)`, `m` = calendar month of
`t + 1`, parameters periodic with period 12. Estimation by the library's
`AutoregressiveModel.fit_periodic` (called by `case.build_process`):

1. `Y = ln(X)` for all four series, the 83 years of the record 1931-2013 concatenated in time.
2. For month `m`: ordinary least squares of the log inflows of month `m` on a constant and the
   log inflows of the month before (January on the December of the previous year). The case uses
   a **diagonal** `A_m` (four univariate regressions); `case.build_process(diagonal=False)`
   (`cross_lags=True`) regresses on all four lags. `Sigma_m` is the sample covariance of the
   residuals across the four series.
3. **Missing year.** A pair of consecutive months `(y_{t-1}, y_t)` enters the regressions only
   if all four series are observed at both times. Since 1983 is missing in S, NE and N, the 13
   pairs from December 1982 to January 1984 drop out for all series: 982 of the 995 pairs of the
   record remain.

Index convention: the parameters of season `m` produce the inflows of calendar month `m` (season
0 maps December to January), the convention of the library. The process for the optimizer is the
fitted `AutoregressiveModel` of kind `"log"` with `initial_season=0` (stage 0 is January) and the
fixed initial state of `hydro.csv`, the inflow of stage 0: SE 55 899.54, S 7 237.84,
NE 14 156.98, N 10 551.62 MWm. These are the January means of the record without 1983
(`fit_gpar.py` prints 55 900, 7 238, 14 157, 10 552). The model is fitted when the case is built;
no parameter file is involved (MSPPy's fitted inflow parameters are in `data/` and used only by
the TS variant, section 7, and its Markov chains are not copied; see the introduction).

Fit and validation (`fit_gpar.py`; 1000 simulated 120-month paths, years 2 to 10, against the 82
complete years of the record):

* pooled R2 (footnote 4 of the paper) 78.6 % in levels and 80.6 % in logs for the diagonal
  variant, 79.9 % and 82.1 % for the full one; the paper reports 78.2 % for its GPAR fit on
  1931-2008;
* the one-year log-space transition `A_Jan A_Dec ... A_Feb` has spectral radius 0.0675
  (stationary); the largest monthly coefficient is 1.032;
* monthly means of the simulation within 0.988 to 1.026 times the historical ones, annual means
  1.001 to 1.004 times; monthly standard deviations within 0.87 to 1.33 times (the largest
  excess in S from May to October, 1.09 to 1.33); lag-1 log correlations within 0.018 of the
  historical ones; the lag-1 correlation of annual means is too weak (SE 0.12 simulated against
  0.30 historical; all four series are printed by `fit_gpar.py`);
* the largest simulated inflow is 1.9 to 2.1 times the historical maximum in SE, NE and N and 5.1
  times in S;
* figures `out/gpar_fan.png` (first simulated year against the 82 historical years, the paper's
  Figure 3) and `out/gpar_qq.png` (Q-Q plot of annual means, the paper's Figure 4), written by
  `fit_gpar.py` (`out/` is not in the repository). In the Q-Q
  plot the simulated driest years of SE are wetter than the historical ones, and the wettest
  years of S are wetter.

## 3. System model (MSPPy's formulation; stage `t` = month, `T = 120`)

Stage `t = 0, ..., 119` is calendar month `t % 12` (stage 0 = January). Zero terminal value,
minimization of the expected discounted total cost `sum_t 0.9906**t c_t`, where `c_t` is the
cost of stage `t` (stage 0 undiscounted).

**Discounting.** The factor is MSPPy's, `case.DISCOUNT_FACTOR = 0.9906` per month. Stage `t` has
the weight `0.9906**t`: 0.893 at stage 12, 0.567 at stage 60 and 0.325 at stage 119. The weights
of the 120 stages sum to 72.13, 60.1 % of 120. `case.build_problem` writes the undiscounted stage
costs; the factor is an option of the optimizer, `DynamicOptimizer(...,
discount_factor=case.DISCOUNT_FACTOR)`. `run.py` passes it (`--discount`, by default the case's
factor). Discounted are:

* the bound and the cost of the forward paths (the library's convention);
* the policy value: the discounted sum of the simulated stage costs
  (`case.discounted_total`), comparable with the bound.

The library reports simulated stage costs (`Simulation.stage_objective`, `total_objective`)
undiscounted. `run.py` stores the totals of the simulated paths and of the historical windows
both discounted and undiscounted, with the suffixes `_discounted` and `_undiscounted`.
Operational statistics stay undiscounted: the cost of months 13 to 24, deficits and storage.

Variables per stage and region `r` (all `>= 0` unless a lower bound is given):

* `v_r` stored energy at the end of the month, `<= storage capacity` (the state, a resource);
* `gh_r` hydro generation, `<= hydro generation capacity`;
* `sp_r` spillage, cost 0.001 per MWm (MSPPy's model constant, `SPILL_COST`);
* `gt_r_k` generation of thermal plant `k` of the region, `LB_k <= gt_r_k <= UB_k`, cost
  `OBJ_k`;
* `df_r_j` deficit of tier `j = 1..4`, `<= DEPTH_j * demand(t % 12, r)`, cost `OBJ_j`;
* `f_a_b` exchange from `a` to `b` on each of the 10 ordered pairs with a positive capacity in
  `exchange.csv`, `<= capacity`, cost from `exchange_cost.csv`.

Constraints per stage:

* water balance `v_r + gh_r + sp_r - v_r(t-1) = inflow_r`, with `inflow_r = rand("inflow_r")`
  (all inflow enters the reservoir); at `t = 0`, `v_r(t-1)` is the initial storage of
  `hydro.csv` and the inflow is the process's initial state;
* load balance `gh_r + sum_k gt_r_k + sum_j df_r_j + sum_{b} f_b_r - sum_{b} f_r_b =
  demand(t % 12, r)`;
* transshipment balance at IM: `sum_a f_a_IM - sum_b f_IM_b = 0`.

Size: 133 variables (12 for storage, hydro and spillage, 95 thermal, 16 deficit, 10 exchange) and
9 rows per stage; 15 960 variables and 1 080 rows over the 120 stages. Every stage LP is feasible
for any storage and inflow: spillage is unbounded, the deficit tiers cover 100 % of the demand,
and the must-run levels of a region are below its demand.

The order of the variables, rows and row terms is part of the case (Clp's results depend on it);
`case.py` creates them in a fixed order.

## 4. Deck (computed from the files; nothing assumed, nothing calibrated)

| | SE | S | NE | N | total |
|---|---|---|---|---|---|
| storage capacity | 200 717.6 | 19 617.2 | 51 806.1 | 12 744.9 | 284 885.8 |
| initial storage | 59 419.3 | 5 874.9 | 12 859.2 | 5 271.5 | 83 424.9 |
| initial storage, % of capacity | 29.6 | 29.9 | 24.8 | 41.4 | 29.3 |
| inflow of stage 0 (January) | 55 899.54 | 7 237.84 | 14 156.98 | 10 551.62 | 87 845.98 |
| mean inflow, record without 1983 | 34 162 | 9 095 | 8 084 | 7 752 | 59 094 |
| hydro generation capacity | 45 414.3 | 13 081.5 | 9 900.9 | 7 629.9 | 76 026.6 |
| demand, mean of the 12 months | 46 038 | 11 324 | 10 615 | 6 673 | 74 651 |
| demand, lowest and highest month | 45 234 (Dec), 47 134 (Mar) | 10 917 (Sep), 12 005 (Mar) | 10 129 (Jun), 11 004 (Nov) | 6 506 (Mar), 6 871 (Nov) | 73 310, 76 372 |
| thermal plants | 43 | 17 | 33 | 2 | 95 |
| thermal capacity (sum of `UB`) | 13 774 | 3 630 | 4 098 | 332 | 21 834 |
| must-run generation (sum of `LB`) | 2 739.6 | 886.2 | 572.5 | 0 | 4 198.4 |
| thermal cost, lowest and highest | 0.01, 1 047.38 | 50.47, 780.00 | 70.16, 834.35 | 329.56 | |

Thermal capacity by cost band (MWm, number of plants in brackets):

| cost per MWm | SE | S | NE | N | total |
|---|---|---|---|---|---|
| up to 100 | 3 688 (8) | 350 (1) | 880 (2) | 0 | 4 918 (11) |
| 100 to 200 | 3 393 (13) | 2 019 (9) | 358 (2) | 0 | 5 770 (24) |
| 200 to 500 | 5 611 (12) | 1 010 (4) | 1 697 (21) | 332 (2) | 8 650 (39) |
| above 500 | 1 082 (10) | 251 (3) | 1 163 (8) | 0 | 2 496 (21) |

Deficit tiers (`deficit.csv`, the values of Table 1 of the 2013 paper): 0-5 % of the demand at
1 142.80, 5-10 % at 2 465.40, 10-20 % at 5 152.46, 20-100 % at 5 845.54.

Interconnections (`exchange.csv`, `exchange_cost.csv`): SE->S 7 379, SE->NE 1 000, SE->IM 4 000,
S->SE 5 625, NE->SE 600, NE->IM 2 236, N->IM 99 999, IM->SE 3 154, IM->NE 3 951, IM->N 3 053.
Cost 0.001 per MWm between regions and 0.0005 to and from IM.

Consequences of the deck that matter for the results:

* The mean inflow (59 094 MWm) covers 79 % of the mean demand (74 651 MWm); with the whole thermal
  capacity (21 834 MWm) the supply is 108 % of the demand. On average about 15 600 MWm, 71 % of
  the thermal capacity, have to come from thermal plants or deficit: more than the 10 688 MWm of
  the plants up to 200 R$/MWm.
* The must-run generation costs 245 083 R$ per month whatever the policy, 2.94e7 over 120
  months undiscounted (1.77e7 discounted).
* The initial storage is 29 % of the capacity, and the inflow of stage 0 is the January mean of
  the record without 1983.

Differences to the papers (Shapiro et al. 2013; Löhndorf and Shapiro 2019):

* **Discounting** by 0.9906 per month, as in MSPPy's examples (section 3); the papers are
  undiscounted. The case's bounds and policy values are discounted sums (the weights sum to 72.13
  instead of 120), so they are not comparable with the papers' numbers.
* **Spillage and exchange costs** come from MSPPy: spillage 0.001 per MWm, exchange 0.001 per MWm
  between regions and 0.0005 to and from IM; the papers state no such costs. They are small
  against the thermal costs.
* **Initial inflow**: MSPPy's (the January mean, above) instead of Table 6 of the 2013 paper
  (53 442.7, 6 029.9, 18 154.9, 5 514.4). The initial storage is the same as in Table 6.
* **N -> IM** has capacity 99 999 (MSPPy's "no limit"); Table 2 of the 2013 paper prints "-"
  for this arc.
* **All inflow is controllable** (enters the reservoir); the 2013 paper's water balance uses the
  controllable energy inflow, whose share is not published.
* **Demand, thermal plants and hydro generation limits** are MSPPy's. The papers do not publish
  theirs, so it is not known whether they are the same.
* **Inflow record** 1931-2013 with 1983 missing in three regions; the 2019 paper used 1931-2008,
  the 2013 paper 1931-2009. Hence 64 instead of 68 historical windows (section 6).

## 5. Lattice and optimizer settings (paper, Section 5.1)

* `K = 100` nodes per stage (`K_0 = 1`), 100 000 paths for the placement and 100 000 for the
  transitions, squared Euclidean distance on inflow levels, seed 1 (`case.build_lattice`);
  sensitivity `K = 10`. `K = 1000` is not run.
* Forward pass on the **continuous process** (`forward_on_process=True`, one path per iteration,
  the same seed for every configuration), backward pass over all nodes; 1000 iterations
  (`min_iterations = max_iterations = 1000`, no stopping test); `seed = 1`;
  `discount_factor = 0.9906` (`case.DISCOUNT_FACTOR`); all other options at the library's
  defaults.
* Risk-averse variant: nested CVaR with `alpha = 0.1`, `lambda = 0.05`.

## 6. Outputs (`run.py`, `figures.py`, `report.md`)

1. Lower bound (root objective, discounted) and per-iteration single-path cost (discounted) with
   a right-aligned moving average of window 100 (MA100, the paper's upper-bound curve), over 1000
   iterations for `K = 100` and `K = 10` (paper Figure 6).
2. The policy on 2000 fresh GPAR paths (seed 1001, the same paths for every policy): mean,
   standard error and quantiles of the discounted 120-month cost (the policy value, comparable
   with the bound), the mean of the undiscounted cost, deficit share.
3. Historical evaluation: the 120-month windows of the record that start in a January and contain
   no missing value, 64 windows starting 1931 to 1973 and 1984 to 2004
   (`case.historical_paths`), simulated with `Policy.simulate_paths` from the initial storage of
   `hydro.csv`; the undiscounted cost of months 13 to 24 per window, its distribution (paper
   Figure 8) and its mean (paper Figure 9).
4. Mean SE stored energy per calendar month over the windows (paper Figure 10).
5. Timing: seconds per iteration, LP solves per second, memory, threads.

## 7. TS variant (MSPPy's `TS.ipynb`; not run yet)

MSPPy's notebook `doc/source/examples/hydro_thermal/TS.ipynb` (commit `bdb10ef7`) solves the
example with MSPPy's fitted inflow model inside the stage problems: the inflows become four more
state variables, and the remaining randomness, a multiplicative noise, is independent from stage
to stage. The case has this formulation as a second model next to the MC model of sections 2 to
5: `case.build_ts_problem`, `build_ts_process`, `build_ts_lattice`, and `run.py --model ts`. As
in MSPPy's notebook, it has 120 stages, the discount factor 0.9906 and, by default, the
risk-neutral objective. It has not been run yet (`report.md`, section 8).

**Formulation.** The system model of section 3 plus four inflow states `a_r >= 0` (MWm, the
inflow of the month; variables `a_SE`, `a_S`, `a_NE`, `a_N`). They replace `rand("inflow_r")` in
the water balance, `v_r + gh_r + sp_r - v_r(t-1) = a_r`, and follow MSPPy's recursion (rows
`ts_SE`, ..., `ts_N`):

* `t = 0`: `a_r = noise_r * inflow0_r`, with `inflow0_r` the initial inflow of `hydro.csv`. The
  process fixes `noise_r = 1` at stage 0, so `a_r = inflow0_r` as in MSPPy; only the historical
  evaluation (below) sets another factor.
* `t >= 1`, month `m = t % 12`: `a_r(t) - noise_r C_t,r a_r(t-1) = noise_r R_t,r` with
  `C_t = gamma[m] exp_mu[m] / exp_mu[(t-1) % 12]` and `R_t = (1 - gamma[m]) exp_mu[m]`
  (`case.ts_coefficients`), that is `a_t = exp(eta_t) ((1 - gamma_m) mu_m + gamma_m mu_m /
  mu_{m-1} a_{t-1})` with `mu_m = exp_mu[m]`, the model of `data/README.md`. `exp_mu` is within
  0.35 % of the geometric mean of the month in the record and 75 % to 98 % of its arithmetic
  mean.
* `noise_r = exp(eta_r)`, `eta ~ N(0, sigma_m)` with the 4 x 4 covariance of `sigma_<m>.csv`,
  `m = t % 12`, independent from stage to stage: an `IndependentProcess` of the four
  `noise_r` with one `LognormalDist` per month (`Seasonal`).

Index conventions, as in MSPPy's code: row `m` of `exp_mu.csv` and `gamma.csv` and the file
`sigma_<m>.csv` belong to calendar month `m` (0 = January); MSPPy's sampler of stage `t` reads
`gamma[t%12]`, `exp_mu[t%12]`, `exp_mu[(t-1)%12]` and `sigma[t%12]`, so the January coefficient
divides by the December `exp_mu`; stage 0 is January. `tests/python/test_brazil_case.py` checks
these rows against the files and the inflow states of simulated paths against MSPPy's formula.

The coefficient of `a_r(t-1)` in row `ts_r` is random. The library evaluates it per lattice node
(and per sampled state off the lattice), and the cut slopes for `a_r(t-1)` come from the duals of
the rows that fix the incoming state, so they include it. Size: 137 variables and 13 rows per
stage (16 440 and 1 560 over the 120 stages); eight states, the four storages and the four
inflows. The MC model is unchanged: the TS model adds its variables and rows after the others.

`gamma.csv` exceeds 1 for SE in June (1.093) and September (1.220) and for N in October (1.046).
There `R_t < 0`, and `a_t` would be negative, the stage LP infeasible (`a_t >= 0`, as in MSPPy),
if the previous month's inflow fell below `(gamma - 1) / gamma` of its `exp_mu`, at most 18.0 %
(SE, September). In 100 000 simulated 120-month paths of the noise process (seed 5) the smallest
previous-month inflow in these three cases was 0.36 times `exp_mu`, and no inflow was negative.

**Lattice.** `build_ts_lattice` builds it as `build_lattice` does for the MC model
(`Lattice.from_process`, 100 000 placement and 100 000 transition paths, squared Euclidean
distance, seed 1), on the noise levels; the root node is at noise 1. Since the noise is
stagewise independent, every node of a stage gets the same transition probabilities, and the
optimizer keeps one cut pool per stage (`share_cuts`, the library's default). `--nodes` is 100
by default, as MSPPy's 100 samples per stage. With 100 nodes the lattice has 11 901 nodes; it
was built in 8.8 s (shared 4-vCPU VM, 2026-10-18).

**Running.**

```sh
PYTHONPATH=python python3 cases/brazil/run.py --model ts --nodes 100 --iterations 1000 --seed 1 --tag ts_k100
```

All other options and the output files are those of the MC model (`run.py --help`). The timing
file records `"model": "ts"`; `figures.py` and `bench_channels.py` skip such runs
(`case.stale_run_reason`). A lattice file written with `--model ts` records the model in its
sidecar, so the MC model does not load it.

**Evaluation.** (a) `--sim-paths` (2000) fresh paths of the continuous noise process (seed
`seed + 1000`), the counterpart of MSPPy's `EvaluationTrue`. (b) The 64 historical windows of
section 6: `case.ts_noise` backs out the noise from the record, `noise_t = X_t / ((1 - gamma_m)
mu_m + gamma_m mu_m / mu_{m-1} X_{t-1})` (`eta_t = log noise_t`) for `t >= 1` and `noise_0 = X_0
/ inflow0` at stage 0. The inflow states then equal the record from stage 0 on, so the TS policy
sees the same inflows as the MC policy. `run.py` prints the largest relative deviation of the
inflow states from the recursion (simulation) and from the record (windows); in a smoke run (24
stages, 5 nodes, 20 iterations, the other options at their defaults) 9.99e-16 and 8.88e-16.

**Differences to MSPPy's notebook.**

* Discretization: MSPPy draws 100 noise vectors per stage (`discretize(n_samples=100,
  random_state=888)`), each with probability 1/100. The case places 100 nodes per stage with the
  lattice construction (streaming k-means on 100 000 draws) and estimates their probabilities
  from 100 000 further draws.
* Training: MSPPy runs 30 iterations, its forward paths sampled from its 100 samples. `run.py`
  runs `--iterations` iterations (1000 in the command above), each with one forward path on the
  continuous process (`--forward lattice` samples the lattice) and a backward pass over all
  nodes.
* Evaluation: MSPPy simulates 100 paths on its samples (`Evaluation`) and 100 on the continuous
  process (`EvaluationTrue`). `run.py` simulates 2000 paths of the continuous process and the
  historical windows, and none on the lattice.
* Stage 0: the factor `noise_r` (fixed at 1 by the process) instead of fixing `a_r` directly.
* The system model is that of section 3. MSPPy's notebook also has the auxiliary variables
  `thermal_sum` and exchange variables for all 25 ordered pairs, 15 of them with capacity 0;
  they change neither the feasible decisions nor the costs.
