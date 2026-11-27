# Brazilian case (MC-SDDP, GPAR inflows) with the Python layer: results

The case is MSPPy's hydro-thermal example: MSPPy's data, copied unchanged, MSPPy's formulation of the example (system model) and MSPPy's monthly discount factor 0.9906 (`README.md`, sections 1, 3 and 4). The inflow model is the GPAR of Löhndorf and Shapiro (2019), fitted to MSPPy's inflow record (`README.md`, section 2). Nothing is calibrated. Section 7 names the papers from which the case originates and compares scale-free quantities with them. All numbers below come from the runs of 2026-10-18 (`run.py`; a few statistics of section 4, such as the most expensive windows and the paired comparisons, are computed from the saved run files `out/py_<tag>_eval.npz`), made one after another on a shared cloud VM with 4 cores (section 1, "Hardware"). The numbers of the inflow model come from `fit_gpar.py` (`README.md`, section 2).

## 1. What was run

**Model** (`case.py`, README section 3).
- Four energy-equivalent reservoirs (SE, S, NE, N) plus the transshipment node IM.
- 120 monthly stages starting in a January; zero terminal value, minimisation of the expected discounted cost `sum_t 0.9906**t c_t` (stage 0 undiscounted). The weights of the 120 stages sum to 72.13, 60.1 % of 120.
- Per stage: storage `v` (state), hydro generation, spillage (cost 0.001), the 95 thermal plants one by one with their must-run levels, 4 deficit tiers per region and 10 interconnections.
- Size: 133 variables and 9 rows per stage (15 960 variables, 1 080 rows in total).
- All inflow enters the water balances as `rand("inflow_r")` on the right-hand side; the demand of stage `t` is row `t % 12` of `demand.csv`.

**Costs.**
- Discounted: the bound (LB), the forward-path costs and their moving average (MA100), and the policy value on simulated paths ("sim", the discounted sum of the simulated stage costs).
- Undiscounted, and labelled so: the operational statistics (cost of months 13-24 of the historical windows, deficits, storage) and every total marked "undiscounted".

**Deck** (`data/`, README section 4). MSPPy's data, unchanged; nothing assumed, nothing tuned.
- Mean demand 74 651 MWm against a mean inflow of 59 094 MWm (record without 1983); thermal capacity 21 834 MWm, of which 4 198 MWm must run.
- The must-run generation costs 2.94e7 over the 120 months (undiscounted), whatever the policy.
- Initial storage 29 % of the capacity (the values of Table 6 of the 2013 paper); the inflow of stage 0 is the January mean of the record without 1983.

**Inflow model** (`case.build_process`, validated by `fit_gpar.py`, README section 2).
- Periodic AR(1) on log inflows: diagonal `A_m` and a full monthly residual covariance `Sigma_m`, fitted by OLS on 1931-2013 with `AutoregressiveModel.fit_periodic`. The 13 month pairs that touch the missing year 1983 are left out (982 pairs remain).
- Pooled R2 is 78.6 % in levels and 80.6 % in logs. The full 4x4 `A_m` gives 79.9 % / 82.1 %.
- Spectral radius of the one-year log-space transition 0.0675 (stationary).
- Simulated monthly means within 0.988 to 1.026 times the historical ones. The lag-1 correlation of annual mean inflow is 0.12, 0.06, 0.13, 0.19 (SE, S, NE, N) in 1000 simulated paths (years 2 to 10, the paths of `fit_gpar.py`) against 0.30, 0.15, 0.40, 0.20 in the record.
- MSPPy's fitted inflow model (`exp_mu.csv`, `gamma.csv`, `sigma_0..11.csv`) is not used; the hydro tutorial compares it with this fit.

**Lattice.** `Lattice.from_process` with K nodes per stage (one root), 100 000 placement and 100 000 transition paths, squared Euclidean distance on inflow levels, seed 1.
- K = 100: 11 901 nodes, built in 8.4 s, checksum 7.245848689943e8 (the CVaR run built the same lattice, same checksum, in 7.9 s).
- K = 10: 1 191 nodes, built in 3.4 s, checksum 7.640779476154e7.

**Optimizer** (all library defaults except the iteration count and the discount factor).
- Call: `DynamicOptimizer(problem, process, lattice=lattice, forward_on_process=True, min_iterations=max_iterations=1000, seed=1, discount_factor=0.9906)`.
- Each iteration samples one forward path from the GPAR process (nearest-node value functions) and runs a backward pass over all nodes.
- Level-1 cut selection without an archive, cut cleaning, Clp with Dantzig dual pricing, scaling off, 32 initial cut rows per stage LP, all 4 threads (the defaults).
- Cut cleaning set 11 830 slope coefficients to zero at K = 100, 823 at K = 10 and 13 539 in the CVaR run.
- Upper-bound estimate: "MA100", the right-aligned moving average of the single forward-path costs over 100 iterations.
- In addition, each final policy is simulated on 2000 fresh GPAR paths (seed 1001, the same paths for every policy) and on the 64 historical windows.

**Files.** Value functions in the binary format (`DynamicOptimizer.save_value_function`): 132.2 MB at K = 100 (written in 0.53 s), 17.1 MB at K = 10, 127.7 MB for the CVaR run. Lattices with `Lattice.save`: 10.5 MB at K = 100, 0.19 MB at K = 10.

**Runs.**
- K = 100 risk neutral (main) and K = 10 risk neutral, 1000 iterations each.
- K = 100 nested CVaR with alpha = 0.1, lambda = 0.05, 1000 iterations.
- K = 1000 was not run.

**Hardware.** Intel Xeon Processor @ 2.10 GHz (family 6, model 207), 4 vCPUs, 16 GB RAM, KVM virtual machine, Linux 6.18, Python 3.11.15; the extension module built in the working copy on 2026-10-10 (build options not recorded). The machine is a shared cloud VM: the load of other tenants on the host is not visible from inside, so timings can vary from one run to the next. No other heavy job ran in the VM during the runs. The 1-minute load average, sampled every 30 s, was 0.07 at the start of the first run, 1.62 after 30 s and between 2.48 and 4.37 from the second minute on (the runs' own four threads).

### Run log

All runs of 2026-10-18 (times UTC), one after another, from the repository root with `PYTHONPATH=python`:

| run | command, tag | start | load at start | wall time | outcome |
|---|---|---|---|---|---|
| inflow model | `fit_gpar.py` | not rerun; its numbers are from an earlier run on the same inflow record (the inflow model does not depend on the discount factor) | - | - | - |
| main, K = 100, 1000 it. | `run.py`, `final_k100` | 16:46:19 | 0.07 | 455 s (434.0 s training) | completed, exit 0 |
| K = 10, 1000 it. | `run.py`, `final_k10` | 16:53:54 | 4.00 (the previous run had just ended) | 84 s (68.6 s training) | completed, exit 0 |
| CVaR (0.1, 0.05), K = 100, 1000 it. | `run.py`, `cvar005` | 16:55:18 | 3.20 (likewise) | 426 s (405.6 s training) | completed, exit 0 |
| figures | `figures.py` | 17:02:24 | 3.70 | 1.7 s | completed; all three tags used |

## 2. Results

Definitions used in the tables:
- "MA100" = mean of the last 100 single-path costs; discounted.
- "sim" = mean of the discounted 120-month cost over 2000 fresh GPAR paths, standard error in brackets.
- Gap = (UB - LB) / UB, with MA100 or sim as UB.
- "hist" = the 64 historical windows (starts in January 1931 to 1973 and 1984 to 2004). The hist costs and the storage are undiscounted.
- Costs in R$.

| quantity | K = 10 | K = 100 | CVaR (0.1, 0.05), K = 100 |
|---|---|---|---|
| LB, it. 1000 | 2.222e8 | 2.443e8 | 3.195e8 (nested objective) |
| MA100, it. 1000 | 3.048e8 | 2.953e8 | 2.945e8 (expected cost) |
| sim | 3.019e8 (0.031e8) | 2.902e8 (0.028e8) | 2.895e8 (0.025e8) |
| gap, MA100 / sim | 27.1 % / 26.4 % | 17.3 % / 15.8 % | - (the LB bounds the nested objective) |
| GPAR paths, undiscounted mean cost | 5.088e8 (0.055e8) | 4.834e8 (0.050e8) | 4.707e8 (0.042e8) |
| GPAR paths, deficit energy, share of the demand | 0.76 % | 0.65 % | 0.52 % |
| hist, months 13-24, mean (se) | 7.89e7 (1.37e7) | 7.37e7 (1.25e7) | 7.31e7 (1.14e7) |
| hist, months 13-24, median | 4.25e7 | 4.29e7 | 4.96e7 |
| hist, mean SE storage by calendar month, min / max (MWm) | 52 589 (Nov) / 132 260 (Apr) | 59 379 (Nov) / 138 404 (Apr) | 74 794 (Nov) / 150 623 (Apr) |

Bounds along the way (discounted):

| run | quantity | it. 100 | it. 200 | it. 300 | it. 500 | it. 1000 |
|---|---|---|---|---|---|---|
| K = 100 | LB | 2.085e8 | 2.246e8 | 2.317e8 | 2.383e8 | 2.443e8 |
| K = 100 | MA100 | 3.76e8 | 3.04e8 | 2.97e8 | 3.06e8 | 2.95e8 |
| K = 10 | LB | 1.927e8 | 2.057e8 | 2.122e8 | 2.172e8 | 2.222e8 |
| K = 10 | MA100 | 3.96e8 | 3.20e8 | 3.10e8 | 3.20e8 | 3.05e8 |
| CVaR, K = 100 | LB (nested objective) | 2.733e8 | 2.906e8 | 3.018e8 | 3.108e8 | 3.195e8 |
| CVaR, K = 100 | MA100 (expected cost) | 3.59e8 | 3.02e8 | 2.96e8 | 3.03e8 | 2.95e8 |

The bound is -3.5e9 at iteration 1 (K = 100; the first cuts come from a single trial point and extrapolate linearly) and positive from iteration 2 in every run. At K = 100 it reaches 95 % of its final value at iteration 309, 97 % at 445 and 99 % at 726; at K = 10 at 268, 425 and 704.

Discounted cost on 2000 GPAR paths, quantiles in units of 1e8:

| policy | 1 % | 5 % | 10 % | 25 % | 50 % | 75 % | 90 % | 95 % | 99 % |
|---|---|---|---|---|---|---|---|---|---|
| K = 100, risk neutral | 1.36 | 1.59 | 1.74 | 2.05 | 2.53 | 3.42 | 4.58 | 5.44 | 7.51 |
| K = 10, risk neutral | 1.33 | 1.57 | 1.72 | 2.05 | 2.62 | 3.63 | 4.87 | 5.75 | 7.87 |
| K = 100, CVaR (0.1, 0.05) | 1.53 | 1.76 | 1.89 | 2.18 | 2.61 | 3.29 | 4.27 | 4.98 | 7.03 |

Checks in every run:
- No storage outside `[0, capacity]` and no NaN, on the GPAR paths and on the historical windows.
- Every run completed without an error (exit status 0).
- LB decreases (relative > 1e-6): none.
- MA100 never below the LB after iteration 100 in the risk-neutral runs. In the CVaR run it is below the LB in 728 of the 901 iterations from 100 on; this is expected, because there the LB bounds the nested CVaR objective, not the expected cost.

## 3. Figures (`cases/brazil/figures/`, made by `figures.py`)

The figures show the three runs of section 1 (`final_k100`, `final_k10`, `cvar005`). `figures.py` uses a run only if it carries the fingerprint of the current data and the case's discount factor.

* `fig_bounds.png`: discounted LB (dotted) and right-aligned MA100 (solid) for K = 10 and K = 100. The right panel shows the CVaR run (LB of the nested objective, MA100 of the expected path cost).
* `fig_hist_costs.png`: undiscounted cost of months 13-24 over the 64 windows (box plot, log scale, triangle = mean); the title names the discount factor of the policies.
* `fig_storage.png`:
  * Top: SE storage as one series built from months 13-24 of every window (1932-1974 and 1985-2005; the gap comes from the missing year 1983).
  * Bottom: mean SE storage by calendar month (all 120 months of all windows).
* `fig_cost_cdf.png`: empirical distribution of the discounted 120-month cost on the 2000 GPAR paths.

![bounds](figures/fig_bounds.png)
![historical costs](figures/fig_hist_costs.png)
![storage](figures/fig_storage.png)
![cost distribution](figures/fig_cost_cdf.png)

## 4. What the results show

* **Gap.** The gap stays open after 1000 iterations: 17.3 % (MA100) and 15.8 % (sim) at K = 100, 27.1 % and 26.4 % at K = 10.
* **Effect of K.**
  * Going from K = 10 to K = 100 raises the LB by 9.9 % (2.222e8 to 2.443e8). It lowers the UB by 0.095e8 (MA100, 3.2 % of its K = 100 value) and 0.117e8 (sim, 4.0 %; paired difference 1.175e7, se 0.040e7, t = 29.5).
  * The K = 10 policy has a heavier upper tail (99 % quantile 7.87e8 against 7.51e8).
* **Convergence pattern.**
  * The LB reaches 97 % of its iteration-1000 value at iteration 445 and is still creeping up (+0.3 % over the last 100 iterations at K = 100).
  * At K = 100, MA100 falls steeply over the first 150 iterations, then moves within 2.69e8 to 3.23e8 (peak at iteration 249) and within 2.69e8 to 3.13e8 from iteration 450 on, driven by single heavy-tailed paths.
  * The same bumps appear for every K and for the CVaR run (all three peak at iteration 249), because the forward paths are the same.
* **Mean SE storage curve** (K = 100, historical windows).
  * It peaks in April (138 404 MWm) and bottoms in November (59 379), a swing of 79 025 MWm. This follows the SE wet season of the inflow data (December to April, `out/gpar_fan.png`): storage fills until the end of the wet season and is drawn down through the dry season.
  * The reservoir is full (at least 99.9 % of the capacity) in 3.1 % of the window-months.
* **Risk aversion** (CVaR (0.1, 0.05) against risk neutral, both K = 100).
  * The CVaR policy keeps 12 219 to 16 165 MWm more SE storage in every calendar month.
  * It thins the upper tail of the cost distribution (99 % quantile 7.03e8 against 7.51e8; mean of the worst 10 % of the paths 5.41e8 against 5.80e8) and raises the lower quantiles (1 %: 1.53e8 against 1.36e8).
  * On the GPAR paths its expected discounted cost does not differ significantly (2.895e8 against 2.902e8; paired difference -0.71e6, se 0.52e6, t = -1.38). Undiscounted it is 1.26e7 lower (paired t = -13.5).
  * On the historical months 13-24 (undiscounted) it costs 0.9 % less (paired t = -0.39, not significant). Over all 120 months of the windows it costs 4.4 % less in the discounted objective (3.872e8 against 4.048e8; paired t = -4.23) and 6.0 % less undiscounted (6.287e8 against 6.687e8; paired t = -5.40).
* **Historical mean and outliers** (undiscounted, K = 100).
  * The mean is driven by a handful of windows. The five most expensive start in 1933, 1954, 1952, 1953 and 1968 (1933: 5.43e8); without them the mean is 4.83e7. Their months 13-24 are 1934, 1955, 1953, 1954 and 1969, five of the six driest years of the record in SE (annual mean inflow 21 795 to 24 428 MWm against 34 162 on average). In the 1933 and 1954 windows the SE reservoir is almost empty at the end of the first year (2 753 and 2 798 MWm).
  * A PAR(1) on logs does not reproduce such droughts: the annual lag-1 correlation of SE inflow is 0.30 in the record and 0.12 in the simulation, and the simulated driest years of SE are wetter than the historical ones (Q-Q plot, `out/gpar_qq.png`). A policy trained on GPAR therefore likely undervalues carry-over storage.
  * 43 of the 64 windows start in 1931-1973 (mean of months 13-24: 9.32e7) and 21 in 1984-2004 (3.38e7); windows starting 1974-1983 are missing because of the gap in 1983.
* **Single-path UB noise.** MA100 at iteration 1000 (2.953e8) and the 2000-path mean (2.902e8, se 0.028e8) differ by 0.051e8. A mean of 100 paths has a standard error of about 0.13e8 (from the spread of the 2000 simulated paths), so the two agree within their noise.

## 5. Performance

Training (4 threads, 1000 iterations, one forward path and a full backward pass per iteration):

| run | load at start | training wall | CPU time | s / iteration at 100 / 500 / 1000 (mean of preceding 10) | LP solves | solves / s | active cuts | max RSS training / whole run |
|---|---|---|---|---|---|---|---|---|
| K = 100, risk neutral | 0.07 | 434.0 s | 1 552 s | 0.28 / 0.41 / 0.60 | 12.02 million | 27 700 | 1 555 114 | 517 MB / 838 MB |
| K = 10, risk neutral | 4.00 | 68.6 s | 181 s | 0.052 / 0.070 / 0.087 | 1.31 million | 19 100 | 156 260 | 144 MB / 465 MB |
| K = 100, CVaR (0.1, 0.05) | 3.20 | 405.6 s | 1 495 s | 0.27 / 0.39 / 0.65 | 12.02 million | 29 600 | 1 468 503 | 507 MB / 827 MB |

The other phases are short: building the problem 0.2-0.3 s, setting up the optimizer 0.02-0.06 s, the lattice 8.4 s (K = 100) and 3.4 s (K = 10), the 2000-path simulation 10.6-11.2 s, the 64 historical windows 0.4 s, writing the value function 0.07-0.53 s. No cut is archived (the default); the peak training memory divided by the number of active cuts is 0.33 kB per cut at K = 100 (517 MB for 1.56 million cuts), an upper bound of the memory per cut.

The K = 100 run used 3.6 of the 4 cores on average (CPU time over wall time), the CVaR run 3.7 and the K = 10 run 2.6, likely because with 10 nodes per stage there are fewer LPs per stage to share among the threads.

The K = 100 run does 12 021 LP solves per iteration. An iteration takes 0.43 s on average, i.e. 36 microseconds of wall time per solve at 4 threads. In CPU time the training used 1 552 s, 129 microseconds per solve.

## 6. How to reproduce

From the repository root:

```sh
python3 setup.py build_ext --inplace                     # extension
PYTHONPATH=python python3 cases/brazil/fit_gpar.py       # validation of the inflow model (optional)
PYTHONPATH=python python3 cases/brazil/run.py --nodes 100 --iterations 1000 --seed 1 --tag final_k100
PYTHONPATH=python python3 cases/brazil/run.py --nodes 10  --iterations 1000 --seed 1 --tag final_k10
PYTHONPATH=python python3 cases/brazil/run.py --nodes 100 --iterations 1000 --seed 1 \
    --risk cvar --alpha 0.1 --lambda 0.05 --tag cvar005
PYTHONPATH=python python3 cases/brazil/figures.py        # figures/*.png
```

The runs use the case's discount factor 0.9906 (`case.DISCOUNT_FACTOR`). The paired differences of section 4 are taken path by path over the same 2000 GPAR paths or the same 64 windows, with t = mean / (sd / sqrt(n)).

Each run writes `out/py_<tag>_summary.csv` (discounted bound and path cost, time, active and archived cuts and LP solves per iteration), `_eval.npz` (simulation and historical evaluation: stage costs undiscounted, totals both `_discounted` and `_undiscounted`), `_lattice.bin`, `_vf.bin` (`.json` with `--vf-format json`) and `_timing.json` (phase timings, load average at the start, memory, dropped coefficients, every LB decrease, the lattice checksum, the summary of the evaluation). `--no-vf` skips the value-function file. The binary files are read back with `Lattice.load` and `DynamicOptimizer.load_value_function`. `_timing.json` also records `discount_factor` (the optimizer's) and `data_sha256`, the fingerprint of the data files (`case.data_fingerprint`). `figures.py` reads the tags `final_k100`, `final_k10` and `cvar005` and uses a tag only if its fingerprint is that of the current data and its discount factor is the case's (`case.stale_run_reason`); it names every skipped tag on standard error.

`run.py --help` lists all options: the lattice (`--nodes`, `--stages`, `--lattice-paths`, `--lattice-file`), the discount factor (`--discount`), the training (`--iterations`, `--seed`, `--forward process|lattice|all-nodes`, `--threads`, `--risk`, `--alpha`, `--lambda`, `--cut-selection`, `--max-archived-cuts`, `--activity-window`, `--cut-impact-tol`, `--cut-coef-tol`, `--no-per-node-basis`, `--pricing dantzig|steepest`, `--scaling`, `--initial-cut-rows`, `--replay-interval`, `--replay-batch-size`, `--replay-selection`, `--progress`), the evaluation (`--no-eval`, `--sim-paths`, `--inspect`) and the output (`--out`, `--tag`, `--no-vf`, `--vf-format`).

`cases/brazil/bench_channels.py` measures the time and memory of every Python-C++ channel on this case.

## 7. The papers

The case originates from two papers (full citations in `README.md`). MSPPy's example follows the model of Shapiro et al. (2013). The GPAR inflow model, the lattice with K = 10 and 100 nodes per stage, the 1000 iterations and the MA100 upper-bound estimate follow Löhndorf and Shapiro (2019), Section 5. The papers solve the undiscounted problem with their own deck, which is not fully published (`README.md`, section 4, "Differences to the papers"). Their bounds, costs and storage levels are therefore not compared. The quantities below are scale-free; the paper's values are from its undiscounted problem, read off its Figure 6 (about +-3 % on each bound) and Figure 10 (+-1 month).

| quantity | this case (discounted, 0.9906) | 2019 paper (undiscounted problem) |
|---|---|---|
| gap, K = 10, it. 1000 | 27.1 % (MA100), 26.4 % (sim) | 24 % |
| gap, K = 100, it. 1000 | 17.3 % (MA100), 15.8 % (sim) | 16 % |
| gap, K = 1000, it. 1000 | not run | 12 % |
| LB at K = 100 over LB at K = 10 | +9.9 % | +5.4 % |
| UB at K = 10 over UB at K = 100 | +3.2 % (MA100), +4.0 % (sim) | +5.7 % |
| mean SE storage by calendar month: minimum, maximum | November, April | May, October |

* **Gap and K.** In both, the gap narrows with K and does not close in 1000 iterations. At K = 100 the gaps agree. At K = 10 ours is wider, and the LB rises more from K = 10 to K = 100: our K = 10 lattice understates the cost more. A possible cause is the lattice construction (the stochastic-approximation step rule), whose centres at small K may sit too close to the middle of the distribution and so understate dry states; this was not tested.
* **Seasonal pattern (open point).** Our curve has its minimum in November and its maximum in April, following the SE wet season of the inflow data (section 4). The reading of the paper's Figure 10 has the minimum in May and the maximum in October, a shift of about six months. It is not settled whether the shift lies in the figure's axis labelling, in the reading, or in a difference between the models.

## 8. TS variant: not run yet

The case also has MSPPy's TS formulation of the example (`TS.ipynb`): MSPPy's fitted inflow model as four inflow states in the stage problems, with stagewise independent lognormal noise on a lattice whose nodes of a stage share their cuts (`README.md`, section 7). It has not been run yet; it will be run with the benchmark recomputation. All results above are of the MC model, and so is the statement of section 1 that MSPPy's fitted inflow model is not used. The command:

```sh
PYTHONPATH=python python3 cases/brazil/run.py --model ts --nodes 100 --iterations 1000 --seed 1 --tag ts_k100
```

`figures.py` does not use TS runs (`case.stale_run_reason`).
