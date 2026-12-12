# Benchmarks: <samp>fast_sddp</samp> against other SDDP libraries

This folder holds the code, the case definitions and the results of the case studies of the
[paper](https://arxiv.org/abs/2612.08576) on <samp>fast_sddp</samp>: the comparison of
<samp>fast_sddp</samp> with three other SDDP implementations on identical problems (SDDP.jl, MSPPy
and StOpt), and the runs of <samp>fast_sddp</samp> alone (scaling, the effect of the design choices,
the convergence check with and without the control variate).

1. `results_m1/` holds the result files of the runs on an Apple M1 from which the tables and
   figures of the paper are made ([results_m1/README.md](results_m1/README.md)).
2. `tables/` and `figures/` hold the scripts that rebuild these tables and figures from the result
   files ([tables/README.md](tables/README.md), [figures/README.md](figures/README.md)).
3. `reproduce/` reruns the computations behind them: every run of the paper, with its cases, seeds
   and settings, and the comparison with the stored runs ([reproduce/README.md](reproduce/README.md)).
4. The rest of this file describes how to install the libraries, prepare the data and run single
   experiments.

## What is compared

Every case builds its scenario lattice once with <samp>fast_sddp</samp> (`harness/prepare.py`), and
every library solves that same lattice: the other libraries read a per-node export of the problem
(`sddpjl/export.py` evaluates every random coefficient at every lattice node with
<samp>fast_sddp</samp>'s own evaluator). Each library trains a fixed number of iterations with its
own defaults, then its policy is evaluated on the same 2000 lattice paths (seed 7). StOpt is the
exception: it is run as designed, with many forward paths per iteration (NSIM), which needs tuning
per case, so its timing runs sweep NSIM and stop at a target bound or a time cap (see
[stopt/README.md](stopt/README.md)). The comparisons are Markovian: every library receives the
lattice's transition probabilities between the nodes of consecutive stages; no problem is reduced to
stagewise independence. All four libraries handle this Markovian case; StOpt's limitation is that it
has no risk measure, so it runs only the risk-neutral variants.

| library | how the problem reaches it | runner | result files |
|---|---|---|---|
| <samp>fast_sddp</samp> (this repository) | `Lattice.load` of the binary lattice, the case's model function | `harness/run.py fast` | `fast_t<threads>_<tag>.json` |
| SDDP.jl 1.15.0 (Julia 1.12.7, JuMP, HiGHS or Gurobi; Clp left out, see SDDP.jl below) | `SDDP.MarkovianGraph` of the transition matrices, one JuMP subproblem per node, resources as state variables | `sddpjl/run_sddp.jl`, `sddpjl/run_sddp_tuned.jl` | `sddpjl_<solver>_t<threads>_<tag>.json` |
| MSPPy (Python, Gurobi from pip) | `MSLP` with Markov-chain uncertainty (Markov states = vectors of node-dependent coefficients) | `msppy/run_msppy.py` | `msppy_t…`, `msppy_cvarfix_t…` |
| StOpt (C++, Clp) | tree version of StOpt's SDDP: the lattice as a StOpt tree with its transition probabilities, one Clp LP per node, NSIM forward paths per iteration | `stopt/run_stopt.sh`, `stopt/sweep_nsim.sh` | `stopt_t4_time1_nsim<n>.json` |

Cases (`cases/<case>.py`; each defines `build_problem(lib)`, `build_lattice(fs)` and `variants()`):

| case | stages, nodes | variants (iterations) |
|---|---|---|
| `brazil50` | Brazilian 4-region hydrothermal case of `cases/brazil` in this repository (MSPPy's data, monthly discount factor 0.9906 for every library), 120 stages x 50 nodes | neutral (300), cvar (200) |
| `brazil_small` | the same, 24 stages x 20 nodes | neutral (600), cvar (600) |
| `brazil_sa100` | `brazil50`'s model on MSPPy's own Markov chain SA100 (120 stages x 100 nodes; `harness/fetch_sa100.sh` fetches it into `data/msppy_sa100/`) | neutral (100) |
| `brazil_k1000` | `brazil50` with 1000 nodes per stage (also `brazil50_k<K>` or `brazil_k<K>` for any `K`, `harness/common.py`) | neutral (300), cvar (200) |
| `portfolio100` | MSPPy's portfolio example (`docs/source/tutorials/portfolio.ipynb`) with all 100 stocks (101 resources), 13 weekly stages x 100 nodes: `Lattice.combine` of a market lattice (10 nodes per stage) and a lattice of drawn idiosyncratic returns (10 per stage); no StOpt (no risk measure) | cvar (300) |
| `portfolio100_f05`, `portfolio100_f1` | `portfolio100` with a transaction cost of 0.5 % and 1 % instead of 0.1 %, the same lattice (`with_fee`, `harness/common.py`) | cvar (300) |
| `portfolio100_m50_i20`, `portfolio100_m20_i50` | `portfolio100` with 1,000 nodes per stage: 50 market and 20 idiosyncratic nodes, or 20 and 50 (`cases/portfolio100_nodes.py`) | cvar (300) |
| `gas` | gas storage on a two-factor price model, 12 stages x 100 nodes | neutral (200), cvar (1500) |
| `battery` | battery arbitrage, 12 x 100 | neutral (300), cvar (1000) |
| `aggregate` | aggregate planning with capacity investment, 12 x 100 | neutral (500), cvar (800) |
| `riskmeasure` | newsvendor (closed-form optimum), 2 x 100 | neutral (50), cvar (100) |
| `getting_started` | inventory model, 12 x 100 | neutral (200), neutral_pernode (200, no cut sharing), cvar (300) |

The module docstrings document the model and the lattice construction. `cvar` is
nested CVaR, (1 - lambda) E + lambda CVaR_alpha per transition, with alpha = 0.1 (`portfolio100`: alpha =
0.25 and lambda = 0.2, its risk-neutral problem is trivial and not run).

The [examples](https://davidwozabal.github.io/fast_sddp/examples/index.html) of the documentation specify the test problems of the
paper in full, each with its mathematical formulation, its random data, its lattice and its risk
measures:

1. `brazil50`, `brazil_small`, `brazil_sa100` and `brazil_k1000`:
   [The Brazilian hydro-thermal system](https://davidwozabal.github.io/fast_sddp/examples/brazil.html).
2. `portfolio100` and its variants: [Portfolio](https://davidwozabal.github.io/fast_sddp/examples/portfolio.html). The page documents
   `portfolio100_m20_i50`, the portfolio case of the paper.
3. `gas`: [Gas storage](https://davidwozabal.github.io/fast_sddp/examples/gas_storage.html).
4. `battery`: [Battery](https://davidwozabal.github.io/fast_sddp/examples/battery.html).
5. `aggregate`: [Aggregate planning](https://davidwozabal.github.io/fast_sddp/examples/aggregate_planning.html).
6. `getting_started`: [Inventory](https://davidwozabal.github.io/fast_sddp/examples/inventory.html).

`riskmeasure` is not a test problem of the paper. Its module docstring specifies it.

## Layout

```
benchmarks/
  README.md          this file
  cases/             the case modules
  harness/           the runners, drivers and reports of fast_sddp:
                     common.py (paths, RECALCULATE.json markers, provenance), prepare.py (lattices and
                     evaluation paths), run.py (fast_sddp runner), run_rules.py and continue_rules.py
                     (several stopping rules on one training run, and its continuation),
                     timing.sh, timing_msppy.sh, brazil_budget.sh, ablation.sh, control_variate.sh
                     (drivers), lib.sh (shared driver helpers), preflight.sh (is the machine idle?),
                     footprint_guard.py and disk_guard.py (end a run at a memory or disk limit),
                     salvage_progress.py (the result file of a run that a guard ended),
                     report3.py (timing table), time_to_target.py (time to target, all libraries),
                     brazil_budget.py (bounds at fixed wall times: the Brazilian and the large cases),
                     policy_report.py (policy values at equal wall time), sddpjl_budget_from_policy.py
                     (SDDP.jl's time-budget results from its checkpoint runs), portfolio_fee.py (the
                     portfolio case under three transaction costs), compare_bounds.py (bit-identical
                     bounds across thread counts), quickstart_timing.py (the paper's Listing 1 with
                     phase timings), fetch_sa100.sh (MSPPy's chain SA100 for brazil_sa100)
  sddpjl/            export.py (per-node export for SDDP.jl, MSPPy, StOpt), variants.py, run_sddp.jl,
                     run_sddp_tuned.jl, jl.sh, timing.sh, Project.toml, Manifest.toml
  msppy/             MSPPy runner (see msppy/README.md; contains code derived from MSPPy, BSD 3-Clause)
  stopt/             StOpt runner (see stopt/README.md): stopt_sddp.cpp, build.sh, run_stopt.sh, sweep_nsim.sh,
                     timing.sh, compare.py
  results_m1/        the result files of the paper (see results_m1/README.md)
  tables/, figures/  the scripts that rebuild the tables and figures of the paper
  reproduce/         reruns every run of the paper (see reproduce/README.md)
  results/           where the runners write their result files by default (BENCH_RESULTS)
  data/              generated inputs (not committed)
  logs/              run logs (not committed)
```

## Environment variables

All paths derive from the location of the files; nothing depends on the current directory. These
variables override the defaults or provide what cannot be in the repository:

| variable | meaning | default |
|---|---|---|
| `FAST_SDDP_PYTHON` | directory put in front of `sys.path` to import `fast_sddp` | `<repository>/python` (the in-place build); empty: the installed package |
| `FAST_PYTHON` | Python interpreter with <samp>fast_sddp</samp>'s dependencies (drivers) | `python3` |
| `BRAZIL_CASE_DIR` | directory of the Brazilian case module (`case.py`) and of its data | `<repository>/cases/brazil` |
| `JULIA` | Julia executable | `julia` |
| `JULIA_PROJECT` | Julia project with SDDP.jl | `benchmarks/sddpjl` |
| `JULIA_DEPOT_PATH` | Julia's package depot (Julia's own variable) | Julia's default |
| `MSPPY_PYTHON` | Python interpreter with MSPPy and gurobipy | `python3` |
| `STOPT_SRC`, `STOPT_BUILD` | StOpt source tree and build directory (for `stopt/build.sh`) | none; required to build the runner |
| `STOPT_BIN` | the StOpt runner executable | `benchmarks/stopt/build/stopt_sddp` |
| `STOPT_WORK` | StOpt's archives during a run | `benchmarks/stopt/work` |
| `BENCH_DATA` | generated inputs | `benchmarks/data` |
| `BENCH_RESULTS` | result JSONs and driver logs | `benchmarks/results` |
| `ITERS` | overrides a variant's iteration count (all runners) | the variant's |
| `SEED` | the seed of a run, recorded as `seed`: <samp>fast_sddp</samp>'s optimizer seed, `Random.seed!` in the SDDP.jl runners (whose threaded runs stay unreproducible: `SDDP.Threaded` schedules iterations as threads finish), the forward sampling of serial MSPPy runs (`RandomState([seed, iteration])`) | none (unseeded) |
| `TIME_LIMIT` | time budget in seconds (<samp>fast_sddp</samp>, SDDP.jl, MSPPy): no iteration limit, every summary row kept, no policy evaluation unless `SIM=1` | none |
| `MEM_LIMIT_GB` | memory guard of <samp>fast_sddp</samp>, SDDP.jl and MSPPy runs: the training stops after the iteration in which the peak RSS exceeds it, status `MEMORY_LIMIT` (MSPPy `memory_limit`), `"memory_stop": true` | 12 |
| `NOSIM` | `1` skips the policy evaluation (<samp>fast_sddp</samp>, SDDP.jl, MSPPy) | off (on with `TIME_LIMIT`) |
| `FAST_OPTS` | further `DynamicOptimizer` options of a <samp>fast_sddp</samp> run as JSON, applied last (`lp_options` merged key by key), e.g. for the ablation and the control-variate runs | none |
| `BENCH_ENV` | a file the drivers source first, with the machine's paths (`FAST_PYTHON`, `MSPPY_PYTHON`, `JULIA`, `STOPT_*`) | `~/sddp-bench/env.sh` if it exists |
| `SKIP_CASES` | space-separated cases the timing drivers leave out | none |
| `BENCH_COMMIT`, `BENCH_DIRTY` | commit and uncommitted-changes flag recorded in every result (`provenance`), exported by the drivers (`harness/lib.sh`) | from `git` |

## Installation

The commands below are for Linux (Ubuntu 24.04). The results in `results_m1/` were made on macOS,
set up as described in "macOS (Apple silicon)" below. Install nothing into the system Python;
every library gets its own virtual environment.

### <samp>fast_sddp</samp>

Python 3.11 with <samp>fast_sddp</samp>'s dependencies plus polars and scipy (the results: numpy
2.4.6, pandas 3.0.6, polars 1.44.2, scipy 1.17.1), and <samp>fast_sddp</samp> built as described in
the repository's README:

```
python3.11 -m venv ~/venv-fast && ~/venv-fast/bin/pip install numpy pandas matplotlib polars scipy
cd <repository> && ~/venv-fast/bin/python setup.py build_ext --inplace
export FAST_PYTHON=~/venv-fast/bin/python
```

The harness imports `fast_sddp` from `<repository>/python` (`FAST_SDDP_PYTHON`).

### SDDP.jl

Julia 1.12.7 (from julialang.org, e.g. the tarball or juliaup); `sddpjl/Project.toml` and
`sddpjl/Manifest.toml` pin SDDP.jl 1.15.0, JuMP 1.32.0, MathOptInterface 1.54.0, HiGHS.jl 1.26.0,
Clp.jl 1.4.0, JSON3 1.14.3 and the solver binaries:

```
export JULIA=<path>/julia-1.12.7/bin/julia
$JULIA --project=benchmarks/sddpjl -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

`sddpjl/jl.sh <threads> <script> <args...>` runs Julia with this project.

SDDP.jl + Clp is not in the comparisons. With several threads (`SDDP.Threaded`, one Clp model per
node, solved at the same time) Clp_jll 1.17.11 gave lower bounds far above every other library's on
`brazil_small` (7.77e7 against 5.53e7), while the same run with one thread agreed with them. The
reports leave the `sddpjl_clp_*` results out, also as targets, and `sddpjl/timing.sh` does not run
Clp by default. The runners still accept `clp`.

### MSPPy

MSPPy at its last commit and gurobipy 13.0.3 from pip, whose bundled size-limited license (2000
variables and 2000 constraints per model) suffices only for runs with few cuts; longer runs are
capped (see [msppy/README.md](msppy/README.md)), and the results in `results_m1/` were made under a
full license; gurobipy 12 and 13 are the pip versions whose bundled license is still valid:

```
python3.11 -m venv ~/venv-msppy
~/venv-msppy/bin/pip install "git+https://github.com/lingquant/msppy.git@bdb10ef7a674a673d7838c3efc7ec58c33e431aa" gurobipy==13.0.3
export MSPPY_PYTHON=~/venv-msppy/bin/python
```

(MSPPy pulls numpy, scipy, pandas, scikit-learn and matplotlib; the results: numpy 2.4.6, scipy
1.17.1, pandas 3.0.6, scikit-learn 1.9.1.)

### StOpt

StOpt from git (<https://gitlab.com/stochastic-control/StOpt>, commit
a9c58ff055d6b420e25b470dd7ced5b06863a0f3) with Ubuntu 24.04's GCC 13, CMake 3.28, Boost 1.83,
Eigen 3.4.0, Clp 1.17.9 and nlohmann-json 3.11.3, without MPI and Python bindings:

```
sudo apt-get install cmake g++ libboost-all-dev libeigen3-dev coinor-libclp-dev coinor-libosi-dev \
    coinor-libcoinutils-dev nlohmann-json3-dev zlib1g-dev libbz2-dev
git clone https://gitlab.com/stochastic-control/StOpt.git && git -C StOpt checkout a9c58ff
cmake -S StOpt -B StOpt-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SDDP=ON -DBUILD_MPI=OFF -DBUILD_PYTHON=OFF -DBUILD_DPCUTS=OFF
cmake --build StOpt-build -j 4
export STOPT_SRC=$PWD/StOpt STOPT_BUILD=$PWD/StOpt-build
<repository>/benchmarks/stopt/build.sh   # the runner -> benchmarks/stopt/build/stopt_sddp (STOPT_BIN)
```

The runner links `libStOpt.so` and `libgeners.so` from `STOPT_BUILD/lib` (rpath) and takes the
headers from `STOPT_SRC`; see [stopt/README.md](stopt/README.md).

### macOS (Apple silicon)

The same setup was installed on an Apple M1 with macOS 26, everything outside the system Python:

- Homebrew: `python@3.11`, `juliaup`, `boost`, `eigen@3` (StOpt needs Eigen 3.4), `libomp`
  (OpenMP for Apple clang) and `nlohmann-json`. Homebrew's `clp` is not needed (see StOpt below).
- <samp>fast_sddp</samp>: a venv of Homebrew's Python 3.11 with the packages above (polars pinned to
  1.44.2), built in place with `setup.py build_ext --inplace` (Apple clang, Coin-OR LTO, automatic
  PGO).
- SDDP.jl: `juliaup add 1.12.7`, then `Pkg.instantiate()` as above. `sddpjl/Project.toml` also
  lists Gurobi.jl 1.9.3, whose `Gurobi_jll` ships Gurobi 13.0.3 (the version of the MSPPy runs),
  for `run_sddp.jl ... gurobi`. It needs a Gurobi license (`~/gurobi.lic`).
- MSPPy: install gurobipy first and MSPPy without build isolation, since MSPPy's `setup.py`
  imports gurobipy:
  `pip install gurobipy==13.0.3 setuptools wheel && pip install --no-build-isolation "git+https://github.com/lingquant/msppy.git@bdb10ef7a674a673d7838c3efc7ec58c33e431aa"`.
- StOpt: configure with
  `-DBUILD_TEST=OFF -DEIGEN3_INCLUDE_DIR=$(brew --prefix eigen@3)/include/eigen3 -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include" -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_omp_LIBRARY=$(brew --prefix libomp)/lib/libomp.dylib -DCMAKE_PREFIX_PATH=$(brew --prefix)`
  in addition to the options above. The runner links Clp statically from a prefix that
  <samp>fast_sddp</samp>'s own script builds (Clp 1.17.11, `-O3`, no LTO or PGO):
  `bash build/build_coin_unix.sh <prefix>`, then `COIN_PREFIX=<prefix> stopt/build.sh`.

Peak memory (`maxrss_mb`) is converted from getrusage's bytes on macOS (kilobytes on Linux).

## Preparing the data

`data/` is generated and not committed. For every case, build the lattice, its JSON and the
evaluation paths with <samp>fast_sddp</samp>, then the per-node export (which also writes the
variants for the Julia and MSPPy runners):

```
cd benchmarks
harness/fetch_sa100.sh          # MSPPy's chain SA100 for brazil_sa100 (about 23 MB, into data/msppy_sa100)
for c in brazil50 brazil_small brazil_sa100 brazil_k1000 portfolio100 portfolio100_m20_i50 gas battery aggregate riskmeasure getting_started; do
  $FAST_PYTHON harness/prepare.py $c && $FAST_PYTHON sddpjl/export.py $c
done
```

Per case this writes `data/<case>.fsl` (<samp>fast_sddp</samp>),
`<case>_paths.npy` (the 2000 evaluation paths), `<case>_meta.json`, `<case>.sddpjl.json` (SDDP.jl,
MSPPy, StOpt) and `<case>.variants.json`; each lattice takes seconds. The lattices and paths use
fixed seeds. `portfolio100` builds its market lattice from 200,010 simulated paths of 2 variables
(under a second); `brazil_k1000` has 118,973 nodes (fewer than
1 + 119 x 1,000, since the construction drops nodes that cannot be reached or have no successor)
and an SDDP.jl export of several hundred MB.

The case name `brazil50_k<K>` is `brazil50` with `K` nodes per stage (same problem, variants and
lattice construction; `harness/common.py`, `load_case`), for the scaling runs:

```
for k in 10 20 100 200 500; do $FAST_PYTHON harness/prepare.py brazil50_k$k; done
for k in 10 200; do $FAST_PYTHON sddpjl/export.py brazil50_k$k; done      # the SDDP.jl runs (K = 50 is brazil50)
```

## Running

One run per call; every runner writes `results/<case>/<variant>/<lib>_t<threads>_<tag>.json` and
prints a one-line summary. `ITERS=<n>` shortens a run (smoke tests):

```
$FAST_PYTHON harness/run.py fast  gas neutral 4 mytag
sddpjl/jl.sh 4 sddpjl/run_sddp.jl gas neutral 4 mytag highs        # solver: highs or gurobi (clp: see SDDP.jl)
msppy/run.sh gas neutral 1 mytag                                     # CVAR_FIX=1 for the tie-safe CVaR cuts
NSIM=1600 stopt/run_stopt.sh gas neutral 4 mytag                     # NSIM forward paths per iteration (default 1)
```

`sddpjl/run_sddp.jl` always runs with SDDP.jl's recommended performance settings (JuMP direct mode with
a recovery callback, no numerical stability report) and records them in the result's
`settings`. `sddpjl/run_sddp_tuned.jl` is the same SDDP.jl model for exploration, with the tuning options
of its header (direct mode, cut deletion, HiGHS options, profiling). The SDDP.jl runner compiles on a
separate warm-up model first; its `t_solve` excludes compilation.

Timing drivers (sequential, for an idle machine; they take hours) and correctness passes. The drivers
source `harness/lib.sh`: they read `BENCH_ENV`, cap runs with a portable timeout, keep a Mac awake
(`caffeinate`), write a header line with date, commit, load and machine to their log, and export the
commit for the result files.

| script | what it runs | log |
|---|---|---|
| `harness/preflight.sh` | checks that the machine is idle (CPU idle share, load, power, Low Power Mode, Spotlight, Time Machine) and that the tree is committed, before every batch of runs | stdout |
| `harness/timing.sh` | <samp>fast_sddp</samp>, every case and variant, 4 and 1 threads, seeds 1-3, tags `time_s1`..`time_s3` (unseeded runs: `time1`..`time3`) | `results/timing.log` |
| `sddpjl/timing.sh [solver...]` | SDDP.jl, every case and variant with 4 threads and each solver (default Gurobi, HiGHS), then 1 thread on two cases (`ONE_THREAD=0`: not), tag `time1`, or with `SEEDS` once per seed, tags `time_s<seed>` | `results/sddpjl_timing.log` |
| `harness/brazil_budget.sh [lib...]` | the Brazilian cases under a time budget (brazil50 20 min, brazil_small 5 min), both variants, one seed: <samp>fast_sddp</samp>, SDDP.jl + Gurobi and + HiGHS (4 threads), MSPPy (serial), tags `budget<s>_s<seed>`; report `harness/brazil_budget.py` | `results/budget.log` |
| `harness/ablation.sh` | <samp>fast_sddp</samp> with one option changed per run (`FAST_OPTS`), risk neutral, 4 threads, seeds 1-3, the default (`abl_default_s<seed>`) right before the settings of each seed and case, tags `abl_<setting>_s<seed>` | `results/ablation.log` |
| `harness/run_rules.py` | several stopping rules of the convergence check on one training run of <samp>fast_sddp</samp> (`Sddp::evaluate_stopping_rule`), one result file per rule as `harness/run.py` would write it; `harness/continue_rules.py` continues a run that a limit ended | stdout |
| `harness/control_variate.sh` | the convergence check (gap 5 % and 1 %) without and with the control variate (`CV_ARMS`), seeds 1-10, tags `cv<0/1>_gap<5/1>_s<seed>`; `CV_SIM=1` simulates the stopped policy on the 2000 common paths (`sim_gap`) | `results/control_variate.log` |
| `harness/timing_msppy.sh` | MSPPy serial, every case and variant (tie-safe CVaR cuts), and one 4-process run, tag `time1` | `results/timing_others.log` |
| `msppy/check.sh` | MSPPy correctness pass, tag `check` | `logs/msppy/` |
| `stopt/timing.sh` | StOpt, 4 threads: NSIM = 1 at the variants' iteration counts, then the NSIM sweeps (`stopt/sweep_nsim.sh`), tags `time1_nsim<n>` | `results/timing_stopt.log`, `logs/stopt/` |

The <samp>fast_sddp</samp> correctness runs (tag `check`) are single `run.py` calls at the variant's
iteration count, mostly with 2 threads (`brazil50` neutral: 4).

## Results

`results/<case>/<variant>/<lib>_t<threads>_<tag>.json`, one file per run. Tags: `check`
(correctness at the full iteration count), `time_s<seed>` and `time1`..`time3` (timing runs on the
idle machine, seeded and unseeded), `smoke` (short functional runs), others for individual
investigations; StOpt's runs are `time1_nsim<n>` (NSIM forward paths per iteration).
[results_m1/README.md](results_m1/README.md) lists the tags of the runs of the paper. The fields
common to all libraries:

| field | meaning |
|---|---|
| `lib`, `case`, `variant`, `threads`, `tag`, `iterations` | the configuration |
| `t_import`, `t_lattice`, `t_build` | seconds to import the library, load the lattice, build the problem |
| `t_solve` | seconds of training (the timing figure) |
| `summary` | per summary row: `iteration`, `bound`, `seconds`, `cuts`, `solves` |
| `bound`, `status` | final bound and stopping status |
| `first_stage` | first-stage decisions (most probable root) |
| `t_sim`, `sim_mean`, `sim_se`, `sim_n` | policy evaluation on the 2000 common paths: `sim_mean` and `sim_se` are the mean and the standard error of the discounted path total sum_t discount_factor**t c_t (stage 0 weight 1, the weights of the bound; the plain sum when discount_factor = 1), the same in all runners |
| `t_total`, `maxrss_mb` | process wall time and peak resident memory |

SDDP.jl adds `solver` and `t_warmup`; MSPPy adds `license`, `cvar_fix` and `maxrss_children_mb`;
StOpt adds `config` (NSIM, time cap, target), `stopped_at_target`, `time_capped`, `cpu_solve` and
LP counts (see [stopt/README.md](stopt/README.md#results)). <samp>fast_sddp</samp>
(`harness/run.py`) also stores `sim_mean_undiscounted` and `sim_se_undiscounted` (the plain sum of
the stage costs) and `discount_factor`. Only the Brazilian cases (`brazil50`, `brazil_small`,
`brazil_sa100`, `brazil_k<K>`) are discounted. Every runner also stores `provenance`: the commit
and whether the tree had uncommitted changes, host, CPU and the load averages at the start and the
end of the run.

**Results that need recalculation.** A file `RECALCULATE.json` in a case folder
(`results/<case>/`) marks all result files of the case as made with inputs the case no longer
has. The report scripts skip a marked folder, with one line per case on stderr; with
`--include-stale` they show its results, the case marked `[needs recalculation]`.
`time_to_target.py --target` exits with status 1 for a marked case, so `stopt/sweep_nsim.sh`
refuses to run on it.

Reports (any Python 3; they read `BENCH_RESULTS`, so `BENCH_RESULTS=results_m1` gives the runs of
the paper):

```
cd benchmarks
python3 harness/report3.py                    # timing table fast_sddp / SDDP.jl HiGHS / SDDP.jl Gurobi / MSPPy
python3 harness/time_to_target.py --compact   # seconds to the coarse / fine tolerance, every library (StOpt: best NSIM)
python3 harness/time_to_target.py --stopt     # StOpt's NSIM sweep per case
python3 harness/brazil_budget.py              # bounds after fixed wall times: the Brazilian and the large cases
python3 harness/policy_report.py              # policy values at equal wall time
python3 msppy/compare.py check                # MSPPy check runs against fast_sddp
python3 stopt/compare.py                      # StOpt runs against fast_sddp
```

`time_to_target.py` takes as each case's target its best known bound: the tightest final bound of
its comparison runs (tags `time*`, StOpt's NSIM sweep included). The tolerances are 1e-3 and
1e-4, or 1e-2 and 1e-3 for `brazil_small` and `brazil50` (`NOT_CONVERGED` in the script), which
are compared at fixed wall times instead (`brazil_budget.py`). With `--with-build` the time to a
tolerance also counts the build of the model (and the lattice, for <samp>fast_sddp</samp>), as the
time-to-target table of the paper does. The script reads only the results (and the case's
optimization sense).
