# StOpt runner

StOpt (Gevret, Langrené, Lelong, Warin and Maheshwari;
<https://gitlab.com/stochastic-control/StOpt>, LGPL 3) is a C++ library for stochastic control
with, among other methods, two SDDP implementations. This runner uses its **tree version**
(`StOpt/sddp/backwardSDDPTree.h`, `forwardSDDPTree.h`, `SDDPCutTree.h`), in which the
uncertainty is a scenario tree or lattice with node-to-node transition probabilities. It is
Markovian by design: every node has its own cuts, and a cut is the conditional expectation over
the node's children under the transition probabilities. No problem is reduced to stagewise
independence.

The runner is one C++ program, `stopt_sddp.cpp`, that reads the per-node export of
`sddpjl/export.py` (the same input SDDP.jl and MSPPy solve) and implements StOpt's two interfaces:

- **simulator** (`SimulatorSDDPBaseTree`): the lattice as a StOpt tree, written to a geners
  archive. Date 0 is an artificial root that moves to the stage-0 nodes with the lattice's root
  probabilities, dates 1..T are the lattice stages, date T+1 a final date with the final cut 0.
  Node values are labels only; the node-dependent coefficients are in the LPs.
- **optimizer** (`OptimizerSDDPBase`): one Clp LP per (date, node), the export's state slots as
  StOpt's state vector, valid bound `theta >= bound` on the cost-to-go. LPs are cached per
  (thread, date, node) and warm-started (`LPCACHE=1`); within a backward date an LP solved for
  a (state, node) pair is reused (`MEMO=1`).

Training is the loop of StOpt's `backwardForwardSDDPTree` (which does not compile without MPI)
without its convergence test: a backward sweep (`backwardSDDPTree`, new cuts at the states of the
last forward sweep), then a forward sweep (`forwardSDDPTree`, new states). The policy is then
evaluated with StOpt's forward sweep along the 2000 common lattice paths.

## How StOpt is meant to be used: many forward paths per iteration

Each iteration simulates **NSIM** forward paths through the lattice. A forward state yields one cut,
at the node it visited, computed from the LPs of that node's K children. Cuts are stored per node:
they are not shared between the nodes of a stage, and there is no cut selection. One iteration
therefore costs about NSIM x K LP solves per stage for about NSIM new cuts (<samp>fast_sddp</samp>
gets a cut at each of the K nodes of a stage from K LP solves). StOpt also rereads every cut of a
date from its cut archive in every sweep, serially, so large NSIM wins mainly by amortizing this
over more LP work per iteration.

With one path per iteration StOpt converged only on `riskmeasure` and the three-asset portfolio (since replaced) within the
variants' iteration counts. The timing runs therefore sweep NSIM per case (`sweep_nsim.sh`),
from about K/4 up to 256K paths per iteration. Below the best value, smaller NSIM was slower on
every case except `riskmeasure` and that portfolio, where any NSIM from 25 up made no difference.
The NSIM with the shortest time to the fine tolerance (`harness/time_to_target.py`):

| case | nodes per stage K | NSIM run | best NSIM |
|---|---|---|---|
| `riskmeasure` | 100 | 1, 25-400 | any (only the root needs cuts) |
| `getting_started` | 100 | 1, 25-3200 | 3200 (800-3200: 7.0-7.8 s) |
| `gas` | 100 | 1, 25-6400 | 1600 |
| `battery` | 100 | 1, 25-25600 | 6400 |
| `aggregate` | 100 | 1, 25-6400 | 800 (400 for the coarse tolerance) |
| `brazil_small` | 20 | 1, 5-2560 | 640 (320 for the coarse tolerance) |
| `brazil50` | 50 | 1, 13-1600 | 800 |

That is, NSIM of roughly 8K to 64K. StOpt's own tree example
(`test/c++/functional/testGasStorageSDDPTree.cpp`) uses 5 forward paths per iteration. NSIM was
chosen per case with hindsight, on the same targets the comparison reports, so a user without
the answer would have to tune it.

(The `brazil_small` and `brazil50` rows, like the other Brazilian results, come from the earlier
deck of the Brazilian case and have to be re-run with the MSPPy data and the discount factor
0.9906; see [../README.md](../README.md), "What is compared". While `RECALCULATE.json` marks a
case folder, `sweep_nsim.sh` gets no target for the case and `timing.sh` skips its sweeps; re-run
the sweeps last, after the other libraries and after the old files and the marker are deleted, in
the order of [../README.md](../README.md), "Results".)

## Files

| file | what it does |
|---|---|
| `stopt_sddp.cpp` | the runner: export to StOpt tree + optimizer, training, evaluation, result JSON (its header lists every option) |
| `build.sh` | compiles `stopt_sddp.cpp` against a StOpt build |
| `run_stopt.sh` | one run (entry point of the drivers): `run_stopt.sh <case> <variant> <threads> <tag>` |
| `sweep_nsim.sh` | timing runs over NSIM values for one case, each stopping at the case's fine target or a time cap |
| `timing.sh` | the timing pass that made the results (NSIM = 1 runs and the sweeps, four parts) |
| `compare.py` | StOpt results against <samp>fast_sddp</samp>'s (bound, policy value) |

## Building

Install and build StOpt as in [../README.md](../README.md#stopt) (Ubuntu packages, the clone at
commit a9c58ff, CMake with `-DBUILD_SDDP=ON -DBUILD_MPI=OFF -DBUILD_PYTHON=OFF`), then:

```
export STOPT_SRC=<StOpt clone> STOPT_BUILD=<StOpt build directory>
stopt/build.sh                      # from benchmarks/, like all commands here
```

| variable | meaning | default |
|---|---|---|
| `STOPT_SRC` | StOpt source tree (headers and `geners-1.11.0/`) | required |
| `STOPT_BUILD` | StOpt build directory (`lib/libStOpt.so`, `lib/libgeners.so`; used as rpath) | required |
| `STOPT_BIN` | the runner executable (written by `build.sh`, run by `run_stopt.sh`) | `benchmarks/stopt/build/stopt_sddp` |
| `CXX` | C++ compiler | `g++` |

Eigen, Clp, CoinUtils, Boost and nlohmann-json come from the system packages. `build.sh` compiles
the StOpt revision (`git -C $STOPT_SRC rev-parse --short HEAD`) into the program; every result
records it as `version`.

## Running

The inputs are those of SDDP.jl and MSPPy: `BENCH_DATA/<case>.sddpjl.json` and
`<case>.variants.json` from `harness/prepare.py` and `sddpjl/export.py` (see
[../README.md](../README.md#preparing-the-data)). One run:

```
NSIM=1600 stopt/run_stopt.sh gas neutral 4 mytag        # -> results/gas/neutral/stopt_t4_mytag.json
NSIM=1600 TMAX=600 TARGET=2.4629115619720903 STOP_REL=1e-4 INTERVAL=1 stopt/run_stopt.sh gas neutral 4 mytag
ITERS=5 stopt/run_stopt.sh riskmeasure neutral 2 smoke  # smoke test
```

`threads` is the number of OpenMP threads: the LPs of a date are solved in parallel in the
backward sweep, the NSIM paths in the forward sweep; archive I/O and cut creation are serial.
Only the risk-neutral variants run: StOpt's tree SDDP has no risk measure, and the runner exits
with status 2 (`UNSUPPORTED`) on a CVaR variant.

| variable | meaning | default |
|---|---|---|
| `NSIM` | forward lattice paths per iteration | 1 |
| `ITERS` | iteration limit | the variant's |
| `TMAX` | training time cap in seconds (no iteration starts after it) | none |
| `TARGET`, `STOP_REL` | stop once the bound is within `STOP_REL` (relative) of `TARGET` | none |
| `INTERVAL` | a summary row every `INTERVAL` iterations | the variant's (the sweeps: 1) |
| `SEED` | forward sampling seed | 12345 |
| `BENCH_DATA`, `BENCH_RESULTS` | inputs and results | `benchmarks/data`, `benchmarks/results` |
| `STOPT_WORK` | where each run keeps StOpt's geners archives (tree, cuts, visited states; deleted at the end unless `KEEP=1`; the cut archive reached 165 MB on `brazil50`) | `benchmarks/stopt/work` |

`LPCACHE`, `MEMO`, `CUTBUF`, `WORKDIR`, `KEEP`, `FDCHECK` (finite-difference check of the cut
gradients) and `OUTNAME` are described at the top of `stopt_sddp.cpp`. Runs with several threads
are not guaranteed to be bit-reproducible.

**Clp check.** In 0.005-0.3% of the solves Clp reports "optimal" when only its internally scaled
problem is optimal and the unscaled problem is still infeasible (status 0 with secondary status
2-4; the runner also rejects 5, 7 and 8). The duals of such a solution can give an invalid cut
(on a case abandoned since, earlier runs without the check had bounds of 1e12 and more). The runner
solves such an LP again on a freshly built model (dual simplex with presolve, then primal simplex
without scaling). If that fails too, the backward step uses the valid cut `theta >= bound`
instead. The result records
`lp_scaled_only_optimal`, `lp_fresh_retries` and `lp_failures_train` / `lp_failures_sim` (the
status `lp_failures` marks runs where the fallback was used: four runs of that case, 1-2 LPs each).

## Timing

```
stopt/sweep_nsim.sh gas 3200 1600 800      # TMAX (default 2400 s), ADAPT=f: cap later runs at f x the fastest time
stopt/timing.sh                            # the whole pass (hours); stopt/timing.sh 3 runs part 3 only
```

`sweep_nsim.sh` runs 4 threads, a bound every iteration, and stops at the fine tolerance of the
case's best known bound (`harness/time_to_target.py --target <case>`, from the results present)
or at the cap. It writes `results/<case>/neutral/stopt_t4_time1_nsim<n>.json` and the log
`logs/stopt/sweep_<case>_nsim<n>.log`. `timing.sh` documents in its header how the NSIM values
and caps of the stored results were chosen; it logs to `results/timing_stopt.log`. The NSIM = 1
runs (`stopt_t4_time1_nsim1.json`) use the variants' iteration counts and summary intervals
with a 900 s cap.

## Results

`results/<case>/neutral/stopt_t4_time1_nsim<n>.json`, one per case and NSIM, all made with the
runner as it is here (StOpt a9c58ff, 4 OpenMP threads, sequentially on an idle 4-vCPU machine).
Earlier StOpt runs were discarded: those made before the Clp check, and those of an "all nodes"
variant that cut every forward state at every node of its date (<samp>fast_sddp</samp>'s scheme
rather than StOpt's). Besides the common fields of [../README.md](../README.md#results):

| field | meaning |
|---|---|
| `config` | `nsim_per_iteration`, `lpcache`, `memo`, `seed`, `interval`, `time_cap`, `stop` (target, rel), `cut_archive_buffer` |
| `iterations`, `iterations_requested` | iterations done and the limit |
| `stopped_at_target`, `time_capped` | why training stopped (`status`: `target_reached`, `time_limit`, `iteration_limit`, `lp_failures`) |
| `cpu_solve` | process CPU seconds of the training (includes OpenMP spin-waiting) |
| `lp_solves`, `lp_fresh_retries`, `lp_scaled_only_optimal`, `lp_failures_train`, `lp_failures_sim` | LP counts (see the Clp check) |
| `sim_mean_stopt_forward` | the mean returned by StOpt's forward sweep on the evaluation paths |
| `cut_archive_mb`, `version` | size of the cut archive; StOpt revision |

The sweep runs stop at the fine target, so their final bounds are not converged values, and
their summaries hold a bound every iteration where the other libraries report one every 5-20
iterations (which favors StOpt in the time to target). The times exclude the convergence-check
simulation of StOpt's own driver. Reports:

```
python3 harness/time_to_target.py --stopt     # the NSIM sweep per case
python3 harness/time_to_target.py --compact   # time to target of every library, with StOpt's best NSIM
python3 stopt/compare.py [--tag time1_nsim800] # StOpt bounds and policy values against fast_sddp's
```
