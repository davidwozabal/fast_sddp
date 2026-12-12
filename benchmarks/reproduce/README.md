# Rerunning the computations of the paper

`reproduce.sh` reruns every run behind the tables and figures of the paper, with the cases, seeds, threads, iteration
counts, time budgets and options of the paper's runs. It then builds the tables and figures from the new result files
and compares the new runs with the stored ones in `../results_m1/`.

## What a rerun repeats

1. <samp>fast_sddp</samp> is deterministic. For a given seed, a run repeats bit for bit the bound of every iteration, the cuts, the
   LP solves, the stops of the convergence check and the policy values, for any number of threads. This holds on the
   same kind of machine with the same build of <samp>fast_sddp</samp> and Clp, and with per-node bases (the default). Other
   processors, compilers or operating systems can round differently, and over thousands of iterations such
   differences can reach later digits.
2. The stored runs were made from 2026-10-20 to 2026-11-18, each with the version of the library of its day (the
   commit is in its `provenance`). In tests with the current library, most runs of the small cases and the runs of the
   convergence check came out bit for bit the same. On the Brazilian cases the bounds differed from the stored ones by
   up to about 2e-14 (relative) and the mean cost of the policy on the common paths by about 1e-7, since later
   versions round some sums differently.
3. MSPPy runs serially and repeats with a seed and the same version of Gurobi.
4. Not repeated:
   1. times, which depend on the machine and its load
   2. everything measured after a fixed wall time: the time budgets, `tab:policy`, `fig:bounds` and the Brazilian
      columns of `tab:ablation`
   3. SDDP.jl with several threads, whose threads take the iterations as they finish, so a seed does not fix its
      results, and StOpt, whose OpenMP threads do the same
   4. the ablation runs of <samp>fast_sddp</samp> without per-node bases (`pnb0`), where every solve starts from the basis that its
      thread last held. On gas storage their bounds differed from the stored ones by up to 6 % in early iterations
      and by about 2e-6 (relative) at the end.
   5. peak memory

## Steps

| step | runs | tables and figures | time on the M1 |
|---|---|---|---|
| `data` | lattices, evaluation paths and per-node exports of 15 cases | all | minutes |
| `timing` | the variants' iteration counts: <samp>fast_sddp</samp> with 4 and 1 threads and SDDP.jl with Gurobi and HiGHS, seeds 1 to 3, MSPPy, StOpt's sweeps over the number of forward paths | `tab:ttt`, the times of `tab:app_fixed`, the common value of `tab:ablation` | about 8 h |
| `fixed` | the iterations of `tab:app_fixed` with the peak memory, and the portfolio case with 1,000 nodes per stage | the memory and the Portfolio row of `tab:app_fixed` | about 3 h |
| `budget` | training for 300 s to one hour, and the runs of SDDP.jl and MSPPy on Brazil SA100 without a memory guard, cut at 14 GB of footprint | `fig:bounds`, the reference of `tab:policy`, K = 1,000 in `tab:app_scaling` | about 11 h |
| `policy` | training paused at two checkpoints, where the policy is evaluated on the 2,000 common paths | `tab:policy`, `fig:bounds` (SDDP.jl) | about 7 h |
| `ablation` | <samp>fast_sddp</samp> with one design choice changed | `tab:ablation` | about 35 min |
| `scaling` | Brazil 120 with 10 to 1,000 nodes per stage, and with 1, 2, 4 and 8 threads | `tab:app_scaling` | about 1 h |
| `cv` | the convergence check with and without the control variate, seeds 1 to 10 (Brazil 120 and K = 1,000: 1 to 3) | `tab:cv` | about 2 days |
| `quickstart` | the listing of Section 3.7 | `fig:quickstart` | seconds |
| `tables` | the six tables, `fig:bounds` and the comparison with the stored runs | | seconds |

The times are those of the paper's runs. In all about three to four days.

The steps depend on each other:
1. `tab:ablation` takes its common value from the runs of step `timing`.
2. `tab:policy` takes its reference from steps `budget`, `policy` and `timing` (StOpt).
3. `fig:bounds` needs steps `budget` and `policy`, since the risk-neutral time budgets of SDDP.jl are taken from its
   policy runs.

## Use

From any folder:

```bash
benchmarks/reproduce/reproduce.sh all                       # every step
benchmarks/reproduce/reproduce.sh ablation tables           # one table
LIBS=fast benchmarks/reproduce/reproduce.sh timing tables   # fast_sddp only
ONLY='^gas/' benchmarks/reproduce/reproduce.sh timing       # the runs whose result file matches
DRY_RUN=1 benchmarks/reproduce/reproduce.sh all             # lists the runs and their commands
SMOKE=1 benchmarks/reproduce/reproduce.sh all               # every run short, to test the setup
```

1. The results go to `benchmarks/results_reproduce/` (`BENCH_RESULTS`, with `SMOKE=1` `benchmarks/results_smoke/`).
   The stored results in `results_m1/` are never written.
2. A run whose result file exists is skipped, so the script goes on where it stopped. `reproduce.log` in the results
   folder has one start and one end line per run, and `logs/` the output of every run.
3. Step `tables` writes the tables to `tables/`, `fig:bounds` to `figures/` and the comparison to `compare.txt`. A table
   whose runs are missing is reported as such.
4. The setup is that of `../README.md`, "Installation". The memory figures and the K = 1,000 test of SDDP.jl
   (`sddpjl_k1000.sh`) need macOS: `/usr/bin/time -l` measures the physical footprint, and the test samples `top`. On
   Linux, `footprint.py` records the peak resident memory instead.
5. Some runs of SDDP.jl and MSPPy outgrow the 16 GB of the M1 (a footprint of up to 26 GB). macOS then swaps to the
   startup disk, so keep about 30 GB free. The times need an otherwise idle machine.

## Comparison with the stored runs

`compare.py` compares every rerun with the stored run of the same name:

```bash
python3 benchmarks/reproduce/compare.py --tables          # benchmarks/results_reproduce against results_m1
```

1. Bit for bit: the iterations, the status, the bound of every iteration, the cuts and LP solves, the policy values,
   the checkpoints, and for a stopping rule its tests and the variance ratio at the stop.
2. The time ratio of the rerun to the stored run.
3. One line per run that differs, with the first quantity that differs and the largest relative difference of the
   bounds. Runs that are not expected to repeat are marked: time budgets, checkpoints, SDDP.jl with several threads,
   StOpt, and <samp>fast_sddp</samp> without per-node bases with several threads.
4. With `--tables`, every cell of the six tables that differs.

## Differences from the paper's runs

1. The paper's runs were made in batches over four weeks. The script makes them in one go with the current version.
2. The control-variate rules of `tab:cv` (prefix `b10_`) are checked in a training of their own, without the classic
   rules that the paper's training also checked. The training does not depend on the rules it checks, so the files of
   these rules are the same (tested on four cases and three seeds).
3. The peak memory of SDDP.jl and MSPPy with seed 1 on Brazil 120 (risk neutral), Brazil SA100 and the portfolio case
   with 100 nodes comes from runs with the tag `b11_fixed_s1`, which the table prefers. In the paper it comes from
   earlier runs with the same settings (tag `mem_s1`).
4. StOpt's sweeps take their targets and time caps from the stored files (`stopt_configs.py`), since the paper's sweeps
   set them from the results of that time. StOpt's run of one hour on Brazil SA100 uses 400 forward paths per
   iteration, the number that the pilot of the paper chose.
5. The SDDP.jl runs with its default settings in `../results_m1/archive/sddpjl_defaults/`, which only
   `tables/tab_ablation.py --target-2026-10-30` reads, are not repeated, since the runner now always uses SDDP.jl's
   performance settings.
6. The runs of SDDP.jl at K = 10, 50 and 200 go to the folder `batch7_repeat/`, which `tables/tab_app_scaling.py` reads
   (the paper's values come from a repeat on an idle machine).
7. MSPPy's runs on Brazil 24 and Brazil 120 at the variants' iteration counts are unseeded (tag `time1`), as in the
   paper.

## Files

1. `reproduce.sh`: the steps.
2. `compare.py`: the comparison with the stored runs.
3. `footprint.py`: runs a command under `/usr/bin/time` and writes its peak memory into the result file
   (`driver.peak_footprint_mb`).
4. `stopt_configs.py`: the configurations of StOpt's sweeps, read from the stored files.
5. `sddpjl_k1000.sh`: SDDP.jl with 1,000 nodes per stage, one iteration, stopped 47 minutes after the training starts.
