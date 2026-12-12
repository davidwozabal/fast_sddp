# The tables of the paper, rebuilt from the result files

One script per table of the paper. Each script prints the table's body rows exactly as the LaTeX source of the paper (`main.tex`)
has them, so that the two can be compared line by line. `make_tables.py` runs all six, writes the rows to `out/<script>.tex` and,
with `--check`, compares them with `main.tex`.

The scripts only read result files (and one log). They do not run the solver or any other script, they do not import the
harness, and they write no `__pycache__`. `../reproduce/` reruns the computations behind the result files, and these scripts
then build the tables from the new files (`BENCH_RESULTS`).

## Commands

From the root of the repository, with Python 3 in isolated mode:

```
python -I benchmarks/tables/make_tables.py --check path/to/main.tex   # all six, compared with main.tex
python -I benchmarks/tables/make_tables.py                            # all six, only written to out/
python -I benchmarks/tables/tab_cv.py                       # one table to stdout (likewise tab_ttt, tab_policy, tab_app_fixed, ...)
python -I benchmarks/tables/tab_cv.py --provenance          # also the files read, grouped by commit (stderr)
python -I benchmarks/tables/tab_ablation.py --target-2026-10-30   # the common values of 2026-10-30 (the cells of the paper)
python -I benchmarks/tables/tab_app_scaling.py --notes      # also the numbers of the text of Appendix B, as LaTeX comments
python -I benchmarks/tables/tab_ablation.py --notes         # also shared against per-node cut pools (the "9 %" of Appendix C)
```

1. The scripts use only the standard library, so any Python 3 works.
2. The results folder is the environment variable `BENCH_RESULTS`, by default `benchmarks/results_m1`, found from the location of the
   scripts.
3. `make_tables.py --check` reports every cell that differs: the table, the row, the column, the value in the paper, the computed
   value and its unrounded value. Rows are aligned by their labels, so a missing or extra row is reported as such. The exit status
   is 0 if everything matches and 1 otherwise. `--target-2026-10-30` is passed on to `tab_ablation.py`, `--out <folder>` writes
   elsewhere.
4. `-h` prints a script's description: files, definitions, formats.

## Conventions of all tables

1. Case folders and labels:

   | folder | label |
   |---|---|
   | getting_started | Inventory |
   | gas | Gas storage |
   | battery | Battery |
   | aggregate | Aggregate planning |
   | brazil_small | Brazil 24 |
   | brazil50 | Brazil 120 |
   | brazil_sa100 | Brazil SA100 |
   | brazil_k1000 | Brazil 120, K = 1,000 |
   | portfolio100_m20_i50 | Portfolio (1,000 nodes per stage) |
   | portfolio100 | Portfolio, 100 nodes |

2. A result file is `<results>/<case>/<variant>/<lib>_t<threads>_<tag>.json`. Files whose names contain smoke, probe or dev, and
   SDDP.jl + Clp (`sddpjl_clp_*`), are never read.
3. Seeds: a configuration with seeded runs (tag ending in `_s<n>`) uses only those, as `harness/time_to_target.py` and
   `harness/report3.py` do.
4. Medians over the runs. Rounding is half up, so a median of ten seeds that ends in .5 rounds up (310.5 to 311).
5. `{,}` is the thousands separator where the paper uses one (tab:cv, the K column of tab:app_scaling).
6. Commit, dirty flag and date are the `provenance` of the result files, which `--provenance` prints. The commits are those of the
   development history of <samp>fast_sddp</samp>, which is not public. The dates below are those of the runs.

## tab:ttt (`tab_ttt.py`)

Files: `<case>/{neutral,cvar}/` of getting_started, gas, battery and aggregate, every file whose tag starts with `time`, 145 in all.

1. `fast_t1_time_s{1,2,3}` and `fast_t4_time_s{1,2,3}`: 2026-10-27.
2. `sddpjl_highs_t4_time_s{1,2,3}` and `sddpjl_gurobi_t4_time_s{1,2,3}`: 2026-11-04/05.
3. `msppy_cvarfix_t1_time_s1`: 2026-10-30.
4. StOpt `stopt_t4_time1_nsim<n>`, risk neutral only, 41 files: 2026-10-21/22.

Definitions (those of `harness/time_to_target.py --with-build --compact`):

1. Common value: the tightest final bound of all these files of the case and variant (the minimum, the cases maximize).
2. Time of a run: the seconds of the first summary row within 1e-3 |common value| of the common value, plus `t_build`, plus
   `t_lattice` where present (<samp>fast_sddp</samp>).
3. Seconds of a configuration: the median over its runs.
4. <samp>fast_sddp</samp> columns: seconds, printed as `time_to_target.py` prints them: three decimals below 1, two from 1, one from 10.
5. SDDP.jl and StOpt: multiples of <samp>fast_sddp</samp> with 4 threads. MSPPy: a multiple of <samp>fast_sddp</samp> with 1 thread. One decimal.
6. StOpt: the number of paths n > 1 with the shortest time (ties go to the tighter final bound), in brackets. With CVaR the cell
   is "--".

## tab:policy (`tab_policy.py`)

Files: `<case>/neutral/` of brazil_small (checkpoints 60 and 300 s), brazil50 (300 and 1,200 s) and brazil_sa100 (300 and
3,600 s).

1. Policy runs, with the mean cost and the 2,000 costs per checkpoint in `checkpoints`:
   1. `fast_t4_policy_s1`, `msppy_cvarfix_t1_policy_s1` and StOpt `stopt_t4_policy_s1_nsim<n>`: 2026-11-01/02.
   2. `sddpjl_highs_t4_policy_s1` (not on SA100) and `sddpjl_gurobi_t4_policy_s1`: 2026-11-05.
2. Reference candidates: every file of the case whose tag starts with `budget<s>`, `policy`, `time1_nsim` or `pilot<s>`, 50 files
   in all.
   1. <samp>fast_sddp</samp> and MSPPy budget runs: 2026-10-27/28 and 2026-10-29/30.
   2. SDDP.jl budget runs: derived from its policy runs.
   3. StOpt: 2026-10-21/22 and 2026-10-29/30.

Definitions:

1. Reference: the highest lower bound that any reference candidate reaches within the longer checkpoint (its last summary row at
   or before it), as `harness/policy_report.py` computes it.
2. Gap: (mean cost on the 2,000 common paths − reference) / |reference|, in %, two decimals. The paper's text says the policy is
   compared with "the optimistic bound at this iteration", but the cells use this common reference.
3. Bold: the lowest mean cost.
4. Stars on the bold cell: a two-sided paired t-test against every other policy on the same 2,000 paths, Student's t with 1,999
   degrees of freedom. The largest p-value decides: `***` below 0.1 %, `**` below 1 %, `*` below 5 %. `policy_report.py` has only
   a one-sided test at 95 %, so the stars are new here.
5. "--": no run (SDDP.jl with HiGHS on Brazil SA100).

## tab:cv (`tab_cv.py`)

Files: `<case>/neutral/`, one file per rule and seed, written by `harness/run_rules.py`. The `*_rules_s*` files hold the training
runs and are not read.

1. CV: `fast_t4_b10_cv1_gap5_s<seed>` and `fast_t4_b10_cv1_gap1_s<seed>`, 109 files: 2026-11-12/13.
2. Classic: `fast_t4_b12_cv0_gap5_s<seed>` and `fast_t4_b12_cv0_gap1_s<seed>`, but `fast_t4_b12p1_cv0_gap1_s<seed>` for Brazil 120
   with 1 %. 109 files: 2026-11-16 to 18.
3. Seeds:
   - 1 to 10 for getting_started, gas, battery, aggregate and brazil_small.
   - 1 to 3 for brazil50 and brazil_k1000.
   - brazil_k1000 with 5 % only.
4. Runs at a limit count with their values at the limit: Brazil 24 classic 1 %, 4 runs at ITERATION_LIMIT, and K = 1,000 classic
   5 %, seed 1 at MEMORY_LIMIT.

Columns, each the median over the seeds:

1. ρ: `stop_variance_ratio` of the CV rule, three significant digits (4.49e-10).
2. Iterations: `iterations`, the rule's last iteration.
3. Test paths in thousands: the sum of `sample_size` over the rule's tests (`fresh_tests`).
4. Seconds: `t_solve` = `t_training` (until the rule's end) + `check_seconds` (its tests). One decimal below 100, integers from
   100 on.

## tab:app_fixed (`tab_app_fixed.py`)

Times and LP solves: the files with tags starting with `time`, seeded runs where there are any, as `harness/report3.py` does.

| files | date |
|---|---|
| `fast_t{1,4}_time_s*` | 2026-10-27, and 2026-11-04/05 on brazil_sa100 and portfolio100 |
| `sddpjl_{highs,gurobi}_t4_time_s*` | 2026-11-04/05 |
| `msppy_cvarfix_t1_time_s1` | 2026-10-30, and 2026-11-04/05 on brazil_sa100 and portfolio100 |
| `msppy_cvarfix_t1_time1` (unseeded) on brazil_small and brazil50 | 2026-10-20 |

The Portfolio row (portfolio100_m20_i50) uses `*_fix100_s*` instead: 2026-11-10. Its SDDP.jl and MSPPy runs ended
at MEMORY_LIMIT and print "--".

Peak memory is `driver.peak_footprint_mb`, the peak physical footprint that `/usr/bin/time -l` measured.

1. Tag `b11_fixed_s<seed>`: 2026-11-15.
2. A seed without such a run uses its run with tag `mem_s<seed>`: 2026-11-06/07. That is
   seed 1 of SDDP.jl and MSPPy on Brazil 120 neutral, Brazil SA100 and Portfolio with 100 nodes.
3. Portfolio row: `fix100_s*`.
4. Memory columns: <samp>fast_sddp</samp> with 4 threads, SDDP.jl with Gurobi, MSPPy.

Definitions:

1. Iterations: those of <samp>fast_sddp</samp>'s runs. SDDP.jl runs three more.
2. Seconds: the median of `t_solve`, formatted as in tab:ttt.
3. LP solves: the median over <samp>fast_sddp</samp>'s 4-thread runs of `total_solves / t_solve`, in
   thousands.
4. Memory: the median footprint in MB. Integers, no thousands separator.

## tab:app_scaling (`tab_app_scaling.py`)

Left part, Brazil 120 risk neutral, 4 threads, seconds per iteration:

1. <samp>fast_sddp</samp>, K = 10 to 500: `brazil50_k<K>/neutral/fast_t4_scale_s1`, or `brazil50/neutral/` for K = 50, 100 iterations,
   `t_solve / iterations`. 2026-10-30.
2. <samp>fast_sddp</samp>, K = 1,000: `brazil_k1000/neutral/fast_t4_budget3600_s1`, the seconds of its summary row of iteration 100, divided
   by 100. 2026-10-30.
3. SDDP.jl with Gurobi, K = 10, 50, 200: `batch7_repeat/<case>/neutral/sddpjl_gurobi_t4_scale_s1`, 53 iterations,
   `t_solve / iterations`. The repeat on the idle machine of 2026-11-05.
   - The files of the same name in the case folders are the first runs, made under load the night before. They give 0.064, 0.342 and 3.075 instead
     of 0.065, 0.34 and 2.47.
   - "--" where there is no run.
4. SDDP.jl, K = 1,000: parsed from `k1000_iter1/k1000.log` (2026-11-06).
   - No iteration ended in the 2,823 s from the start of the training to the stop.
   - The cell prints the paper's claim of 45 minutes, "> 2,700", which this run was made to check.
   - If the log showed an iteration ending earlier, the cell would be its time instead.
5. Formats:
   - <samp>fast_sddp</samp>: three decimals below 1, two from 1 on.
   - SDDP.jl: two decimals, with at least two significant digits (0.065).

Right part: the speed-up `t_solve(1 thread) / t_solve(n threads)`, two decimals, from
`{gas,brazil_small,brazil50}/neutral/fast_t<n>_thr_s1` with n = 1, 2, 4 (2026-10-30). The script warns if the bounds of
the runs with 1, 2, 4 and 8 threads of a case are not bit-identical, the claim of the text. They are.

`--notes` adds the numbers of the Appendix B text, as LaTeX comments:

1. Seconds per iteration: 0.022, 0.60 and 1.2.
2. SDDP.jl over <samp>fast_sddp</samp>: 3.0 and 9.9.
3. SDDP.jl at K = 1,000: top's memory figure 48 GB at the start of the training and 64 GB at the stop (the paper's "about 60 GB").
4. <samp>fast_sddp</samp> at K = 1,000 after one hour: 7,091 MB = 6.9 GB, from `brazil_k1000/neutral/fast_t4_b11_budget3600_s1` (2026-11-15).
5. Four threads reduce the training time by factors of 2.4 to 3.1 (2.37 to 3.10).

## tab:ablation (`tab_ablation.py`)

Files: `<case>/neutral/fast_t4_abl_<setting>_s{1,2,3}` for gas, aggregate, brazil_small and brazil50, settings default, pnb0,
steep, scaling, scr0, icr256, cutsoff, dominance, activity, replay. 120 files, 2026-10-30 13:22 to 14:00.

Definitions (with the common value of 2026-10-30 they reproduce every cell of the table):

1. Gas storage and aggregate planning:
   - Per seed: the training seconds, without the build, of the first summary row within 1e-3 |c| of the common value c, for the
     setting over the default of the same seed.
   - The cell is the median of the three ratios.
   - A run that does not reach the tolerance has the ratio infinity. A median of infinity prints "--".
2. Common value c, by default: the one of tab:ttt, the tightest final bound of the `time*` files of the folder. Today that is
   2.462915939 for gas (`sddpjl_highs_t4_time_s3`) and 11.42542459 for aggregate (`sddpjl_gurobi_t4_time_s3`), both from 2026-11-04/05.
3. `--target-2026-10-30`: the common value of the day the table was made.
   - It uses the `time*` files of the folder dated before 2026-10-31. StOpt's files carry no date and are from 2026-10-21.
   - It adds the SDDP.jl runs with its default settings in `archive/sddpjl_defaults/<case>/neutral/` (2026-10-20 and 2026-10-30).
   - This gives 2.462916342 for gas (`sddpjl_highs_t1_time1`) and 11.42546266 for aggregate (`fast_t1_time_s3`).
   - The gas cells are the same with both values. Four aggregate cells differ (above).
4. Brazil 24 and Brazil 120:
   - Per seed: the change in % of the setting's lower bound at the default's training time, relative to the default's final lower
     bound, positive if better.
   - The bound at that time is the last summary row at or before the seconds of the default's last row.
   - The cell is the median of the three changes, with sign.

`--notes` compares shared and per-node cut pools on the inventory case: `getting_started/neutral` against
`getting_started/neutral_pernode`, `fast_t{1,4}_time_s{1,2,3}`, 2026-10-27. The definition behind the "9 %" of Appendix C is not
recorded. The nearest values:

1. With 4 threads, the time to 0.1 % is 0.0831 s against 0.0907 s. That is 8.4 % less, or per-node pools take 9.2 % longer.
2. The 200 iterations take 0.524 s against 0.584 s, 10.3 % less.

## Files

1. `_tables.py`, the shared helpers:
   - the results folder and JSON loading, with a record of the provenance of every file read
   - the selection of runs by name and tag
   - medians, rounding half up and the number formats
   - the paired t-test
   - the rows, cells and command line
2. `tab_ttt.py`, `tab_policy.py`, `tab_cv.py`, `tab_app_fixed.py`, `tab_app_scaling.py`, `tab_ablation.py`: one table each.
   `build(argv)` returns the rows with their unrounded values, which `make_tables.py` uses.
3. `make_tables.py`: all tables, the files in `out/`, and the check against `main.tex` (`--check`).
4. `out/`: the body rows of the last run of `make_tables.py`.
