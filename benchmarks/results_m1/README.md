# Results of the paper, on an Apple M1

This folder holds the result files of the runs from which the tables and figures of the paper are
made. The scripts of [../tables](../tables/README.md) and [../figures](../figures/README.md) read
them, and their READMEs say which files make which table or figure. The public repository holds
only the files that these scripts read.

## The machine and the software

1. A MacBook Pro with an Apple M1 (4 performance and 4 efficiency cores) and 16 GB of memory, on
   AC power. macOS 26.6.2 until 2026-10-22, macOS 27.0.1 from 2026-10-27 on. The runs were made
   from 2026-10-20 to 2026-11-18.
2. One run at a time. The libraries that run in parallel used 4 threads (the performance cores),
   MSPPy ran serially.
3. The software as pinned in [../README.md](../README.md), "Installation". SDDP.jl ran with its
   performance settings, and with Gurobi 13.0.3 (academic license) or HiGHS. MSPPy ran with
   Gurobi 13.0.3 under a full license, without the size limit of the license that comes with pip.
4. Other programs ran during some of the runs. The `provenance` of every result file records the
   load averages at the start and the end of the run. A load above the run's own threads can make
   its times longer. It does not change its bounds, iterations, LP solves or policy values.
5. The commit in the `provenance` of a file refers to the development history of
   <samp>fast_sddp</samp>, which is not public.

## Files

1. `<case>/<variant>/<lib>_t<threads>_<tag>.json`: one run. [../README.md](../README.md),
   "Results", describes the fields.
2. `archive/sddpjl_defaults/<case>/<variant>/`: runs of SDDP.jl with its default settings, made
   before the runs with its performance settings. Only `tables/tab_ablation.py
   --target-2026-10-30` reads them.
3. `batch7_repeat/<case>/neutral/sddpjl_gurobi_t4_scale_s1.json`: the scaling runs of SDDP.jl on
   Brazil 120 with 10, 50 and 200 nodes per stage, repeated on an idle machine. The files of the
   same name in the case folders are the first runs, made under load.
4. `footprint_cut/brazil_sa100/neutral/`: the one-hour runs of SDDP.jl and MSPPy on Brazil SA100
   (tag `b11_budget3600_s1`, no memory guard), cut by `../harness/footprint_cut.py` at the first
   iteration whose physical footprint exceeds 14 GB. `fig:bounds` shows them. The footprint per
   iteration comes from the runs' progress logs in `batch11_progress/`.
5. `k1000_iter1/k1000.log`: the log of one run of SDDP.jl with Gurobi on `brazil_k1000`, one
   iteration with 4 threads, stopped 47 minutes after the training started. No iteration ended by
   then. The log has one line per phase of the run and, once per minute, its memory and the swap.

## Tags

| tag | runs |
|---|---|
| `time_s<seed>`, `time1` | timing runs at the iteration counts of the variants, seeded and unseeded |
| `time1_nsim<n>` | StOpt with n forward paths per iteration |
| `budget<s>_s1` | training for s seconds (`TIME_LIMIT`). SDDP.jl's risk-neutral ones on the Brazilian cases are taken from its `policy_s1` runs (`harness/sddpjl_budget_from_policy.py`, the field `derived_from`) |
| `pilot300_nsim<n>`, `budget3600_nsim400` | StOpt for 300 s with n forward paths, and for one hour with 400 |
| `policy_s1`, `policy_s1_nsim<n>` | training paused at two checkpoints (`CHECKPOINTS`), where the policy is evaluated on the 2,000 common paths |
| `abl_<setting>_s<seed>` | <samp>fast_sddp</samp> with one option changed (`harness/ablation.sh`) |
| `b10_cv1_gap<g>_s<seed>` | the convergence check with the control variate, tolerance g %, one file per rule (`harness/run_rules.py`) |
| `b12_cv0_gap<g>_s<seed>`, `b12p1_cv0_gap1_s<seed>` | the classic convergence check, the same way. `b12p1_` is Brazil 120 at 1 %, with a training run of its own |
| `b11_fixed_s<seed>`, `b11_budget3600_s1`, `mem_s1` | runs whose peak memory footprint `/usr/bin/time -l` measured, in the field `driver` |
| `fix100_s<seed>` | the portfolio case with 1,000 nodes per stage, 100 iterations |
| `nodes_s1` | the portfolio case with 1,000 nodes per stage, one hour |
| `scale_s1` | Brazil 120 with K nodes per stage (`brazil50_k<K>`) |
| `thr_s1` | 1, 2, 4 and 8 threads, with bit-identical bounds |

The prefixes `b10_`, `b11_`, `b12_` and `b12p1_` only keep the files of different runs apart.
