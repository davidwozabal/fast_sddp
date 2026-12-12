# MSPPy runner

MSPPy (Ding, Ahmed and Shapiro; <https://github.com/lingquant/msppy>, BSD 3-Clause, last commit
bdb10ef, May 2021) solves the per-node export of `sddpjl/export.py` as an `MSLP` with Markov-chain
uncertainty, with Gurobi from pip.

| file | what it does |
|---|---|
| `build_msppy.py` | export (`BENCH_DATA/<case>.sddpjl.json`) to an MSPPy `MSLP`: one stage per lattice stage, the Markov states are the vectors of a stage's node-dependent coefficients, the export's state slots are MSPPy state variables, nested CVaR through `set_AVaR(method="direct")` |
| `run_msppy.py` | one run: build, `SDDP.solve` for the iteration count, first-stage decisions, evaluation on the 2000 common lattice paths, result JSON `msppy[_cvarfix]_t<threads>_<tag>.json` |
| `run.sh` | entry point used by the drivers (`MSPPY_PYTHON`, `FIT=1` by default) |
| `check.sh` | the correctness pass (tag `check`, 2 processes) |
| `compare.py` | MSPPy check results against <samp>fast_sddp</samp>'s |
| `measure_fix.py` | `CVAR_FIX=1`: MSPPy's `Expectation_AVaR` with the CVaR tail chosen by sort position (MSPPy puts every child tied with the value at risk into the tail, which gives invalid cuts when child values tie); `TIE_COUNT=1` counts the cut computations the fix changes |
| `compat.py` | MSPPy's `StochasticModel.addConstr` with the one gurobipy call changed for gurobipy 12 and later (the pip versions whose bundled size-limited license is still valid) |
| `LICENSE.msppy` | MSPPy's license |

**Attribution.** `measure_fix.py` is derived from `msppy/utils/measure.py` (function
`Expectation_AVaR`) and `compat.py` contains the body of `StochasticModel.addConstr` from
`msppy/sp.py`, both from MSPPy, Copyright (c) 2019, Lingquan Ding, distributed under the BSD
3-Clause License reproduced in [LICENSE.msppy](LICENSE.msppy). The changes are marked in the files.

**License limit.** The Gurobi license bundled with pip's gurobipy allows 2000 variables and 2000
linear constraints per model; every cut is a constraint. A run that would exceed it stops with a
message, or, with `FIT=1` (the default of `run.sh`), runs the largest iteration count that fits
and records `license_capped_from` in the result. `run_msppy.py` detects the license type before the run (a test model with 2001 constraints)
and records it as `license.limit` (2000, or `null` for a full license such as an academic
`~/gurobi.lic`). Under a full license nothing is capped.

**macOS.** MSPPy hands its Gurobi models to its worker processes by fork (its evaluation always
starts one); `run_msppy.py` therefore selects the start method `fork`, the default on Linux, since
macOS defaults to `spawn`, which cannot pickle the models.
