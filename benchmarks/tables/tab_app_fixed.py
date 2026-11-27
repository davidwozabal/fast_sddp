"""Table tab:app_fixed: training time for a fixed number of iterations, LP solves per second and peak memory.

Usage: python benchmarks/tables/tab_app_fixed.py [--provenance]

Rows: Inventory, Gas storage, Battery, Aggregate planning, Brazil 24, Brazil 120 (risk neutral and CVaR), Brazil SA100
(risk neutral), Portfolio (portfolio100_m20_i50, 1,000 nodes per stage, CVaR) and Portfolio with 100 nodes
(portfolio100, CVaR).

Result files, in <results>/<case>/<variant>/:
1. Times and LP solves: the runs with tags time* (time_s<seed>, seeds 1 to 3, and MSPPy time_s1, or the unseeded time1
   of MSPPy on Brazil 24 and Brazil 120): fast_t1_, fast_t4_, sddpjl_highs_t4_, sddpjl_gurobi_t4_, msppy_cvarfix_t1_.
   A configuration with seeded runs uses only those (as harness/report3.py). The Portfolio row: tags fix100_s<seed>.
2. Peak memory: the peak physical footprint that /usr/bin/time -l measured (driver.peak_footprint_mb), runs with tags
   b11_fixed_s<seed>, and for a seed without such a run its run with tag mem_s<seed> (seed 1 of
   SDDP.jl and MSPPy on Brazil 120 neutral, Brazil SA100 and Portfolio with 100 nodes). The Portfolio row: fix100_s<seed>.
   fast_sddp with 4 threads, SDDP.jl with Gurobi, MSPPy.

Definitions:
1. iterations: the iterations of fast_sddp's runs (SDDP.jl runs three more).
2. Seconds: the median of t_solve over the runs of a configuration, three digits as harness/time_to_target.py prints
   them (no decimals from 100 on, one from 10, two from 1, three below 1), rounded half up.
3. LP solves: the median over fast_sddp's runs with 4 threads of total_solves / t_solve, in thousands, as an integer.
4. Memory: the median of the footprints in MB, as an integer.
5. "--": no runs (SDDP.jl with HiGHS on the three largest rows), or runs that a memory guard ended (status MEMORY_LIMIT:
   SDDP.jl and MSPPy on the Portfolio row).
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _tables as T

LABEL = "tab:app_fixed"
ROWS = [("getting_started", "neutral"), ("getting_started", "cvar"), None,
        ("gas", "neutral"), ("gas", "cvar"), None,
        ("battery", "neutral"), ("battery", "cvar"), None,
        ("aggregate", "neutral"), ("aggregate", "cvar"), None,
        ("brazil_small", "neutral"), ("brazil_small", "cvar"), None,
        ("brazil50", "neutral"), ("brazil50", "cvar"), None,
        ("brazil_sa100", "neutral"),
        ("portfolio100_m20_i50", "cvar"),
        ("portfolio100", "cvar")]
TIME_TAG = {"portfolio100_m20_i50": "fix100"}                      # default "time"
MEM_TAGS = {"portfolio100_m20_i50": ("fix100",)}                   # default ("b11_fixed", "mem"), in this order
TIME_LIBS = ["fast_t1", "fast_t4", "sddpjl_highs_t4", "sddpjl_gurobi_t4", "msppy_cvarfix_t1"]
MEM_LIBS = ["fast_t4", "sddpjl_gurobi_t4", "msppy_cvarfix_t1"]
COLUMNS = ["case", "risk", "iterations", "fast_sddp 1 thread", "fast_sddp 4 threads", "SDDP.jl HiGHS", "SDDP.jl Gurobi",
           "MSPPy", "LP solves (10^3/s)", "memory fast_sddp", "memory SDDP.jl", "memory MSPPy"]


def time_runs(case, variant, prefix):
    tag = TIME_TAG.get(case, "time")
    return [d for _, d in T.seeded_or_all(T.runs(os.path.join(case, variant), prefix=prefix,
                                                 tag=lambda t: t.startswith(tag)))]


def memory_runs(case, variant, prefix):
    """One run per seed: the first of MEM_TAGS with a run of that seed."""
    by_seed = {}
    for tag in MEM_TAGS.get(case, ("b11_fixed", "mem")):
        for p in T.files(os.path.join(case, variant), prefix=prefix, tag=lambda t: t.startswith(tag + "_s")):
            seed = T.seed_of(T.tag_of(T.base_of(p)))
            if seed is not None and seed not in by_seed:
                by_seed[seed] = T.load(p)
    return [by_seed[s] for s in sorted(by_seed)]


def solves_per_second(d):
    n = d.get("total_solves") or (d.get("summary", {}).get("solves") or [None])[-1]
    return n / d["t_solve"]


def build(argv=()):
    lines = []
    first = True
    for row in ROWS:
        if row is None:
            lines.append(T.Raw(r"\addlinespace"))
            first = True
            continue
        case, variant = row
        label = T.CASE_LABEL[case] if first else ""
        first = case not in ("getting_started", "gas", "battery", "aggregate", "brazil_small", "brazil50")
        rs = {lib: time_runs(case, variant, lib) for lib in TIME_LIBS}
        fast4 = rs["fast_t4"]
        iters = T.median(d["iterations"] for d in fast4)
        cells = [T.Cell(label), T.Cell(T.RISK_LABEL[variant]), T.Cell(T.fmt_int(iters), iters)]
        for lib in TIME_LIBS:
            if not rs[lib] or any(T.memory_limited(d) for d in rs[lib]):
                cells.append(T.dash())
                continue
            sec = T.median(d["t_solve"] for d in rs[lib])
            cells.append(T.Cell(T.fmt_3(sec), sec))
        lp = T.median(solves_per_second(d) for d in fast4) / 1000.0
        cells.append(T.Cell(T.fmt_int(lp), lp))
        for lib in MEM_LIBS:
            ms = memory_runs(case, variant, lib)
            if not ms or any(T.memory_limited(d) for d in ms):
                cells.append(T.dash())
                continue
            mb = T.median(d["driver"]["peak_footprint_mb"] for d in ms)
            cells.append(T.Cell(T.fmt_int(mb), mb))
        lines.append(T.Row("%s %s" % (T.CASE_LABEL[case], T.RISK_LABEL[variant]), cells, COLUMNS, nkey=2))
    return lines


if __name__ == "__main__":
    sys.exit(T.main(build))
