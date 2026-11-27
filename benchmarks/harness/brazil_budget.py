"""The bounds after fixed wall times of the cases compared that way: brazil_small (24 stages) after 30 s,
1 min and 5 min of training, brazil50 (120 stages) after 1, 5 and 20 min, and the large cases brazil_sa100,
portfolio100 and brazil_k1000 (one-hour budgets; portfolio100 with nested CVaR, the others risk neutral) after
1, 5, 20 and 60 min.

Reads the time-budget runs (TIME_LIMIT, tags budget<seconds>_s<seed>) of fast-sddp (4 threads), SDDP.jl with
Gurobi and HiGHS (4 threads) and MSPPy (serial), and StOpt's runs (risk neutral only): its NSIM sweep
(stopt_t4_time1_nsim<n>) and, for the large cases, its pilot and budget runs (stopt_t4_pilot<s>_nsim<n>,
stopt_t4_budget<s>_nsim<n>). The bound of a run at a checkpoint is that of its last summary row at or before it (the
seconds of the training, without import, model building and evaluation). With several seeds the cell is
the median over them. StOpt: the best bound over the NSIM runs at the checkpoint, each run cut there,
with the NSIM. Marks: "*" the run ended before the checkpoint (memory stop, time limit or, for StOpt, its
cap or target; the bound is its last one), "M" a memory stop (MEM_LIMIT_GB) before the checkpoint, "-"
no complete iteration yet. The gap is relative to the best bound of the case and variant over the comparison
runs and the time-budget runs (tags time*, budget*; harness/time_to_target.py, best_bound).

Usage: python3 harness/brazil_budget.py [--variant neutral|cvar]   (default: both; reads BENCH_RESULTS)"""
import re
import statistics
import sys

import time_to_target as tt

CHECKPOINTS = {"brazil_small": (30, 60, 300), "brazil50": (60, 300, 1200), "brazil_sa100": (60, 300, 1200, 3600),
               "portfolio100": (60, 300, 1200, 3600), "portfolio100_f05": (60, 300, 1200, 3600),
               "portfolio100_f1": (60, 300, 1200, 3600), "brazil_k1000": (60, 300, 1200, 3600)}
STOPT = re.compile(r"stopt_t4_(?:time1|pilot\d+|budget\d+)_nsim(\d+)$")
CONFIGS = [("fast-sddp t4", r"fast_t4_budget\d+_s\d+$"), ("SDDP.jl Gurobi t4", r"sddpjl_gurobi_t4_budget\d+_s\d+$"),
           ("SDDP.jl HiGHS t4", r"sddpjl_highs_t4_budget\d+_s\d+$"),
           ("MSPPy t1", r"msppy(_cvarfix)?_t1_budget\d+_s\d+$")]


def at(d, sec):
    """(bound, iteration, ended_before, memory_stop) of a run at `sec` seconds, or None without a row."""
    s = d["summary"]
    rows = [(b, it) for b, it, t in zip(s["bound"], s["iteration"], s["seconds"]) if t <= sec]
    if not rows:
        return None
    ended = s["seconds"][-1] <= sec and len(rows) == len(s["bound"])
    return rows[-1][0], rows[-1][1], ended, ended and bool(d.get("memory_stop"))


def fmt(v, best, mx):
    gap = ((v - best) if mx else (best - v)) / abs(best)
    return "%.5g (%+.2f%%)" % (v, -100 * gap)


def table(case, variant):
    tt.VARIANT = variant
    try:
        (best, src), mx = tt.best_bound(case, tags=re.compile(r"(time|budget)"))
    except SystemExit:                                   # no runs of this case and variant (yet)
        return
    cps = CHECKPOINTS[case]
    print("\n%s %s: best bound %.7g (%s); bound (gap to it) after %s s" % (case, variant, best, src,
                                                                         " / ".join(str(c) for c in cps)))
    print("| library | " + " | ".join("%d s" % c for c in cps) + " | runs |")
    print("|---" * (len(cps) + 2) + "|")
    runs = tt.runs(case)
    for name, pat in CONFIGS:
        rs = [(b, d) for b, d in runs if re.match(pat, b)]
        if not rs:
            continue
        cells = []
        for c in cps:
            vals = [at(d, c) for _, d in rs]
            got = [v for v in vals if v is not None]
            if not got:
                cells.append("-")
                continue
            mark = "M" if any(v[3] for v in got) else "*" if any(v[2] for v in got) else ""
            cells.append(fmt(statistics.median(v[0] for v in got), best, mx) + mark
                         + ("" if len(got) == len(vals) else " (%d of %d)" % (len(got), len(vals))))
        print("| %s | %s | %d |" % (name, " | ".join(cells), len(rs)))
    st = sorted((int(m.group(1)), b, d) for b, d in runs for m in [STOPT.match(b)] if m)
    if st:
        cells = []
        for c in cps:
            cand = [(v, n) for n, _, d in st if n != 1 for v in [at(d, c)] if v is not None]
            if not cand:
                cells.append("-")
                continue
            v, n = (min if mx else max)(cand, key=lambda x: x[0][0])
            cells.append("%s%s NSIM %d" % (fmt(v[0], best, mx), "*" if v[2] else "", n))
        print("| StOpt t4 (best NSIM) | %s | %d |" % (" | ".join(cells), len(st)))


def main():
    variants = [sys.argv[sys.argv.index("--variant") + 1]] if "--variant" in sys.argv else ["neutral", "cvar"]
    for case in CHECKPOINTS:
        for v in variants:
            table(case, v)


if __name__ == "__main__":
    main()
