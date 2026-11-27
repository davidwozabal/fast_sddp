"""Timing table (tags time*): fast_sddp, SDDP.jl (HiGHS / Gurobi) and MSPPy (with the tie-safe CVaR cuts, the runs msppy_cvarfix_*);
the runs of SDDP.jl + Clp are left out (Clp: README.md, "SDDP.jl"). Training time, bound, peak
memory and LP solves per second
(LP solves of the training over its time; SDDP.jl runs record their solves since 2026-10-23), each the
median over the runs of a configuration: its seeded runs (tags ending in _s<n>) where it has any, else its
unseeded repetitions.
Usage: python harness/report3.py [--include-stale] (reads BENCH_RESULTS). Case folders with RECALCULATE.json
are skipped (one line per case on stderr); with --include-stale they are shown, the case marked
[needs recalculation]."""
import glob, json, re, statistics as st, sys
from collections import defaultdict
from common import RESULTS as R, STALE_OPTION, case_label, result_case, stale_notice
include_stale = STALE_OPTION in sys.argv[1:]
marked = stale_notice(include_stale)
runs = defaultdict(list)
for f in glob.glob(R + "/*/*/*.json"):
    case = result_case(f)
    if case == "archive" or (case in marked and not include_stale):
        continue
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if "lib" not in d or d.get("solver") == "clp" or not str(d.get("tag", "")).startswith("time"):
        continue
    if "_cdm" in f or (d["lib"] == "msppy" and not d.get("cvar_fix")):
        continue
    lib = d["lib"] if d["lib"] != "sddpjl" else "jl-" + d.get("solver", "?")
    runs[(d["case"], d["variant"], d["threads"], lib)].append(d)
SEEDED = re.compile(r"(^|_)s\d+$")
for k, rs in runs.items():                 # seeded runs replace the unseeded repetitions
    if any(SEEDED.search(str(r.get("tag", ""))) for r in rs):
        runs[k] = [r for r in rs if SEEDED.search(str(r.get("tag", "")))]
med = lambda xs: st.median(xs) if xs else float("nan")


def solves_per_s(r):
    n = r.get("total_solves") or (r.get("summary", {}).get("solves") or [None])[-1]
    return n / r["t_solve"] if n else float("nan")
keys = sorted({(c, v, t) for (c, v, t, _) in runs})
libs = ["fast", "jl-highs", "jl-gurobi", "msppy"]
print("| case | variant | thr | iters | " + " | ".join("%s s" % l for l in libs) + " | bounds (" + " / ".join(libs) + ") | MB ("
      + " / ".join(libs) + ") | solves/s (" + " / ".join(libs) + ") | runs |")
print("|---|---|---|---|" + "---|" * len(libs) + "---|---|---|---|")
for (c, v, t) in keys:
    row = [c, v, str(t)]
    it = None
    cells = []
    for l in libs:
        rs = runs.get((c, v, t, l), [])
        if rs:
            it = rs[0]["iterations"]
        cells.append("%.2f" % med([r["t_solve"] for r in rs]) if rs else "")
    b = [med([r["bound"] for r in runs.get((c, v, t, l), [])]) for l in libs]
    m = [med([r.get("maxrss_mb", float("nan")) for r in runs.get((c, v, t, l), [])]) for l in libs]
    sp = [med([solves_per_s(r) for r in runs.get((c, v, t, l), [])]) for l in libs]
    n = [str(len(runs.get((c, v, t, l), []))) for l in libs]
    print("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (case_label(c, marked), v, t, it, " | ".join(cells),
                                                           " / ".join("%.7g" % x for x in b), " / ".join("%.0f" % x for x in m),
                                                           " / ".join("%.0f" % x for x in sp), "/".join(n)))
