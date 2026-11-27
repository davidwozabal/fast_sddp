"""Time to target: the training wall time each library needs until its bound is within a relative
tolerance of the case's best known bound, read from the summary trajectories in results/.

The best known bound of a case is the tightest final bound of its comparison runs (minimum upper bound
for a maximisation, maximum lower bound for a minimisation): the runs with tags time*, StOpt's
NSIM sweep (time1_nsim<n>) included, not the ablation (abl_*), control-variate (cv*), time-budget
(budget*), scaling (scale*, thr*) or determinism (det*) runs, whose options or stopping rules differ (until
2026-10-28 every run counted, and an ablation run with experience replay set a target no timing run reached).
Smoke, probe and dev runs are excluded. The main tolerance of the converged cases is 1e-3, the finer 1e-4 is for the
appendix; the two cases that did not converge in the runs of the earlier deck (brazil50, brazil_small)
use 1e-2 and 1e-3 of the best bound reached. A run reaches a tolerance at the first summary row whose
bound is within it (bound - best <= tol |best| for a maximisation, best - bound <= tol |best| for a
minimisation). Every runner now records a bound every iteration (fast-sddp and StOpt's NSIM runs always
did, SDDP.jl and MSPPy since 2026-10-28); older SDDP.jl and MSPPy results hold one only every 'interval'
iterations (5-20), so their time is that of the first such row.

The times come from the comparison runs (tags time*). Where a configuration has
seeded runs (tags ending in _s<n>, from SEED), only those count and the median is over the seeds;
otherwise its unseeded repetitions count. The two Brazilian cases are compared at fixed wall times instead
(harness/brazil_budget.py) and are left out of the tables here (not of --stopt and --target).

Usage: python3 harness/time_to_target.py            one line per case and library configuration (median
                                                    over repetitions; StOpt: NSIM = 1 and the best NSIM)
       --variant <v>                                with any of the options below: the variant (default
                                                    neutral; StOpt runs only the risk-neutral variants)
       python3 harness/time_to_target.py --runs     also every run
       python3 harness/time_to_target.py --stopt    StOpt's NSIM sweep (stopt_t4_time1_nsim<n>) per case
       python3 harness/time_to_target.py --md       the summary as a markdown table
       python3 harness/time_to_target.py --compact  one row per case and library (coarse / fine), and peak memory
       python3 harness/time_to_target.py --with-build   with any of the tables above (Table tab:ttt of the paper: with
                                                    --compact): the time to a tolerance counts the model build, so it
                                                    is the time of the first summary row within the tolerance plus
                                                    t_build (plus t_lattice for fast_sddp, the only runner with one).
                                                    Medians over the seeds as without it. StOpt's best NSIM is the one
                                                    with the shortest such time to the coarse tolerance (0.1 % on the
                                                    cases of these tables), not the fine one. --stopt: only its tol1
                                                    and tol2 columns change. Without the option: the training time alone
       python3 harness/time_to_target.py --target <case>   prints '<best bound> <finer tolerance>' (stopt/sweep_nsim.sh)
A case folder with RECALCULATE.json is skipped (one line per case on stderr; --target exits with status 1);
--include-stale (with any of the above) uses it, the case marked [needs recalculation].
Reads BENCH_RESULTS (default benchmarks/results); any Python 3."""
import glob
import json
import os
import re
import statistics
import sys

from common import DATA, RESULTS as RES, STALE_MARKER, STALE_OPTION, case_label, stale_cases, stale_notice

CASES = ["riskmeasure", "getting_started", "gas", "battery", "aggregate"]
BRAZIL = ["brazil_small", "brazil50"]       # in --stopt only (compared at fixed wall times: brazil_budget.py)
SEEDED = re.compile(r"(^|_)s\d+$")         # tags of seeded runs (SEED), e.g. time_s1
NOT_CONVERGED = {"brazil_small", "brazil50"}
SKIP_TAGS = ("smoke", "probe", "dev")
SKIP_LIBS = ("sddpjl_clp_",)        # result files of SDDP.jl + Clp (not in the paper; Clp: README.md, "SDDP.jl"),
                                     # also left out of the best bounds
VARIANT = "neutral"     # main() sets it from --variant
INCLUDE_STALE = False   # main() sets it from --include-stale; False: runs() skips case folders with RECALCULATE.json
WITH_BUILD = False      # main() sets it from --with-build; True: reach() adds build_seconds() and stopt_best() uses the coarse tolerance
_MARKED = None
# configurations, in table order: (column, file prefix, tag prefix); a configuration without a timing run
# falls back to its 'check' runs at the same thread count
CONFIGS = [
    ("fast t1", "fast_t1", "time"),
    ("fast t4", "fast_t4", "time"),
    ("SDDP.jl HiGHS t4", "sddpjl_highs_t4", "time"),
    ("SDDP.jl Gurobi t4", "sddpjl_gurobi_t4", "time"),
    ("SDDP.jl Gurobi t1", "sddpjl_gurobi_t1", "time"),
    ("MSPPy t1", "msppy_cvarfix_t1", "time"),
]


# the optimisation sense of each case (as in its export, BENCH_DATA/<case>.sddpjl.json, which is used when present)
MAXIMIZE = {"riskmeasure": True, "getting_started": True, "gas": True, "battery": True, "aggregate": True,
            "brazil_small": False, "brazil50": False, "brazil_sa100": False, "brazil_k1000": False,
            "portfolio100": True, "portfolio100_f05": True, "portfolio100_f1": True}


def maximize(case):
    f = os.path.join(DATA, case + ".sddpjl.json")
    if os.path.exists(f):
        return json.load(open(f))["maximize"]
    return MAXIMIZE[case]


def marked():
    """{case: marker} of the case folders with RECALCULATE.json (read once)."""
    global _MARKED
    if _MARKED is None:
        _MARKED = stale_cases()
    return _MARKED


def runs(case, variant=None):
    out = []
    if case in marked() and not INCLUDE_STALE:
        return out
    for f in sorted(glob.glob(os.path.join(RES, case, variant or VARIANT, "*.json"))):
        base = os.path.basename(f)[:-5]
        if any(t in base for t in SKIP_TAGS) or base.startswith(SKIP_LIBS):
            continue
        d = json.load(open(f))
        s = d.get("summary")
        if not isinstance(s, dict) or not s.get("iteration"):
            continue
        out.append((base, d))
    return out


def tag_of(base):
    """The tag of a result file's base name <lib>_t<threads>_<tag> (lib may contain underscores)."""
    m = re.match(r".*?_t\d+_(.+)$", base)
    return m.group(1) if m else ""


COMPARISON = re.compile(r"time")              # the tags of the comparison runs (best bound and times)


def best_bound(case, tags=COMPARISON):
    """((bound, file), maximize): the tightest final bound of the runs whose tag matches `tags`."""
    mx = maximize(case)
    vals = [(d["bound"], b) for b, d in runs(case) if tags.match(tag_of(b))]
    if not vals:
        raise SystemExit("%s: no result with a summary%s" % (case, " (its results need recalculation, %s; %s uses them)"
                                                          % (STALE_MARKER, STALE_OPTION) if case in marked() else ""))
    return (min if mx else max)(vals), mx


def tols(case):
    return (1e-2, 1e-3) if case in NOT_CONVERGED else (1e-3, 1e-4)


def build_seconds(d):
    """The model build of a run: t_build, plus t_lattice where the run has one (fast_sddp)."""
    return d["t_build"] + d.get("t_lattice", 0.0)


def reach(d, best, mx, tol):
    """(seconds, iteration, reached): the first summary row within tol, else the last row. WITH_BUILD: the seconds
    include the model build."""
    s = d["summary"]
    extra = build_seconds(d) if WITH_BUILD else 0.0
    for it, b, sec in zip(s["iteration"], s["bound"], s["seconds"]):
        gap = (b - best) if mx else (best - b)
        if gap <= tol * abs(best):
            return sec + extra, it, True
    return d.get("t_solve", s["seconds"][-1]) + extra, s["iteration"][-1], False


def fmt(v):
    if v >= 100:
        return "%.0f" % v
    if v >= 10:
        return "%.1f" % v
    if v >= 1:
        return "%.2f" % v
    return "%.3f" % v


def cell(group, k):
    """group: list of (tag, r1, r2, rss); k = 1 or 2 -> text for the tolerance."""
    reached = [g[k][0] for g in group if g[k][2]]
    if len(reached) == len(group):
        return fmt(statistics.median(reached))
    if reached:
        return "%s (%d of %d runs; others not in %s)" % (
            "/".join(fmt(v) for v in reached), len(reached), len(group),
            "/".join(fmt(g[k][0]) for g in group if not g[k][2]))
    return "not reached in %s" % fmt(max(g[k][0] for g in group))


def stopt_runs(case):
    out = []
    for base, d in runs(case):
        m = re.match(r"stopt_t4_time1_nsim(\d+)$", base)
        if m:
            out.append((int(m.group(1)), base, d))
    return sorted(out)


def stopt_best(case, best, mx, t1, t2):
    """the NSIM with the shortest time to the finer tolerance (then the coarser one, then the bound);
    WITH_BUILD: to the coarser tolerance (then the bound)"""
    cands = []
    for n, base, d in stopt_runs(case):
        if n == 1:
            continue
        r1, r2 = reach(d, best, mx, t1), reach(d, best, mx, t2)
        tail = (d["bound"] - best) * (1 if mx else -1)
        if WITH_BUILD:
            key = (not r1[2], r1[0] if r1[2] else 0., tail)
        else:
            key = (not r2[2], r2[0] if r2[2] else 0., not r1[2], r1[0] if r1[2] else 0., tail)
        cands.append((key, n, base, d, r1, r2))
    return min(cands, key=lambda c: c[0]) if cands else None


def table(case):
    (best, src), mx = best_bound(case)
    t1, t2 = tols(case)
    groups = {}
    for base, d in runs(case):
        for col, prefix, tagp in CONFIGS:
            if not base.startswith(prefix + "_"):
                continue
            tag = base[len(prefix) + 1:]
            if tag.startswith(tagp):
                groups.setdefault(col, []).append((tag, reach(d, best, mx, t1), reach(d, best, mx, t2), d.get("maxrss_mb")))
            elif tag.startswith("check") and tagp == "time":
                groups.setdefault(col + " (check)", []).append((tag, reach(d, best, mx, t1), reach(d, best, mx, t2), d.get("maxrss_mb")))
    for col, g in groups.items():                # seeded runs replace the unseeded repetitions
        if any(SEEDED.search(x[0]) for x in g):
            groups[col] = [x for x in g if SEEDED.search(x[0])]
    rows = []
    for col, _, _ in CONFIGS:
        alt = "MSPPy t2 (check)" if col == "MSPPy t1" else col + " (check)"
        g = groups.get(col) or groups.get(alt)
        if g:
            name = col if col in groups else alt
            rss = [x[3] for x in g if x[3]]
            rows.append((name, len(g), cell(g, 1), cell(g, 2), fmt(statistics.median(rss)) if rss else "-",
                         ",".join(str(x[2][1]) if x[2][2] else "-" for x in g)))
    for n, base, d in stopt_runs(case):
        if n == 1:
            g = [("time1_nsim1", reach(d, best, mx, t1), reach(d, best, mx, t2), d.get("maxrss_mb"))]
            rows.append(("StOpt t4 NSIM=1", 1, cell(g, 1), cell(g, 2), fmt(d["maxrss_mb"]), str(g[0][2][1]) if g[0][2][2] else "-"))
    b = stopt_best(case, best, mx, t1, t2)
    if b:
        _, n, base, d, r1, r2 = b
        g = [("best", r1, r2, d.get("maxrss_mb"))]
        rows.append(("StOpt t4 NSIM=%d" % n, 1, cell(g, 1), cell(g, 2), fmt(d["maxrss_mb"]), str(r2[1]) if r2[2] else "-"))
    return (best, src, mx, t1, t2), rows


def main():
    global INCLUDE_STALE, VARIANT, WITH_BUILD
    INCLUDE_STALE = STALE_OPTION in sys.argv
    WITH_BUILD = "--with-build" in sys.argv
    if "--variant" in sys.argv:
        VARIANT = sys.argv[sys.argv.index("--variant") + 1]
    if "--target" in sys.argv:
        case = sys.argv[sys.argv.index("--target") + 1]
        if case in stale_notice(INCLUDE_STALE, cases=[case]) and not INCLUDE_STALE:
            sys.exit(1)
        (best, _), _ = best_bound(case)
        print("%.17g %g" % (best, tols(case)[1]))
        return
    if WITH_BUILD:
        print("(--with-build: the times include the model build, StOpt's best NSIM is chosen at the coarse tolerance)")
    stale = stale_notice(INCLUDE_STALE, cases=CASES)
    cases = [c for c in CASES if INCLUDE_STALE or c not in stale]
    if "--stopt" in sys.argv:
        for case in cases + [c for c in BRAZIL if INCLUDE_STALE or c not in stale_notice(INCLUDE_STALE, cases=BRAZIL)]:
            (best, src), mx = best_bound(case)
            t1, t2 = tols(case)
            print("== %s (best %.10g; tol %g / %g)" % (case_label(case, stale), best, t1, t2))
            for n, base, d in stopt_runs(case):
                r1, r2 = reach(d, best, mx, t1), reach(d, best, mx, t2)
                s = d["summary"]
                at = []
                for T in (30, 100, 300, 1000):
                    bs = [b for b, sec in zip(s["bound"], s["seconds"]) if sec <= T]
                    at.append("%.1e" % (abs(bs[-1] - best) / abs(best)) if bs and T <= s["seconds"][-1] * 1.0001 + 1e-9 else "-")
                print("   NSIM %5d  tol1 %-9s s it %-5s  tol2 %-9s s it %-5s  iters %-5s t_solve %-8s gap %.1e  gap@30/100/300/1000s %s  %s  rss %s MB" % (
                    n, fmt(r1[0]) + ("" if r1[2] else "*"), r1[1], fmt(r2[0]) + ("" if r2[2] else "*"), r2[1],
                    d["iterations"], fmt(d["t_solve"]), abs(d["bound"] - best) / abs(best), "/".join(at), d.get("status"),
                    fmt(d["maxrss_mb"])))
        print("(* = not reached; the time is the run's training time)")
        return
    if "--compact" in sys.argv:
        # one row per case: seconds to the coarse / fine tolerance per library (median over repetitions)
        cols = ["fast t1", "fast t4", "SDDP.jl HiGHS t4", "SDDP.jl Gurobi t4", "MSPPy", "StOpt t4 best NSIM"]
        print("| case (tolerances) | " + " | ".join(cols) + " |")
        print("|---" * (len(cols) + 1) + "|")
        mem = {}
        for case in cases:
            (best, src, mx, t1, t2), rows = table(case)
            cells = []
            for c in cols:
                r = None
                for row in rows:
                    name = row[0]
                    base = name.replace(" (check)", "")
                    if c == "MSPPy" and name.startswith("MSPPy"):
                        r = row
                    elif c == "StOpt t4 best NSIM" and name.startswith("StOpt t4 NSIM=") and name != "StOpt t4 NSIM=1":
                        r = row
                    elif base == c:
                        r = row
                if r is None:
                    cells.append("")
                    continue
                txt = "%s / %s" % (r[2], r[3])
                if c == "StOpt t4 best NSIM":
                    txt += " (NSIM %s)" % r[0].split("=")[1]
                if r[0].endswith("(check)"):
                    txt += " [check run]"
                if c == "MSPPy" and r[0].startswith("MSPPy t2"):
                    txt += " [2 processes]"
                cells.append(txt)
                mem.setdefault(case, {})[c] = r[4]
            print("| %s (%g / %g) | %s |" % (case_label(case, stale), t1, t2, " | ".join(cells)))
        print()
        print("| case | " + " | ".join(cols) + " |")
        print("|---" * (len(cols) + 1) + "|")
        for case in cases:
            print("| %s | %s |" % (case_label(case, stale), " | ".join(mem.get(case, {}).get(c, "") for c in cols)))
        return
    md = "--md" in sys.argv
    per_run = "--runs" in sys.argv
    for case in cases:
        (best, src, mx, t1, t2), rows = table(case)
        head = "%s (%s, best bound %.10g from %s; tolerances %g / %g%s)" % (
            case_label(case, stale), "max" if mx else "min", best, src, t1, t2,
            "; not converged: tolerances of the best bound reached" if case in NOT_CONVERGED else "")
        if md:
            print("\n**%s**\n\n| configuration | runs | s to %g | s to %g | iterations to %g | peak MB |\n|---|---|---|---|---|---|" % (head, t1, t2, t2))
            for r in rows:
                print("| %s | %d | %s | %s | %s | %s |" % (r[0], r[1], r[2], r[3], r[5], r[4]))
        else:
            print("== " + head)
            for r in rows:
                print("   %-26s n=%d  %-40s %-40s it %-14s rss %s MB" % (r[0], r[1], r[2], r[3], r[5], r[4]))
        if per_run:
            (best_, _), mx_ = best_bound(case)
            for base, d in runs(case):
                print("      %-36s %s %s rss %s" % (base, reach(d, best_, mx_, t1), reach(d, best_, mx_, t2), d.get("maxrss_mb")))


if __name__ == "__main__":
    main()
