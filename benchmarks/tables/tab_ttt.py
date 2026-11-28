"""Table tab:ttt: time to build the model and train it until the optimistic bound is within 0.1 % of the common value.

Usage: python benchmarks/tables/tab_ttt.py [--provenance]

Result files, in <results>/<case>/<variant>/ for Inventory (getting_started), Gas storage (gas), Battery (battery) and
Aggregate planning (aggregate), risk neutral and CVaR:
1. fast_t1_time_s<seed>, fast_t4_time_s<seed>, sddpjl_highs_t4_time_s<seed>, sddpjl_gurobi_t4_time_s<seed>, seeds 1 to 3,
   and msppy_cvarfix_t1_time_s1 (a configuration with seeded runs uses only those, as harness/time_to_target.py).
2. StOpt, risk neutral only: stopt_t4_time1_nsim<n>.

Definitions (those of harness/time_to_target.py --with-build --compact):
1. Common value: the tightest final bound of all comparison runs of the case and variant, i.e. every file whose tag
   starts with "time" (StOpt's runs included), the minimum for these maximizations.
2. Time of a run: the seconds of the first summary row whose bound is within 1e-3 |common value| of the common value,
   plus t_build, plus t_lattice where the run has one (fast_sddp). Seconds of a configuration: the median over its runs.
3. Columns 3 and 4: seconds of fast_sddp with 1 and 4 threads. SDDP.jl and StOpt: multiples of fast_sddp with 4
   threads. MSPPy (serial): a multiple of fast_sddp with 1 thread.
4. StOpt: the number of forward paths per iteration n > 1 with the shortest time (ties: the tighter final bound),
   printed in brackets. Risk neutral only, "--" with CVaR.
5. Formats: seconds as time_to_target.py prints them (three decimals below 1, two below 10), multiples with one
   decimal, rounded half up.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import re

import _tables as T

LABEL = "tab:ttt"
CASES = ["getting_started", "gas", "battery", "aggregate"]
VARIANTS = ["neutral", "cvar"]
TOL = 1e-3
COLUMNS = ["case", "risk", "fast_sddp 1 thread (s)", "fast_sddp 4 threads (s)", "SDDP.jl HiGHS (multiple)",
           "SDDP.jl Gurobi (multiple)", "StOpt (multiple, paths)", "MSPPy (multiple)"]
CONFIGS = [("fast1", "fast_t1"), ("fast4", "fast_t4"), ("highs", "sddpjl_highs_t4"), ("gurobi", "sddpjl_gurobi_t4"),
           ("msppy", "msppy_cvarfix_t1")]
STOPT = re.compile(r"^stopt_t4_time1_nsim(\d+)$")


def comparison_runs(case, variant):
    """[(base, data)] of the comparison runs, the tags time*."""
    return T.runs(os.path.join(case, variant), tag=lambda t: t.startswith("time"))


def common_value(rs, mx):
    """(bound, base) of the tightest final bound of the runs."""
    vals = [(d["bound"], b) for b, d in rs]
    return (min if mx else max)(vals)


def reach(d, best, mx, tol=TOL, build=True):
    """(seconds, reached): the first summary row within tol of best, plus the model build if build."""
    s = d["summary"]
    extra = d["t_build"] + d.get("t_lattice", 0.0) if build else 0.0
    for b, sec in zip(s["bound"], s["seconds"]):
        if ((b - best) if mx else (best - b)) <= tol * abs(best):
            return sec + extra, True
    return d.get("t_solve", s["seconds"][-1]) + extra, False


def config_seconds(rs, prefix, best, mx):
    """Median time of a configuration, None if it has no runs or one of them does not reach the tolerance."""
    group = T.seeded_or_all([(b, d) for b, d in rs if b.startswith(prefix + "_")])
    if not group:
        return None
    times = [reach(d, best, mx) for _, d in group]
    if not all(ok for _, ok in times):
        return None
    return T.median(t for t, _ in times)


def stopt_choice(rs, best, mx):
    """(seconds, n) of StOpt's best number of forward paths n > 1, None without runs."""
    cands = []
    for b, d in rs:
        m = STOPT.match(b)
        if not m or int(m.group(1)) <= 1:
            continue
        sec, ok = reach(d, best, mx)
        tail = (d["bound"] - best) * (1 if mx else -1)
        cands.append(((not ok, sec if ok else 0.0, tail), int(m.group(1)), sec, ok))
    if not cands:
        return None
    _, n, sec, ok = min(cands)
    return (sec, n) if ok else None


def multiple(x, ref):
    return T.Cell(T.fmt_fixed(x / ref, 1), x / ref) if x is not None and ref else T.Cell("n/r")


def build(argv=()):
    lines = []
    for i, case in enumerate(CASES):
        if i:
            lines.append(T.Raw(r"\addlinespace"))
        mx = T.MAXIMIZE[case]
        for j, variant in enumerate(VARIANTS):
            rs = comparison_runs(case, variant)
            best, _ = common_value(rs, mx)
            sec = {key: config_seconds(rs, prefix, best, mx) for key, prefix in CONFIGS}
            cells = [T.Cell("" if j else T.CASE_LABEL[case]), T.Cell(T.RISK_LABEL[variant])]
            for key in ("fast1", "fast4"):
                cells.append(T.Cell(T.fmt_3(sec[key]), sec[key]) if sec[key] is not None else T.Cell("n/r"))
            cells.append(multiple(sec["highs"], sec["fast4"]))
            cells.append(multiple(sec["gurobi"], sec["fast4"]))
            st = stopt_choice(rs, best, mx) if variant == "neutral" else None
            if variant != "neutral":
                cells.append(T.dash())
            elif st is None:
                cells.append(T.Cell("n/r"))
            else:
                cells.append(T.Cell("%s (%d)" % (T.fmt_fixed(st[0] / sec["fast4"], 1), st[1]), st[0] / sec["fast4"]))
            cells.append(multiple(sec["msppy"], sec["fast1"]))
            lines.append(T.Row("%s %s" % (T.CASE_LABEL[case], T.RISK_LABEL[variant]), cells, COLUMNS, nkey=2))
    return lines


if __name__ == "__main__":
    sys.exit(T.main(build))
