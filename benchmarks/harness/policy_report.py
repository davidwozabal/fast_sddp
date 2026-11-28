"""Policy values at equal wall time: per case and checkpoint, every library's
bound, iterations and policy value on the 2,000 common lattice paths, read from the CHECKPOINTS runs (tags
policy_s<seed>, StOpt policy_s<seed>_nsim<n>, the entry of the run whose checkpoints include it).

The reference of a case is the highest lower bound that any equal-time run of the case reaches within the
case's longer checkpoint: the last summary row at or before it of the policy runs and of the existing
time-budget runs (tags budget*, StOpt's NSIM sweep time1_nsim<n> and its pilot and budget runs). The gaps
are relative to it, (policy value - reference) / |reference| and (reference - bound) / |reference|. The best
library of a checkpoint is the one with the lowest mean cost. The other libraries' paired differences to it
are over the 2,000 paths (all libraries evaluate the same paths): mean, standard error and a one-sided test
at 95 % (mean / SE > 1.645: the library's policy is significantly worse). The evaluated policy is the one
after the first iteration that ends at or after the checkpoint, so its training seconds can exceed the
checkpoint by an iteration (column s).

Usage: python3 harness/policy_report.py [--seed n]   (default 1, reads BENCH_RESULTS, any Python 3)"""
import json
import math
import os
import re
import sys

import time_to_target as tt

CASES = {"brazil_small": (60, 300), "brazil50": (300, 1200), "brazil_sa100": (300, 3600)}
LIBS = [("fast-sddp t4", r"fast_t4_%s$"), ("SDDP.jl HiGHS t4", r"sddpjl_highs_t4_%s$"),
        ("SDDP.jl Gurobi t4", r"sddpjl_gurobi_t4_%s$"), ("MSPPy t1", r"msppy(_cvarfix)?_t1_%s$"),
        ("StOpt t4", r"stopt_t4_%s_nsim(\d+)$")]
EQUAL_TIME = re.compile(r"(budget\d+|policy|time1_nsim|pilot\d+)")
Z95 = 1.6448536269514722         # one-sided 95 %


def bound_within(d, sec):
    """The bound of a run's last summary row at or before `sec` seconds, None without one."""
    s = d["summary"]
    b = [v for v, t in zip(s["bound"], s["seconds"]) if t <= sec]
    return b[-1] if b else None


def reference(case, runs, sec):
    got = [(bound_within(d, sec), b) for b, d in runs if EQUAL_TIME.match(tt.tag_of(b))]
    got = [g for g in got if g[0] is not None]
    return max(got) if got else (None, None)


def mean_se(x):
    n = len(x)
    mu = sum(x) / n
    return mu, math.sqrt(sum((v - mu) ** 2 for v in x) / (n - 1) / n)


def entries(runs, tag, ck):
    """[(library, entry, run, NSIM or None)] at checkpoint ck."""
    out = []
    for name, pat in LIBS:
        for b, d in runs:
            m = re.match(pat % re.escape(tag), b)
            if not m:
                continue
            for e in d.get("checkpoints", []):
                if e["checkpoint"] == ck:
                    out.append((name, e, b, int(m.group(m.lastindex)) if name.startswith("StOpt") else None))
    return out


def pct(v):
    return "%+.2f %%" % (100 * v)


def table(case, seed):
    tt.VARIANT = "neutral"
    runs = tt.runs(case)
    if tt.maximize(case):
        raise SystemExit("%s: the report assumes a minimization (lower bounds)" % case)
    cks = CASES[case]
    ref, src = reference(case, runs, cks[-1])
    tag = "policy_s%d" % seed
    if ref is None:
        return
    print("\n### %s\n\nReference: %.7g, the highest lower bound within %d s (%s).\n" % (case, ref, cks[-1], src))
    for ck in cks:
        es = entries(runs, tag, ck)
        if not es:
            continue
        best = min(es, key=lambda x: x[1]["sim_mean"])
        print("**%s, %d s** (lowest mean cost: %s)\n" % (case, ck, best[0]))
        print("| library | s | iterations | bound | bound gap | policy value (SE) | policy gap | "
              "difference to the best (SE) | worse at 95 % |")
        print("|---|---|---|---|---|---|---|---|---|")
        for name, e, b, n in es:
            lib = name + (" NSIM %d" % n if n else "")
            if e is best[1]:
                diff, sig = "-", "-"
            else:
                mu, se = mean_se([x - y for x, y in zip(e["costs"], best[1]["costs"])])
                diff, sig = "%.4g (%.3g)" % (mu, se), "yes" if mu > Z95 * se else "no"
            print("| %s | %.0f | %d | %.6g | %s | %.6g (%.3g) | %s | %s | %s |" % (
                lib, e["seconds"], e["iteration"], e["bound"], pct((ref - e["bound"]) / abs(ref)), e["sim_mean"],
                e["sim_se"], pct((e["sim_mean"] - ref) / abs(ref)), diff, sig))
        print()
    print("| run | evaluations (s) | training (s) | total (s) | load at the start |")
    print("|---|---|---|---|---|")
    for b, d in runs:
        if not any(re.match(pat % re.escape(tag), b) for _, pat in LIBS):
            continue
        print("| %s | %s | %.0f | %.0f | %s |" % (b, " / ".join("%.0f" % e["t_sim"] for e in d.get("checkpoints", [])),
                                                 d["t_solve"], d["t_total"],
                                                 " ".join(str(x) for x in d["provenance"].get("loadavg_start", []))))


def main():
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1
    for case in CASES:
        if os.path.isdir(os.path.join(tt.RES, case)):
            table(case, seed)


if __name__ == "__main__":
    main()
