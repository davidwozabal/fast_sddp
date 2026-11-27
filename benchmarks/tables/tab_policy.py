"""Table tab:policy: gap in % of the value of each library's policy after fixed wall times on the Brazilian cases.

Usage: python benchmarks/tables/tab_policy.py [--seed n] [--provenance]      (default seed 1)

Result files, in <results>/<case>/neutral/ for Brazil 24 (brazil_small, checkpoints 60 and 300 s), Brazil 120 (brazil50,
300 and 1200 s) and Brazil SA100 (brazil_sa100, 300 and 3600 s):
1. The policy runs (SDDP.jl's with its performance settings): fast_t4_policy_s1, sddpjl_highs_t4_policy_s1 (not on SA100),
   sddpjl_gurobi_t4_policy_s1, msppy_cvarfix_t1_policy_s1 and StOpt's stopt_t4_policy_s1_nsim<n> (the file whose
   checkpoints include the time). Each holds, per checkpoint, the mean cost and the 2,000 costs of its policy on the
   common lattice paths (field checkpoints).
2. For the reference: every run of the case whose tag starts with budget<s>, policy, time1_nsim or pilot<s>.

Definitions (those of harness/policy_report.py, plus the stars):
1. Reference of a case: the highest lower bound that any of these runs reaches within the longer checkpoint (the bound
   of its last summary row at or before it).
2. Gap of a policy: (mean cost on the 2,000 paths - reference) / |reference|, in %, two decimals, rounded half up.
3. Bold: the policy with the lowest mean cost. Stars on it: two-sided paired t-tests (Student's t, 1,999 degrees of
   freedom) of every other policy against it on the 2,000 paths; the largest p-value decides: *** below 0.1 %, ** below
   1 %, * below 5 %, none otherwise.
4. "--": the library has no run of the case (SDDP.jl with HiGHS on Brazil SA100).
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import re

import _tables as T

LABEL = "tab:policy"
CASES = [("brazil_small", (60, 300)), ("brazil50", (300, 1200)), ("brazil_sa100", (300, 3600))]
LIBS = [("fast_sddp", r"fast_t4_%s$"), ("SDDP.jl HiGHS", r"sddpjl_highs_t4_%s$"), ("SDDP.jl Gurobi", r"sddpjl_gurobi_t4_%s$"),
        ("MSPPy", r"msppy(?:_cvarfix)?_t1_%s$"), ("StOpt", r"stopt_t4_%s_nsim\d+$")]
COLUMNS = ["case", "minutes"] + [name for name, _ in LIBS]
EQUAL_TIME = re.compile(r"(budget\d+|policy|time1_nsim|pilot\d+)")


def bound_within(d, sec):
    s = d["summary"]
    b = [v for v, t in zip(s["bound"], s["seconds"]) if t <= sec]
    return b[-1] if b else None


def reference(case, sec, mx):
    """(bound, base): the best bound within sec seconds over the equal-time runs of the case."""
    got = []
    for b, d in T.runs(os.path.join(case, "neutral"), tag=lambda t: bool(EQUAL_TIME.match(t))):
        v = bound_within(d, sec)
        if v is not None:
            got.append((v, b))
    return (min if mx else max)(got)


def entries(case, tag, ck):
    """{library: checkpoint entry at ck} of the policy runs with tag."""
    out = {}
    for b, d in T.runs(os.path.join(case, "neutral"), tag=lambda t: t.startswith(tag)):
        for name, pat in LIBS:
            if re.match(pat % re.escape(tag), b):
                for e in d.get("checkpoints", []):
                    if e["checkpoint"] == ck:
                        assert name not in out, (case, ck, name)
                        out[name] = e
    return out


def build(argv=()):
    seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 1
    tag = "policy_s%d" % seed
    lines = []
    for i, (case, cks) in enumerate(CASES):
        if i:
            lines.append(T.Raw(r"\addlinespace"))
        mx = T.MAXIMIZE[case]
        ref, _ = reference(case, cks[-1], mx)
        for j, ck in enumerate(cks):
            es = entries(case, tag, ck)
            best = (max if mx else min)(es, key=lambda name: es[name]["sim_mean"])
            p_max = max(T.paired_t_test(es[name]["costs"], es[best]["costs"])[2] for name in es if name != best)
            cells = [T.Cell("" if j else T.CASE_LABEL[case]), T.Cell("%d" % round(ck / 60))]
            for name, _ in LIBS:
                if name not in es:
                    cells.append(T.dash())
                    continue
                gap = 100 * ((ref - es[name]["sim_mean"]) if mx else (es[name]["sim_mean"] - ref)) / abs(ref)
                text = T.fmt_fixed(gap, 2)
                if name == best:
                    s = T.stars(p_max)
                    text = r"\textbf{%s}" % text + (r"\rlap{$^{%s}$}" % s if s else "")
                cells.append(T.Cell(text, gap))
            lines.append(T.Row("%s %d min" % (T.CASE_LABEL[case], round(ck / 60)), cells, COLUMNS, nkey=2))
    return lines


if __name__ == "__main__":
    sys.exit(T.main(build))
