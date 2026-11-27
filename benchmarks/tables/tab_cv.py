"""Table tab:cv: the convergence check without (classic) and with the control variate (CV), risk-neutral variants.

Usage: python benchmarks/tables/tab_cv.py [--provenance]

Result files, in <results>/<case>/neutral/, one file per rule and seed, written by harness/run_rules.py:
1. CV: fast_t4_b10_cv1_gap5_s<seed> and fast_t4_b10_cv1_gap1_s<seed>.
2. Classic (the classic check at the level gamma, without spending): fast_t4_b12_cv0_gap5_s<seed> and
   fast_t4_b12_cv0_gap1_s<seed>, except Brazil 120 with 1 %: fast_t4_b12p1_cv0_gap1_s<seed>.
3. Cases and seeds: Inventory (getting_started), Gas storage (gas), Battery (battery), Aggregate planning (aggregate)
   and Brazil 24 (brazil_small) with seeds 1 to 10, Brazil 120 (brazil50) and K = 1,000 (brazil_k1000) with seeds 1
   to 3, K = 1,000 with 5 % only. Every file of a rule counts, also the runs that ended at a limit (ITERATION_LIMIT,
   MEMORY_LIMIT), with their values at the limit.

Columns, each the median over the seeds:
1. rho: stop_variance_ratio of the CV rule, the variance ratio of the control variate at the stop.
2. iterations: the field iterations (the rule's last iteration).
3. test paths in thousands: the sum of sample_size over the rule's tests (fresh_tests).
4. seconds: t_solve, the training until the rule's end plus the seconds of its own tests (t_training + check_seconds).
Rounding half up (a median of ten seeds that ends in .5 rounds up). rho with three significant digits, iterations and
test paths as integers, seconds with one decimal below 100 and as integers from 100 on, {,} as thousands separator.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import re

import _tables as T

LABEL = "tab:cv"
CASES = ["getting_started", "gas", "battery", "aggregate", "brazil_small", "brazil50", "brazil_k1000"]
TOLERANCES = [5, 1]
CV_TAG = "b10_cv1_gap%d"
CLASSIC_TAG = {("brazil50", 1): "b12p1_cv0_gap%d"}       # default "b12_cv0_gap%d"
COLUMNS = ["case", "rho", "iterations classic", "iterations CV", "test paths classic", "test paths CV",
           "seconds classic", "seconds CV"]


def rule_files(case, tag):
    """The per-seed result files of a rule: fast_t4_<tag>_s<seed>.json."""
    pat = re.compile(r"^fast_t4_%s_s\d+$" % re.escape(tag))
    return [T.load(p) for p in T.files(os.path.join(case, "neutral"), prefix="fast_t4") if pat.match(T.base_of(p))]


def stats(rs):
    return {
        "iterations": T.median(d["iterations"] for d in rs),
        "paths": T.median(sum(t["sample_size"] for t in d["fresh_tests"]) for d in rs) / 1000.0,
        "seconds": T.median(d["t_solve"] for d in rs),
    }


def seconds_cell(x):
    return T.Cell(T.fmt_int(x, sep=True) if x >= 100 else T.fmt_fixed(x, 1), x)


def build(argv=()):
    lines = []
    for k, tol in enumerate(TOLERANCES):
        if k:
            lines.append(T.Raw(r"\midrule"))
        lines.append(T.Raw(r"\multicolumn{8}{l}{gap tolerance $%d$\%%} \\" % tol))
        lines.append(T.Raw(r"\addlinespace"))
        for case in CASES:
            cv = rule_files(case, CV_TAG % tol)
            classic = rule_files(case, CLASSIC_TAG.get((case, tol), "b12_cv0_gap%d") % tol)
            if not cv and not classic:
                continue                                # K = 1,000 has no runs with 1 %
            a, b = stats(classic), stats(cv)
            rho = T.median(d["stop_variance_ratio"] for d in cv)
            cells = [T.Cell(T.CASE_LABEL[case]), T.Cell(T.fmt_sci(rho, 2), rho),
                     T.Cell(T.fmt_int(a["iterations"], sep=True), a["iterations"]),
                     T.Cell(T.fmt_int(b["iterations"], sep=True), b["iterations"]),
                     T.Cell(T.fmt_int(a["paths"], sep=True), a["paths"]),
                     T.Cell(T.fmt_int(b["paths"], sep=True), b["paths"]),
                     seconds_cell(a["seconds"]), seconds_cell(b["seconds"])]
            lines.append(T.Row("%d %%: %s" % (tol, T.CASE_LABEL[case]), cells, COLUMNS, nkey=1))
    return lines


if __name__ == "__main__":
    sys.exit(T.main(build))
