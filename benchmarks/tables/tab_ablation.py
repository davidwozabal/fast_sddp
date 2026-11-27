"""Table tab:ablation: the effect of switching off one design choice at a time, risk neutral, four threads.

Usage: python benchmarks/tables/tab_ablation.py [--target-2026-10-30] [--notes] [--provenance]
       --target-2026-10-30  gas storage and aggregate planning with the common values of 2026-10-30, when the table
                            was computed (see below), which reproduces the cells of the paper
       --notes              also prints the comparison of shared and per-node cut pools on the inventory case (the
                            "9 %" of Appendix C) as LaTeX comments

Result files: <results>/<case>/neutral/fast_t4_abl_<setting>_s<seed>, seeds 1 to 3, for gas storage (gas), aggregate
planning (aggregate), Brazil 24 (brazil_small) and Brazil 120 (brazil50), with the settings default, pnb0, steep, scaling,
scr0, icr256, cutsoff, dominance, activity and replay (2026-10-30). The default of a seed ran
right before the settings of that seed.

Definitions:
1. Gas storage and aggregate planning: per seed, the training seconds (without the model build) of the first summary
   row whose bound is within 1e-3 |c| of the common value c, for the setting over those for the default; the cell is
   the median of the three ratios, two decimals. A run that does not reach the tolerance has the ratio infinity, and a
   median of infinity prints "--".
2. The common value c (default): as in tab:ttt, the tightest final bound of the comparison runs of the case, every
   file in <results>/<case>/neutral/ whose tag starts with "time".
   --target-2026-10-30: the common value of 2026-10-30, when the table was made: the comparison runs that existed then,
   i.e. the files above dated before 2026-10-31 (StOpt's runs carry no date and are from 2026-10-21), plus the SDDP.jl
   runs with its default settings, later moved to <results>/archive/sddpjl_defaults/<case>/neutral/ (tags time*, SDDP.jl + Clp left
   out). This gives 2.462916342 (gas) and 11.42546266 (aggregate) instead of 2.462915939 and 11.42542459 today.
3. Brazil 24 and Brazil 120: per seed, the change in % of the setting's lower bound at the default's training time (its
   last summary row at or before the seconds of the default's last summary row) relative to the default's final lower
   bound, positive if better; the cell is the median over the three seeds, with sign and two decimals.
Rounding half up.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import math
import re

import _tables as T

LABEL = "tab:ablation"
SETTINGS = [("pnb0", "per-node bases off"), ("steep", "steepest edge pricing"), ("scaling", "Clp scaling on"),
            ("scr0", "no cut row scaling"), ("icr256", "256 initial cut rows"), None,
            ("cutsoff", "no cut selection"), ("dominance", r"dominance instead of Level~1"),
            ("activity", r"activity instead of Level~1"), None,
            ("replay", "experience replay")]
TIME_CASES = ["gas", "aggregate"]
BOUND_CASES = ["brazil_small", "brazil50"]
SEEDS = (1, 2, 3)
TOL = 1e-3
CUTOFF_2026_10_30 = "2026-10-31"
COLUMNS = ["setting", "gas (time ratio)", "aggregate (time ratio)", "Brazil 24 (bound change %)",
           "Brazil 120 (bound change %)"]


def comparison_bounds(folder):
    """[(final bound, base, date)] of the runs in folder whose tag starts with "time"."""
    out = []
    for b, d in T.runs(folder, tag=lambda t: t.startswith("time")):
        out.append((d["bound"], b, (d.get("provenance") or {}).get("date")))
    return out


def common_value(case, as_of_2026_10_30=False):
    mx = T.MAXIMIZE[case]
    vals = comparison_bounds(os.path.join(case, "neutral"))
    if as_of_2026_10_30:
        vals = [v for v in vals if not v[2] or v[2] < CUTOFF_2026_10_30]
        vals += [v for v in comparison_bounds(os.path.join("archive", "sddpjl_defaults", case, "neutral"))
                 if not v[2] or v[2] < CUTOFF_2026_10_30]
    return (min if mx else max)(vals)[:2]


def ablation(case, setting, seed):
    return T.load(os.path.join(case, "neutral", "fast_t4_abl_%s_s%d.json" % (setting, seed)))


def seconds_to(d, c, mx):
    s = d["summary"]
    for b, sec in zip(s["bound"], s["seconds"]):
        if ((b - c) if mx else (c - b)) <= TOL * abs(c):
            return sec
    return math.inf


def time_cell(case, setting, c):
    mx = T.MAXIMIZE[case]
    ratios = []
    for seed in SEEDS:
        t0 = seconds_to(ablation(case, "default", seed), c, mx)
        ratios.append(seconds_to(ablation(case, setting, seed), c, mx) / t0)
    r = T.median(ratios)
    return T.dash() if math.isinf(r) else T.Cell(T.fmt_fixed(r, 2), r)


def bound_cell(case, setting):
    sign = -1 if T.MAXIMIZE[case] else 1               # positive = better
    changes = []
    for seed in SEEDS:
        s0 = ablation(case, "default", seed)["summary"]
        t0, b0 = s0["seconds"][-1], s0["bound"][-1]
        s = ablation(case, setting, seed)["summary"]
        b = [v for v, t in zip(s["bound"], s["seconds"]) if t <= t0]
        if not b:
            return T.Cell("n/a")
        changes.append(sign * 100 * (b[-1] - b0) / abs(b0))
    x = T.median(changes)
    return T.Cell(T.fmt_signed(x, 2), x)


def build(argv=()):
    old = "--target-2026-10-30" in argv
    targets = {case: common_value(case, old) for case in TIME_CASES}
    for case, (c, src) in targets.items():
        print("%s: common value %.10g (%s)%s" % (case, c, src, ", as of 2026-10-30" if old else ""), file=sys.stderr)
    lines = []
    for item in SETTINGS:
        if item is None:
            lines.append(T.Raw(r"\addlinespace"))
            continue
        setting, label = item
        cells = [T.Cell(label)]
        cells += [time_cell(case, setting, targets[case][0]) for case in TIME_CASES]
        cells += [bound_cell(case, setting) for case in BOUND_CASES]
        lines.append(T.Row(label.replace("~", " "), cells, COLUMNS, nkey=1))
    if "--notes" in argv:
        lines += notes()
    return lines


def notes():
    """Shared against per-node cut pools on the inventory case (getting_started, neutral against neutral_pernode,
    tags time_s<seed>, 200 iterations): the definition of the "9 %" of Appendix C is not recorded, so several are shown."""
    out = []
    c, _ = common_value("getting_started")
    for threads in (4, 1):
        shared = [T.load(os.path.join("getting_started", "neutral", "fast_t%d_time_s%d.json" % (threads, s))) for s in SEEDS]
        pernode = [T.load(os.path.join("getting_started", "neutral_pernode", "fast_t%d_time_s%d.json" % (threads, s)))
                   for s in SEEDS]
        a, b = T.median(d["t_solve"] for d in shared), T.median(d["t_solve"] for d in pernode)
        ta = T.median(seconds_to(d, c, True) for d in shared)
        tb = T.median(seconds_to(d, c, True) for d in pernode)
        out.append("%% shared cut pools, %d thread%s: training %.4f s against %.4f s per node (%.1f %% less); time to "
                   "0.1 %% %.4f s against %.4f s (%.1f %% less, per-node pools %.1f %% longer)"
                   % (threads, "s" if threads > 1 else "", a, b, 100 * (1 - a / b), ta, tb, 100 * (1 - ta / tb),
                      100 * (tb / ta - 1)))
    return [T.Raw(s) for s in out]


if __name__ == "__main__":
    sys.exit(T.main(build))
