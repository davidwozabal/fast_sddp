"""Compares MSPPy check results with fast_sddp: python msppy/compare.py [tag] [--include-stale]   (reads BENCH_RESULTS)
Case folders with RECALCULATE.json are skipped (one line per case on stderr); with --include-stale they are
shown, the case marked [needs recalculation].
fast reference: fast_t2_check.json, else fast_t4_check.json, else the fast time runs (mean bound /
sim over them, range shown). For license-capped runs the fast bound is read from fast's summary at
the same iteration (nearest summary row not after it)."""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness"))
from common import RESULTS as R, STALE_OPTION, case_label, result_case, stale_notice  # noqa: E402
args = [a for a in sys.argv[1:] if a != STALE_OPTION]
tag = args[0] if args else "check"
include_stale = STALE_OPTION in sys.argv[1:]
marked = stale_notice(include_stale)


def fast_ref(case, variant):
    d = os.path.join(R, case, variant)
    for name in ("fast_t2_check.json", "fast_t4_check.json"):
        if os.path.exists(os.path.join(d, name)):
            return [json.load(open(os.path.join(d, name)))]
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "fast_t*_time*.json")))]


def bound_at(res, it):
    s = res["summary"]
    best = None
    for i, b in zip(s["iteration"], s["bound"]):
        if i <= it:
            best = b
    return best


rows = []
for f in sorted(glob.glob(os.path.join(R, "*", "*", "msppy*_t*_%s.json" % tag))):
    if result_case(f) in marked and not include_stale:
        continue
    a = json.load(open(f))
    refs = fast_ref(a["case"], a["variant"])
    if not refs:
        continue
    it = a["iterations"]
    fb = [bound_at(r, it) if it < r["iterations"] else r["bound"] for r in refs]
    fs = [r["sim_mean"] for r in refs]
    fbm = sum(fb) / len(fb)
    fsm = sum(fs) / len(fs)
    lib = os.path.basename(f).split("_t")[0]
    fsr = refs[0]["first_stage"]
    fsd = max([abs(a["first_stage"][k] - fsr[k]) for k in fsr if k in a["first_stage"]] or [float("nan")])
    rows.append((case_label(a["case"], marked), a["variant"], lib, it, a["bound"], fbm, (a["bound"] - fbm) / abs(fbm), a["sim_mean"], fsm,
                 (a["sim_mean"] - fsm) / abs(fsm), a["sim_se"], a["t_solve"], len(refs),
                 (min(fb), max(fb)) if len(fb) > 1 else None, fsd))
w = max([16] + [len(r[0]) for r in rows])          # the case column; wider for marked cases
print("%-*s %-15s %-13s %5s %15s %15s %10s %13s %13s %9s %8s %8s" % (w, "case", "variant", "lib", "iter", "bound",
                                                                   "fast bound", "rel diff", "sim", "fast sim", "sim rel",
                                                                   "sim se", "t_solve") + " fs-diff")
for r in rows:
    print("%-*s %-15s %-13s %5d %15.9g %15.9g %10.2e %13.7g %13.7g %9.2e %8.2g %8.1f %8.1e%s" % ((w,) + r[:12] + (r[14],) + (
        "" if r[13] is None else "  (fast: %d runs, bound range %.6g..%.6g)" % (r[12], r[13][0], r[13][1]),)))
