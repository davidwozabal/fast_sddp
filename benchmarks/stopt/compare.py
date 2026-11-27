"""Compares StOpt result files with fast_sddp's (bound at the same iteration and final, sim_mean).
Usage: python3 stopt/compare.py [lib ...] [--tag TAG] [--include-stale]   (default lib: stopt; TAG may be a
comma-separated list). Case folders with RECALCULATE.json are skipped (one line per case on stderr); with
--include-stale they are shown, the case marked [needs recalculation].
Reads BENCH_RESULTS (default benchmarks/results). The NSIM sweep runs stop at a target or a time cap, so
their final bounds are not converged values; an iteration of StOpt (NSIM forward paths) is not one of fast_sddp."""
import glob, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness"))
from common import RESULTS as RES, STALE_OPTION, case_label, result_case, stale_notice  # noqa: E402

argv = sys.argv[1:]
include_stale = STALE_OPTION in argv
marked = stale_notice(include_stale)
tags = None
if "--tag" in argv:
    i = argv.index("--tag")
    tags = argv[i + 1].split(",")
    del argv[i:i + 2]
args = [a for a in argv if not a.startswith("--")]
libs = args or ["stopt"]


def fast_ref(case, variant):
    for name in ("fast_t2_check.json", "fast_t4_check.json", "fast_t4_time1.json"):
        f = os.path.join(RES, case, variant, name)
        if os.path.exists(f):
            return json.load(open(f)), name
    return None, None


def fast_bound_at(fd, it):
    s = fd["summary"]
    best = None
    for i, b in zip(s["iteration"], s["bound"]):
        if i <= it:
            best = b
    return best


rows = []
for lib in libs:
    for f in sorted(glob.glob(os.path.join(RES, "*", "*", lib + "_t*_*.json"))):
        base = os.path.basename(f)
        rest = base[len(lib) + 2:]
        if not rest[0].isdigit():
            continue                      # another lib whose name starts with this one
        if result_case(f) in marked and not include_stale:
            continue
        tag = rest.split("_", 1)[1][:-5]
        if tags and tag not in tags:
            continue
        d = json.load(open(f))
        fd, fname = fast_ref(d["case"], d["variant"])
        fb = fd["bound"] if fd else float("nan")
        fb_it = fast_bound_at(fd, d["iterations"]) if fd else float("nan")
        rel = (d["bound"] - fb) / abs(fb) if fd else float("nan")
        rel_it = (d["bound"] - fb_it) / abs(fb_it) if fd and fb_it else float("nan")
        rows.append((lib, case_label(d["case"], marked), d["variant"], tag, d["iterations"], d["bound"], fb, rel, fb_it, rel_it,
                     d["sim_mean"], d["sim_se"], fd["sim_mean"] if fd else float("nan"), d["t_solve"], d["t_sim"],
                     d.get("lp_failures_train", 0) + d.get("lp_failures_sim", 0), fname))
hdr = ("lib", "case", "variant", "tag", "iters", "bound", "fast_bound", "rel", "fast_bound@it", "rel@it", "sim", "sim_se",
       "fast_sim", "t_solve", "t_sim", "lpfail", "fast_file")
print(" | ".join(hdr))
for r in rows:
    print(" | ".join(("%.8g" % x) if isinstance(x, float) else str(x) for x in r))
