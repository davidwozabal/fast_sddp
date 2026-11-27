"""Time-budget results of SDDP.jl taken from its checkpoint runs. A checkpoint run records the bound of every iteration, with the pauses for the policy evaluations left out of
the seconds (sddpjl/run_sddp.jl, CHECKPOINTS), so it is also the trajectory of a time-budget run up to its last
checkpoint. Writes sddpjl_<solver>_t4_budget<last checkpoint>_s<seed>.json next to each
sddpjl_<solver>_t4_policy_s<seed>.json: the run without its per-path costs, marked "derived_from" and with the seconds
at which it paused ("paused_at"). The reports and the bounds figure then read the usual tags. Its peak memory
includes the evaluations ("maxrss_includes_evaluation").

Usage: python3 harness/sddpjl_budget_from_policy.py <case>...   (reads BENCH_RESULTS, any Python 3)"""
import glob
import json
import os
import re
import sys

from common import RESULTS as R


def derive(path):
    d = json.load(open(path))
    cks = d["checkpoints"]
    last = cks[-1]["checkpoint"]
    tag = re.sub(r"^policy", "budget%d" % last, d["tag"])
    out = {k: v for k, v in d.items() if k != "checkpoints"}
    out.update(tag=tag, time_limit=last, status="MEMORY_LIMIT" if d["memory_stop"] else "time_limit",
               derived_from=os.path.basename(path), paused_at=[c["seconds"] for c in cks],
               maxrss_includes_evaluation=True)
    dest = path.replace(d["tag"] + ".json", tag + ".json")
    with open(dest, "w") as f:
        json.dump(out, f)
    print("%s: bound %.6g after %d iterations and %.0f s" % (dest, out["bound"], out["iterations"], out["t_solve"]))


def main():
    for case in sys.argv[1:]:
        files = glob.glob(os.path.join(R, case, "neutral", "sddpjl_*_t4_policy_s*.json"))
        if not files:
            print("%s: no checkpoint run of SDDP.jl" % case)
        for path in sorted(files):
            derive(path)


if __name__ == "__main__":
    main()
