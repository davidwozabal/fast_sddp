"""Prints the configurations of StOpt's timing runs of the paper, one run per line, for reproduce.sh.

Usage: python3 stopt_configs.py [results folder [case...]]   (default benchmarks/results_m1, all cases)

StOpt's timing runs (tags time1_nsim<n>) sweep the number of forward paths per iteration, NSIM, and stop at a target
bound or a time cap. The targets and caps were set from the results that existed when the sweep ran
(stopt/sweep_nsim.sh, stopt/timing.sh), so a rerun takes them from the stored result files instead, which record them
in "config". Each line: case, tag, then the variables of stopt/run_stopt.sh (NSIM, TMAX, ITERS, INTERVAL and, with a
target, TARGET and STOP_REL), as KEY=value pairs. Floats are printed with repr, so the values are exact.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    results = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "results_m1")
    cases = sys.argv[2:] or ["*"]
    files = sorted(p for c in cases for p in glob.glob(os.path.join(results, c, "neutral", "stopt_t4_time1_nsim*.json")))
    for p in files:
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        c = d["config"]
        cap = c["time_cap"]
        env = ["NSIM=%d" % c["nsim_per_iteration"], "TMAX=%s" % (int(cap) if cap == int(cap) else repr(cap)),
               "ITERS=%d" % d["iterations_requested"], "INTERVAL=%d" % c["interval"]]
        stop = c.get("stop")
        if stop:
            env += ["TARGET=%r" % stop["target"], "STOP_REL=%r" % stop["rel"]]
        print(d["case"], d["tag"], " ".join(env))


if __name__ == "__main__":
    main()
