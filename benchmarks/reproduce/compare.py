"""Compares rerun result files with the stored results of the paper, run by run, and the tables made from both.

Usage (from any folder, any Python 3):

    python3 benchmarks/reproduce/compare.py [--rerun <folder>] [--stored <folder>] [--tables] [--all]

1. Runs. Every result file of the rerun folder (default benchmarks/results_reproduce) that the stored folder
   (default benchmarks/results_m1) has under the same relative path is compared with it:
   1. Bit for bit: the iterations, the status, the bound of every summary row, the cuts and LP solves of the last
      row, the final bound, the policy value on the common paths (sim_mean, sim_se), the bounds and policy values
      at the checkpoints, and for a rule of the convergence check its tests (iteration, sample size, policy value)
      and the variance ratio at the stop.
   2. The time ratio t_solve(rerun) / t_solve(stored).
   One line per run: "identical" or the first quantity that differs, with the largest relative difference of
   the bounds. --all also prints the identical runs, which are otherwise only counted.
2. Expected differences. The values of a run repeat bit for bit only if its course does not depend on the wall
   time and the run is deterministic: fast-sddp and MSPPy (serial) with a fixed number of iterations or a
   convergence check, on the same kind of machine and with the same build. The lines of the other runs are
   marked: time budgets (TIME_LIMIT), policies at equal wall time (CHECKPOINTS), StOpt (time caps and targets),
   SDDP.jl with several threads (its threads take iterations as they finish) and fast-sddp without per-node bases
   with several threads (every solve starts from the basis that its thread last held).
3. --tables builds the six tables from both folders (benchmarks/tables/make_tables.py) and prints every cell
   that differs. A table whose runs the rerun folder lacks is reported as missing.
The exit status is 0, also when values differ: the report is the result.
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
TABLES = os.path.join(BENCH, "tables")
SCRIPTS = ["tab_ttt", "tab_policy", "tab_cv", "tab_app_fixed", "tab_app_scaling", "tab_ablation"]


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def rel(a, b):
    """Relative difference of two numbers (0 if both are equal, also both NaN or both None)."""
    if a == b:
        return 0.0
    if a is None or b is None:
        return math.inf
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return math.inf
    if math.isnan(a) and math.isnan(b):
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def expected_to_differ(d):
    """Why the values of a run are not expected to repeat, or None."""
    lib = d.get("lib")
    if lib == "stopt":
        return "StOpt"
    if lib == "sddpjl" and (d.get("threads") or 1) > 1:
        return "SDDP.jl threaded"
    if lib == "fast" and (d.get("options") or {}).get("per_node_basis") is False and (d.get("threads") or 1) > 1:
        return "no per-node bases"
    if d.get("time_limit") and not d.get("rules") and not d.get("combined_run"):
        return "time budget"
    if d.get("checkpoints") or d.get("status") == "CHECKPOINTS":
        return "wall-time checkpoints"
    return None


def compare_run(new, old):
    """The differences of two result files of the same run: list of (quantity, largest relative difference)."""
    out = []

    def same(name, a, b):
        if a != b and rel(a, b) != 0.0:
            out.append((name, rel(a, b)))

    same("iterations", new.get("iterations"), old.get("iterations"))
    same("status", new.get("status"), old.get("status"))
    sn, so = new.get("summary") or {}, old.get("summary") or {}
    bn, bo = sn.get("bound") or [], so.get("bound") or []
    k = min(len(bn), len(bo))
    worst = max((rel(bn[i], bo[i]) for i in range(k)), default=0.0)
    if worst or len(bn) != len(bo):
        first = next((i for i in range(k) if rel(bn[i], bo[i])), k)
        out.append(("bound of row %d of %d/%d" % (first + 1, len(bn), len(bo)), worst))
    for key in ("cuts", "solves"):
        a, b = sn.get(key) or [], so.get(key) or []
        if a and b:
            same("%s of the last row" % key, a[-1], b[-1])
    for key in ("bound", "total_solves", "sim_mean", "sim_se", "stop_sample_size", "stop_variance_ratio"):
        same(key, new.get(key), old.get(key))
    cn, co = new.get("checkpoints") or [], old.get("checkpoints") or []
    for i, (a, b) in enumerate(zip(cn, co)):
        for key in ("iteration", "bound", "sim_mean"):
            if rel(a.get(key), b.get(key)):
                out.append(("checkpoint %d %s" % (i + 1, key), rel(a.get(key), b.get(key))))
    tn, to = new.get("fresh_tests") or [], old.get("fresh_tests") or []
    if len(tn) != len(to):
        out.append(("number of tests %d/%d" % (len(tn), len(to)), math.inf))
    for i, (a, b) in enumerate(zip(tn, to)):
        for key in ("iteration", "sample_size", "policy_value"):
            if rel(a.get(key), b.get(key)):
                out.append(("test %d %s" % (i + 1, key), rel(a.get(key), b.get(key))))
                break
    return out


def runs(rerun, stored, show_all):
    files = sorted(p for p in glob.glob(os.path.join(rerun, "**", "*.json"), recursive=True)
                   if not p.endswith(".partial.json"))
    counts = {"identical": 0, "differ": 0, "expected": 0, "new": 0}
    ratios = []
    for p in files:
        relpath = os.path.relpath(p, rerun)
        q = os.path.join(stored, relpath)
        if not os.path.exists(q):
            counts["new"] += 1
            continue
        try:
            new, old = load(p), load(q)
        except (OSError, ValueError) as e:
            print("%-70s unreadable: %s" % (relpath, e))
            continue
        if not isinstance(new, dict) or "lib" not in new:
            continue
        diffs = compare_run(new, old)
        why = expected_to_differ(old)
        t = (new.get("t_solve"), old.get("t_solve"))
        ratio = t[0] / t[1] if t[0] and t[1] else None
        if ratio:
            ratios.append(ratio)
        rtxt = "time %.3f" % ratio if ratio else "time n/a"
        if not diffs:
            counts["identical"] += 1
            if show_all:
                print("%-70s identical      %s" % (relpath, rtxt))
            continue
        counts["expected" if why else "differ"] += 1
        name, worst = diffs[0]
        print("%-70s %-14s %s, largest relative difference %.2g%s"
              % (relpath, "differs" if not why else "(%s)" % why, name, max(w for _, w in diffs), "; " + rtxt))
    print("\nruns: %d identical, %d differ, %d differ as expected (marked), %d not in the stored results"
          % (counts["identical"], counts["differ"], counts["expected"], counts["new"]))
    if ratios:
        ratios.sort()
        print("time ratio rerun / stored: median %.3f, from %.3f to %.3f" % (ratios[len(ratios) // 2], ratios[0],
                                                                         ratios[-1]))


def rows(path):
    """The body rows of a table file: label -> cells."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line.endswith("\\\\"):
                continue
            cells = [c.strip() for c in line[:-2].split("&")]
            out[cells[0]] = cells
    return out


def tables(rerun, stored):
    env = dict(os.environ)
    with tempfile.TemporaryDirectory() as tmp:
        made = {}
        for label, folder in (("stored", stored), ("rerun", rerun)):
            env["BENCH_RESULTS"] = os.path.abspath(folder)
            made[label] = {}
            for s in SCRIPTS:
                r = subprocess.run([sys.executable, "-I", os.path.join(TABLES, s + ".py")], env=env,
                                   capture_output=True, text=True, cwd=tmp)
                if r.returncode != 0:
                    made[label][s] = None
                    if label == "rerun":
                        last = (r.stderr.strip().splitlines() or ["?"])[-1]
                        print("%s: not made from the rerun folder (%s)" % (s, last[:120]))
                    continue
                p = os.path.join(tmp, "%s_%s.tex" % (label, s))
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(r.stdout)
                made[label][s] = p
        for s in SCRIPTS:
            a, b = made["rerun"].get(s), made["stored"].get(s)
            if not a or not b:
                continue
            ra, rb = rows(a), rows(b)
            diffs = []
            for key in rb:
                if key not in ra:
                    diffs.append("%s: row missing" % key)
                    continue
                for j, (x, y) in enumerate(zip(ra[key], rb[key])):
                    if x != y:
                        diffs.append("%s, column %d: stored %s, rerun %s" % (key, j + 1, y, x))
            ncells = sum(len(v) - 1 for v in rb.values())
            print("%s: %s" % (s, "all %d cells equal" % ncells if not diffs
                              else "%d of %d cells differ" % (len(diffs), ncells)))
            for line in diffs:
                print("  " + line)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rerun", default=os.path.join(BENCH, "results_reproduce"))
    ap.add_argument("--stored", default=os.path.join(BENCH, "results_m1"))
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if not os.path.isdir(a.rerun):
        sys.exit("compare: no rerun folder %s" % a.rerun)
    runs(a.rerun, a.stored, a.all)
    if a.tables:
        print()
        tables(a.rerun, a.stored)


if __name__ == "__main__":
    main()
