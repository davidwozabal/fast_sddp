"""Shared paths and helpers of the benchmark harness.

Imported by the Pythons of fast_sddp and of MSPPy, so there are no library
imports at module level. All paths derive from the location of this file or from environment
variables (see ../README.md):

  BENCH_DATA        lattices, exports and evaluation paths      (default <benchmarks>/data)
  BENCH_RESULTS     result JSONs                                 (default <benchmarks>/results)
  FAST_SDDP_PYTHON  directory put in front of sys.path to import fast_sddp
                    (default <repository>/python; set it empty to use an installed fast_sddp)

A case folder of BENCH_RESULTS that contains RECALCULATE.json holds results that need recalculation
(../README.md, "Results"): the report scripts skip it, with one line per case from stale_notice, unless
they are called with --include-stale; then they show its rows with the case name marked STALE_LABEL.
"""
import glob
import importlib
import json
import os
import re
import sys

HARNESS = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HARNESS)                 # benchmarks/
REPO = os.path.dirname(BENCH)                    # the fast-sddp repository
DATA = os.environ.get("BENCH_DATA") or os.path.join(BENCH, "data")
RESULTS = os.environ.get("BENCH_RESULTS") or os.path.join(BENCH, "results")
EVAL_PATHS = 2000
EVAL_SEED = 7
STALE_MARKER = "RECALCULATE.json"
STALE_OPTION = "--include-stale"
STALE_LABEL = "[needs recalculation]"

for _p in (BENCH, HARNESS):                      # BENCH: the `cases` package
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_case(name):
    """The case module cases.<name>; brazil50_k<K> (or brazil_k<K>) is brazil50 with K nodes per stage,
    portfolio100_f05 and portfolio100_f1 are portfolio100 with a transaction cost of 0.5 % and 1 %."""
    m = re.fullmatch(r"brazil(?:50)?_k(\d+)", name)
    if m:
        return importlib.import_module("cases.brazil50").with_nodes(int(m.group(1)))
    m = re.fullmatch(r"portfolio100_f(05|1)", name)
    if m:
        return importlib.import_module("cases.portfolio100").with_fee({"05": 0.005, "1": 0.01}[m.group(1)])
    return importlib.import_module("cases." + name)


def data_base(case_name):
    return os.path.join(DATA, case_name)


def stale_cases(results=None):
    """{case: marker} for every case folder of the results that contains RECALCULATE.json. The marker is
    the file's content (empty if unreadable) plus "n_files", the number of result JSONs in the folder."""
    results = results or RESULTS
    out = {}
    for f in sorted(glob.glob(os.path.join(results, "*", STALE_MARKER))):
        folder = os.path.dirname(f)
        try:
            with open(f) as fh:
                marker = json.load(fh)
        except (OSError, ValueError):
            marker = None
        marker = dict(marker) if isinstance(marker, dict) else {}
        marker["n_files"] = sum(1 for root, _, names in os.walk(folder) for n in names
                                if n.endswith(".json") and n != STALE_MARKER)
        out[os.path.basename(folder)] = marker
    return out


def stale_notice(include=False, cases=None, results=None):
    """Prints (to stderr) one line per marked case folder (only those in `cases`, if given) and returns
    {case: marker} of all of them. include: the caller shows these results, marked, instead of skipping them."""
    marked = stale_cases(results)
    for case, m in marked.items():
        if cases is not None and case not in cases:
            continue
        sys.stderr.write("%s: %d result files need recalculation (%s)%s: %s\n" % (
            case, m["n_files"], STALE_MARKER, ", included and marked %s" % STALE_LABEL if include else "",
            m.get("reason", "no reason given")))
    return marked


def result_case(path, results=None):
    """The case of a result file: its first path component below the results folder."""
    return os.path.relpath(path, results or RESULTS).split(os.sep)[0]


def case_label(case, marked):
    """The case name as the reports print it: with STALE_LABEL if the case is in `marked`."""
    return "%s %s" % (case, STALE_LABEL) if case in marked else case


def provenance():
    """Commit, machine and load of a run, stored in every result file ("provenance"). The commit and its
    dirty flag come from BENCH_COMMIT / BENCH_DIRTY (exported by the drivers, harness/lib.sh), else from git."""
    import platform
    import subprocess

    def out(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""
    commit = os.environ.get("BENCH_COMMIT") or out("git", "-C", REPO, "rev-parse", "HEAD") or "unknown"
    dirty = os.environ.get("BENCH_DIRTY")
    if dirty is None:
        dirty = "1" if out("git", "-C", REPO, "status", "--porcelain", "--untracked-files=no", "--", ".",
                           ":(exclude)benchmarks/results", ":(exclude)benchmarks/results_m1") else "0"
    cpu = out("sysctl", "-n", "machdep.cpu.brand_string") if sys.platform == "darwin" else ""
    if not cpu and os.path.exists("/proc/cpuinfo"):
        cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
    import time
    return {"commit": commit, "dirty": dirty == "1", "host": platform.node(), "platform": platform.platform(),
            "cpu": cpu, "cpus": os.cpu_count(), "python": platform.python_version(),
            "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "loadavg_start": [round(x, 2) for x in os.getloadavg()]}


def end_provenance(prov):
    """Adds the load averages at the end of the run to a provenance() record."""
    prov["loadavg_end"] = [round(x, 2) for x in os.getloadavg()]
    return prov


def checkpoints_env():
    """The checkpoints of CHECKPOINTS (comma-separated training seconds), sorted, [] without it."""
    v = os.environ.get("CHECKPOINTS", "").strip()
    return sorted(float(x) for x in v.split(",")) if v else []


def checkpoint_record(checkpoint, seconds, iteration, bound, costs, t_sim, **extra):
    """One entry of a result's "checkpoints" (CHECKPOINTS runs, the same fields in every runner): the
    checkpoint, the training seconds and iterations of the evaluated policy (the first iteration end at or
    after the checkpoint), its bound, its value on the common paths (mean, standard error, number of paths,
    the per-path costs, discounted like the bound), the seconds of the evaluation, the peak memory and the
    load averages after the evaluation."""
    costs = [float(c) for c in costs]
    n = len(costs)
    mu = sum(costs) / n
    se = (sum((c - mu) ** 2 for c in costs) / (n - 1) / n) ** 0.5
    return dict({"checkpoint": checkpoint, "seconds": seconds, "iteration": iteration, "bound": bound,
                 "sim_mean": mu, "sim_se": se, "sim_n": n, "t_sim": t_sim, "maxrss_mb": maxrss_mb(),
                 "loadavg": [round(x, 2) for x in os.getloadavg()]}, **extra, costs=costs)


def maxrss_mb(children=False):
    """Peak resident memory in MB of this process (or of its waited-for children): getrusage's
    ru_maxrss is in kilobytes on Linux and in bytes on macOS."""
    import resource
    ru = resource.getrusage(resource.RUSAGE_CHILDREN if children else resource.RUSAGE_SELF)
    return ru.ru_maxrss / (1048576.0 if sys.platform == "darwin" else 1024.0)


def footprint_mb(pid=None):
    """The physical footprint of process `pid` (default: this process) now, in MB of 1,048,576 bytes like maxrss_mb,
    None where it cannot be read (not macOS, or a process of another user). The physical footprint (top's MEM) is the
    resident memory plus what macOS has compressed or swapped out, so unlike RSS it shows when a run outgrows the
    machine (harness/run_rules.py). macOS only: proc_pid_rusage with RUSAGE_INFO_V2, field ri_phys_footprint at byte
    offset 72 (16 bytes of uuid, then 7 uint64 fields)."""
    import ctypes
    import ctypes.util
    if sys.platform != "darwin":
        return None
    global _LIBC
    try:
        _LIBC
    except NameError:
        _LIBC = ctypes.CDLL(ctypes.util.find_library("c"))
    buf = (ctypes.c_uint8 * 512)()
    if _LIBC.proc_pid_rusage(os.getpid() if pid is None else int(pid), 2, ctypes.byref(buf)) != 0:
        return None
    return int.from_bytes(bytes(buf[72:80]), "little") / 1048576.0


def test_record(t, maximize, **extra):
    """A test of fast_sddp's convergence check for a result file. t is a test dict of the core, an entry of
    DynamicOptimizer._tests or the "test" of Sddp.evaluate_stopping_rule. band is the end of the test's one-sided
    normal confidence bound that is worse for the policy (mean - half_width for rewards, mean + half_width for costs),
    and certified_gap is that end against the bound, relative to the bound: the test passes the tolerance g iff it is
    at most g. Non-finite values become null, extra items are added."""
    import math

    def num(v):
        return float(v) if v is not None and math.isfinite(float(v)) else None
    n, mean, h, sd = int(t["sample_size"]), float(t["mean"]), float(t["half_width"]), float(t["std_dev"])
    out = {"iteration": int(t["iteration"]), "trigger": t["trigger"], "bound": float(t["optimistic_bound"]),
           "policy_value": mean, "std_error": num(sd / math.sqrt(n)), "sample_size": n,
           "status": "BOUNDS_CONVERGED" if t["passed"] else "UNFINISHED", "variance_ratio": num(t["variance_ratio"]),
           "std_dev": num(sd), "half_width": num(h), "band": num(mean - h if maximize else mean + h),
           "certified_gap": num(t["certified_gap"]), "passed": bool(t["passed"])}
    if "number" in t:                       # since 2026-11-12: the test's number j in its rule and its level gamma_j
        out.update(number=int(t["number"]), level=num(t["level"]))
    out.update(extra)
    return out


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def import_fast_sddp():
    """fast_sddp from FAST_SDDP_PYTHON (default: the repository's python/ directory)."""
    path = os.environ.get("FAST_SDDP_PYTHON", os.path.join(REPO, "python"))
    if path and path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module("fast_sddp")

