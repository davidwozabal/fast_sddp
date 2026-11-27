"""Time and memory of the Python-C++ channels on the Brazilian case.

Usage (from the repository root)::

    PYTHONPATH=python python3 cases/brazil/bench_channels.py                 # all channels
    PYTHONPATH=python python3 cases/brazil/bench_channels.py simulate df     # some of them

Every channel runs in a fresh interpreter, repeated ``--repeats`` times; the output is one JSON
line per channel with the median and the range of the times and two memory figures: ``peak_mb``,
the rise of the peak resident set size during the timed calls over the resident size before them,
and ``kept_mb``, the resident memory still held afterwards (by the returned objects). The memory
figures need psutil (optional; without it they are omitted).

Sizes: lattice with 100 nodes per stage and 120 stages (seed 1), simulations with 2000 paths. The
channels that need a lattice or a trained optimizer load ``out/py_final_k100_lattice.bin`` and
``out/py_final_k100_vf.bin`` (written by ``run.py --tag final_k100``; the iteration count is read
from ``out/py_final_k100_timing.json``), but only if that timing file carries the fingerprint of
the current data files (``data_sha256``, ``case.data_fingerprint``) and the case's discount factor
(``discount_factor``, ``case.DISCOUNT_FACTOR``) and is a run of the MC model (``model``; a run of
``run.py --model ts`` is not used; ``case.stale_run_reason``). Otherwise, or without
these files, they build the lattice and train 100 iterations first, and the ``vf`` entry of the
output says why. The optimizers are built with the case's discount factor.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

CHANNELS = ("import", "model", "model_bulk", "optimizer", "lattice_arrays", "lattice_nodes", "lattice_simulate",
            "process_simulate", "sample", "cuts_per_node", "cuts_per_stage", "vf_value", "vf_save_binary",
            "vf_load_binary", "vf_export_json", "vf_import_json", "policy_solve", "simulate", "df", "polars",
            "polars_long", "simulate_paths", "summary")


def rss_mb():
    """Current resident set size (MB), or None without psutil."""
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / 1e6


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def measure(fn, repeats):
    """Times fn() repeats times; returns (times, peak rise, memory kept by the last result)."""
    gc.collect()
    before = rss_mb()
    times, result = [], None
    for _ in range(repeats):
        result = None
        gc.collect()
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    after = rss_mb()
    peak = peak_mb()
    del result
    return times, (None if before is None else max(0.0, peak - before)), (None if before is None else after - before)


def stored_run_problem(case, timing_path):
    """None if the timing file of a stored run carries the fingerprint of the current data files
    (``data_sha256``) and the case's discount factor (``discount_factor``), both written by run.py,
    and is a run of the MC model (``model``; a run of ``run.py --model ts`` is not used), else the
    reason why the run is not used."""
    if not timing_path.exists():
        return "no %s" % timing_path.name
    reason = case.stale_run_reason(json.loads(timing_path.read_text()))
    return None if reason is None else "%s: %s" % (timing_path.name, reason)


def build_problem_bulk(case, num_stages=120):
    """The Brazilian problem with the same variables and rows as case.build_problem, built in bulk:
    per stage one add_variables call and one add_constraints call; the variables, rows and row
    terms come out in the same order as case.build_problem."""
    import numpy as np
    from fast_sddp import DecisionProblem, rand
    D = case.DATA
    regions, nodes = case.REGIONS, case.NODES
    p = DecisionProblem("brazil")
    p.maximize = False
    v_prev = None
    inf = float("inf")
    for t in range(num_stages):
        # the stage's variables in one add_variables call: names, lower and upper bounds, costs
        spec = []
        for i, r in enumerate(regions):
            spec += [("v_" + r, 0.0, float(D["storage_ub"][i]), 0.0), ("gh_" + r, 0.0, float(D["hydro_ub"][i]), 0.0),
                     ("sp_" + r, 0.0, inf, case.SPILL_COST)]
        for i, r in enumerate(regions):
            spec += [("gt_%s_%d" % (r, k), float(lb), float(ub), float(cost))
                     for k, (lb, ub, cost) in enumerate(D["thermal"][i])]
        for i, r in enumerate(regions):
            dem = float(D["demand"][t % 12, i])
            spec += [("df_%s_%d" % (r, j + 1), 0.0, float(depth) * dem, float(cost))
                     for j, (depth, cost) in enumerate(zip(D["deficit_depth"], D["deficit_cost"]))]
        spec += [("f_%s_%s" % (nodes[a], nodes[b]), 0.0, cap, cost) for a, b, cap, cost in D["arcs"]]
        names, lb, ub, obj = zip(*spec)
        cols = list(p.add_variables(t, list(names), lb=list(lb), ub=list(ub), obj=list(obj)))
        pos = {n: k for k, n in enumerate(names)}
        if v_prev is not None:
            for r in regions:
                pos["prev_" + r] = len(cols)
                cols.append(v_prev[r])
        A = np.zeros((len(nodes) + len(regions), len(cols)))
        rhs, names = [], []
        for k, r in enumerate(regions):
            A[k, [pos["v_" + r], pos["gh_" + r], pos["sp_" + r]]] = 1.0
            if v_prev is not None:
                A[k, pos["prev_" + r]] = -1.0
            rhs.append(rand("inflow_" + r) + float(D["storage_initial"][k]) if t == 0 else rand("inflow_" + r))
            names.append("water_" + r)
        for k, n in enumerate(nodes, start=len(regions)):
            node = k - len(regions)
            if n != "IM":
                A[k, pos["gh_" + n]] = 1.0
                for j in range(len(D["thermal"][node])):
                    A[k, pos["gt_%s_%d" % (n, j)]] = 1.0
                for j in range(len(D["deficit_depth"])):
                    A[k, pos["df_%s_%d" % (n, j + 1)]] = 1.0
                rhs.append(float(D["demand"][t % 12, node]))
                names.append("load_" + n)
            else:
                rhs.append(0.0)
                names.append("transship_IM")
            for a, b, _, _ in D["arcs"]:
                if b == node:
                    A[k, pos["f_%s_%s" % (nodes[a], nodes[b])]] += 1.0
                if a == node:
                    A[k, pos["f_%s_%s" % (nodes[a], nodes[b])]] -= 1.0
        p.add_constraints(cols, A, "==", rhs, names=names)
        v_prev = {r: cols[pos["v_" + r]] for r in regions}
    return p


def run_channel(name, repeats):
    """Sets up and measures one channel in this process; returns its result dict."""
    sys.path.insert(0, str(HERE))
    if name == "import":
        code = "import fast_sddp"
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            subprocess.run([sys.executable, "-c", code], check=True)
            times.append(time.perf_counter() - t0)
        mods = subprocess.run([sys.executable, "-c", "import sys, fast_sddp; print(','.join(m for m in "
                               "('pandas', 'matplotlib', 'polars') if m in sys.modules))"],
                              check=True, capture_output=True, text=True).stdout.strip()
        return {"times": times, "note": "loads: numpy%s" % ((", " + mods) if mods else "")}
    import numpy as np
    import case
    from fast_sddp import DynamicOptimizer, Lattice, TimeSeriesSample
    if name == "model":
        return dict(zip(("times", "peak_mb", "kept_mb"), measure(lambda: case.build_problem(), repeats)))
    if name == "model_bulk":
        if not hasattr(__import__("fast_sddp").DecisionProblem, "add_constraints"):
            return {"skipped": "no add_constraints"}
        return dict(zip(("times", "peak_mb", "kept_mb"), measure(lambda: build_problem_bulk(case), repeats)))
    process = case.build_process()
    lat_path, vf_path = OUT / "py_final_k100_lattice.bin", OUT / "py_final_k100_vf.bin"
    timing_path = OUT / "py_final_k100_timing.json"
    stale = stored_run_problem(case, timing_path)          # None: the stored run is of the current data
    if stale is None and lat_path.exists():
        lattice = Lattice.load(str(lat_path))
    else:
        lattice = case.build_lattice(process, nodes_per_stage=100, seed=1)
    if name in ("lattice_arrays", "lattice_nodes"):
        inner = lattice._inner

        def arrays():
            fresh = Lattice(inner)       # empty caches
            return [(fresh._values(t), fresh._probs(t), fresh._fwd(t), fresh._bwd(t)) for t in range(inner.T)]

        def nodes():
            fresh = Lattice(inner)
            return [fresh.get_nodes(t) for t in range(inner.T)]
        return dict(zip(("times", "peak_mb", "kept_mb"), measure(arrays if name == "lattice_arrays" else nodes, repeats)))
    if name == "lattice_simulate":
        return dict(zip(("times", "peak_mb", "kept_mb"), measure(lambda: lattice.simulate(2000, seed=1), repeats)))
    if name == "process_simulate":
        return dict(zip(("times", "peak_mb", "kept_mb"),
                        measure(lambda: process.simulate(2000, num_stages=120, seed=1), repeats)))
    if name == "sample":
        data = process.simulate(2000, num_stages=120, seed=1).values.copy()

        def sample():
            tss = TimeSeriesSample(data, case.INFLOW_NAMES)
            tss._build(120)
            return tss, tss.values
        return dict(zip(("times", "peak_mb", "kept_mb"), measure(sample, repeats)))
    problem = case.build_problem()
    kw = dict(lattice=lattice, forward_on_process=True, seed=1, discount_factor=case.DISCOUNT_FACTOR)
    if name == "optimizer":
        return dict(zip(("times", "peak_mb", "kept_mb"), measure(lambda: DynamicOptimizer(problem, process, **kw), repeats)))
    opt = DynamicOptimizer(problem, process, **kw)
    if stale is None and vf_path.exists() and lat_path.exists():
        if name == "vf_load_binary":
            return dict(zip(("times", "peak_mb", "kept_mb"),
                            measure(lambda: opt.load_value_function(str(vf_path)), repeats)))
        info = opt.load_value_function(str(vf_path))
        iterations = json.loads(timing_path.read_text())["args"]["iterations"]
        source = "%s iterations, %d cuts (out/py_final_k100_vf.bin)" % (iterations, info["num_cuts"])
    else:
        opt.iterate(100)
        source = "100 iterations (stored run not used: %s)" % (stale or "no lattice or value-function file")
    T = opt._sddp.num_stages
    result = {"vf": source}
    if name == "summary":
        opt.iterate(1)
        r = measure(lambda: opt.summary, repeats)
    elif name == "cuts_per_node":
        r = measure(lambda: [opt._sddp.cuts(t, i) for t in range(T - 1) for i in range(lattice.nodes_per_stage[t])],
                    repeats)
    elif name == "cuts_per_stage":
        if not hasattr(opt._sddp, "stage_cuts"):
            return {"skipped": "no stage_cuts"}
        r = measure(lambda: [opt._sddp.stage_cuts(t) for t in range(T - 1)], repeats)
    elif name == "vf_value":
        vf = opt.get_value_function(60, lattice.get_nodes(60)[3])
        x = np.array([1.0e5, 1.0e4, 3.0e4, 6.0e3])
        r = measure(lambda: [vf.get_value(x) for _ in range(1000)], repeats)
        result["note"] = "1000 calls, %d cuts at the node" % vf.size
    elif name == "vf_save_binary":
        path = str(OUT / "bench_channels_vf.bin")
        r = measure(lambda: opt.save_value_function(path), repeats)
        result["file_mb"] = os.path.getsize(path) / 1e6
        os.remove(path)
    elif name == "vf_export_json":
        r = measure(opt.export_value_function, repeats)
    elif name == "vf_import_json":
        text = opt.export_value_function()
        other = DynamicOptimizer(problem, process, **kw)
        r = measure(lambda: other.import_value_function(text), repeats)
        result["file_mb"] = len(text) / 1e6
    elif name == "policy_solve":
        pol = opt.policy
        first = pol.get_first_stage_solution()
        node = lattice.get_nodes(1)[5]
        r = measure(lambda: [pol.get_solution(1, node, resources=first) for _ in range(1000)], repeats)
        core = pol._core()
        xs, xin = np.asarray(node.values), np.asarray(first._x_out)
        tc = measure(lambda: [core.solve(1, xs, xin) for _ in range(1000)], repeats)[0]
        result["core_times"] = tc
        result["note"] = "1000 calls"
    elif name in ("simulate", "df", "polars", "polars_long"):
        sim_fn = lambda: opt.policy.simulate(2000, process=process, seed=1001)   # noqa: E731
        if name == "simulate":
            r = measure(sim_fn, repeats)
        else:
            sim = sim_fn()
            if name == "df":
                def df():
                    sim._df = None
                    return sim.df
                r = measure(df, repeats)
            else:
                if not hasattr(sim, "to_polars"):
                    return {"skipped": "no to_polars"}
                try:
                    import polars  # noqa: F401
                except ImportError:
                    return {"skipped": "polars not installed"}
                r = measure(lambda: sim.to_polars(long=name == "polars_long"), repeats)
    elif name == "simulate_paths":
        paths, _ = case.historical_paths()
        r = measure(lambda: opt.policy.simulate_paths(paths), repeats)
    else:
        raise ValueError("unknown channel %s" % name)
    result.update(zip(("times", "peak_mb", "kept_mb"), r))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("channels", nargs="*", default=list(CHANNELS), help="channels (default: all): " + ", ".join(CHANNELS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        res = run_channel(a.channels[0], a.repeats)
        print("RESULT " + json.dumps(res))
        return
    for name in a.channels:
        out = subprocess.run([sys.executable, __file__, name, "--repeats", str(a.repeats), "--child"],
                             capture_output=True, text=True, env=os.environ)
        line = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")]
        if out.returncode != 0 or not line:
            print(json.dumps({"channel": name, "error": out.stderr.strip().splitlines()[-1:]}), flush=True)
            continue
        res = json.loads(line[0][7:])
        res["channel"] = name
        if "times" in res:
            t = sorted(res["times"])
            res["median_s"], res["min_s"], res["max_s"] = statistics.median(t), t[0], t[-1]
            del res["times"]
        if "core_times" in res:
            res["core_median_s"] = statistics.median(res.pop("core_times"))
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
