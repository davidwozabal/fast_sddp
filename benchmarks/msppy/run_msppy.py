"""Runs one benchmark configuration with MSPPy (SDDP on the Markov-chain MSLP) and writes a result
JSON in the harness schema to BENCH_RESULTS/<case>/<variant>/msppy_t<threads>_<tag>.json.

Usage: $MSPPY_PYTHON msppy/run_msppy.py <case> <variant> <threads> <tag>   (or msppy/run.sh ...)
Env:   ITERS=<n>  override the variant's iteration count (forward passes)
       CVAR_FIX=1 use measure_fix.Expectation_AVaR (tie-safe CVaR cut weights) instead of MSPPy's;
                  result file msppy_cvarfix_t<threads>_<tag>.json
       TIE_COUNT=1 (check runs) count the CVaR cut computations that CVAR_FIX would change
       FIT=1      if the run would exceed the size-limited Gurobi license (2000 constraints per
                  model; every cut is a constraint), cap the iterations to what fits instead of
                  aborting. The limit applies only when the licence is size-limited (pip's bundled
                  licence); under a full licence (e.g. ~/gurobi.lic) nothing is capped
       SEED=<n>   (threads = 1 only) the forward sampling of iteration i draws from RandomState([n, i])
                  instead of MSPPy's RandomState(i) (recorded as "seed", null without it)
       TIME_LIMIT=<s> time budget: MSPPy's max_time, no iteration limit; the policy evaluation is
                  skipped unless SIM=1 (NOSIM=1 skips it always)
       CHECKPOINTS=<s,...> policy values at equal training time: solve with max_time the time left to the next
                  checkpoint, the policy evaluation on the common paths, solve again (the same solver keeps its
                  cuts, bounds and iteration count), and so on. The summary's seconds leave out the evaluations.
                  "checkpoints" has one entry per checkpoint (harness/common.py, checkpoint_record, with the
                  per-path costs), status "checkpoints", no final evaluation
The summary has a row for every iteration (forward pass, or step of `threads` passes).
       MEM_LIMIT_GB=<g> memory guard (default 12): before an iteration whose start finds the peak RSS
                  above it, the training stops (through MSPPy's own interruption path; never before
                  the first iteration), status memory_limit, "memory_stop": true
       PROGRESS_LOG=<file> one JSON line per event, appended and flushed at once, so a kill loses nothing: the
                  end of the build, and at the start of every iteration the one before (forward passes, training
                  seconds, bound), each with the physical footprint (macOS, harness/common.py footprint_mb) and the
                  peak RSS. harness/salvage_progress.py reads it for a run that harness/footprint_guard.py ended.
                  The result also records the footprint after the build and at the end
threads > 1: MSPPy's own parallel scheme, n_processes = n_steps = threads (each SDDP iteration forks
`threads` processes, each runs one forward/backward pass; cuts are merged afterwards), with
max_iterations = iterations / threads so the number of forward passes (and cuts per node) equals
the variant's iteration count."""
import os
import sys
import time

T_START = time.perf_counter()
import json
import multiprocessing
import traceback

import numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gurobipy
import build_msppy
from msppy.evaluation import Evaluation
from msppy.solver import SDDP

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness"))
from common import (RESULTS, checkpoint_record, checkpoints_env, end_provenance, footprint_mb, maxrss_mb,  # noqa: E402
                    provenance)  # (harness/common.py, stdlib only)

PROGRESS_LOG = os.environ.get("PROGRESS_LOG", "")


def progress(**rec):
    """One line of PROGRESS_LOG (nothing without it)."""
    if not PROGRESS_LOG:
        return
    rec.update(unix=time.time(), footprint_mb=footprint_mb(), maxrss_mb=maxrss_mb())
    with open(PROGRESS_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())

SIZE_LIMIT = 2000                 # rows and columns per model under pip's bundled licence


def license_limit():
    """SIZE_LIMIT under a size-limited Gurobi licence, None under a full one: a model with
    SIZE_LIMIT + 1 constraints either solves or fails with SIZE_LIMIT_EXCEEDED."""
    try:
        with gurobipy.Env(params={"OutputFlag": 0}) as env, gurobipy.Model(env=env) as m:
            x = m.addVars(SIZE_LIMIT + 1)
            m.addConstrs(x[i] >= 0 for i in range(SIZE_LIMIT + 1))
            m.optimize()
        return None
    except gurobipy.GurobiError as e:
        if e.errno == gurobipy.GRB.Error.SIZE_LIMIT_EXCEEDED:
            return SIZE_LIMIT
        raise


class BenchSDDP(SDDP):
    """MSPPy's SDDP plus per-iteration wall-clock stamps, a failure check for the worker
    processes (MSPPy ignores their exit codes; a failed worker would leave all-zero cuts), an
    optional seed of the serial forward sampling and a memory guard."""

    def __init__(self, MSP, seed=None, mem_limit_mb=None):
        super().__init__(MSP)
        self.stamps = []
        self.t0 = time.perf_counter()
        self._err = multiprocessing.Value("i", 0)
        self.seed = seed
        self.mem_limit_mb = mem_limit_mb
        self.memory_stop = False
        self.n_steps_log = 1          # forward passes per iteration, for PROGRESS_LOG (set by main)

    def _guard(self):
        if self.db:
            progress(event="iteration", iteration=len(self.db) * self.n_steps_log, seconds=self.stamps[-1],
                     bound=float(self.db[-1]))
        # KeyboardInterrupt is the one exception MSPPy's solve loop catches: it ends the training
        # after the last complete iteration, as a user interruption would.
        if self.mem_limit_mb is not None and self.db and maxrss_mb() > self.mem_limit_mb:
            self.memory_stop = True
            raise KeyboardInterrupt

    def _SDDP_single(self):
        self._guard()
        if self.seed is None:
            r = super()._SDDP_single()
        else:                         # MSPPy's _SDDP_single with a seeded random state
            random_state = numpy.random.RandomState([self.seed, self.iteration])
            temp = self._forward(random_state)
            solution = temp['forward_solution']
            self.rgl_center = solution
            solution = self._select_trial_solution(random_state, solution)
            self._backward(solution)
            r = [temp['pv']]
        self.stamps.append(time.perf_counter() - self.t0)
        return r

    def _SDDP_single_process(self, *args, **kwargs):
        try:
            return super()._SDDP_single_process(*args, **kwargs)
        except BaseException:
            traceback.print_exc()
            self._err.value = 1
            raise

    def _SDDP_multiprocessesing(self):
        self._guard()
        r = super()._SDDP_multiprocessesing()
        if self._err.value:
            raise RuntimeError("an MSPPy worker process failed (see traceback above)")
        self.stamps.append(time.perf_counter() - self.t0)
        return r


class PathEvaluation(Evaluation):
    """MSPPy's Evaluation (policy simulation through SDDP._forward) on given Markov-state paths
    instead of sampled ones: sample_path_idx = (stage-wise independent sample per stage (always 0,
    there is one), Markov state per stage)."""

    def __init__(self, MSP, paths):
        super().__init__(MSP)
        self._paths = paths

    def _compute_sample_path_idx_and_markovian_path(self, T):
        self.n_sample_paths = len(self._paths)
        self.sample_path_idx = [([0] * T, list(p)) for p in self._paths]


def max_constrs(msp):
    n = 0
    for t in range(msp.T):
        M = msp.models[t] if isinstance(msp.models[t], list) else [msp.models[t]]
        for m in M:
            n = max(n, m._model.NumConstrs)
    return n


def max_vars(msp):
    n = 0
    for t in range(msp.T):
        M = msp.models[t] if isinstance(msp.models[t], list) else [msp.models[t]]
        for m in M:
            n = max(n, m._model.NumVars)
    return n


def main():
    case, variant, threads, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    # MSPPy's workers (solve with n_processes > 1, and Evaluation always) inherit the Gurobi models by
    # fork, the default on Linux. macOS defaults to spawn, which cannot pickle them.
    multiprocessing.set_start_method("fork")
    data, variants = build_msppy.load(case)
    vopts = variants[variant]
    iters = int(os.environ.get("ITERS", vopts["iterations"]))
    seed = int(os.environ["SEED"]) if os.environ.get("SEED") else None
    time_limit = float(os.environ["TIME_LIMIT"]) if os.environ.get("TIME_LIMIT") else None
    checkpoints = checkpoints_env()
    if checkpoints and time_limit is not None:
        raise SystemExit("CHECKPOINTS and TIME_LIMIT exclude each other")
    nosim = os.environ.get("NOSIM") == "1" or (time_limit is not None and os.environ.get("SIM") != "1")
    if seed is not None and threads != 1:
        raise SystemExit("SEED needs threads = 1 (MSPPy's parallel scheme seeds its processes itself)")
    out = {"lib": "msppy", "case": case, "variant": variant, "threads": threads, "tag": tag,
           "version": "msppy 0.1 (git bdb10ef, 2021) + gurobipy %d.%d.%d" % gurobipy.gurobi.version(),
           "solver": "gurobi", "provenance": provenance(), "seed": seed, "time_limit": time_limit}
    out["t_import"] = time.perf_counter() - T_START

    t = time.perf_counter()
    cvar_fix = os.environ.get("CVAR_FIX") == "1"
    out["cvar_fix"] = cvar_fix
    tie_count = os.environ.get("TIE_COUNT") == "1" and not cvar_fix
    msp, info = build_msppy.build(data, vopts, threads, cvar_fix=cvar_fix, tie_count=tie_count)
    msp._update()                  # MSPPy's own setup (CTG, link rows, per-Markov-state copies)
    out["t_build"] = time.perf_counter() - t
    out["footprint_after_build_mb"] = footprint_mb()
    out["maxrss_after_build_mb"] = maxrss_mb()
    progress(event="build ends", t_build=out["t_build"], train_start_unix=time.time())
    off, TT = info["off"], info["TT"]

    n_steps = max(1, threads)
    base = max_constrs(msp)
    limit = license_limit()
    fit = None if limit is None else (limit - base) // n_steps * n_steps
    out["license"] = {"max_constrs_before_cuts": base, "max_vars": max_vars(msp), "limit": limit,
                      "max_iterations_that_fit": fit}
    if limit is not None and (base + iters > limit or max_vars(msp) > limit):
        msg = ("size-limited Gurobi license: %d iterations need %d constraints per model (%d rows + one "
               "cut per forward pass), limit %d; at most %d iterations fit" % (iters, base + iters, base,
                                                                              limit, fit))
        if os.environ.get("FIT") != "1":
            raise SystemExit(msg + " (set FIT=1 to run those)")
        print(msg + ": running %d" % fit, flush=True)
        out["license_capped_from"] = iters
        iters = fit
    if iters % n_steps:
        raise SystemExit("iterations must be a multiple of threads")
    out["iterations"] = iters

    solver = BenchSDDP(msp, seed=seed, mem_limit_mb=float(os.environ.get("MEM_LIMIT_GB", "12")) * 1024)
    solver.n_steps_log = n_steps
    paths = [[0] * off + [int(x) for x in p] for p in data["paths"]]

    def path_costs():        # MSPPy's Evaluation runs in forked processes: the solver's models stay as they are
        ev = PathEvaluation(msp, paths)
        ev.run(n_simulations=len(paths), n_processes=threads)
        return ev.pv
    t = time.perf_counter()
    solver.t0 = t
    if checkpoints:
        out["checkpoints"], t_eval = [], 0.0
        for c in checkpoints:
            trained = solver.stamps[-1] if solver.stamps else 0.0
            if not solver.memory_stop and trained < c:
                solver.solve(max_iterations=10 ** 9, max_time=c - trained, n_processes=threads, n_steps=n_steps,
                             logFile=0, logToConsole=0)
            te = time.perf_counter()
            costs = path_costs()
            te = time.perf_counter() - te
            solver.t0 += te          # the stamps (summary seconds) count training time only
            t_eval += te
            out["checkpoints"].append(checkpoint_record(c, solver.stamps[-1], len(solver.db) * n_steps,
                                                        float(solver.db[-1]), costs, te, memory_stop=solver.memory_stop))
            if solver.memory_stop:
                break
        out["t_solve"] = time.perf_counter() - t - t_eval
        out["t_sim"] = t_eval
    elif time_limit is None:
        solver.solve(max_iterations=iters // n_steps, n_processes=threads, n_steps=n_steps,
                     logFile=0, logToConsole=0)
        out["t_solve"] = time.perf_counter() - t
    else:
        solver.solve(max_iterations=10 ** 9, max_time=time_limit, n_processes=threads, n_steps=n_steps,
                     logFile=0, logToConsole=0)
        out["t_solve"] = time.perf_counter() - t
    db = [float(x) for x in solver.db]
    iters = len(db) * n_steps          # the forward passes done (the limit, or fewer after a stop)
    if db:
        progress(event="training ends", iteration=iters, seconds=solver.stamps[-1], bound=db[-1])
    out["iterations"] = iters
    out["memory_stop"] = solver.memory_stop
    passes = [(i + 1) * n_steps for i in range(len(db))]
    sel = range(len(db))      # every iteration (until 2026-10-28 every variant's interval, 5-20)
    cut_nodes = sum(len(msp.models[t]) for t in range(TT - 1))
    lp_per_pass = TT + sum(len(msp.models[t]) for t in range(1, TT))
    out["summary"] = {"iteration": [passes[i] for i in sel], "bound": [db[i] for i in sel],
                      "seconds": [solver.stamps[i] for i in sel],
                      "cuts": [passes[i] * cut_nodes for i in sel],
                      "solves": [passes[i] * lp_per_pass + (i + 1) for i in sel]}
    out["status"] = ("memory_limit" if solver.memory_stop else "checkpoints" if checkpoints else
                     "time_limit" if time_limit is not None else "iteration_limit")
    out["total_solves"] = out["summary"]["solves"][-1]
    out["bound"] = db[-1]
    ncuts = {len(m.cuts) for t in range(TT - 1) for m in msp.models[t]}
    assert ncuts == {iters}, ncuts

    # First-stage decisions at the most probable root (incoming state 0 behind a dummy stage).
    r0 = int(numpy.argmax(info["root_probs"]))
    m = msp.models[off][r0]
    if off:
        m._update_link_constrs([0.0] * info["NSLOT"])
    m.optimize()
    names = info["names"]
    if info["risk"] and "tie_counter" in info["risk"]:
        c = info["risk"]["tie_counter"]
        out["cvar_measure_calls"], out["cvar_calls_changed_by_fix"] = int(c[0]), int(c[1])
        print("CVaR measure calls %d, calls whose cut the tie fix would change %d" % (c[0], c[1]), flush=True)
    out["first_stage"] = {names[k]: float(m._model.getVarByName(vn).X) for k, vn in info["stage_vars"][0].items()}

    # Policy evaluation on the 2000 common lattice paths (MSPPy's Evaluation, given paths).
    if checkpoints:          # the policy of the last checkpoint
        out.update({k: out["checkpoints"][-1][k] for k in ("sim_mean", "sim_se", "sim_n")})
    elif nosim:
        out.update(sim_mean=None, sim_se=None, sim_n=0)
    else:
        t = time.perf_counter()
        tot = numpy.asarray(path_costs(), dtype=float)
        out["t_sim"] = time.perf_counter() - t
        out["sim_mean"] = float(tot.mean())
        out["sim_se"] = float(tot.std(ddof=1) / numpy.sqrt(len(tot)))
        out["sim_n"] = int(len(tot))
    out["t_total"] = time.perf_counter() - T_START
    out["maxrss_mb"] = maxrss_mb()
    out["maxrss_children_mb"] = maxrss_mb(children=True)
    out["footprint_mb"] = footprint_mb()
    end_provenance(out["provenance"])
    dest = os.path.join(RESULTS, case, variant, "%s_t%d_%s.json" % ("msppy_cvarfix" if cvar_fix else "msppy", threads, tag))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("lib", "case", "variant", "threads", "iterations", "bound", "sim_mean",
                                          "sim_se", "t_solve", "t_total")}))


if __name__ == "__main__":
    main()
