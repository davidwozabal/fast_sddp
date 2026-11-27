"""Runs one benchmark configuration with fast_sddp and writes a result JSON.
Usage: $FAST_PYTHON harness/run.py fast <case> <variant> <threads> <tag>
FAST_PYTHON is the Python with fast_sddp's dependencies. fast_sddp is imported from FAST_SDDP_PYTHON
(default the repository's python/ directory). The other libraries have runners of their own (../README.md).
Env: ITERS overrides the variant's iteration count. The result goes to
BENCH_RESULTS/<case>/<variant>/<lib>_t<threads>_<tag>.json (default benchmarks/results).
Options:
  SEED=<n>          the optimizer's seed (recorded as "seed", null without it)
  FAST_OPTS=<json>  further DynamicOptimizer options, applied last (lp_options merged key by key), e.g.
                    '{"per_node_basis": false}' or '{"bound_test": true, "gap_tolerance": 0.01,
                    "control_variate": true, "min_iterations": 5, "max_iterations": 1000}'
  TIME_LIMIT=<s>    time budget: time_limit=<s>, no iteration limit, no convergence check; the summary
                    keeps every row with its seconds; no policy evaluation unless SIM=1
  NOSIM=1           skip the policy evaluation
  TRADES=1          portfolio cases, with a policy evaluation: "trades", what the policy does on the common paths
                    (harness/portfolio_fee.py, trade_stats)
  CHECKPOINTS=<s,...> policy values at equal training time: the training (iterate, one iteration at a
                    time, no time limit, no convergence check) runs until its cumulative training time
                    (the summary's seconds, which leave out the evaluations) reaches a checkpoint, the
                    policy is simulated on the common paths, and the training continues to the next
                    checkpoint. "checkpoints" has one entry per checkpoint (common.checkpoint_record, with
                    the per-path costs), status CHECKPOINTS, no final evaluation
  MEM_LIMIT_GB=<g>  memory guard (default 12): the training stops after the iteration in which the
                    peak RSS exceeds it, status MEMORY_LIMIT, "memory_stop": true
Every fast run sets control_variate explicitly: False unless the variant or FAST_OPTS sets it (since
2026-10-30 the library's default is True where a check can run; the runs without a check keep the classic
setting of the stored batches). The summary keeps every iteration (bound, seconds, cuts, LP solves, the
window that the screen of the convergence check uses: policy_value, std_error, sample_size, variance_ratio,
and fresh_test, the trigger of the iteration's fresh-path test: NONE, SCREEN or SCHEDULE). Since 2026-11-15
every row reports the window and the summary also keeps the sample of a test (test_value, test_std_error,
test_sample_size, test_variance_ratio, NaN and 0 without a test). In the result files written before, the
row of a test reports the test instead of the window. With a convergence
check the result also has the sample size and the variance ratio of the test at the stop (None when the run
did not stop at a test, as in run_rules.py; before 2026-11-15 those of the last row), every fresh-path test (fresh_tests:
iteration, trigger, bound, policy value, standard error, sample size, status) and an estimate of the fresh
paths simulated by all checks (fresh_paths_est: LP solves above the median per iteration, divided by the
stages).
sim_mean / sim_se: the discounted path totals sum_t gamma**t c_t (stage 0 weight 1, gamma the variant's
discount_factor, 1 if none), as in the other runners; sim_mean_undiscounted / sim_se_undiscounted: the plain sums."""
import json, os, sys, time
T_START = time.perf_counter()
import numpy as np
from common import (RESULTS, checkpoint_record, checkpoints_env, data_base, end_provenance, footprint_mb, import_fast_sddp,
                    load_case, maxrss_mb, provenance, write_json, test_record)

lib_name, case_name, variant, threads, tag = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
if lib_name != "fast":
    raise SystemExit("harness/run.py runs fast_sddp only (lib \"fast\")")
case = load_case(case_name)
cfg = case.variants()[variant]
# The policy value is discounted like the bound: sum_t gamma**t c_t, stage 0 undiscounted (the other
# runners read the factor from "fast" too).
gamma = float(cfg.get("fast", {}).get("discount_factor", 1.0))
iters = int(os.environ.get("ITERS", cfg["iterations"]))
SEED = os.environ.get("SEED")
TIME_LIMIT = os.environ.get("TIME_LIMIT")
FAST_OPTS = json.loads(os.environ.get("FAST_OPTS") or "{}")
MEM_LIMIT_MB = float(os.environ.get("MEM_LIMIT_GB", "12")) * 1024
CHECKPOINTS = checkpoints_env()
if CHECKPOINTS and TIME_LIMIT:
    raise SystemExit("CHECKPOINTS: without TIME_LIMIT")
NOSIM = os.environ.get("NOSIM") == "1" or (bool(TIME_LIMIT) and os.environ.get("SIM") != "1") or bool(CHECKPOINTS)
base = data_base(case_name)
paths = np.load(base + "_paths.npy")
meta = json.load(open(base + "_meta.json"))
names = meta["names"]
out = {"lib": lib_name, "case": case_name, "variant": variant, "threads": threads, "tag": tag, "iterations": iters,
       "provenance": provenance()}

lib = import_fast_sddp()
out["version"] = getattr(lib, "__version__", "?")
t = time.perf_counter(); out["t_import"] = t - T_START
lat = lib.Lattice.load(base + ".fsl")
out["t_lattice"] = time.perf_counter() - t
t = time.perf_counter()
prob = case.build_problem(lib)
out["t_build"] = time.perf_counter() - t
kw = dict(min_iterations=iters, max_iterations=iters, num_threads=threads, log_interval=cfg.get("interval", 10),
          control_variate=False)
kw.update(cfg.get("fast", {}))
if SEED is not None:
    kw["seed"] = int(SEED)
if TIME_LIMIT:
    kw.update(time_limit=float(TIME_LIMIT), max_iterations=10 ** 9, bound_test=False)
if CHECKPOINTS:
    kw.update(max_iterations=10 ** 9, bound_test=False)
for k, v in FAST_OPTS.items():
    kw[k] = dict(kw.get("lp_options", {}), **v) if k == "lp_options" else v
out.update(seed=None if SEED is None else int(SEED), time_limit=float(TIME_LIMIT) if TIME_LIMIT else None,
           fast_opts=FAST_OPTS, options={k: v for k, v in kw.items() if k != "num_threads"})
opt = lib.DynamicOptimizer(prob, lat, **kw)

def path_costs():
    so = np.asarray(opt.policy.simulate_paths(paths, num_threads=threads).stage_objective, dtype=float)
    return (so * gamma ** np.arange(so.shape[1])).sum(axis=1)
memory_stop = False
t = time.perf_counter()
if CHECKPOINTS:                             # pause and continue: the evaluations are not training time
    out["checkpoints"], row, t_eval = [], None, 0.0
    for c in CHECKPOINTS:
        while not memory_stop and (row is None or row["seconds"] < c):
            row = opt.iterate(1)
            memory_stop = maxrss_mb() > MEM_LIMIT_MB
        te = time.perf_counter()
        costs = path_costs()
        te = time.perf_counter() - te
        t_eval += te
        out["checkpoints"].append(checkpoint_record(c, float(row["seconds"]), int(row["iteration"]),
                                                    float(row["optimistic_bound"]), costs, te,
                                                    memory_stop=memory_stop))
        if memory_stop:
            break
    out["t_solve"] = time.perf_counter() - t - t_eval
    out["t_sim"] = t_eval
else:
    opt.solve(background=True)
    while opt.is_running:                   # memory guard: stop after the running iteration
        opt.join(timeout=1.0)
        if opt.is_running and maxrss_mb() > MEM_LIMIT_MB:
            memory_stop = True
            opt.stop()
            opt.join()
    opt.join()                              # raises a failure of the training
    out["t_solve"] = time.perf_counter() - t
s = opt.summary

def col(name, conv=float):
    return [None if conv is float and not np.isfinite(v) else conv(v) for v in s[name]]
out["summary"] = {"iteration": [int(i) for i in s.index], "bound": s["optimistic_bound"].tolist(),
                  "seconds": s["seconds"].tolist(), "cuts": [int(c) for c in s["num_cuts"]],
                  "solves": [int(c) for c in s["num_solves"]],
                  "replay_solves": [int(c) for c in s["num_replay_solves"]],
                  "policy_value": col("policy_value"), "std_error": col("std_error"),
                  "sample_size": col("sample_size", int), "variance_ratio": col("variance_ratio"),
                  "fresh_test": [str(t) for t in s["fresh_test"]]}
has_test_columns = "test_value" in s    # since 2026-11-15: every row reports the window, a test its own columns
if has_test_columns:
    out["summary"].update(test_value=col("test_value"), test_std_error=col("test_std_error"),
                          test_sample_size=col("test_sample_size", int),
                          test_variance_ratio=col("test_variance_ratio"))
out["status"] = "MEMORY_LIMIT" if memory_stop else "CHECKPOINTS" if CHECKPOINTS else str(opt.status)
out["memory_stop"] = memory_stop
out["iterations"] = int(s.index[-1])
out["total_solves"] = int(s["num_solves"].iloc[-1])
out["bound"] = float(opt.optimistic_bound())
if kw.get("bound_test", True) and kw["min_iterations"] < kw["max_iterations"]:
    d = np.diff(np.concatenate([[0], s["num_solves"].to_numpy()]))
    extra = np.clip(d[1:] - np.median(d[1:]), 0, None) if len(d) > 2 else np.zeros(0)
    out["fresh_solves_est"] = int(extra.sum())
    out["fresh_paths_est"] = float(extra.sum() / lat.num_stages)
    # the sample of the test at the stop, as in run_rules.py: the test columns of the last row when a test
    # ran there (with a library before 2026-11-15 the last row itself, which then reported the test)
    last = s.iloc[-1]
    if has_test_columns:
        by_test = str(last["fresh_test"]) != "NONE"
        out["stop_sample_size"] = int(last["test_sample_size"]) if by_test else None
        vr = float(last["test_variance_ratio"]) if by_test else float("nan")
    else:
        out["stop_sample_size"] = int(last["sample_size"])
        vr = float(last["variance_ratio"])
    out["stop_variance_ratio"] = vr if np.isfinite(vr) else None
    # every test of the convergence check (DynamicOptimizer.convergence_tests): its sample, the end of its one-sided
    # normal confidence bound that is worse for the policy (band) and the gap it certifies (common.test_record)
    out["fresh_tests"] = [test_record(t, prob.maximize) for t in opt._tests]
fs = opt.policy.get_first_stage_solution()
out["first_stage"] = {k: float(v) for k, v in dict(fs.decisions).items()}
if NOSIM:
    so = None
else:
    t = time.perf_counter()
    sim = opt.policy.simulate_paths(paths, num_threads=threads)
    out["t_sim"] = time.perf_counter() - t
    so = np.asarray(sim.stage_objective, dtype=float)   # immediate, undiscounted stage objectives
    if os.environ.get("TRADES") == "1":                 # the portfolio cases: what the policy does on the common paths
        from portfolio_fee import trade_stats
        out["trades"] = trade_stats(sim, out["first_stage"], case.T)
if so is not None:
    w = gamma ** np.arange(so.shape[1])
    tot = (so * w).sum(axis=1)                              # discounted path totals (the bound's weights)
    und = so.sum(axis=1)
    out["sim_mean"] = float(tot.mean())
    out["sim_se"] = float(tot.std(ddof=1) / np.sqrt(len(tot)))
    out["sim_n"] = int(len(tot))
    out["sim_mean_undiscounted"] = float(und.mean())
    out["sim_se_undiscounted"] = float(und.std(ddof=1) / np.sqrt(len(und)))
    if kw.get("risk_measure", "expectation") == "expectation":
        # the gap between the bound and the policy value, relative to the bound (positive: policy worse)
        out["sim_gap"] = (out["bound"] - out["sim_mean"]) / abs(out["bound"]) * (1 if prob.maximize else -1)
elif out.get("checkpoints"):                    # the policy of the last checkpoint
    out.update({k: out["checkpoints"][-1][k] for k in ("sim_mean", "sim_se", "sim_n")})
else:
    out.update(sim_mean=None, sim_se=None, sim_n=0)
out["discount_factor"] = gamma
out["t_total"] = time.perf_counter() - T_START
out["maxrss_mb"] = maxrss_mb()
out["footprint_mb"] = footprint_mb()           # the physical footprint at the end (macOS), harness/common.py
end_provenance(out["provenance"])
dest = os.path.join(RESULTS, case_name, variant, "%s_t%d_%s.json" % (lib_name, threads, tag))
write_json(dest, out)
print(json.dumps({k: out[k] for k in ("lib", "case", "variant", "threads", "bound", "sim_mean", "sim_se", "t_solve", "t_total")}))
