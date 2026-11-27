"""Several stopping rules of the convergence check on one training run of fast_sddp. The training does not depend on
the check or its tolerance, only the stop does, so one run with bound_test off evaluates the check of every rule after
every iteration (Sddp::evaluate_stopping_rule), with the rule's own state on the run's test paths, exactly as a run
with this rule would.
Usage: $FAST_PYTHON harness/run_rules.py <case> <variant> <threads> <prefix>
Writes to BENCH_RESULTS/<case>/<variant>/:
  fast_t<threads>_<prefix><cv>_gap<g>_s<seed>.json   one file per rule as soon as the rule has stopped, in the format of
                                                     harness/run.py, with "combined_run": true
  fast_t<threads>_<prefix>rules_s<seed>.json         the training run: its rows, every rule's tests and costs, at the end
                                                     (.partial.json instead, every REWRITE seconds while it runs)
What a rule's file reports leaves out the other rules:
  t_solve, summary seconds   the seconds of the training up to the rule's stop plus those of the rule's own checks. The
                             evaluations on the common paths are not training time, as in harness/run.py
  total_solves               the LP solves of the training up to the stop plus those of the rule's own checks
The training itself keeps the tangent store of the control variate for all rules. A classic rule's seconds include
it, unlike a separate classic run.
Env: SEED (default 1), RULES (default "1:0.05,1:0.01,0:0.05,0:0.01": control variate 1 or 0, gap tolerance),
     TIME_LIMIT (seconds of a rule, default none), MAX_ITERS (iterations of a rule, default none), SCHEDULE (default 50,
     bound_test_schedule), MIN_ITERS (default 5), MEM_LIMIT_GB (default 12: all rules end after the iteration in which the
     peak RSS exceeds it, status MEMORY_LIMIT), MEM_FOOTPRINT_GB (default 14, macOS only: the same after the iteration
     at whose end the physical footprint exceeds it), STOP_EPOCH (Unix time: the rules left end there, status HARD_STOP),
     NOSIM=1 (no evaluations), REWRITE (default 600), FAST_OPTS (further options), BENCH_RESULTS, BENCH_DATA,
     STATE_DIR (where the state of a run goes, default <BENCH_DATA>/checkpoints, git-ignored), SAVE_STATE=0 (no state).
A run that a limit ended (a rule with status TIME_LIMIT, MEMORY_LIMIT or HARD_STOP) saves its value functions at its end,
<case>_<variant>_fast_t<threads>_<prefix>rules_s<seed>.vf, so that it can be continued
(harness/continue_rules.py). The file holds the cuts and the LP state, not the stored tangents of the control
variate or the forward paths to come (DynamicOptimizer.load_value_function).
INDEP_EVAL=1: when a rule ends (a stop or a limit), the policy is also
evaluated on independent lattice paths, with the adjusted objectives of the control variate and with the plain ones on the
same paths (DynamicOptimizer.evaluate_control_variate: the paths of seed s come from make_rng(s, 2^43, p), a stream that no
training path, test path or common path uses). Batches of INDEP_BATCH paths (default 2,000) with the seeds INDEP_SEED,
INDEP_SEED + 1, ... (default 9001) are added until the standard error of the gap with the adjusted objectives, relative to the
bound, is at most INDEP_SE (default 0.0005, that is 0.05 percentage points), or INDEP_MAX paths (default 128,000). Every rule
uses the same batches, so the policies of a run are compared on the same paths. A rule's file gets "independent_eval". These
evaluations do not count in the rule's seconds.
TEST_CHANGE=1: after every test of a rule its first paths are simulated
again with the same policy (Sddp.evaluate_test_paths, adjusted with the rule's control variate), which gives the values of
the test's sample path by path: min(n, TEST_CHANGE_MAX) paths of its n (default 20,000, 0 for all), so that this costs at
most a fifth of a test at the cap of 100,000. They are compared with those of the rule's previous test on the paths both
share: the standard deviation over these paths of the change of a path's value, over that of its values in the previous
test. The test's record gets "change" (the
iterations apart, the shared paths, both standard deviations, their ratio and, when all n paths were simulated again,
their mean against the test's mean). These simulations count neither in the rule's seconds nor in its LP solves (the core
does not count them).
The physical footprint (top's MEM) is the resident memory plus what macOS has compressed or swapped out. RSS leaves
these out, so a run can outgrow the machine while its RSS stays low: Brazil 120 with K = 1,000 nodes per stage reached
a footprint of 20 GB at an RSS of 3 GB on the 16 GB M1, and its iterations became 2 to 3 times slower, hence
the limit of 14 GB. Each result records the footprint at its end ("footprint_mb")."""
import ctypes, ctypes.util, importlib, json, os, sys, time
T_START = time.perf_counter()
import numpy as np
from common import (RESULTS, data_base, end_provenance, import_fast_sddp, load_case, maxrss_mb, provenance, test_record,
                    write_json)


def number(v):
    """A float for JSON, null for NaN and infinity (harness/run.py: col)."""
    v = float(v)
    return v if np.isfinite(v) else None


class RusageInfoV2(ctypes.Structure):
    """struct rusage_info_v2 of <sys/resource.h> on macOS, filled by proc_pid_rusage."""
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
        "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime", "ri_proc_exit_abstime", "ri_child_user_time",
        "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups", "ri_child_pageins",
        "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten")]


LIBC = ctypes.CDLL(ctypes.util.find_library("c")) if sys.platform == "darwin" else None


def footprint_mb():
    """The physical footprint of this process now, in MB of 1,048,576 bytes like maxrss_mb, None where it cannot be read."""
    if LIBC is None:
        return None
    buf = RusageInfoV2()
    if LIBC.proc_pid_rusage(os.getpid(), 2, ctypes.byref(buf)) != 0:   # 2: RUSAGE_INFO_V2
        return None
    return buf.ri_phys_footprint / 1048576.0


case_name, variant, threads, prefix = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
case = load_case(case_name)
cfg = case.variants()[variant]
SEED = int(os.environ.get("SEED", "1"))
TIME_LIMIT = float(os.environ["TIME_LIMIT"]) if os.environ.get("TIME_LIMIT") else None
MAX_ITERS = int(os.environ["MAX_ITERS"]) if os.environ.get("MAX_ITERS") else None
SCHEDULE = int(os.environ.get("SCHEDULE", "50"))
MIN_ITERS = int(os.environ.get("MIN_ITERS", "5"))
MEM_LIMIT_MB = float(os.environ.get("MEM_LIMIT_GB", "12")) * 1024
MEM_FOOTPRINT_MB = float(os.environ.get("MEM_FOOTPRINT_GB", "14")) * 1024
STOP_EPOCH = float(os.environ["STOP_EPOCH"]) if os.environ.get("STOP_EPOCH") else None
NOSIM = os.environ.get("NOSIM") == "1"
TEST_CHANGE = os.environ.get("TEST_CHANGE") == "1"
TEST_CHANGE_MAX = int(os.environ.get("TEST_CHANGE_MAX", "20000"))
INDEP_EVAL = os.environ.get("INDEP_EVAL") == "1"
INDEP_SEED = int(os.environ.get("INDEP_SEED", "9001"))
INDEP_SE = float(os.environ.get("INDEP_SE", "0.0005"))
INDEP_BATCH = int(os.environ.get("INDEP_BATCH", "2000"))
INDEP_MAX = int(os.environ.get("INDEP_MAX", "128000"))
REWRITE = float(os.environ.get("REWRITE", "600"))
FAST_OPTS = json.loads(os.environ.get("FAST_OPTS") or "{}")
gamma = float(cfg.get("fast", {}).get("discount_factor", 1.0))
base = data_base(case_name)
paths = np.load(base + "_paths.npy")

lib = import_fast_sddp()
t = time.perf_counter()
t_import = t - T_START
lat = lib.Lattice.load(base + ".fsl")
t_lattice = time.perf_counter() - t
t = time.perf_counter()
prob = case.build_problem(lib)
t_build = time.perf_counter() - t
kw = dict(min_iterations=MIN_ITERS, max_iterations=10 ** 9, num_threads=threads, log_interval=cfg.get("interval", 10),
          bound_test=False, control_variate=True, bound_test_schedule=SCHEDULE)
kw.update(cfg.get("fast", {}))
kw["seed"] = SEED
kw.update(FAST_OPTS)
opt = lib.DynamicOptimizer(prob, lat, **kw)
core = importlib.import_module("fast_sddp._fast_sddp")
maximize = bool(prob.maximize)


class Rule:
    """A rule's state, its tests and its costs so far."""

    def __init__(self, cv, gap):
        self.cv, self.gap = bool(int(cv)), float(gap)
        self.core = core.StoppingRule(self.gap, self.cv, SCHEDULE)
        self.check_seconds, self.check_solves = 0.0, 0
        self.change_seconds, self.last_values = 0.0, None                    # TEST_CHANGE
        self.tests = []
        self.status = None
        self.tag = "%scv%d_gap%g_s%d" % (prefix, int(cv), 100 * self.gap, SEED)


rules = [Rule(*r.split(":")) for r in os.environ.get("RULES", "1:0.05,1:0.01,0:0.05,0:0.01").split(",")]
prov = provenance()
common = {"lib": "fast", "case": case_name, "variant": variant, "threads": threads, "seed": SEED, "time_limit": TIME_LIMIT,
          "fast_opts": FAST_OPTS, "options": {k: v for k, v in kw.items() if k != "num_threads"},
          "version": getattr(lib, "__version__", "?"), "t_import": t_import, "t_lattice": t_lattice, "t_build": t_build,
          "discount_factor": gamma, "provenance": prov, "combined_run": True}
train = {"iteration": [], "bound": [], "seconds": [], "solves": []}           # seconds and solves of the training alone
evaluated = {}                                                                # iteration -> the policy's values
t_eval_all = 0.0


def evaluate(k):
    """The current policy on the common paths, as harness/run.py. The training continues with its cuts afterwards."""
    global t_eval_all
    if NOSIM:
        return {}
    if k not in evaluated:
        t0 = time.perf_counter()
        sim = opt.policy.simulate_paths(paths, num_threads=threads)
        t_sim = time.perf_counter() - t0
        t_eval_all += t_sim
        so = np.asarray(sim.stage_objective, dtype=float)
        tot = (so * gamma ** np.arange(so.shape[1])).sum(axis=1)
        und = so.sum(axis=1)
        evaluated[k] = {"t_sim": t_sim, "sim_mean": float(tot.mean()), "sim_se": float(tot.std(ddof=1) / np.sqrt(len(tot))),
                        "sim_n": int(len(tot)), "sim_mean_undiscounted": float(und.mean()),
                        "sim_se_undiscounted": float(und.std(ddof=1) / np.sqrt(len(und)))}
    return evaluated[k]


indep = {}                                                                    # iteration -> the independent evaluation
t_indep_all = 0.0


def independent(k):
    """The policy after iteration k on independent lattice paths, adjusted and plain (INDEP_EVAL)."""
    global t_indep_all
    if k in indep:
        return indep[k]
    t0 = time.perf_counter()
    bound = train["bound"][-1]
    sign = -1.0 if maximize else 1.0                                          # gap = sign * (value - bound) / |bound|
    adj, raw, seeds = [], [], []
    while True:
        r = opt.evaluate_control_variate(INDEP_BATCH, seed=INDEP_SEED + len(seeds))
        seeds.append(INDEP_SEED + len(seeds))
        adj.append(np.asarray(r["adjusted"], dtype=float))
        raw.append(np.asarray(r["objective"], dtype=float))
        a = np.concatenate(adj)
        se = a.std(ddof=1) / np.sqrt(len(a)) / abs(bound)
        if se <= INDEP_SE or len(a) >= INDEP_MAX:
            break
    a, p = np.concatenate(adj), np.concatenate(raw)
    n = len(a)
    out = {"iteration": k, "bound": bound, "n": n, "seeds": seeds, "batch": INDEP_BATCH, "stream": "evaluate_control_variate",
           "adjusted_mean": float(a.mean()), "adjusted_se": float(a.std(ddof=1) / np.sqrt(n)),
           "plain_mean": float(p.mean()), "plain_se": float(p.std(ddof=1) / np.sqrt(n)),
           "gap": sign * (float(a.mean()) - bound) / abs(bound), "gap_se": float(a.std(ddof=1) / np.sqrt(n)) / abs(bound),
           "plain_gap": sign * (float(p.mean()) - bound) / abs(bound), "plain_gap_se": float(p.std(ddof=1) / np.sqrt(n)) / abs(bound),
           "variance_ratio": float(a.var(ddof=1) / p.var(ddof=1)) if p.var(ddof=1) > 0 else None,
           "seconds": time.perf_counter() - t0}
    t_indep_all += out["seconds"]
    indep[k] = out
    print(json.dumps({"independent_eval": {x: out[x] for x in ("iteration", "n", "gap", "gap_se", "plain_gap", "plain_gap_se", "seconds")}}),
          flush=True)
    return out


def test_change(rule, rec):
    """TEST_CHANGE: the values of the test's paths simulated again, against those of the rule's previous test."""
    t0 = time.perf_counter()
    n = int(rec["sample_size"])
    again = min(n, TEST_CHANGE_MAX) if TEST_CHANGE_MAX > 0 else n
    v = np.asarray(opt._sddp.evaluate_test_paths(0, again, rule.cv), dtype=float)
    out = {"n": n, "simulated_again": again}
    if again == n:
        out.update(mean_again=float(v.mean()),
                   mean_rel_diff=abs(float(v.mean()) - rec["policy_value"]) / max(1.0, abs(rec["policy_value"])))
    if rule.last_values is not None:
        k0, prev = rule.last_values
        m = min(len(prev), n)
        change, before = v[:m] - prev[:m], prev[:m]
        sd_change = float(change.std(ddof=1)) if m > 1 else None
        sd_before = float(before.std(ddof=1)) if m > 1 else None
        out.update(previous_iteration=k0, iterations_apart=rec["iteration"] - k0, shared=m, change_sd=sd_change,
                   value_sd=sd_before, ratio=sd_change / sd_before if sd_before else None)
    rule.last_values = (rec["iteration"], v)
    out["seconds"] = time.perf_counter() - t0
    rule.change_seconds += out["seconds"]
    return out


def finish(rule, status, k):
    """The rule stops after iteration k: its result file, in the format of harness/run.py."""
    rule.status = status
    seconds = train["seconds"][-1] + rule.check_seconds
    bound = train["bound"][-1]
    out = dict(common, tag=rule.tag, status=status, iterations=k, bound=bound, t_solve=seconds,
               total_solves=train["solves"][-1] + rule.check_solves, memory_stop=status == "MEMORY_LIMIT",
               gap_tolerance=rule.gap, control_variate=rule.cv, check_seconds=rule.check_seconds,
               check_solves=rule.check_solves, fresh_tests=rule.tests, t_training=train["seconds"][-1])
    if TEST_CHANGE:
        out["test_change_seconds"] = rule.change_seconds
    # the last test's sample where the rule stopped by it, as the last summary row of a separate run
    last = rule.tests[-1] if rule.tests else None
    by_test = last is not None and last["iteration"] == k
    out["stop_sample_size"] = last["sample_size"] if by_test else None
    out["stop_variance_ratio"] = last["variance_ratio"] if by_test else None
    fs = opt.policy.get_first_stage_solution()
    out["first_stage"] = {a: float(v) for a, v in dict(fs.decisions).items()}
    out.update(evaluate(k))
    if INDEP_EVAL:
        out["independent_eval"] = independent(k)
    if "sim_mean" in out:
        out["sim_gap"] = (bound - out["sim_mean"]) / abs(bound) * (1 if maximize else -1)
    else:
        out.update(sim_mean=None, sim_se=None, sim_n=0)
    out["t_total"] = time.perf_counter() - T_START
    out["maxrss_mb"] = maxrss_mb()
    out["footprint_mb"] = footprint_mb()
    out["provenance"] = end_provenance(dict(prov))
    dest = os.path.join(RESULTS, case_name, variant, "fast_t%d_%s.json" % (threads, rule.tag))
    write_json(dest, out)
    print(json.dumps({k2: out[k2] for k2 in ("tag", "status", "iterations", "bound", "t_solve", "total_solves", "sim_mean", "sim_se")}),
          flush=True)


def write_run(status):
    out = dict(common, tag=prefix + "rules_s%d" % SEED, status=status, summary=train, t_eval=t_eval_all, t_indep=t_indep_all,
               iterations=train["iteration"][-1] if train["iteration"] else 0, bound=train["bound"][-1] if train["bound"] else None,
               rules=[{"tag": r.tag, "control_variate": r.cv, "gap_tolerance": r.gap, "status": r.status,
                       "check_seconds": r.check_seconds, "check_solves": r.check_solves, "fresh_tests": r.tests,
                       "test_change_seconds": r.change_seconds} for r in rules],
               t_solve=train["seconds"][-1] if train["seconds"] else 0.0, t_total=time.perf_counter() - T_START,
               maxrss_mb=maxrss_mb(), footprint_mb=footprint_mb(), memory_stop_by=memory_stop_by)
    out["provenance"] = end_provenance(dict(prov))
    # a run still going writes to .partial.json, so that the file without it marks a finished run
    dest = os.path.join(RESULTS, case_name, variant, "fast_t%d_%s" % (threads, out["tag"]))
    write_json(dest + (".partial.json" if status == "RUNNING" else ".json"), out)
    if status != "RUNNING" and os.path.exists(dest + ".partial.json"):
        os.remove(dest + ".partial.json")


next_write = time.perf_counter() + REWRITE
ended = "ALL_RULES_STOPPED"
memory_stop_by = None                                                         # the measure that ended the run, if one did
while any(r.status is None for r in rules):
    row = opt.iterate(1)
    k = int(row["iteration"])
    train["iteration"].append(k)
    train["bound"].append(float(row["optimistic_bound"]))
    train["seconds"].append(float(row["seconds"]))
    train["solves"].append(int(row["num_solves"]) - sum(r.check_solves for r in rules))   # without the checks so far
    rss, fp = maxrss_mb(), footprint_mb()
    memory_stop = rss > MEM_LIMIT_MB or (fp is not None and fp > MEM_FOOTPRINT_MB)
    if memory_stop and memory_stop_by is None:
        memory_stop_by = {"iteration": k, "maxrss_mb": rss, "footprint_mb": fp,
                          "measure": "peak RSS above MEM_LIMIT_GB" if rss > MEM_LIMIT_MB else "footprint above MEM_FOOTPRINT_GB"}
    hard_stop = STOP_EPOCH is not None and time.time() >= STOP_EPOCH
    for r in rules:
        if r.status is not None:
            continue
        # in the order of the library's stopping rules: time limit, iteration limit, the check
        if TIME_LIMIT is not None and train["seconds"][-1] + r.check_seconds > TIME_LIMIT:
            finish(r, "TIME_LIMIT", k)
            continue
        if MAX_ITERS is not None and k >= MAX_ITERS:
            finish(r, "ITERATION_LIMIT", k)
            continue
        c = opt._sddp.evaluate_stopping_rule(r.core)
        r.check_seconds += c["seconds"]
        r.check_solves += c["solves"]
        if c["fresh_test"] != "NONE":
            rec = test_record(c["test"], maximize, solves=c["solves"], seconds=c["seconds"])
            if TEST_CHANGE:
                rec["change"] = test_change(r, rec)
            r.tests.append(rec)
        if c["status"] != "UNFINISHED":
            finish(r, c["status"], k)
        elif memory_stop:
            finish(r, "MEMORY_LIMIT", k)
        elif hard_stop:
            finish(r, "HARD_STOP", k)
    if memory_stop or hard_stop:
        ended = "MEMORY_LIMIT" if memory_stop else "HARD_STOP"
    if time.perf_counter() >= next_write:
        write_run("RUNNING")
        next_write = time.perf_counter() + REWRITE
write_run(ended)

# After the results, so that a failed save costs only the state. It changes nothing that the run has reported.
if os.environ.get("SAVE_STATE") != "0" and any(r.status in ("TIME_LIMIT", "MEMORY_LIMIT", "HARD_STOP") for r in rules):
    try:
        folder = os.environ.get("STATE_DIR") or os.path.join(os.path.dirname(base), "checkpoints")
        os.makedirs(folder, exist_ok=True)
        state = os.path.join(folder, "%s_%s_fast_t%d_%srules_s%d.vf" % (case_name, variant, threads, prefix, SEED))
        t0 = time.perf_counter()
        opt.save_value_function(state, include_archive=True)
        print(json.dumps({"saved_state": state, "iteration": train["iteration"][-1], "bytes": os.path.getsize(state),
                          "seconds": time.perf_counter() - t0}), flush=True)
    except Exception as e:                                                    # the results above stay valid
        print("the state of the run was not saved: %s" % e, flush=True)
