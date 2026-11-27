"""Continues a run of harness/run_rules.py that a limit ended, from where it stopped: a warm start of the training,
not a new run. A new optimizer loads the value functions of the run
(run_rules.py saves them at the end of such a run) and trains on. Every rule that a limit ended goes on with its clock, its tests and its
solves so far. The rules that stopped by their check are not touched.
Usage: $FAST_PYTHON harness/continue_rules.py <case> <variant> <threads> <prefix of the run> <prefix of the continuation>
       $FAST_PYTHON harness/continue_rules.py <case> <variant> <threads> <prefix of the run> --open      the rules a limit ended, exit 10 if there is none, 11 without a result file
       $FAST_PYTHON harness/continue_rules.py <case> <variant> <threads> <prefix of the run> --rebuild   the state of a run that has none
--rebuild is for a run that ended before run_rules.py saved anything. The training does not depend on the checks, so the seed and the thread count
of the run give the same training without them. It trains to the run's last iteration, compares the bound with the run's at every iteration, ends
with exit status 3 at the first difference, compares the policy on the common paths at the end and saves the state the run would have saved.
The continuation first checks the state: the bound and the policy value on the common paths must equal the run's exactly, else exit status 3.
Writes to BENCH_RESULTS/<case>/<variant>/:
  fast_t<threads>_<prefix><cv>_gap<g>_s<seed>.json   one file per rule when it stops, in the format of run_rules.py. iterations, t_solve,
                                                     t_training, total_solves, check_seconds, check_solves and fresh_tests count from the start of the
                                                     run, t_after_state and iterations_after_state from the state. New tests have "continued": true
  fast_t<threads>_<prefix>rules_s<seed>.json         the continuation: its rows after the state (iteration, seconds and solves count from the start
                                                     of the run), its rules (.partial.json instead, every REWRITE seconds while it runs). It can
                                                     be continued in the same way, with the state of a continuation that a limit ended
What a continued rule's seconds count: the training up to its stop and its own checks, as in run_rules.py. They do not count a rebuild or the evaluations.
What a continuation does not reproduce of one longer run:
  1. It draws other forward paths and test paths, from the seed CONTINUE_SEED, since the same seed would repeat those of the run.
  2. A rule's window of forward objectives starts empty, so its first screen is window_size iterations after the state (20 iterations).
  3. The state is that of the end of the run, so a rule that hit its limit earlier ran no tests between its limit and the state. It cannot stop there,
     and its clock does not count these tests.
  4. The surrogates of the control variate are not in the file. The next iterations rebuild them (a CV rule only, DynamicOptimizer.load_value_function).
Its schedule of tests goes on: the next scheduled test is the one due after the state, not a new first one.
Env: SEED (the seed of the run, default 1), CONTINUE_SECONDS (seconds of a rule after the state, default 28800), CONTINUE_SEED (default the run's seed plus 1000),
     MEM_LIMIT_GB (default 12), STOP_EPOCH (Unix time: the rules left end there, status HARD_STOP), NOSIM=1 (no evaluations), REWRITE (default 600),
     BENCH_RESULTS, BENCH_DATA, STATE_DIR (default <BENCH_DATA>/checkpoints)."""
import importlib, json, os, sys, time
T_START = time.perf_counter()
import numpy as np
from common import (RESULTS, data_base, end_provenance, import_fast_sddp, load_case, maxrss_mb, provenance, test_record,
                    write_json)

LIMITS = ("TIME_LIMIT", "MEMORY_LIMIT", "HARD_STOP")
case_name, variant, threads, old_prefix, action = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
SEED = int(os.environ.get("SEED", "1"))
folder = os.path.join(RESULTS, case_name, variant)
base = data_base(case_name)
STATE_DIR = os.environ.get("STATE_DIR") or os.path.join(os.path.dirname(base), "checkpoints")


def state_file(prefix):
    return os.path.join(STATE_DIR, "%s_%s_fast_t%d_%srules_s%d.vf" % (case_name, variant, threads, prefix, SEED))


try:
    with open(os.path.join(folder, "fast_t%d_%srules_s%d.json" % (threads, old_prefix, SEED))) as f:
        old = json.load(f)
except (OSError, ValueError):
    print("%s, seed %d: no result file of the run with the prefix %s" % (case_name, SEED, old_prefix))
    sys.exit(11)
open_rules = [r for r in old["rules"] if r["status"] in LIMITS]
if action == "--open":
    for r in open_rules:
        print(r["tag"], r["status"])
    sys.exit(0 if open_rules else 10)

N = int(old["iterations"])                                                     # the state's iteration
NOSIM = os.environ.get("NOSIM") == "1"
MEM_LIMIT_MB = float(os.environ.get("MEM_LIMIT_GB", "12")) * 1024
STOP_EPOCH = float(os.environ["STOP_EPOCH"]) if os.environ.get("STOP_EPOCH") else None
REWRITE = float(os.environ.get("REWRITE", "600"))
LIMIT = float(os.environ.get("CONTINUE_SECONDS", "28800"))
gamma = float(old["discount_factor"])
paths = np.load(base + "_paths.npy")
lib = import_fast_sddp()
core = importlib.import_module("fast_sddp._fast_sddp")
case = load_case(case_name)
lat = lib.Lattice.load(base + ".fsl")
prob = case.build_problem(lib)
maximize = bool(prob.maximize)


def fail(text):
    print("FAILED: " + text, flush=True)
    sys.exit(3)


def policy_value(opt):
    """The policy on the common paths, as harness/run_rules.py: (seconds, values of the result file)."""
    t0 = time.perf_counter()
    sim = opt.policy.simulate_paths(paths, num_threads=threads)
    seconds = time.perf_counter() - t0
    so = np.asarray(sim.stage_objective, dtype=float)
    tot = (so * gamma ** np.arange(so.shape[1])).sum(axis=1)
    und = so.sum(axis=1)
    return seconds, {"t_sim": seconds, "sim_mean": float(tot.mean()), "sim_se": float(tot.std(ddof=1) / np.sqrt(len(tot))), "sim_n": int(len(tot)),
                     "sim_mean_undiscounted": float(und.mean()), "sim_se_undiscounted": float(und.std(ddof=1) / np.sqrt(len(und)))}


def check_state(opt):
    """The bound and the policy of the state against the run's last ones, exactly. Returns what was compared."""
    if opt.optimistic_bound() != old["bound"]:
        fail("the bound of the state is %r, the run ended with %r" % (opt.optimistic_bound(), old["bound"]))
    out = {"bound": old["bound"], "policy_compared_with": None, "policy_value": None}
    if NOSIM:
        return out
    for r in old["rules"]:
        try:
            with open(os.path.join(folder, "fast_t%d_%s.json" % (threads, r["tag"]))) as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        if d.get("iterations") == N and d.get("sim_mean") is not None:
            _, v = policy_value(opt)
            if v["sim_mean"] != d["sim_mean"]:
                fail("the policy value of the state on the common paths is %r, the run has %r (%s)" % (v["sim_mean"], d["sim_mean"], r["tag"]))
            out.update(policy_compared_with=r["tag"], policy_value=d["sim_mean"])
            print("the state equals the run: bound %.10e, policy value %.10e" % (out["bound"], out["policy_value"]), flush=True)
            return out
    print("the state equals the run in its bound %.10e. No rule of the run has a policy value at iteration %d to compare with" % (out["bound"], N), flush=True)
    return out


if action == "--rebuild":
    if not open_rules:
        fail("no rule of the run was ended by a limit")
    if os.path.exists(state_file(old_prefix)):
        fail("the state exists: " + state_file(old_prefix))
    opt = lib.DynamicOptimizer(prob, lat, **dict(old["options"], num_threads=threads))
    bounds = old["summary"]["bound"]
    t0 = time.perf_counter()
    for k in range(N):
        row = opt.iterate(1)
        if float(row["optimistic_bound"]) != bounds[k]:
            fail("iteration %d has the bound %r, the run has %r" % (k + 1, float(row["optimistic_bound"]), bounds[k]))
        if (k + 1) % 500 == 0:
            print("iteration %d, bound %.10e equals the run's, %.0f s, the run took %.0f s" % (k + 1, bounds[k], time.perf_counter() - t0, old["summary"]["seconds"][k]), flush=True)
    seconds = time.perf_counter() - t0
    check = check_state(opt)
    os.makedirs(STATE_DIR, exist_ok=True)
    t0 = time.perf_counter()
    opt.save_value_function(state_file(old_prefix), include_archive=True)
    print(json.dumps({"rebuilt_state": state_file(old_prefix), "iteration": N, "training_seconds": seconds, "training_seconds_of_the_run": old["summary"]["seconds"][-1],
                      "bytes": os.path.getsize(state_file(old_prefix)), "save_seconds": time.perf_counter() - t0, "check": check, "maxrss_mb": maxrss_mb()}), flush=True)
    sys.exit(0)

prefix = action
if not open_rules:
    fail("no rule of the run was ended by a limit")
if not os.path.exists(state_file(old_prefix)):
    fail("no state: " + state_file(old_prefix))
continue_seed = int(os.environ.get("CONTINUE_SEED") or int(old["options"]["seed"]) + 1000)
kw = dict(old["options"], num_threads=threads, seed=continue_seed)
opt = lib.DynamicOptimizer(prob, lat, **kw)
t0 = time.perf_counter()
info = opt.load_value_function(state_file(old_prefix))
load_seconds = time.perf_counter() - t0
check = check_state(opt)
print("loaded %s in %.1f s: %d cuts, %d archived, %d trial points" % (state_file(old_prefix), load_seconds, info["num_cuts"], info["num_archived"], info["num_points"]), flush=True)

T0 = float(old["summary"]["seconds"][-1])                                      # training seconds up to the state
S0 = int(old["summary"]["solves"][-1])                                         # training solves up to the state
schedule = int(old["options"].get("bound_test_schedule", 50))
next_old = schedule
while 0 < next_old <= N:
    next_old *= 2                                                              # the next scheduled test after the state, in the run's iterations


def number(v):
    """A float for JSON, null for NaN and infinity (harness/run.py: col)."""
    v = float(v)
    return v if np.isfinite(v) else None


class Rule:
    """A rule of the run that goes on: its tests, seconds and solves up to the state and after it."""

    def __init__(self, r):
        self.cv, self.gap = bool(r["control_variate"]), float(r["gap_tolerance"])
        self.core = core.StoppingRule(self.gap, self.cv, next_old - N if next_old > 0 else 0)
        self.old_seconds, self.old_solves = float(r["check_seconds"]), int(r["check_solves"])
        self.old_tests = list(r["fresh_tests"])
        self.old_tag, self.old_status = r["tag"], r["status"]
        self.seconds, self.solves = 0.0, 0                                     # checks after the state
        self.tests = []                                                        # tests after the state
        self.status = None
        self.tag = "%scv%d_gap%g_s%d" % (prefix, int(self.cv), 100 * self.gap, SEED)


rules = [Rule(r) for r in open_rules]
prov = provenance()
continued_from = {"prefix": old_prefix, "state": os.path.basename(state_file(old_prefix)), "iteration": N, "training_seconds": T0, "training_solves": S0,
                  "check": check, "load_seconds": load_seconds, "num_cuts": info["num_cuts"], "num_archived": info["num_archived"], "next_scheduled_test": next_old,
                  "tags": [r.old_tag for r in rules], "seed_of_the_run": int(old["options"]["seed"]), "commit_of_the_run": (old.get("provenance") or {}).get("commit")}
common = {"lib": "fast", "case": case_name, "variant": variant, "threads": threads, "seed": SEED, "continue_seed": continue_seed, "time_limit": LIMIT,
          "options": {k: v for k, v in kw.items() if k != "num_threads"}, "version": getattr(lib, "__version__", "?"), "discount_factor": gamma,
          "provenance": prov, "combined_run": True, "continued_from": continued_from}
train = {"iteration": [], "bound": [], "seconds": [], "solves": []}            # after the state, counted from the start of the run
evaluated = {}
t_eval_all = 0.0


def evaluate(k):
    global t_eval_all
    if NOSIM:
        return {}
    if k not in evaluated:
        seconds, evaluated[k] = policy_value(opt)
        t_eval_all += seconds
    return evaluated[k]


def finish(rule, status, k):
    """The rule stops after iteration k of the run: its result file, in the format of harness/run_rules.py, counted from the start of the run."""
    rule.status = status
    bound = train["bound"][-1]
    tests = rule.old_tests + rule.tests
    out = dict(common, tag=rule.tag, status=status, iterations=k, iterations_after_state=k - N, bound=bound,
               t_solve=train["seconds"][-1] + rule.old_seconds + rule.seconds, t_after_state=train["seconds"][-1] - T0 + rule.seconds,
               total_solves=train["solves"][-1] + rule.old_solves + rule.solves, memory_stop=status == "MEMORY_LIMIT", gap_tolerance=rule.gap,
               control_variate=rule.cv, check_seconds=rule.old_seconds + rule.seconds, check_solves=rule.old_solves + rule.solves, fresh_tests=tests,
               t_training=train["seconds"][-1], status_of_the_run=rule.old_status)
    last = tests[-1] if tests else None
    by_test = last is not None and last["iteration"] == k
    out["stop_sample_size"] = last["sample_size"] if by_test else None
    out["stop_variance_ratio"] = last["variance_ratio"] if by_test else None
    fs = opt.policy.get_first_stage_solution()
    out["first_stage"] = {a: float(v) for a, v in dict(fs.decisions).items()}
    out.update(evaluate(k))
    if "sim_mean" in out:
        out["sim_gap"] = (bound - out["sim_mean"]) / abs(bound) * (1 if maximize else -1)
    else:
        out.update(sim_mean=None, sim_se=None, sim_n=0)
    out["t_total"] = time.perf_counter() - T_START
    out["maxrss_mb"] = maxrss_mb()
    out["provenance"] = end_provenance(dict(prov))
    write_json(os.path.join(folder, "fast_t%d_%s.json" % (threads, rule.tag)), out)
    print(json.dumps({k2: out[k2] for k2 in ("tag", "status", "iterations", "iterations_after_state", "bound", "t_solve", "t_after_state", "total_solves", "sim_mean", "sim_se")}), flush=True)


def write_run(status):
    out = dict(common, tag=prefix + "rules_s%d" % SEED, status=status, summary=train, t_eval=t_eval_all,
               iterations=train["iteration"][-1] if train["iteration"] else N, bound=train["bound"][-1] if train["bound"] else old["bound"],
               rules=[{"tag": r.tag, "control_variate": r.cv, "gap_tolerance": r.gap, "status": r.status, "check_seconds": r.old_seconds + r.seconds,
                       "check_solves": r.old_solves + r.solves, "fresh_tests": r.old_tests + r.tests} for r in rules],
               t_solve=train["seconds"][-1] if train["seconds"] else T0, t_total=time.perf_counter() - T_START, maxrss_mb=maxrss_mb())
    out["provenance"] = end_provenance(dict(prov))
    dest = os.path.join(folder, "fast_t%d_%s" % (threads, out["tag"]))
    write_json(dest + (".partial.json" if status == "RUNNING" else ".json"), out)
    if status != "RUNNING" and os.path.exists(dest + ".partial.json"):
        os.remove(dest + ".partial.json")


next_write = time.perf_counter() + REWRITE
ended = "ALL_RULES_STOPPED"
while any(r.status is None for r in rules):
    row = opt.iterate(1)
    k = N + int(row["iteration"])
    after = float(row["seconds"])
    train["iteration"].append(k)
    train["bound"].append(float(row["optimistic_bound"]))
    train["seconds"].append(T0 + after)
    train["solves"].append(S0 + int(row["num_solves"]) - sum(r.solves for r in rules))
    memory_stop = maxrss_mb() > MEM_LIMIT_MB
    hard_stop = STOP_EPOCH is not None and time.time() >= STOP_EPOCH
    for r in rules:
        if r.status is not None:
            continue
        if after + r.seconds > LIMIT:
            finish(r, "TIME_LIMIT", k)
            continue
        c = opt._sddp.evaluate_stopping_rule(r.core)
        r.seconds += c["seconds"]
        r.solves += c["solves"]
        if c["fresh_test"] != "NONE":
            r.tests.append(test_record(c["test"], maximize, solves=c["solves"], seconds=c["seconds"], continued=True))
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

# After the results, as in harness/run_rules.py: a failed save costs only the state.
if os.environ.get("SAVE_STATE") != "0" and any(r.status in LIMITS for r in rules):
    try:
        os.makedirs(STATE_DIR, exist_ok=True)
        t0 = time.perf_counter()
        opt.save_value_function(state_file(prefix), include_archive=True)
        print(json.dumps({"saved_state": state_file(prefix), "iteration": train["iteration"][-1], "bytes": os.path.getsize(state_file(prefix)),
                          "seconds": time.perf_counter() - t0}), flush=True)
    except Exception as e:
        print("the state of the continuation was not saved: %s" % e, flush=True)
