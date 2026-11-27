"""A result file for a run of SDDP.jl or MSPPy that ended without writing one: harness/footprint_guard.py ended it, or
the driver's cap did. Its progress log holds the build and the end of every iteration with the time and the bound, so the file
records where the run was when it ended: the iterations it completed, their bounds and seconds of training, and the phase
(build or training).
Usage: python harness/salvage_progress.py <sddpjl|msppy> <case> <variant> <threads> <tag> <label> <progress log> <guard record>
The progress log is sddpjl/run_sddp.jl's PHASE_LOG or msppy/run_msppy.py's PROGRESS_LOG. The file goes where the runner would
have written it (sddpjl_gurobi_t<threads>_<tag>.json, msppy_cvarfix_t<threads>_<tag>.json) with "salvaged": true, status
MEMORY_LIMIT when the guard ended the run, KILLED otherwise. The seconds of an iteration are its end minus the start of the
training, both from the log (SDDP.jl's own log counts from the same start, within a few milliseconds)."""
import json, os, re, sys, time

from common import RESULTS, write_json

lib, case, variant, threads, tag, label, progress, guard = sys.argv[1:9]
threads = int(threads)
g = None
try:
    with open(guard) as f:
        lines = [l for l in f if l.strip()]
    g = json.loads(lines[-1]) if lines else None
except (OSError, ValueError):
    pass
ended_by_guard = bool(g and g.get("ended"))
rows = {"iteration": [], "bound": [], "seconds": []}
t_build = train_start = build_start = None
fp_build = None
last_fp = None
try:
    with open(progress) as f:
        text = f.read().splitlines()
except OSError:
    text = []
if lib == "sddpjl":
    for line in text:
        m = re.match(r"\S+ (\d+) (.*) \(peak RSS (\d+) MB(?:, footprint (-?\d+|NaN) MB)?\)$", line)
        if not m:
            continue
        unix, what = float(m.group(1)), m.group(2)
        if m.group(4) not in (None, "NaN"):
            last_fp = float(m.group(4))
        if what.startswith("build starts"):
            build_start = unix
        elif what.startswith("training starts"):
            u = re.search(r"unix=([\d.eE+-]+)", what)
            train_start = float(u.group(1)) if u else unix
            t = re.search(r"t_build=([\d.]+)", what)
            t_build = float(t.group(1)) if t else None
            fp_build = last_fp
        elif what.startswith("iteration "):
            it = re.match(r"iteration (\d+) ends bound=(\S+)(?: unix=([\d.eE+-]+))?", what)
            if it and train_start is not None:
                rows["iteration"].append(int(it.group(1)))
                rows["bound"].append(float(it.group(2)))
                rows["seconds"].append((float(it.group(3)) if it.group(3) else unix) - train_start)
    fname = "sddpjl_gurobi_t%d_%s.json" % (threads, tag)
else:
    for line in text:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        last_fp = r.get("footprint_mb", last_fp)
        if r.get("event") == "build ends":
            t_build, train_start, fp_build = r.get("t_build"), r.get("train_start_unix"), r.get("footprint_mb")
        elif r.get("event") in ("iteration", "training ends") and (not rows["iteration"] or r["iteration"] > rows["iteration"][-1]):
            rows["iteration"].append(int(r["iteration"]))
            rows["bound"].append(float(r["bound"]))
            rows["seconds"].append(float(r["seconds"]))
    fname = "msppy_cvarfix_t%d_%s.json" % (threads, tag)
end_unix = g.get("unix") if g and g.get("ended") else None
out = {"lib": lib, "case": case, "variant": variant, "threads": threads, "tag": tag, "salvaged": True, "label": label,
       "status": "MEMORY_LIMIT" if ended_by_guard else "KILLED", "memory_stop": ended_by_guard,
       "phase_at_end": "training" if train_start is not None else "build", "summary": rows,
       "iterations": rows["iteration"][-1] if rows["iteration"] else 0, "bound": rows["bound"][-1] if rows["bound"] else None,
       "t_build": t_build, "footprint_after_build_mb": fp_build, "guard": g,
       "seconds_of_training_at_the_end": (end_unix - train_start) if (end_unix and train_start) else None,
       "seconds_of_build_at_the_end": (end_unix - build_start) if (end_unix and build_start and train_start is None) else None,
       "footprint_mb": g.get("footprint_mb") if g else last_fp, "maxrss_mb": g.get("rss_mb") if g else None,
       "provenance": {"commit": os.environ.get("BENCH_COMMIT"), "dirty": os.environ.get("BENCH_DIRTY") == "1",
                      "salvaged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
       "sim_mean": None, "sim_se": None, "sim_n": 0}
dest = os.path.join(RESULTS, case, variant, fname)
if os.path.exists(dest):
    raise SystemExit("%s exists: nothing salvaged" % dest)
write_json(dest, out)
print("salvaged %s: status %s, phase %s, %d iterations, footprint %s MB" % (dest, out["status"], out["phase_at_end"], out["iterations"],
                                                                         out["footprint_mb"]))
