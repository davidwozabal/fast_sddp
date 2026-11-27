"""Cuts a time-budget run at the first iteration at whose end the physical footprint exceeds a limit (default 14 GB,
14,336 MB), where harness/footprint_guard.py would have ended it: the output keeps the summary rows up to and including
that iteration, with status MEMORY_LIMIT and a guard record like the runners' (marked as derived).
The footprint per iteration comes from the run's progress log (results_m1/batch11_progress/<run>.progress): SDDP.jl's
text lines "iteration N ends ... (peak RSS R MB, footprint F MB)" (PHASE_LOG of sddpjl/run_sddp.jl) and MSPPy's JSON
lines with "footprint_mb" (PROGRESS_LOG of msppy/run_msppy.py).
Used for Brazil SA100 in figures/make_bounds_figure.py: the runs of SDDP.jl and MSPPy of 2026-11-15 ran without a memory
guard, and the cut applies to them the 14 GB limit that ended their runs on the portfolio case.
Usage: python3 harness/footprint_cut.py <result.json> <run.progress> <out.json> [limit_mb]"""
import json, os, re, sys


def footprints(progress):
    """iteration -> footprint in MB at its end"""
    out = {}
    for line in open(progress):
        line = line.strip()
        if line.startswith("{"):
            r = json.loads(line)
            if r.get("event") == "iteration" and "footprint_mb" in r:
                out[int(r["iteration"])] = float(r["footprint_mb"])
            continue
        m = re.search(r"iteration (\d+) ends .*footprint (\d+(?:\.\d+)?) MB", line)
        if m:
            out[int(m.group(1))] = float(m.group(2))
    return out


def main():
    src, progress, dst = sys.argv[1:4]
    limit = float(sys.argv[4]) if len(sys.argv) > 4 else 14336.0
    d = json.load(open(src))
    fp = footprints(progress)
    s = d["summary"]
    its = [int(i) for i in s["iteration"]]
    k = next((n for n, i in enumerate(its) if fp.get(i, 0.0) > limit), None)
    if k is None:
        sys.exit("%s: no iteration ends above %.0f MB" % (src, limit))
    s = {key: list(v[:k + 1]) for key, v in s.items()}
    d["summary"] = s
    d["iterations"] = its[k]
    d["status"] = "MEMORY_LIMIT"
    d["memory_stop"] = True
    d["t_solve"] = s["seconds"][-1]
    d["footprint_mb"] = fp[its[k]]
    d["guard"] = {"guard": "footprint", "ended": True, "limit_mb": limit, "footprint_mb": fp[its[k]],
                  "seconds": s["seconds"][-1], "derived": True,
                  "derived_from": os.path.relpath(src, os.path.dirname(os.path.abspath(dst))),
                  "progress": os.path.relpath(progress, os.path.dirname(os.path.abspath(dst))),
                  "note": "cut after the run by harness/footprint_cut.py: the run had no memory guard"}
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    json.dump(d, open(dst, "w"), indent=1)
    print("%s: cut after iteration %d of %d at %.1f s, footprint %.0f MB, bound %.10g -> %s" % (
        os.path.basename(src), its[k], len(its), s["seconds"][-1], fp[its[k]], s["bound"][-1], dst))


if __name__ == "__main__":
    main()
