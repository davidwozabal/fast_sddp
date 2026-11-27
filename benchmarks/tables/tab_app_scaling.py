"""Table tab:app_scaling: seconds per iteration on Brazil 120 (risk neutral) with K nodes per stage, and the speed-up of
fast_sddp with 2 and 4 threads.

Usage: python benchmarks/tables/tab_app_scaling.py [--notes] [--provenance]
       --notes also prints the numbers of the text of Appendix B as LaTeX comments.

Left part, four threads, risk neutral:
1. fast_sddp, K = 10 to 500: <results>/brazil50_k<K>/neutral/fast_t4_scale_s1 (K = 50: brazil50/neutral), 100
   iterations, t_solve / iterations. K = 1,000: brazil_k1000/neutral/fast_t4_budget3600_s1 (a one-hour run), the
   seconds of its summary row of iteration 100 divided by 100.
2. SDDP.jl with Gurobi, K = 10, 50, 200: <results>/batch7_repeat/<case>/neutral/sddpjl_gurobi_t4_scale_s1, 53
   iterations (50 and the three that SDDP.jl does beyond the limit), t_solve / iterations. These are the repeat runs on
   the quiet machine of 2026-11-05 05:46, not the files of the same name in the case folders (the first runs, made under
   load, which give 0.064, 0.342 and 3.075). "--": no run.
3. SDDP.jl, K = 1,000: <results>/k1000_iter1/k1000.log (a clean test of one iteration). The cell is "> 2,700", 45
   minutes, the claim of the paper that this test checks, if the log shows that no
   iteration ended within the first 2,700 s of the training. Otherwise the cell is the end of the first iteration.
Formats: fast_sddp with three decimals below 1 and two from 1 on, SDDP.jl with two decimals and at least two significant
digits, rounded half up.

Right part: the speed-up t_solve(1 thread) / t_solve(n threads) of fast_sddp for the fixed number of iterations, files
<results>/{gas,brazil_small,brazil50}/neutral/fast_t<n>_thr_s1 with n = 1, 2, 4, two decimals. The script warns (on
stderr) if the bounds of the runs with 1, 2, 4 and 8 threads of a case are not bit-identical (the text: bit-identical
for all numbers of threads).
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import re

import _tables as T

LABEL = "tab:app_scaling"
NODES = [(10, "brazil50_k10"), (20, "brazil50_k20"), (50, "brazil50"), (100, "brazil50_k100"), (200, "brazil50_k200"),
         (500, "brazil50_k500"), (1000, "brazil_k1000")]
K1000_LOG = os.path.join("k1000_iter1", "k1000.log")
CLAIM_SECONDS = 2700        # 45 minutes: the paper's claim for SDDP.jl at K = 1,000, which the run of k1000_iter1 checks
SPEEDUP_CASES = ["gas", "brazil_small", "brazil50"]
THREADS = [2, 4]                # the columns of the right part
CHECKED = [2, 4, 8]             # the runs whose bounds must equal those with one thread
LEFT = ["K", "fast_sddp (s per iteration)", "SDDP.jl Gurobi (s per iteration)"]
RIGHT = ["case", "2 threads", "4 threads"]


def fast_per_iteration(case):
    p = T.path(case, "neutral", "fast_t4_scale_s1.json")
    if os.path.exists(p):
        d = T.load(p)
        return d["t_solve"] / d["iterations"]
    d = T.load(os.path.join(case, "neutral", "fast_t4_budget3600_s1.json"))
    s = d["summary"]
    i = s["iteration"].index(100)
    return s["seconds"][i] / 100.0


def sddpjl_per_iteration(case):
    p = T.path("batch7_repeat", case, "neutral", "sddpjl_gurobi_t4_scale_s1.json")
    if not os.path.exists(p):
        return None
    d = T.load(p)
    return d["t_solve"] / d["iterations"]


def parse_k1000_log():
    """{start, stop, iteration_ends, top_gb}: epoch seconds of the start of the training and of the stop, of every line
    that reports the end of an iteration, and top's memory figure (GB) at every sample during the training."""
    p = T.path(K1000_LOG)
    out = {"start": None, "stop": None, "iteration_ends": [], "top_gb": [], "commit": None, "dirty": None}
    with open(p) as fh:
        for line in fh:
            parts = line.split(" ", 2)
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            t, msg = int(parts[1]), parts[2]
            m = re.search(r"commit (\w+)(\+dirty)?", msg)
            if m and out["commit"] is None:
                out["commit"], out["dirty"] = m.group(1)[:7], bool(m.group(2))
            if msg.startswith("training starts"):
                out["start"] = t
            elif msg.startswith("stopping the run") or msg.startswith("run ends"):
                out["stop"] = out["stop"] or t
            elif re.match(r"iteration \d+ ends|iteration ends", msg):
                out["iteration_ends"].append(t)
            m = re.search(r"top_mem=(\d+(?:\.\d+)?)G", msg)
            if m and out["start"] is not None:
                out["top_gb"].append((t, float(m.group(1))))
    T.note_read(p, commit=out["commit"] or "-", dirty=out["dirty"], date=None)
    return out


def sddpjl_k1000_cell():
    log = parse_k1000_log()
    ends = [t - log["start"] for t in log["iteration_ends"]]
    if ends and min(ends) <= CLAIM_SECONDS:
        return T.Cell(T.fmt_2dec(min(ends)), min(ends))
    if log["stop"] is not None and log["stop"] - log["start"] >= CLAIM_SECONDS:
        return T.Cell(r"$> %s$" % T.fmt_int(CLAIM_SECONDS, sep=True), CLAIM_SECONDS)
    return T.Cell("n/a")


def thread_runs(case):
    return {n: T.load(os.path.join(case, "neutral", "fast_t%d_thr_s1.json" % n)) for n in [1] + CHECKED}


def build(argv=()):
    lines = []
    for k, case in NODES:
        f = fast_per_iteration(case)
        if k == 1000:
            j = sddpjl_k1000_cell()
        else:
            v = sddpjl_per_iteration(case)
            j = T.Cell(T.fmt_2dec(v), v) if v is not None else T.dash()
        lines.append(T.Row("K = %d" % k, [T.Cell(T.fmt_int(k, sep=True)), T.Cell(T.fmt_3(f), f), j], LEFT, nkey=1))
    lines.append(T.Raw(""))                                      # the second tabular
    for case in SPEEDUP_CASES:
        rs = thread_runs(case)
        if any(rs[n]["summary"]["bound"] != rs[1]["summary"]["bound"] for n in CHECKED):
            print("warning: %s: the bounds differ between the thread counts" % case, file=sys.stderr)
        cells = [T.Cell(T.CASE_LABEL[case])]
        for n in THREADS:
            x = rs[1]["t_solve"] / rs[n]["t_solve"]
            cells.append(T.Cell(T.fmt_fixed(x, 2), x))
        lines.append(T.Row(T.CASE_LABEL[case], cells, RIGHT, nkey=1))
    if "--notes" in argv:
        lines += notes()
    return lines


def notes():
    """The numbers of the text of Appendix B, as LaTeX comment lines."""
    out = []
    f = {k: fast_per_iteration(c) for k, c in NODES}
    j = {k: sddpjl_per_iteration(c) for k, c in NODES}
    out.append("% fast_sddp seconds per iteration: K = 10 " + T.fmt_3(f[10]) + ", K = 500 " + T.fmt_2dec(f[500])
               + ", K = 1,000 " + T.fmt_fixed(f[1000], 1))
    out.append("%% SDDP.jl Gurobi over fast_sddp: K = 10 %s, K = 50 %s, K = 200 %s" % tuple(
        T.fmt_fixed(j[k] / f[k], 1) for k in (10, 50, 200)))
    log = parse_k1000_log()
    tops = log["top_gb"]
    out.append("%% SDDP.jl at K = 1,000 (k1000_iter1/k1000.log): no iteration ended in the %d s from the start of the "
               "training to the stop; top's memory figure %g GB at the first sample of the training, %g GB at the last"
               % (log["stop"] - log["start"], tops[0][1], tops[-1][1]))
    d = T.load(os.path.join("brazil_k1000", "neutral", "fast_t4_b11_budget3600_s1.json"))
    out.append("%% fast_sddp at K = 1,000 after one hour (fast_t4_b11_budget3600_s1): peak footprint %s MB = %s GB"
               % (T.fmt_int(d["driver"]["peak_footprint_mb"]), T.fmt_fixed(d["driver"]["peak_footprint_mb"] / 1024, 1)))
    four = []
    for case in SPEEDUP_CASES:
        rs = thread_runs(case)
        four.append(rs[1]["t_solve"] / rs[4]["t_solve"])
    out.append("%% four threads reduce the training time by factors of %s to %s (%s to %s)"
               % (T.fmt_fixed(min(four), 1), T.fmt_fixed(max(four), 1), T.fmt_fixed(min(four), 2), T.fmt_fixed(max(four), 2)))
    return [T.Raw(s) for s in out]


if __name__ == "__main__":
    sys.exit(T.main(build))
