"""Train and evaluate the Brazilian case with fast_sddp (the only driver of the case).

Usage (from the repository root, extension built with ``python3 setup.py build_ext --inplace``)::

    PYTHONPATH=python python3 cases/brazil/run.py --nodes 100 --iterations 1000 --seed 1 --tag main
    PYTHONPATH=python python3 cases/brazil/run.py --risk cvar --alpha 0.1 --lambda 0.05 --tag cvar005
    PYTHONPATH=python python3 cases/brazil/run.py --iterations 300 --no-eval --tag bench    # training only
    PYTHONPATH=python python3 cases/brazil/run.py --nodes 20 --iterations 100 --replay-interval 5 \
        --replay-batch-size 20 --no-eval --tag replay                                      # experience replay
    PYTHONPATH=python python3 cases/brazil/run.py --model ts --nodes 100 --iterations 1000 --tag ts_k100  # TS model

Models (``--model``): ``mc`` (default), MC-SDDP on a lattice of the fitted GPAR inflow process
(``case.build_problem``, ``build_process``, ``build_lattice``); ``ts``, MSPPy's TS formulation
(``TS.ipynb``): inflow states in the stage problems and stagewise independent noise exp(eta),
eta ~ N(0, sigma_m), on a lattice with one transition row per stage, so the nodes of a stage share
their cuts (``case.build_ts_problem``, ``build_ts_process``, ``build_ts_lattice``; ``--nodes``
defaults to 100 as MSPPy's 100 samples per stage). Everything else (options, outputs) is the same
for both models; "the process" below is the GPAR process or the TS noise.

Training: exactly ``--iterations`` iterations (no stopping test), each with one forward path (on the
process by default, ``--forward lattice`` samples the lattice; ``--forward all-nodes`` solves
every lattice node instead, ``forward_pass="all_nodes"``) and a backward pass over all lattice
nodes; the bound of every iteration is recorded. The script calls ``iterate(1)`` in a loop,
so that it can print progress and record every iteration without any polling.

Discounting: the optimizer gets ``discount_factor=--discount``, by default the case's
``case.DISCOUNT_FACTOR`` (0.9906 per month, MSPPy's). The bound and the forward-path costs (``lower_bound``, ``path_cost``) are the
discounted objective sum_t gamma**t c_t (stage 0 undiscounted). The simulated stage costs
(``Simulation.stage_objective``) are undiscounted; the script stores the totals of every simulated
path and historical window both discounted (``*_total_discounted``, comparable with the bound) and
undiscounted (``*_total_undiscounted``). The operational statistics (cost of months 13-24,
deficits, storage) are undiscounted.

Evaluation (skipped with ``--no-eval``): (a) ``--sim-paths`` fresh paths of the process (seed
``seed + 1000``; 0 skips it), (b) the historical windows of ``--stages`` months that start in a
January and contain no missing value (``case.historical_paths``; for 120 months the 64 windows
starting 1931..1973 and 1984..2004), initial storage of ``data/hydro.csv``. With ``--model ts``
the windows are replayed as the noise that reproduces them (``case.ts_noise``), so the inflow
states equal the record from stage 0 on; the CHECK line prints the largest relative deviation of
the inflow states from the record and, on the simulated paths, from the recursion
(``case.ts_inflows``). ``--inspect`` prints the root decision and the dispatch along two
simulated paths.

Outputs in ``--out`` (default ``cases/brazil/out/``):

* ``py_<tag>_summary.csv``: per iteration the bound (``lower_bound``) and the cost of the forward
  path (``path_cost``), both discounted, the time, the cut and solve counts;
* ``py_<tag>_eval.npz``: ``lower_bound``, ``path_cost``; for the simulation ``sim_stage_costs``
  (paths, T; undiscounted), ``sim_total_discounted``, ``sim_total_undiscounted``,
  ``sim_quantile_levels``, ``sim_quantiles_discounted``, ``sim_quantiles_undiscounted``,
  ``sim_v_SE``; for the historical windows ``hist_years``, ``hist_stage_costs`` (windows, T;
  undiscounted), ``hist_total_discounted``, ``hist_total_undiscounted``,
  ``hist_cost_13_24_undiscounted``, ``hist_storage``, ``hist_v_SE_by_month``;
* ``py_<tag>_lattice.bin`` and ``py_<tag>_vf.bin`` (``.json`` with ``--vf-format json``);
* ``py_<tag>_timing.json``: phase timings, memory, the summary statistics (``final_lb``,
  ``path_ma100``, ``sim_total_discounted_mean`` / ``_se``, ``sim_total_undiscounted_mean`` / ``_se``,
  ``sim_gap_to_bound`` (risk neutral only; null with ``--risk cvar``, whose bound is the nested
  CVaR objective), ``hist_total_discounted_mean``, ``hist_total_undiscounted_mean``,
  ``hist_cost_13_24_undiscounted_mean`` / ``_se`` / ``_median``, ...; with ``--model ts`` also
  ``ts_sim_inflow_max_rel_dev`` and ``ts_hist_inflow_max_rel_dev``), the command-line options
  (``args``), ``model`` (``mc`` or ``ts``), ``discount_factor`` (the optimizer's) and
  ``data_sha256``, the fingerprint of the data files (``case.data_fingerprint``); written last, so
  an interrupted run leaves none.

``figures.py`` and ``bench_channels.py`` use a run only if
its fingerprint is that of the current data and its discount factor is the case's
(``case.stale_run_reason``); ``figures.py`` and ``bench_channels.py`` also skip runs of the TS
model (``model``). The lines starting with RESULT, CHECK, SIM and HIST summarise the run
on standard output; the gaps between the path costs and the bound in the progress, RESULT and SIM
lines are printed for risk-neutral runs only (with ``--risk cvar`` the bound is the nested CVaR
objective, not the expected cost).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import case  # noqa: E402
from fast_sddp import DynamicOptimizer, Lattice  # noqa: E402

QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


def max_rss_mb() -> float:
    """Peak resident set size of this process so far, in MB."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3       # bytes on macOS, kB on Linux


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_argument_group("case")
    g.add_argument("--model", choices=case.MODELS, default="mc",
                   help="mc: the GPAR inflow process on its lattice; ts: MSPPy's TS formulation (inflow states, "
                        "stagewise independent noise)")
    g.add_argument("--nodes", type=int, default=100, help="lattice nodes per stage (stage 0 has one)")
    g.add_argument("--stages", type=int, default=case.NUM_STAGES, help="number of monthly stages")
    g.add_argument("--discount", type=float, default=case.DISCOUNT_FACTOR,
                   help="monthly discount factor of the optimizer (default: the case's %g, MSPPy's; "
                        "1 for an undiscounted run)" % case.DISCOUNT_FACTOR)
    g.add_argument("--lattice-paths", type=int, default=100000,
                   help="sample paths for the node placement and for the transition counts")
    g.add_argument("--lattice-file", default=None,
                   help="binary lattice file: loaded (instead of building the lattice) if it exists and its "
                        "sidecar <file>.json records the current data fingerprint, --nodes, --stages, "
                        "--lattice-paths and --seed; otherwise the lattice is built and saved there with the sidecar")
    g = ap.add_argument_group("training")
    g.add_argument("--iterations", type=int, default=1000)
    g.add_argument("--seed", type=int, default=1, help="seed of the lattice and the optimizer")
    g.add_argument("--threads", type=int, default=0, help="0 = all cores")
    g.add_argument("--forward", choices=("process", "lattice", "all-nodes"), default="process",
                   help="sample the forward paths from the process (GPAR, or the TS noise) or from the lattice, "
                        "or solve every lattice node (forward_pass all_nodes)")
    g.add_argument("--risk", choices=("expectation", "cvar"), default="expectation")
    g.add_argument("--alpha", type=float, default=0.1, help="CVaR tail probability")
    g.add_argument("--lambda", dest="lam", type=float, default=0.05, help="CVaR weight")
    g.add_argument("--cut-selection", default=None, choices=["dominance", "level1", "activity", "off"],
                   help="cut selection rule (default: the library's default)")
    g.add_argument("--max-archived-cuts", type=int, default=None,
                   help="archive cap per node (-1 = unlimited; default: the library's default)")
    g.add_argument("--activity-window", type=int, default=None,
                   help="iterations without a binding solve (activity)")
    g.add_argument("--cut-impact-tol", type=float, default=None, help="cut cleaning: impact tolerance")
    g.add_argument("--cut-coef-tol", type=float, default=None, help="cut cleaning: coefficient tolerance")
    g.add_argument("--no-per-node-basis", action="store_true",
                   help="warm-start from the thread's previous solve instead of the node's basis")
    g.add_argument("--pricing", choices=("dantzig", "steepest"), default=None,
                   help="Clp dual pricing (default: the library's default, Dantzig)")
    g.add_argument("--scaling", action="store_true", help="Clp scaling (default off)")
    g.add_argument("--initial-cut-rows", type=int, default=None, help="initial cut rows per stage LP")
    g.add_argument("--replay-interval", type=int, default=0,
                   help="experience replay in every n-th iteration (0: off)")
    g.add_argument("--replay-batch-size", type=int, default=20,
                   help="trial points per stage and replay (0: all stored points)")
    g.add_argument("--replay-selection", default="cyclic", choices=["cyclic", "random", "recent", "best", "worst"])
    g.add_argument("--progress", type=int, default=50, help="print a progress line every n iterations (0: none)")
    g = ap.add_argument_group("evaluation and output")
    g.add_argument("--no-eval", action="store_true", help="skip the simulation and the historical evaluation")
    g.add_argument("--sim-paths", type=int, default=2000, help="paths of the process in the simulation (0: none)")
    g.add_argument("--inspect", action="store_true", help="print the root decision and two simulated dispatches")
    g.add_argument("--tag", default="main")
    g.add_argument("--out", default=str(HERE / "out"), help="output directory")
    g.add_argument("--no-vf", action="store_true", help="skip writing the value function")
    g.add_argument("--vf-format", choices=("binary", "json"), default="binary",
                   help="file format of the value function and the lattice (binary: .bin, json: .json)")
    return ap.parse_args(argv)


def read_json(path):
    """The content of a JSON file, or None if it is missing or unreadable."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def lattice_checksum(lattice):
    """Sum of all node values and transition probabilities, added one after the other (stage by
    stage: values, then transitions), so that equal lattices give equal checksums to the last bit."""
    parts = []
    for t in range(lattice.num_stages):
        parts.append(lattice._values(t).ravel())
        parts.append(lattice._fwd(t)[2])
    return float(np.cumsum(np.concatenate(parts))[-1])


def optimizer_options(a, threads):
    """Keyword arguments of DynamicOptimizer for the command line a (besides the process and the
    lattice, which are passed separately)."""
    kw = dict(forward_on_process=a.forward == "process", min_iterations=a.iterations, max_iterations=a.iterations,
              seed=a.seed, discount_factor=a.discount)
    if a.forward == "all-nodes":
        kw["forward_pass"] = "all_nodes"
    if threads is not None:
        kw["num_threads"] = threads
    for key, value in (("max_archived_cuts", a.max_archived_cuts), ("activity_window", a.activity_window),
                       ("cut_impact_tolerance", a.cut_impact_tol), ("cut_coef_tolerance", a.cut_coef_tol)):
        if value is not None:
            kw[key] = value
    if a.cut_selection is not None:
        kw["cut_selection"] = a.cut_selection
    if a.replay_interval > 0:
        kw.update(replay_interval=a.replay_interval, replay_batch_size=a.replay_batch_size or None,
                  replay_selection=a.replay_selection)
    if a.no_per_node_basis:
        kw["per_node_basis"] = False
    if a.risk == "cvar":
        kw.update(risk_measure="nested_cvar", cvar_alpha=a.alpha, cvar_lambda=a.lam)
    lp_options = {}
    if a.pricing is not None:
        lp_options["steepest_edge"] = a.pricing == "steepest"
    if a.scaling:
        lp_options["scaling"] = True
    if a.initial_cut_rows is not None:
        lp_options["initial_cut_rows"] = a.initial_cut_rows
    if lp_options:
        kw["lp_options"] = lp_options
    return kw


def train(opt, iterations, progress, risk_neutral=True):
    """Runs the iterations one at a time; returns per-iteration arrays (bound, seconds, cuts,
    archived cuts, solves) and the training wall time. The progress lines show the gap between the
    moving average of the path costs and the bound only if risk_neutral (otherwise the bound is the
    nested CVaR objective)."""
    lb = np.empty(iterations)
    secs = np.empty(iterations)
    counts = np.empty((iterations, 3), dtype=np.int64)        # active cuts, archived cuts, solves
    start = time.perf_counter()
    for k in range(iterations):
        row = opt.iterate(1)
        lb[k] = row["optimistic_bound"]
        secs[k] = time.perf_counter() - start
        counts[k] = row["num_cuts"], row["num_archived"], row["num_solves"]
        it = k + 1
        if progress > 0 and (it % progress == 0 or it == iterations):
            pc = opt.forward_objective
            w = min(it, 100)
            ma = float(pc[it - w:it].mean())
            gap = "  gap %5.1f%%" % (100.0 * (ma - lb[k]) / ma) if risk_neutral else ""
            print("iter %5d  lb %.6e  path %.6e  ma%d %.6e%s  %8.1f s  cuts %8d  archived %9d  "
                  "solves %10d" % (it, lb[k], pc[it - 1], w, ma, gap, secs[k], counts[k, 0], counts[k, 1],
                                   counts[k, 2]), flush=True)
    return lb, secs, counts, time.perf_counter() - start


def inspect(opt, process, a, threads):
    """Prints the root solution and the dispatch of two simulated paths at a few stages."""
    sol = opt.policy.get_first_stage_solution()
    print("\nroot solution (objective, discounted: %.6e, immediate cost %.4g):" % (sol.objective, sol.stage_objective))
    print("  " + " ".join("%s=%.0f" % kv for kv in sol.decisions.items() if abs(kv[1]) >= 0.5))
    prices = sol.shadow_prices                                     # v_SE..v_N; TS: also a_SE..a_N
    print("  shadow prices of storage: " + " ".join("%.4g" % prices["v_" + r] for r in case.REGIONS))
    if a.model == "ts":
        print("  shadow prices of the inflow states: " + " ".join("%.4g" % prices["a_" + r] for r in case.REGIONS))
    sim = opt.policy.simulate(3, process=process, seed=a.seed + 17, num_threads=threads)
    total_d = case.discounted_total(sim.stage_objective, a.discount)
    for p in range(2):
        print("simulated path %d (total cost discounted %.4e, undiscounted %.4e):"
              % (p, total_d[p], sim.total_objective[p]))
        for t in (1, 4, 9, 16, 28, 60):
            if t >= sim.num_stages:
                continue
            print("  stage %d (month %d) cost (undiscounted) %.4g" % (t, t % 12 + 1, sim.stage_objective[p, t]))
            state_format = "%s=%.3f" if a.model == "ts" else "%s=%.0f"         # TS: noise factors near 1
            print("    " + " ".join(state_format % (n, v[p, t]) for n, v in sim.state.items()))
            dec = ["%s=%.0f" % (n, v[p, t]) for n, v in sim.decisions.items() if abs(v[p, t]) >= 0.5]
            for k in range(0, len(dec), 8):
                print("    " + " ".join(dec[k:k + 8]))


def main(argv=None) -> None:
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    threads = None if a.threads <= 0 else a.threads
    pre = "py_%s" % a.tag
    ts = a.model == "ts"
    timing = {"model": a.model, "data_sha256": case.data_fingerprint(), "discount_factor": a.discount,
              "load_average_at_start": list(os.getloadavg()), "args": vars(a)}
    print("brazil: model=%s tag=%s K=%d iterations=%d seed=%d threads=%s forward=%s risk=%s alpha=%g lambda=%g "
          "T=%d discount=%g" % (a.model, a.tag, a.nodes, a.iterations, a.seed, a.threads or "all", a.forward, a.risk,
                                a.alpha, a.lam, a.stages, a.discount))
    print("load average at start: %.2f %.2f %.2f" % os.getloadavg())

    # ------------------------------------------------------------------ build
    t0 = time.perf_counter()
    process = (case.build_ts_process if ts else case.build_process)(num_stages=a.stages)
    timing["process_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    lattice_meta = {"data_sha256": timing["data_sha256"], "nodes": a.nodes, "stages": a.stages,
                    "lattice_paths": a.lattice_paths, "seed": a.seed}
    if ts:
        lattice_meta["model"] = "ts"          # the sidecars of the MC model carry no model, as before
    sidecar = a.lattice_file + ".json" if a.lattice_file else None
    if a.lattice_file and os.path.exists(a.lattice_file) and read_json(sidecar) == lattice_meta:
        lattice = Lattice.load(a.lattice_file)
        print("lattice loaded from", a.lattice_file)
    else:
        if a.lattice_file and os.path.exists(a.lattice_file):
            print("lattice file %s not used: its sidecar %s does not record the current data and settings; "
                  "building the lattice" % (a.lattice_file, sidecar))
        lattice = (case.build_ts_lattice if ts else case.build_lattice)(
            process, nodes_per_stage=a.nodes, seed=a.seed, num_stages=a.stages, lattice_paths=a.lattice_paths,
            num_threads=threads)
        if a.lattice_file:
            lattice.save(a.lattice_file)
            with open(sidecar, "w") as f:
                json.dump(lattice_meta, f, indent=1)
    timing["lattice_s"] = time.perf_counter() - t0
    checksum = lattice_checksum(lattice)
    print("lattice: %d nodes, %.2f s, checksum %.12e" % (lattice.num_nodes, timing["lattice_s"], checksum))

    t0 = time.perf_counter()
    problem = (case.build_ts_problem if ts else case.build_problem)(num_stages=a.stages)
    timing["problem_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    opt = DynamicOptimizer(problem, process, lattice=lattice, **optimizer_options(a, threads))
    timing["optimizer_setup_s"] = time.perf_counter() - t0
    timing["discount_factor"] = float(opt.options["discount_factor"])        # the optimizer's
    print("problem built in %.2f s (%d variables, %d constraints), optimizer set up in %.2f s"
          % (timing["problem_s"], len(problem.variables), len(problem.constraints), timing["optimizer_setup_s"]))

    # ------------------------------------------------------------------ training
    cpu0 = resource.getrusage(resource.RUSAGE_SELF)
    risk_neutral = a.risk == "expectation"            # else the bound is the nested CVaR objective
    lb, secs, counts, timing["train_wall_s"] = train(opt, a.iterations, a.progress, risk_neutral)
    cpu1 = resource.getrusage(resource.RUSAGE_SELF)
    timing["train_cpu_s"] = (cpu1.ru_utime - cpu0.ru_utime) + (cpu1.ru_stime - cpu0.ru_stime)
    cuts, archived, solves = counts[:, 0], counts[:, 1], counts[:, 2]
    pc = np.asarray(opt.forward_objective, dtype=float)
    if len(pc) != len(lb):
        raise RuntimeError("forward_objective (%d) and iterations (%d) differ" % (len(pc), len(lb)))
    with open(out / (pre + "_summary.csv"), "w") as f:
        f.write("iteration,lower_bound,path_cost,seconds,cuts,archived,solves\n")
        for k in range(len(lb)):
            f.write("%d,%r,%r,%r,%d,%d,%d\n" % (k + 1, float(lb[k]), float(pc[k]), float(secs[k]), cuts[k], archived[k],
                                                solves[k]))

    n = len(lb)
    w = min(n, 100)
    ma = pc[n - w:].mean()
    rel = np.diff(lb) / np.maximum(1.0, np.abs(lb[:-1]))
    drops = rel < -1e-6
    ma100 = np.convolve(pc, np.ones(100) / 100.0, mode="valid") if n >= 100 else np.zeros(0)
    ma_below = int(np.sum(ma100 < lb[99:])) if n >= 100 else 0
    timing.update(train_core_s=float(secs[-1]), solves=int(solves[-1]), cuts=int(cuts[-1]),
                  solves_per_s=float(solves[-1] / secs[-1]), final_lb=float(lb[-1]), path_ma100=float(ma),
                  lb_drops=int(drops.sum()), worst_rel_drop=float(max(0.0, -rel.min())) if n > 1 else 0.0,
                  archived=int(archived[-1]), dropped_coefficients=int(opt._sddp.num_dropped_coefficients()),
                  lb_drop_list=[[int(k) + 2, float(-rel[k]), float(lb[k]), float(lb[k + 1])] for k in np.flatnonzero(drops)],
                  ma100_below_lb=ma_below, lattice_checksum=checksum, replay_solves=int(opt.num_replay_solves))
    for at in (100, 500, 1000):
        if at <= n:
            lo = max(1, at - 10)
            timing["sec_per_iter@%d" % at] = float((secs[at - 1] - secs[lo - 1]) / (at - lo))
    timing["max_rss_after_training_mb"] = max_rss_mb()
    gap_note = "gap=%.2f%%" % (100 * (ma - lb[-1]) / ma) if risk_neutral else "(bound: nested CVaR objective)"
    print("RESULT final_lb=%.6e mean_last%d_path=%.6e %s  train %.1f s  %.0f solves/s  "
          "cuts %d archived %d dropped coefficients %d  solves %d (replay %d)"
          % (lb[-1], w, ma, gap_note, timing["train_wall_s"], timing["solves_per_s"], cuts[-1],
             timing["archived"], timing["dropped_coefficients"], timing["solves"], timing["replay_solves"]))
    print("CHECK lb_drops(>1e-6 rel)=%d worst_rel_drop=%.3g ma100_below_lb=%d of %d"
          % (timing["lb_drops"], timing["worst_rel_drop"], ma_below, max(0, n - 99)))
    for d in timing["lb_drop_list"]:
        print("LB drop at iteration %d: %.3g relative (%.6e -> %.6e)" % tuple(d))
    if a.inspect:
        inspect(opt, process, a, threads)

    # ------------------------------------------------------------------ evaluation
    ev = {}
    if not a.no_eval:
        policy = opt.policy
        if a.sim_paths > 0:
            t0 = time.perf_counter()
            sim = policy.simulate(sample_size=a.sim_paths, process=process, seed=a.seed + 1000,
                                  num_threads=threads)
            timing["sim_s"] = time.perf_counter() - t0
            stage_cost = np.array(sim.stage_objective, dtype=float)              # (paths, T), undiscounted
            cu = sim.total_objective                                              # undiscounted totals
            cd = case.discounted_total(stage_cost, a.discount)                    # comparable with the bound
            qd, qu = np.quantile(cd, QUANTILES), np.quantile(cu, QUANTILES)
            se_d, se_u = (x.std(ddof=1) / np.sqrt(len(x)) for x in (cd, cu))
            gap = (cd.mean() - lb[-1]) / cd.mean() if risk_neutral else None   # CVaR: bound is not a cost
            dec = sim.decisions
            deficit = sum(dec[k].sum() for k in dec if k.startswith("df_"))
            dem = sum(case.demand(t, r) for t in range(a.stages) for r in case.REGIONS) * len(cu)
            vmax = case.DATA["storage_ub"]
            viol = sum(int(np.sum((dec["v_" + r] < -1e-6) | (dec["v_" + r] > vmax[k] * (1 + 1e-9) + 1e-6)))
                       for k, r in enumerate(case.REGIONS))
            ev.update(sim_stage_costs=stage_cost, sim_total_discounted=cd, sim_total_undiscounted=cu,
                      sim_quantile_levels=np.array(QUANTILES), sim_quantiles_discounted=qd,
                      sim_quantiles_undiscounted=qu, sim_v_SE=dec["v_SE"].astype(np.float32))
            if ts:                    # the inflow states against the recursion for the sampled noise
                noise = np.stack([sim.state[n] for n in case.TS_NOISE_NAMES], axis=2)
                inflow = np.stack([dec["a_" + r] for r in case.REGIONS], axis=2)
                timing["ts_sim_inflow_max_rel_dev"] = float(np.max(np.abs(inflow / case.ts_inflows(noise) - 1.0)))
                del noise, inflow
            timing.update(sim_total_discounted_mean=float(cd.mean()), sim_total_discounted_se=float(se_d),
                          sim_total_undiscounted_mean=float(cu.mean()), sim_total_undiscounted_se=float(se_u),
                          sim_gap_to_bound=None if gap is None else float(gap), sim_deficit_share=float(deficit / dem),
                          sim_storage_violations=viol)
            gap_note = ("(gap to the bound %.2f%%)" % (100 * gap) if gap is not None
                        else "(the bound is the nested CVaR objective; no gap)")
            print("SIM paths=%d (%.2f s) total cost discounted: mean=%.4e se=%.3e %s  "
                  "undiscounted: mean=%.4e se=%.3e" % (len(cu), timing["sim_s"], cd.mean(), se_d, gap_note,
                                                       cu.mean(), se_u))
            print("SIM deficit %.3f%% of demand  storage out of bounds %d" % (100 * deficit / dem, viol))
            print("SIM quantiles of the discounted total " +
                  " ".join("q%02.0f=%.4e" % (100 * p, v) for p, v in zip(QUANTILES, qd)))
            del sim, dec

        paths, years = case.historical_paths(num_stages=a.stages)
        t0 = time.perf_counter()
        hs = policy.simulate_paths(case.ts_noise(paths) if ts else paths, num_threads=threads)
        timing["hist_s"] = time.perf_counter() - t0
        if ts:                        # the inflow states against the record
            inflow = np.stack([hs.decisions["a_" + r] for r in case.REGIONS], axis=2)
            timing["ts_hist_inflow_max_rel_dev"] = float(np.max(np.abs(inflow / paths - 1.0)))
        stage_cost = np.array(hs.stage_objective, dtype=float)                   # (windows, T), undiscounted
        tot_u = stage_cost.sum(axis=1)
        tot_d = case.discounted_total(stage_cost, a.discount)
        c1324 = stage_cost[:, 12:24].sum(axis=1)                                  # undiscounted
        V = np.stack([hs.decisions["v_" + r] for r in case.REGIONS], axis=2)      # (windows, T, 4)
        month = np.arange(a.stages) % 12
        v_se_month = np.array([V[:, month == m, 0].mean() for m in range(12)])
        vmax = case.DATA["storage_ub"]
        viol = int(sum(np.sum((V[:, :, k] < -1e-6) | (V[:, :, k] > vmax[k] * (1 + 1e-9) + 1e-6))
                       for k in range(len(case.REGIONS))))
        nan = int(np.isnan(V).sum() + np.isnan(stage_cost).sum())
        ev.update(hist_years=np.array(years), hist_stage_costs=stage_cost, hist_total_discounted=tot_d,
                  hist_total_undiscounted=tot_u, hist_cost_13_24_undiscounted=c1324, hist_storage=V,
                  hist_v_SE_by_month=v_se_month)
        timing.update(hist_cost_13_24_undiscounted_mean=float(c1324.mean()),
                      hist_cost_13_24_undiscounted_se=float(c1324.std(ddof=1) / np.sqrt(len(c1324))),
                      hist_cost_13_24_undiscounted_median=float(np.median(c1324)),
                      hist_total_discounted_mean=float(tot_d.mean()), hist_total_undiscounted_mean=float(tot_u.mean()),
                      hist_v_SE_by_month=[float(x) for x in v_se_month], hist_storage_violations=viol, hist_nan=nan)
        print("HIST windows=%d (%.2f s) total cost discounted: mean=%.4e  undiscounted: mean=%.4e"
              % (len(tot_u), timing["hist_s"], tot_d.mean(), tot_u.mean()))
        print("HIST cost of months 13-24 (undiscounted) mean=%.4e se=%.3e median=%.4e"
              % (c1324.mean(), timing["hist_cost_13_24_undiscounted_se"], np.median(c1324)))
        print("HIST mean v_SE by calendar month: " + " ".join("%.0f" % x for x in v_se_month))
        print("CHECK storage_out_of_bounds=%d nan=%d" % (viol, nan))
        if ts:
            print("CHECK inflow states, largest relative deviation: from the recursion (simulation) %s, "
                  "from the record (historical windows) %.3g"
                  % ("%.3g" % timing["ts_sim_inflow_max_rel_dev"] if "ts_sim_inflow_max_rel_dev" in timing else "-",
                     timing["ts_hist_inflow_max_rel_dev"]))
    np.savez(out / (pre + "_eval.npz"), lower_bound=lb, path_cost=pc, **ev)

    # ------------------------------------------------------------------ persistence
    t0 = time.perf_counter()
    if a.vf_format == "binary":
        lattice.save(str(out / (pre + "_lattice.bin")))
    else:
        lattice.to_json(str(out / (pre + "_lattice.json")))
    timing["lattice_save_s"] = time.perf_counter() - t0
    if not a.no_vf:
        t0 = time.perf_counter()
        if a.vf_format == "binary":
            path = out / (pre + "_vf.bin")
            opt.save_value_function(str(path))
            timing["vf_save_s"] = time.perf_counter() - t0
            timing["vf_mb"] = path.stat().st_size / 1e6
        else:
            vf = opt.export_value_function()
            with open(out / (pre + "_vf.json"), "w") as f:
                f.write(vf)
            timing["vf_save_s"] = time.perf_counter() - t0
            timing["vf_mb"] = len(vf) / 1e6
            del vf
    timing["max_rss_mb"] = max_rss_mb()
    with open(out / (pre + "_timing.json"), "w") as f:
        json.dump(timing, f, indent=1)
    print("TIMING " + " ".join("%s=%.2f" % (k, v) for k, v in timing.items() if k.endswith("_s")))
    print("MEMORY max RSS after training %.0f MB, at the end %.0f MB"
          % (timing["max_rss_after_training_mb"], timing["max_rss_mb"]))


if __name__ == "__main__":
    main()
