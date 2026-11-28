"""Phase timings of the quick-start script of the paper (Listing 1: the inventory problem, a lattice of
100 nodes per stage, training with the stopping rule at a 1 % tolerance (since 2026-10-30), 10,000
out-of-sample paths, two plots).

The code between the timers is the listing's, unchanged. Phases: imports (fast_sddp and matplotlib),
model, optimizer (the constructor builds the lattice from the process and compiles the stage LPs),
training (solve), simulation, plots (the listing's three plotting lines), and, outside the listing, the
rendering of the figure to a PNG (savefig). The total is measured from the start of this script (after
the interpreter has started; the driver also records the wall time of the whole process).
Usage: MPLBACKEND=Agg $FAST_PYTHON harness/quickstart_timing.py <result.json>"""
import time
T0 = time.perf_counter()
import json
import os
import sys

sys.path.insert(0, os.environ.get("FAST_SDDP_PYTHON") or os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "python"))
phase = {}
t = time.perf_counter()
from fast_sddp import AutoregressiveModel, DecisionProblem, DynamicOptimizer, NormalDist, rand
import matplotlib.pyplot as plt
phase["imports"] = time.perf_counter() - t

t = time.perf_counter()
T, p, c, h = 12, 1.1, 0.9, 0.1              # months, price, cost, holding cost
model = DecisionProblem("inventory")        # maximizes by default
I = [model.add_variable(0, "I", lb=0, ub=100)] + [None] * (T - 1)
obj = -c * I[0]
for t_ in range(1, T):
    I[t_] = model.add_variable(t_, "I", lb=0, ub=100)    # inventory (state variable)
    b = model.add_variable(t_, "b", lb=0)               # purchases
    s = model.add_variable(t_, "s", lb=0)               # sales
    I[t_] == I[t_ - 1] + b - s                     # inventory balance
    s <= I[t_ - 1]                                # sell only what is in stock
    s <= rand("D")                               # ... and at most the demand
    obj += p * s - c * b - h * (I[t_ - 1] - s)
model.obj = obj

# geometric random walk: ln D_t = ln D_{t-1} + e_t with e_t ~ N(-0.02, 0.2^2)
demand = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=1.0,
                             error=NormalDist(mean=-0.02, std=0.2), kind="log")
phase["model"] = time.perf_counter() - t
t = time.perf_counter()
opt = DynamicOptimizer(model, demand, nodes_per_stage=100, seed=1,    # builds the lattice
                       gap_tolerance=0.01)                            # stopping tolerance 1 %
phase["optimizer_with_lattice"] = time.perf_counter() - t
t = time.perf_counter()
opt.solve()                                                           # trains the policy
phase["training"] = time.perf_counter() - t
t = time.perf_counter()
sim = opt.policy.simulate(sample_size=10000, process=demand, seed=2)  # out of sample
phase["simulation"] = time.perf_counter() - t

t = time.perf_counter()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
opt.plot_convergence(ax=ax1)                      # bounds and convergence checks
sim.plot_stage_objective(cumsum=True, ax=ax2)     # cumulative profit on 10,000 paths
phase["plots"] = time.perf_counter() - t
total = time.perf_counter() - T0
t = time.perf_counter()
out_png = os.path.splitext(sys.argv[1])[0] + ".png"
fig.savefig(out_png, dpi=150)
phase["savefig_not_in_listing"] = time.perf_counter() - t

s_ = opt.summary
out = {"phases_s": phase, "total_s": total, "status": str(opt.status), "iterations": int(s_.index[-1]),
       "bound": float(opt.optimistic_bound()), "sim_mean": float(sim.total_objective.mean()),
       "num_threads": opt.options.get("num_threads") if isinstance(getattr(opt, "options", None), dict) else None,
       "cpus": os.cpu_count()}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import end_provenance, maxrss_mb, provenance, write_json  # noqa: E402
out["maxrss_mb"] = maxrss_mb()
out["provenance"] = end_provenance(provenance())
write_json(sys.argv[1], out)
print(json.dumps({k: out[k] for k in ("phases_s", "total_s", "status", "iterations", "bound", "sim_mean")}))
