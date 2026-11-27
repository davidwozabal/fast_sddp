"""The figure of the quick start: the training progress and the cumulative profit of the policy.

Runs quickstart.py, simulates the policy on 10,000 fresh paths of the demand process and draws
the convergence of the training next to a fan chart of the cumulative profit. Run from the repository
root (after building the extension); the figure is written to the path given as the first
argument (default docs/source/_static/quickstart.png):

    PYTHONPATH=python python3 docs/source/examples/quickstart_plot.py
"""
import contextlib
import io
import os
import runpy
import sys

import matplotlib

matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):          # the quick start's own output
    quickstart = runpy.run_path(os.path.join(HERE, "quickstart.py"))
opt, demand = quickstart["opt"], quickstart["demand"]

# ---------------------------------------------------------------------------- figure
import matplotlib.pyplot as plt

sim = opt.policy.simulate(sample_size=10000, process=demand, seed=2)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
# the bounds and the convergence checks of the training (opt.summary)
opt.plot_convergence(ax=ax1)
# the profit accumulated up to every month: quantile bands and mean of the paths
sim.plot_stage_objective(cumsum=True, ax=ax2)
ax1.set_ylabel("expected profit")
ax2.set_ylabel("cumulative profit")

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "_static", "quickstart.png")
fig.savefig(path, dpi=150)
