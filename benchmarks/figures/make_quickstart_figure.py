"""Figure fig:quickstart of the paper: runs Listing lst:quickstart verbatim (between the markers),
restyles its two plots for print (fonts, size, axis labels, the legends) and prints the numbers quoted in the text.

    PYTHONPATH=<repository>/python python3 make_quickstart_figure.py   # writes quickstart.pdf into the current directory
"""
import time
_t0 = time.perf_counter()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]})
    _f = plt.figure(); _f.text(0, 0, r"$x$"); _f.savefig("/dev/null", format="pdf"); plt.close(_f)
except Exception:
    plt.rcParams.update({"text.usetex": False, "font.family": "serif", "font.serif": ["cmr10"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True})
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})

# ------------------------------------------------------------------ Listing lst:quickstart, verbatim
from fast_sddp import AutoregressiveModel, DecisionProblem, DynamicOptimizer, NormalDist, rand
import matplotlib.pyplot as plt

T, p, c, h = 12, 1.1, 0.9, 0.1              # months, price, cost, holding cost
model = DecisionProblem("inventory")        # maximizes by default
I = [model.add_variable(0, "I", ub=100)] + [None] * (T - 1)
obj = -c * I[0]
for t in range(1, T):
    I[t] = model.add_variable(t, "I", ub=100)    # inventory (state variable)
    b = model.add_variable(t, "b")               # purchases
    s = model.add_variable(t, "s")               # sales
    I[t] == I[t - 1] + b - s                     # inventory balance
    s <= I[t - 1]                                # sell only what is in stock
    s <= rand("D")                               # ... and at most the demand
    obj += p * s - c * b - h * (I[t - 1] - s)
model.obj = obj

# geometric random walk: ln D_t = ln D_{t-1} + e_t with e_t ~ N(-0.02, 0.2^2)
demand = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=1.0,
                             error=NormalDist(mean=-0.02, std=0.2), kind="log")
opt = DynamicOptimizer(model, demand, nodes_per_stage=100, seed=1,    # builds the lattice
                       gap_tolerance=0.01)                            # stopping tolerance 1 %
opt.solve()                                                           # trains the policy
sim = opt.policy.simulate(sample_size=10000, process=demand, seed=2)  # out of sample

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
opt.plot_convergence(ax=ax1)                      # bounds and convergence checks
sim.plot_stage_objective(cumsum=True, ax=ax2)     # cumulative profit on 10,000 paths

# ------------------------------------------------------------------ end of the listing
_t1 = time.perf_counter()
import math
from statistics import NormalDist as _Normal
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# numbers quoted in the text
res = opt.summary
last = res.iloc[-1]
oos = sim.total_objective
oos_mean, oos_se = oos.mean(), oos.std(ddof=1) / np.sqrt(len(oos))
tol, conf = opt.options["gap_tolerance"], opt.options["confidence_level"]
z = _Normal().inv_cdf(conf)                     # the band of the screen in the plot, at the level gamma = conf
print("listing incl. imports and plots: %.2f s, training %.2f s, %d iterations, status %s"
      % (_t1 - _t0, last["seconds"], res.index[-1], opt.status))
print("optimistic bound %.2f, tolerance zone from %.2f" % (last["optimistic_bound"], (1 - tol) * last["optimistic_bound"]))
# every test of the convergence check (opt.convergence_tests): its number j and level gamma_j (bound_test_spending:
# 1 - (1 - gamma) / (j (j + 1))), its test paths, the half-width h of its one-sided normal confidence bounds at its
# level (as plotted), the tolerance zone [(1 - tol) U_k, U_k] of the bound U_k and the gap that the test certified,
# (U_k - (m - h)) / U_k
tests = opt.convergence_tests
zf = _Normal().inv_cdf(opt.options["bound_test_fail_level"])    # the level of the early failure
for k, r in tests.iterrows():
    lo, hi, zone = r["mean"] - r["half_width"], r["mean"] + r["half_width"], (1 - tol) * r["optimistic_bound"]
    # a test fails early when the end of its interval at the level gamma_f that is better for the policy misses the
    # target (it is checked before the precision at every sample size), otherwise it decides at its precision or N
    early = r["mean"] + zf * res.loc[k, "test_std_error"] < zone
    verdict = "passed" if r["passed"] else ("failed, clearly short (even the upper end at the level %.3f lies below "
                                            "the zone)" % opt.options["bound_test_fail_level"]) if early else "failed"
    print("test %d after iteration %d (%s): level %.4f%% (z %.3f), %d paths, policy value %.2f +- %.2f, bar %.2f to %.2f, "
          "bound %.2f, zone from %.2f, certified gap %.2f%%: %s"
          % (r["number"], k, r["trigger"].lower(), 100 * r["level"], _Normal().inv_cdf(r["level"]), r["sample_size"],
             r["mean"], r["half_width"], lo, hi, r["optimistic_bound"], zone, 100 * r["certified_gap"], verdict))
zj = np.array([_Normal().inv_cdf(l) for l in tests["level"]])
print("tests: %d, %d scheduled, %d triggered by the screen; bar half-width = z_j * std_error: %s"
      % (len(tests), (tests["trigger"] == "SCHEDULE").sum(), (tests["trigger"] == "SCREEN").sum(),
         bool(np.allclose(tests["half_width"], zj * res.loc[tests.index, "test_std_error"], rtol=1e-9))))
print("gap of the last test's mean to the bound (on the lattice) %.2f%%" % (100 * (1 - tests["mean"].iloc[-1] / last["optimistic_bound"])))
print("variance ratio at the stop %.4f (control_variate=%s)" % (last["test_variance_ratio"], opt.options["control_variate"]))
# the lower bound line of the plot: the window of the last w forward profits in every row (since 2026-11-15 also at
# the tests), with the lower end of its band at the level of the screen
print("lower bound line at the stop (iteration %d): window mean %.2f, se %.3f, lower end %.2f at the level %g %%, "
      "%d points (iterations %d to %d)" % (res.index[-1], last["policy_value"], last["std_error"],
                                          last["policy_value"] - z * last["std_error"], 100 * conf, len(ax1.lines[1].get_xdata()),
                                          ax1.lines[1].get_xdata()[0], ax1.lines[1].get_xdata()[-1]))
print("options of the check:", {key: opt.options.get(key) for key in (
    "confidence_level", "bound_test_spending", "bound_test_spacing", "bound_test_fail_level", "bound_test_precision",
    "bound_test_initial_sample_size", "bound_test_max_sample_size", "bound_test_schedule", "window_size")})
print("out of sample on %d paths: %.2f +- %.2f (95%% CI), gap to the bound %.2f%%"
      % (len(oos), oos_mean, 1.96 * oos_se, 100 * (1 - oos_mean / last["optimistic_bound"])))
K, w = int(res.index[-1]), opt.options["window_size"]
print("y axis: iterations from %d on (max(w, min(ceil(K / 10) + w, ceil(K / 2))), K = %d, w = %d), limits %.2f to %.2f"
      % (max(w, min(math.ceil(K / 10) + w, math.ceil(K / 2))), K, w, *ax1.get_ylim()))
cum = np.cumsum(np.asarray(sim.stage_objective, dtype=float), axis=1)
print("cumulative profit, mean by month:", np.round(cum.mean(axis=0), 2))
print("cumulative profit after the last month: 5 %% %.1f, median %.1f, 95 %% %.1f"
      % tuple(np.quantile(cum[:, -1], [0.05, 0.5, 0.95])))
Imat = sim.df[("decisions", "I")].unstack().values
Dmat = sim.df[("state", "D")].unstack().values
print("initial purchase I_0: %.2f" % opt.policy.get_first_stage_solution().decisions["I"])
print("median I_t / D_t for t = 1..9:", np.round(np.median(Imat[:, 1:10] / Dmat[:, 1:10], axis=0), 3))

# restyle for print: size, axis labels and the legends, the plotted data are those of the listing
fig.set_size_inches(6.27, 2.7)
fig.subplots_adjust(wspace=0.3)
ax1.set_xlabel(r"iteration $k$")
ax1.set_ylabel("profit")
# the convergence plot's legend above the axes in three columns: the bound and its tolerance, the lower
# bound and its confidence band, the checks; "%" escaped for LaTeX
entries = dict(zip(*reversed(ax1.get_legend_handles_labels())))     # label -> artist
first = ["Upper bound", "Lower bound", "Convergence check"]
second = sorted((l for l in entries if l not in first), key=lambda l: not l.startswith("Tolerance"))
order = [x for pair in zip(first, second + [None]) for x in pair if x is not None]   # column by column
ax1.get_legend().remove()
ax1.legend([entries[l] for l in order], [l.replace("%", r"\%") if plt.rcParams["text.usetex"] else l for l in order],
           loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, fontsize=7, handlelength=1.5, columnspacing=1.2,
           borderaxespad=0.0, frameon=False)
fan = ax2.collections[0]
mean_line = ax2.get_lines()[-1]
ax2.legend([Patch(facecolor=fan.get_facecolor()[0][:3], alpha=0.45),
            Line2D([], [], color=mean_line.get_color(), linestyle=mean_line.get_linestyle())],
           ["quantile bands", "mean"], loc="upper left", handlelength=1.8, frameon=False)
ax2.set_xlabel(r"month $t$")
ax2.set_ylabel("cumulative profit")
fig.savefig("quickstart.pdf", bbox_inches="tight", pad_inches=0.02)
print("wrote quickstart.pdf")
