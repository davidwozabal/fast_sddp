"""Figure fig:bounds of the fast_sddp paper: bounds over wall time on the cases compared at equal wall times,
from the time-budget runs of benchmarks/results_m1.
1. Brazil 120 (brazil50), risk neutral and nested CVaR, 20 minutes (tags budget1200_s1).
2. Brazil SA100 (brazil_sa100), risk neutral, and the portfolio case with 1,000 nodes per stage (portfolio100_m20_i50, or
   the case named by the environment variable BOUNDS_PORTFOLIO, with its y limits from the bounds after one minute), nested
   CVaR, one hour (tags budget3600_s1). fast_sddp's one-hour run of the portfolio case has the tag nodes_s1 (BOUNDS_FAST_TAG
   overrides it). A run of the panel that a memory guard ended before the hour (status MEMORY_LIMIT) ends with a cross at its
   last bound, and a run without any iteration has no line. On Brazil SA100, SDDP.jl and MSPPy are the runs of 2026-11-15
   (tags b11_budget3600_s1, no memory guard), cut at the first iteration that ends above 14 GB of physical footprint
   (harness/footprint_cut.py, results_m1/footprint_cut), the limit of the footprint guard that ended the portfolio runs.
StOpt (risk neutral only): the best of its runs with more than one forward path per iteration at every point in
time, chosen in hindsight. Every bound is shown in % of the best bound of all runs of its panel within the budget.
Usage: python make_bounds_figure.py [results directory]   (default: benchmarks/results_m1 next to this folder)
Writes bounds.pdf and bounds.png into the current directory and prints the best bound of every panel."""
import glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]})
    _f = plt.figure(); _f.text(0, 0, r"$x$"); _f.savefig(os.devnull, format="pdf"); plt.close(_f)
except Exception:
    plt.rcParams.update({"text.usetex": False, "font.family": "serif", "font.serif": ["cmr10"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True})
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                         "results_m1")
TEX = plt.rcParams["text.usetex"]
FAST = r"fast\_sddp" if TEX else r"fast$\_$sddp"   # cmr10 has no underscore glyph
PCT = r"\%" if TEX else "%"
LIBS = [(FAST, "fast_t4_budget{b}_s1", "#2a78d6", "-", 1.6),
        ("SDDP.jl + Gurobi", "sddpjl_gurobi_t4_budget{b}_s1", "#eb6834", (0, (5, 2)), 1.2),
        ("SDDP.jl + HiGHS", "sddpjl_highs_t4_budget{b}_s1", "#1baf7a", (0, (5, 1.5, 1, 1.5)), 1.2),
        ("MSPPy", "msppy_cvarfix_t1_budget{b}_s1", "#eda100", (0, (1, 1.2)), 1.4),
        ("StOpt", None, "#e87ba4", (0, (8, 2)), 1.2)]
# (case folder, variant, title, budget in seconds, maximization, y limits)
PORTFOLIO = os.environ.get("BOUNDS_PORTFOLIO", "portfolio100_m20_i50")
FAST_TAG = os.environ.get("BOUNDS_FAST_TAG", "nodes_s1")
# (case folder, variant, library) -> result file relative to the results directory, instead of the library's tag
OVERRIDE = {("brazil_sa100", "neutral", "SDDP.jl + Gurobi"): "footprint_cut/brazil_sa100/neutral/sddpjl_gurobi_t4_b11_budget3600_s1.json",
            ("brazil_sa100", "neutral", "MSPPy"): "footprint_cut/brazil_sa100/neutral/msppy_cvarfix_t1_b11_budget3600_s1.json"}
PANELS = [("brazil50", "neutral", "Brazil 120, risk neutral", 1200, False, (80, 100.5)),
          ("brazil50", "cvar", "Brazil 120, nested CVaR", 1200, False, (80, 100.5)),
          ("brazil_sa100", "neutral", "Brazil SA100, risk neutral", 3600, False, (60, 100.5)),
          (PORTFOLIO, "cvar", "Portfolio, nested CVaR", 3600, True, (99.995, 100.12) if PORTFOLIO == "portfolio100" else None)]
TICKS = {1200: ([1, 10, 60, 300, 1200], ["1 s", "10 s", "1 min", "5 min", "20 min"]),
         3600: ([1, 10, 60, 300, 1200, 3600], ["1 s", "10 s", "1 min", "5 min", "20 min", "1 h"])}


def trajectory(d, budget):
    s = d["summary"]
    t = np.asarray(s["seconds"], float); b = np.asarray(s["bound"], float)
    keep = t <= budget
    return t[keep], b[keep]


def stopt_envelope(folder, budget):
    """best bound over StOpt's runs with more than one forward path per iteration at every point of a time grid"""
    grid = np.geomspace(0.5, budget, 400)
    env = np.full(grid.shape, -np.inf)
    for f in glob.glob(os.path.join(folder, "stopt_t4_*nsim*.json")):
        if int(re.search(r"nsim(\d+)", f).group(1)) <= 1:
            continue
        t, b = trajectory(json.load(open(f)), budget)
        if not len(t):
            continue
        idx = np.searchsorted(t, grid, side="right") - 1
        env = np.maximum(env, np.where(idx >= 0, b[np.clip(idx, 0, None)], -np.inf))
    ok = np.isfinite(env)
    return grid[ok], env[ok]


fig, axes = plt.subplots(2, 2)
for ax, (case, var, title, budget, mx, ylim) in zip(axes.flat, PANELS):
    folder = os.path.join(RES, case, var)
    series = []
    for name, base, color, ls, lw in LIBS:
        if base is None:
            if var != "neutral" or not glob.glob(os.path.join(folder, "stopt_t4_*nsim*.json")):
                continue
            t, b = stopt_envelope(folder, budget)
        else:
            fname = base.format(b=int(budget)) + ".json"
            if case == PORTFOLIO and name == FAST and FAST_TAG:
                fname = "fast_t4_%s.json" % FAST_TAG
            path = os.path.join(folder, fname)
            if (case, var, name) in OVERRIDE:
                fname = OVERRIDE[(case, var, name)]
                path = os.path.join(RES, fname)
            if not os.path.exists(path):
                continue
            d = json.load(open(path))
            t, b = trajectory(d, budget)
            if not len(t):
                print("%s %s: %s has no iteration within the budget" % (case, var, fname))
                continue
            if str(d.get("status", "")).upper() == "MEMORY_LIMIT":
                print("%s %s: %s ended by a memory guard after %.0f s, iteration %d, bound %.10g" % (
                    case, var, fname, t[-1], len(t), b[-1]))
                series.append((name, t, b, color, ls, lw, "x"))
                continue
        series.append((name, t, b, color, ls, lw, None))
    best = min(b.min() for _, _, b, *_ in series) if mx else max(b.max() for _, _, b, *_ in series)
    for name, t, b, color, ls, lw, end in reversed(series):      # fast_sddp drawn last, on top
        ax.plot(t, 100 * b / best, color=color, ls=ls, lw=lw, label=name, zorder=3 if name == FAST else 2)
        if end:
            ax.plot(t[-1:], 100 * b[-1:] / best, marker=end, color=color, ms=5, mew=1.2, ls="none", zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(1, budget)
    ax.set_xticks(TICKS[budget][0])
    ax.set_xticklabels(TICKS[budget][1])
    ax.minorticks_off()
    if ylim is None:                                             # the highest bound of any library after one minute
        top = max(100 * b[t <= 60][-1] / best for _, t, b, *_ in series if (t <= 60).any())
        ylim = (100 - 0.04 * (top - 100), 100 + 1.05 * (top - 100))
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color="#e5e4e0", lw=0.6)
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(("upper" if mx else "lower") + " bound (" + PCT + " of best)")
    print("%-14s %-8s best %.10g (%s)" % (case, var, best, "min upper bound" if mx else "max lower bound"))
for ax in axes[1]:
    ax.set_xlabel("wall time")
if PORTFOLIO == "portfolio100":
    axes[1, 1].set_yticks([100, 100.05, 100.1])
    axes[1, 1].set_yticklabels(["100.00", "100.05", "100.10"])
else:
    axes[1, 1].ticklabel_format(axis="y", useOffset=False)
handles, labels = [], []
for ax in axes.flat:
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in labels:
            handles.append(h); labels.append(l)
order = [labels.index(n) for n, *_ in LIBS if n in labels]
fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=5,
           bbox_to_anchor=(0.5, 0.0), handlelength=2.6)
fig.set_size_inches(6.27, 4.9)
fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=1.2, w_pad=1.5)
fig.savefig("bounds.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("bounds.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
