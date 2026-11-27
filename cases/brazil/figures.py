"""Figures of the Brazilian case (Python runs of run.py) for report.md.

Usage (from the repository root, after run.py)::

    python3 cases/brazil/figures.py

Reads ``out/py_<tag>_summary.csv``, ``out/py_<tag>_eval.npz`` and ``out/py_<tag>_timing.json`` for
the tags ``final_k10``, ``final_k100`` (risk neutral) and ``cvar005`` (nested CVaR). A tag is used
only if its ``timing.json`` exists, records the fingerprint of the current data files
(``data_sha256``, ``case.data_fingerprint``) and was made with the case's discount factor
(``discount_factor``, ``case.DISCOUNT_FACTOR``) and is a run of the MC model (``model``; a run of
``run.py --model ts`` is not used; ``case.stale_run_reason``); a missing run, a run without a
fingerprint, a run of other data, a run from before the case was discounted, a run with another
discount factor and a run of the TS model are skipped, each with a warning on standard error that names the
tag. The number of nodes, the cut selection rule and the CVaR parameters in the labels come from
the run's options (``timing.json``). Axis ranges, window counts and years follow the data.
Costs: the bounds, the path costs and the cost distribution of the simulation are discounted (the
objective); the costs of months 13-24 of the historical windows are undiscounted, and the titles of
fig_hist_costs.png and of the lower panel of fig_storage.png name the discount factor the policies
were trained with.
Writes PNGs to ``cases/brazil/figures/``: fig_bounds.png, fig_hist_costs.png, fig_storage.png,
fig_cost_cdf.png. The environment variables BRAZIL_OUT and BRAZIL_FIG replace the two folders (the
runs read and the figures written), for example for runs made with ``run.py --out``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("BRAZIL_OUT") or HERE / "out")
FIG = Path(os.environ.get("BRAZIL_FIG") or HERE / "figures")
sys.path.insert(0, str(HERE))

import case  # noqa: E402

# Risk-neutral runs: (tag, K if the run has no timing file, colour); colours in a fixed categorical order.
RUNS = [("final_k10", 10, "#eb6834"), ("final_k100", 100, "#2a78d6")]
MAIN_TAG, K10_TAG = "final_k100", "final_k10"
CVAR_TAG = "cvar005"
CVAR_COLOR = "#4a3aa7"
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
    "lines.linewidth": 1.6,
})


_CURRENT = {}                                           # tag -> the timing file of a run of the current case, or None


def current_run(tag):
    """The timing record of run.py for the tag if it was made with the current data files (its
    ``data_sha256`` equals ``case.data_fingerprint()``) and the case's discount factor (its
    ``discount_factor`` equals ``case.DISCOUNT_FACTOR``) and is a run of the MC model (``model``; a
    run of ``run.py --model ts`` is not used), else None; the first call for a tag that
    is not used prints the reason on standard error."""
    if tag not in _CURRENT:
        path = OUT / f"py_{tag}_timing.json"
        timing, reason = None, None
        if not path.exists():
            reason = "no %s" % path.name
        else:
            timing = json.loads(path.read_text())
            stale = case.stale_run_reason(timing)
            if stale is not None:
                reason = "%s: %s" % (path.name, stale)
        if reason is not None:
            print("figures.py: WARNING: run %r skipped: %s" % (tag, reason), file=sys.stderr)
            timing = None
        _CURRENT[tag] = timing
    return _CURRENT[tag]


def load_summary(tag):
    path = OUT / f"py_{tag}_summary.csv"
    if current_run(tag) is None or not path.exists():
        return None
    d = np.genfromtxt(path, delimiter=",", names=True)
    return d["lower_bound"], d["path_cost"]


def load_eval(tag):
    path = OUT / f"py_{tag}_eval.npz"
    return dict(np.load(path)) if current_run(tag) is not None and path.exists() else None


def load_args(tag):
    """The command-line options of run.py for the tag (empty if the run is not used)."""
    timing = current_run(tag)
    return timing.get("args", {}) if timing is not None else {}


def nodes(tag, default):
    return int(load_args(tag).get("nodes", default))


def stages(tag):
    return int(load_args(tag).get("stages", case.NUM_STAGES))


def rule_note(tag):
    """The cut selection rule of a run for a label: the library's default (level-1) or the
    rule given on the command line."""
    rule = load_args(tag).get("cut_selection")
    return "level-1" if rule in (None, "level1") else rule + " rule"


def cvar_label(tag):
    a = load_args(tag)
    return "CVaR (%g, %g)" % (a.get("alpha", 0.1), a.get("lam", 0.05))


def year_ranges(years):
    """'1931..1973, 1984..2004' for a sorted list of years."""
    parts, start = [], years[0]
    for prev, y in zip(years, list(years[1:]) + [None]):
        if y != prev + 1:
            parts.append(str(start) if start == prev else "%d..%d" % (start, prev))
            start = y
    return ", ".join(parts)


def log_ticks(lo, hi, mantissas=(1, 2, 5)):
    """Ticks m times powers of ten (m in mantissas) that cover [lo, hi] (lo > 0)."""
    ticks = [m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))) - 1, int(np.ceil(np.log10(hi))) + 1)
             for m in mantissas]
    inside = [t for t in ticks if lo <= t <= hi]
    return inside if len(inside) >= 2 else [t for t in ticks if lo / 10 <= t <= hi * 10]


def cost_label(num_stages):
    """'discounted 120-month cost' (or '120-month cost' for an undiscounted case)."""
    return ("%d-month cost" if case.DISCOUNT_FACTOR == 1.0 else "discounted %d-month cost") % num_stages


def trained_note(sep="\n"):
    """'' for an undiscounted case, else sep + 'policies trained with discount factor <factor>' (for
    titles of figures whose quantities are undiscounted)."""
    if case.DISCOUNT_FACTOR == 1.0:
        return ""
    return sep + "policies trained with discount factor %g" % case.DISCOUNT_FACTOR


def ma_right(x, w=100):
    """Right-aligned moving average: value at iteration i is the mean of iterations i-w+1..i."""
    c = np.convolve(x, np.ones(w) / w, "valid")
    return np.arange(w, len(x) + 1), c


def fig_bounds():
    cv = load_summary(CVAR_TAG)
    series = [(tag, nodes(tag, K), col, load_summary(tag), " (%s)" % rule_note(tag)) for tag, K, col in RUNS]
    series = [s for s in series if s[3] is not None]
    if not series and cv is None:
        return
    ncol = 2 if cv is not None else 1
    fig, axes = plt.subplots(1, ncol, figsize=(11 if ncol == 2 else 7.5, 4.8),
                             gridspec_kw={"width_ratios": [1.6, 1]} if ncol == 2 else None)
    ax = axes[0] if ncol == 2 else axes
    xmax = max([1000] + [len(s[3][0]) for s in series])
    shown = []                                          # values that set the vertical range
    for tag, K, col, data, note in series:
        lb, pc = data
        it = np.arange(1, len(lb) + 1)
        ax.plot(it, lb / 1e8, color=col, linestyle=(0, (2, 1.5)), linewidth=1.4)
        x, m = ma_right(pc, min(100, len(pc)))
        ax.plot(x, m / 1e8, color=col, label=f"K = {K}{note}")
        shown += [lb[len(lb) // 10:], m]
    ax.set_xlim(0, xmax * 1.02)
    ylim = None
    if shown:
        allv = np.concatenate(shown) / 1e8
        ylim = (0.9 * allv.min(), 1.1 * allv.max())
        ax.set_ylim(*ylim)
    ax.set_xlabel("iteration")
    ax.set_ylabel(cost_label(stages(MAIN_TAG)) + " (1e8 R$)")
    ax.set_title("Risk neutral: lower bound (dotted) and 100-iteration\nmoving average of single-path costs (solid)",
                 fontsize=10, loc="left", color=INK)
    if series:
        ax.legend(loc="upper right", fontsize=9)
    if ncol == 2:
        ax2 = axes[1]
        lb, pc = cv
        it = np.arange(1, len(lb) + 1)
        ax2.plot(it, lb / 1e8, color=CVAR_COLOR, linestyle=(0, (2, 1.5)), linewidth=1.4,
                 label="lower bound (nested CVaR objective)")
        x, m = ma_right(pc, min(100, len(pc)))
        ax2.plot(x, m / 1e8, color=CVAR_COLOR, label="path-cost moving average (expected cost)")
        ax2.set_xlim(0, len(lb))
        vals = np.concatenate([lb[len(lb) // 10:], m]) / 1e8
        lo, hi = 0.9 * vals.min(), 1.1 * vals.max()
        if ylim is not None:
            lo, hi = min(lo, ylim[0]), max(hi, ylim[1])
        ax2.set_ylim(lo, hi)
        ax2.set_xlabel("iteration")
        ax2.set_ylabel(cost_label(stages(CVAR_TAG)) + " (1e8 R$)")
        a = load_args(CVAR_TAG)
        ax2.set_title("Nested CVaR, alpha = %g, lambda = %g, K = %d\n(%s)"
                      % (a.get("alpha", 0.1), a.get("lam", 0.05), nodes(CVAR_TAG, 100), rule_note(CVAR_TAG)),
                      fontsize=10, loc="left", color=INK)
        ax2.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_bounds.png", dpi=150)
    plt.close(fig)


def fig_hist_costs():
    runs = [(MAIN_TAG, "risk neutral\nK = %d" % nodes(MAIN_TAG, 100)),
            (K10_TAG, "risk neutral\nK = %d" % nodes(K10_TAG, 10)),
            (CVAR_TAG, "%s\nK = %d" % (cvar_label(CVAR_TAG), nodes(CVAR_TAG, 100)))]
    evals = [(lab, load_eval(tag)) for tag, lab in runs]
    evals = [(lab, e) for lab, e in evals if e is not None and "hist_cost_13_24_undiscounted" in e]
    if not evals:
        return
    data = [(lab, e["hist_cost_13_24_undiscounted"]) for lab, e in evals]
    years = [int(y) for y in evals[0][1]["hist_years"]]
    num_stages = evals[0][1]["hist_stage_costs"].shape[1]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    vals = [c / 1e7 for _, c in data]
    ax.boxplot(vals, whis=1.5, widths=0.45, patch_artist=True,
               boxprops=dict(facecolor="#cde2fb", edgecolor="#1c5cab"), medianprops=dict(color="#1c5cab", linewidth=2),
               whiskerprops=dict(color=INK2), capprops=dict(color=INK2),
               flierprops=dict(marker="o", markersize=4, markerfacecolor="none", markeredgecolor=INK2))
    ax.set_xticks(range(1, len(vals) + 1), [lab for lab, _ in data])
    for k, v in enumerate(vals, start=1):
        ax.plot(k, v.mean(), marker="^", color="#008300", markersize=9, linestyle="none",
                label="mean over the %d windows" % len(v) if k == 1 else None)
        ax.annotate("mean %.2f\nmedian %.2f" % (v.mean(), np.median(v)), (k + 0.26, np.median(v)), fontsize=8,
                    color=INK2, va="center", zorder=5,       # above the grid lines
                    bbox=dict(boxstyle="square,pad=0.15", facecolor=ax.get_facecolor(), edgecolor="none"))
    ax.set_yscale("log")
    allv = np.concatenate(vals)
    allv = allv[allv > 0]
    lo, hi = allv.min() / 1.5, allv.max() * 3.0                 # room for the legend above the data
    ticks = log_ticks(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_yticks(ticks, [("%g" % t) for t in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("cost of months 13-24, undiscounted (1e7 R$, log scale)")
    ax.set_title("Historical evaluation: %d windows of %d months (January %s)%s"
                 % (len(years), num_stages, year_ranges(years), trained_note()), fontsize=10, loc="left")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_hist_costs.png", dpi=150)
    plt.close(fig)


def fig_storage():
    e = load_eval(MAIN_TAG)
    if e is None:
        return
    cv = load_eval(CVAR_TAG)
    V = e["hist_storage"][:, :, 0]                 # (windows, T) SE storage
    years = [int(y) for y in e["hist_years"]]
    cap = float(case.DATA["storage_ub"][0])
    main_label = "risk neutral, K = %d" % nodes(MAIN_TAG, 100)
    cvar_lab = "%s, K = %d" % (cvar_label(CVAR_TAG), nodes(CVAR_TAG, 100))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), gridspec_kw={"height_ratios": [1.1, 1]})

    def months_13_24(storage):
        """Months 13-24 of every window (the year after the window's start) in calendar time,
        with a break (NaN) where consecutive windows do not start in consecutive years."""
        ts, vs = [], []
        for w, y in enumerate(years):
            if w > 0 and y != years[w - 1] + 1:
                ts.append([np.nan])
                vs.append([np.nan])
            ts.append(y + 1 + np.arange(12) / 12.0)
            vs.append(storage[w, 12:24])
        return np.concatenate(ts), np.concatenate(vs)

    t, series = months_13_24(V)
    a1.plot(t, series, color="#2a78d6", linewidth=1.0, label=main_label)
    if cv is not None:
        _, s2 = months_13_24(cv["hist_storage"][:, :, 0])
        a1.plot(t, s2, color=CVAR_COLOR, linewidth=0.8, alpha=0.8, label=cvar_lab)
    a1.axhline(cap, color=INK2, linestyle=":", linewidth=1.0)
    a1.text(np.nanmin(t), cap * 1.012, "capacity %s" % f"{cap:,.0f}".replace(",", " "), fontsize=8, color=INK2,
            va="bottom")
    a1.set_ylim(0, cap * 1.07)
    a1.set_xlim(np.nanmin(t), np.nanmax(t) + 1 / 12)
    a1.set_ylabel("SE stored energy (MWm)")
    a1.set_xlabel("year (months 13-24 of the window starting the previous January)")
    a1.set_title("SE reservoir under the trained policy on the historical record", fontsize=10, loc="left")
    a1.legend(loc="lower right", fontsize=8.5, ncol=2)

    month = np.arange(V.shape[1]) % 12
    m_all = np.array([V[:, month == m].mean() for m in range(12)])
    x = np.arange(12)
    a2.plot(x, m_all, color="#2a78d6", marker="o", markersize=5, label="%s (all %d months)" % (main_label, V.shape[1]))
    if cv is not None:
        Vc = cv["hist_storage"][:, :, 0]
        a2.plot(x, [Vc[:, month == m].mean() for m in range(12)], color=CVAR_COLOR, marker="s", markersize=4,
                label=cvar_lab)
    a2.set_xticks(x, MONTHS)
    a2.set_ylim(0, cap)
    a2.set_ylabel("mean SE stored energy (MWm)")
    a2.set_xlabel("calendar month (end of month)")
    a2.set_title("Mean SE storage by calendar month over the %d windows%s" % (V.shape[0], trained_note("; ")),
                 fontsize=10, loc="left")
    a2.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_storage.png", dpi=150)
    plt.close(fig)


def fig_cost_cdf():
    runs = ((MAIN_TAG, "risk neutral, K = %d" % nodes(MAIN_TAG, 100), "#2a78d6"),
            (K10_TAG, "risk neutral, K = %d" % nodes(K10_TAG, 10), "#eb6834"),
            (CVAR_TAG, "%s, K = %d" % (cvar_label(CVAR_TAG), nodes(CVAR_TAG, 100)), CVAR_COLOR))
    curves = [(lab, col, np.sort(e["sim_total_discounted"]) / 1e8) for tag, lab, col in runs
              for e in [load_eval(tag)] if e is not None and "sim_total_discounted" in e]
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for lab, col, c in curves:
        ax.step(c, np.arange(1, len(c) + 1) / len(c), where="post", color=col,
                label="%s (mean %.2f)" % (lab, c.mean()))
    ax.set_xscale("log")
    allc = np.concatenate([c for _, _, c in curves])
    ticks = log_ticks(allc[allc > 0].min(), allc.max(), (1, 1.5, 2, 3, 5, 7))
    ax.set_xticks(ticks, ["%g" % t for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(cost_label(stages(MAIN_TAG)) + " (1e8 R$, log scale)")
    ax.set_ylabel("empirical cumulative probability")
    ax.set_title("Cost of the trained policies on %d fresh GPAR paths" % len(curves[0][2]), fontsize=10, loc="left")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_cost_cdf.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    fig_bounds()
    fig_hist_costs()
    fig_storage()
    fig_cost_cdf()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
