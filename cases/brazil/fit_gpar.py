"""Validate the GPAR inflow model of the Brazilian hydro-thermal case.

Model (Loehndorf and Shapiro 2019, eq. 4.1), periodic with period 12, fitted by the library's
``AutoregressiveModel.fit_periodic`` (``case.build_process``):

    ln b_{t+1} = a_m + A_m ln b_t + eps_{t+1},   eps_{t+1} ~ N(0, Sigma_m),   m = month of t + 1.

Index convention (the library's): the parameters of season ``m`` produce the inflow of calendar
month ``m`` (0 = January) from that of the month before; season 0 maps December to January. With
stage 0 in January (season 0) the transition ``t -> t + 1`` uses season ``(t + 1) % 12``. The case
uses diagonal ``A_m`` (each region on its own lag).

Usage (from the repository root)::

    python3 cases/brazil/fit_gpar.py

Prints the fit diagnostics of the diagonal and the full variant (pooled R2 against the paper's
78.2 %, stationarity, residual standard deviations) and the validation of the case's process
against the record 1931-2013 (monthly means, standard deviations and lag-1 correlations of 1000
simulated 120-month paths), and writes ``out/gpar_fan.png`` and ``out/gpar_qq.png``. A year with a
missing value in any series (1983, missing in S, NE and N) is left out of the historical
statistics of all series, as in the fit and in MSPPy's initial inflow; the SE line of the table
with 1983 is printed in addition.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import case

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"

SERIES = tuple(case.REGIONS)
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
PAPER_R2 = 0.782
SIM_SEED = 20190101


# --------------------------------------------------------------------------------------------
# diagnostics
# --------------------------------------------------------------------------------------------
def spectral_radius_annual(process) -> float:
    """Spectral radius of the one-year log-space transition from January to January,
    A_0 @ A_11 @ ... @ A_1 (A_m produces month m)."""
    weights = process.lag_coefficients[1].values
    A = np.eye(len(SERIES))
    for m in range(1, 13):
        A = weights[m % 12] @ A
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def lag1_corr_by_month(series: np.ndarray) -> np.ndarray:
    """Lag-1 correlation of log inflow per calendar month m (between m-1 and m), shape (12, n).

    ``series`` is (..., n_years, 12, n) in calendar order starting with January: leading axes are
    independent blocks (e.g. simulated paths). January is paired with the December of the previous
    year of the same block (the first January of every block is dropped); the pairs are formed
    before the blocks are pooled, so no pair crosses from one block into the next. Pairs with a
    missing value (NaN) are left out; the caller sets a year with a missing value in any series
    (1983) to NaN in all series, as in the fit.
    """
    logx = np.log(series)
    n = logx.shape[-1]
    out = np.zeros((12, n))
    for m in range(12):
        if m == 0:
            y, lag = logx[..., 1:, 0, :], logx[..., :-1, 11, :]
        else:
            y, lag = logx[..., m, :], logx[..., m - 1, :]
        y, lag = y.reshape(-1, n), lag.reshape(-1, n)          # flatten only after pairing
        for r in range(n):
            ok = np.isfinite(y[:, r]) & np.isfinite(lag[:, r])
            out[m, r] = np.corrcoef(y[ok, r], lag[ok, r])[0, 1]
    return out


def print_table(X: np.ndarray, sim: np.ndarray, period: str, X_full: np.ndarray | None = None) -> None:
    """Monthly mean/std (levels) and lag-1 log correlations, simulated (years 2..) vs history.

    ``X`` is the record with every year that has a missing value in any series (1983) set to NaN
    in all series, as in the fit and in MSPPy's initial inflow; NaN values are left out. If
    ``X_full`` (the record as read) is given, the year line of SE with 1983 is printed in addition.
    """
    n_paths, n_stages, _ = sim.shape
    years = n_stages // 12
    # (paths, years - 1, 12, n): year 1 dropped (initial-state effect); paths stay separate blocks
    sim_p = sim[:, : years * 12].reshape(n_paths, years, 12, -1)[:, 1:]
    sim_y = sim_p.reshape(-1, 12, sim.shape[2])
    h_mean, h_std = np.nanmean(X, axis=0), np.nanstd(X, axis=0, ddof=1)
    s_mean, s_std = sim_y.mean(axis=0), sim_y.std(axis=0, ddof=1)
    h_rho, s_rho = lag1_corr_by_month(X), lag1_corr_by_month(sim_p)
    print("\nMonthly inflow statistics, MWm (sim: %d paths, years 2-%d; hist: %s)" % (n_paths, years, period))
    for r, name in enumerate(SERIES):
        print(f"\n  {name}: {'':3s} {'mean hist':>10s} {'mean sim':>10s} {'ratio':>6s}  "
              f"{'std hist':>9s} {'std sim':>9s} {'ratio':>6s}  {'rho1 hist':>9s} {'rho1 sim':>9s}")
        for m in range(12):
            print(f"      {MONTHS[m]:3s}  {h_mean[m, r]:10.0f} {s_mean[m, r]:10.0f} "
                  f"{s_mean[m, r] / h_mean[m, r]:6.3f}  {h_std[m, r]:9.0f} {s_std[m, r]:9.0f} "
                  f"{s_std[m, r] / h_std[m, r]:6.3f}  {h_rho[m, r]:9.3f} {s_rho[m, r]:9.3f}")
        ah, asim = np.nanmean(X[:, :, r]), sim_y[:, :, r].mean()
        print(f"      year {ah:10.0f} {asim:10.0f} {asim / ah:6.3f}")
        if X_full is not None and r == 0:
            af = np.nanmean(X_full[:, :, r])
            print(f"      year {af:10.0f} {asim:10.0f} {asim / af:6.3f}   (hist with 1983, observed for SE only)")
    # Persistence beyond a month: lag-1 correlation of the annual means, history (consecutive
    # complete years) against the simulation (consecutive years within a path).
    hist_annual = X.mean(axis=1)                       # NaN for a year with a missing value
    x, y = hist_annual[:-1], hist_annual[1:]
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
    sim_annual = sim_p.mean(axis=2)                    # (paths, years - 1, n)
    sx, sy = sim_annual[:, :-1].reshape(-1, sim.shape[2]), sim_annual[:, 1:].reshape(-1, sim.shape[2])
    print("\n  lag-1 correlation of annual means (hist: consecutive complete years; sim: within paths)")
    print("      " + "  ".join(f"{name}: hist {np.corrcoef(x[ok, r], y[ok, r])[0, 1]:.2f} "
                              f"sim {np.corrcoef(sx[:, r], sy[:, r])[0, 1]:.2f}" for r, name in enumerate(SERIES)))


# --------------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------------
def plot_fan(X: np.ndarray, sim: np.ndarray, path: Path, period: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    t = np.arange(12)
    first = sim[:, :12]
    for r, ax in enumerate(axes.ravel()):
        for y in range(X.shape[0]):
            ax.plot(t, X[y, :, r], color="0.55", lw=0.5, alpha=0.6,
                    label="history " + period if y == 0 else None)
        q = np.percentile(first[:, :, r], [5, 25, 50, 75, 95], axis=0)
        ax.fill_between(t, q[0], q[4], color="tab:blue", alpha=0.18, label="sim 5-95 %")
        ax.fill_between(t, q[1], q[3], color="tab:blue", alpha=0.35, label="sim 25-75 %")
        ax.plot(t, q[2], color="tab:blue", lw=1.8, label="sim median")
        ax.plot(t, np.nanmedian(X[:, :, r], axis=0), color="k", lw=1.2, ls="--",
                label="hist median")
        ax.set_title(f"{SERIES[r]} (sim from the initial inflow, January)")
        ax.set_ylabel("MWm")
        ax.set_xticks(t, MONTHS, fontsize=8)
        ax.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=7, loc="upper right")
    observed = int(np.sum(~np.isnan(X).any(axis=(1, 2))))
    fig.suptitle(f"GPAR: {len(sim)} simulated 12-month paths vs {observed} complete historical years")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_qq(X: np.ndarray, sim: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_paths, n_stages, n_series = sim.shape
    years = n_stages // 12
    sim_annual = sim[:, : years * 12].reshape(n_paths, years, 12, n_series)[:, 1:].mean(axis=2)
    sim_annual = sim_annual.reshape(-1, n_series)
    hist_annual = X.mean(axis=1)                    # NaN for a year with a missing value (1983, all series)
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.5))
    for r, ax in enumerate(axes.ravel()):
        h = np.sort(hist_annual[~np.isnan(hist_annual[:, r]), r])
        probs = (np.arange(1, len(h) + 1) - 0.5) / len(h)
        s = np.quantile(sim_annual[:, r], probs)
        lo, hi = min(h[0], s[0]), max(h[-1], s[-1])
        ax.plot([lo, hi], [lo, hi], color="0.5", lw=1)
        ax.scatter(h, s, s=12, color="tab:blue")
        ax.set_title(SERIES[r])
        ax.set_xlabel("historical annual mean, MWm")
        ax.set_ylabel("simulated annual mean, MWm")
    fig.suptitle("Q-Q of annual mean inflow: GPAR simulation (years 2-10) vs history")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------------------------
def main() -> None:
    X, years = case.load_history()
    print(f"history: {len(years)} years ({years[0]}-{years[-1]}) x 12 months x {X.shape[2]} series {SERIES}")
    for r, name in enumerate(SERIES):
        missing = [y for y, row in zip(years, X[:, :, r]) if np.isnan(row).any()]
        if missing:
            print(f"  {name}: missing values in {', '.join(map(str, missing))}")
    # The fit uses a pair of months only if all series are observed at both, so a year with a
    # missing value in any series drops out for all of them. Compare with the same record: set
    # such years to NaN in every series (keep the rows, so that consecutive years stay adjacent).
    incomplete = np.isnan(X).any(axis=(1, 2))      # 1983
    Xc = X.copy()
    Xc[incomplete] = np.nan
    left_out = [y for y, bad in zip(years, incomplete) if bad]
    period = f"{years[0]}-{years[-1]}"
    if left_out:
        period += f" without {', '.join(map(str, left_out))}"
    period += f", {int(np.sum(~incomplete))} years"
    print(f"compared with the simulation: {period} (a year with a missing value is left out for all series)")

    processes = {"diagonal": case.build_process(), "full": case.build_process(diagonal=False)}
    reports = {v: p.fit_report for v, p in processes.items()}
    print(f"\nPooled R2 (paper GPAR: {100 * PAPER_R2:.1f} %), {int(reports['full'].num_obs.sum())} "
          "month-observations x 4 series")
    print(f"  {'variant':9s} {'log':>8s} {'level':>8s}   per-series level R2 (SE S NE N)   rho(annual A)")
    for v, rep in reports.items():
        ps = " ".join(f"{100 * x:5.1f}" for x in rep.r2_level_per_series)
        print(f"  {v:9s} {100 * rep.r2_log:7.1f}% {100 * rep.r2_level:7.1f}%   {ps}"
              f"      {spectral_radius_annual(processes[v]):.4f}")
    cands = [(abs(getattr(reports[v], "r2_" + d) - PAPER_R2), v, d) for v in reports for d in ("log", "level")]
    _, closest, definition = min(cands)
    print(f"\nclosest to the paper: variant '{closest}' with the {definition}-space R2; the case uses 'diagonal'")

    process = processes["diagonal"]
    rho = spectral_radius_annual(process)
    print(f"stationarity: spectral radius of A_Jan A_Dec ... A_Feb = {rho:.4f} "
          f"({'stationary' if rho < 1 else 'NOT stationary'})")
    max_diag = max(float(np.max(np.abs(np.diag(Am)))) for Am in process.lag_coefficients[1].values)
    print(f"max |A_m[r, r]| over months = {max_diag:.3f}")
    print("residual std (log) per transition, SE S NE N:")
    residual_std = reports["diagonal"].residual_std         # row m: the transition into month m
    for m in range(12):
        sd = residual_std[(m + 1) % 12]
        print(f"  {MONTHS[m]}->{MONTHS[(m + 1) % 12]}: " + " ".join(f"{x:.3f}" for x in sd))

    sim = process.simulate(1000, num_stages=120, seed=SIM_SEED).values
    if not np.all(np.isfinite(sim)):
        raise RuntimeError("simulation produced non-finite inflows")
    print("\nsimulation: 1000 x 120, max inflow / historical max per series: "
          + " ".join(f"{sim[:, :, r].max() / np.nanmax(Xc[:, :, r]):.2f}" for r in range(4))
          + f" (hist: {period})")
    print_table(Xc, sim, period, X_full=X)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_fan(Xc, sim, OUT_DIR / "gpar_fan.png", period)
    plot_qq(Xc, sim, OUT_DIR / "gpar_qq.png")
    print(f"\nwrote {OUT_DIR / 'gpar_fan.png'} and {OUT_DIR / 'gpar_qq.png'}")


if __name__ == "__main__":
    main()
