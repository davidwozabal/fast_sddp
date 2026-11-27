"""Brazilian hydro-thermal case in the modelling syntax of the fast_sddp package: the MC model
(MC-SDDP on a lattice of the fitted GPAR inflow process; ``build_problem``, ``build_process``,
``build_lattice``) and the TS model (MSPPy's ``TS.ipynb``: inflow states and stagewise independent
noise; ``build_ts_problem``, ``build_ts_process``, ``build_ts_lattice``).

Data: the example data of MSPPy (``data/``, copied unchanged; provenance, licence and file layout
in ``data/README.md``), read by ``load_data`` and ``load_history``. Regions in data order 0 = SE,
1 = S, 2 = NE, 3 = N, and the transshipment node 4 = IM. Energies in MWm, costs per MWm.

Model (MSPPy's formulation of the example), stage t = 0, ..., T - 1 in calendar month t % 12
(stage 0 = January), minimisation of the expected discounted cost sum_t DISCOUNT_FACTOR**t c_t
(MSPPy's monthly discount factor 0.9906; stage 0 undiscounted). ``build_problem`` builds the
stage problems with their undiscounted stage costs c_t; the discount factor is an option of the
optimizer (``DynamicOptimizer(..., discount_factor=DISCOUNT_FACTOR)``, as ``run.py`` does):

* per region: stored energy ``v_<r>`` in [0, storage capacity] (the state), hydro generation
  ``gh_<r>`` in [0, generation capacity], spillage ``sp_<r>`` >= 0 at cost ``SPILL_COST``;
* the thermal plants of the region one by one, ``gt_<r>_<k>`` in [LB, UB] at cost OBJ
  (``thermal_<i>.csv``; LB > 0 is a must-run level);
* four deficit tiers ``df_<r>_<j>``, j = 1..4, each up to DEPTH_j times the month's demand, at
  cost OBJ_j (``deficit.csv``);
* the exchange ``f_<a>_<b>`` on every ordered pair with a positive capacity in ``exchange.csv``
  (10 arcs; 99999 is MSPPy's "no limit" and is kept as the capacity), at the cost of
  ``exchange_cost.csv``;
* water balance ``v + gh + sp - v_prev = inflow`` (all inflow enters the reservoir; at t = 0,
  ``v_prev`` is the initial storage of ``hydro.csv``);
* load balance ``gh + sum gt + sum df + imports - exports = demand`` per region with the demand
  of row t % 12 of ``demand.csv``, and ``imports - exports = 0`` at IM.

Inflow process: the GPAR model, a periodic AR(1) on the logarithms of the four inflows fitted to
the record 1931-2013 (``hist_0..3.csv``; the year 1983 is missing in three of them, and the pairs
that touch it are left out) with ``AutoregressiveModel.fit_periodic`` (diagonal coefficient
matrices; ``fit_gpar.py`` validates it). Stage 0 is January (season 0) with the initial inflow of
``hydro.csv``.

TS model (MSPPy's ``TS.ipynb``): the same system model plus four inflow states ``a_<r>`` >= 0
(MWm), the inflow of the month, which replace ``rand("inflow_<r>")`` in the water balance
(``v + gh + sp - v_prev = a``). The rows ``ts_<r>`` give them MSPPy's recursion: at t = 0,
``a = noise * inflow_0`` (``inflow_0`` the initial inflow of ``hydro.csv``; the process fixes
noise = 1 there, so a = inflow_0 as in MSPPy, and only ``ts_noise`` sets another stage-0 factor,
to start a historical window from its January); at t >= 1 in month m = t % 12,
``a - noise * C_t a_prev = noise * R_t`` with ``C_t = gamma[m] exp_mu[m] / exp_mu[(t-1) % 12]`` and
``R_t = (1 - gamma[m]) exp_mu[m]`` (``ts_coefficients``; ``exp_mu.csv``, ``gamma.csv``). The noise
``noise_<r>`` is exp(eta), eta ~ N(0, sigma_m) with the covariance of ``sigma_<m>.csv``,
independent from stage to stage (``build_ts_process``). 137 variables and 13 rows per stage.

The order of the variables, rows and row terms is part of the case: Clp's results depend on the
column and row order of the stage LPs, so another order changes the bound trajectory in the last
digits. The TS model adds its variables and rows after those of the MC model; the MC model is
built exactly as before the TS model existed.

Usage::

    from fast_sddp import DynamicOptimizer
    from case import DISCOUNT_FACTOR, build_problem, build_process, build_lattice, historical_paths
    problem = build_problem()                     # T = 120, undiscounted stage costs
    process = build_process()
    lattice = build_lattice(process)              # K = 100, 100 000 + 100 000 paths, seed 1
    opt = DynamicOptimizer(problem, process, lattice=lattice, discount_factor=DISCOUNT_FACTOR)
    paths, years = historical_paths()             # (64, 120, 4), [1931, ..., 1973, 1984, ..., 2004]

    ts_process = build_ts_process()               # noise_SE, ..., stagewise independent
    ts_opt = DynamicOptimizer(build_ts_problem(), ts_process, lattice=build_ts_lattice(ts_process),
                              discount_factor=DISCOUNT_FACTOR)
    ts_paths = ts_noise(paths)                    # the noise that reproduces the windows
"""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent.parent
if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from fast_sddp import (AutoregressiveModel, DecisionProblem, IndependentProcess, Lattice,  # noqa: E402
                       LognormalDist, Seasonal, rand)

DATA_DIR = HERE / "data"

REGIONS = ["SE", "S", "NE", "N"]
NODES = REGIONS + ["IM"]
INFLOW_NAMES = ["inflow_%s" % r for r in REGIONS]
# the TS model's process (exp(eta))
TS_NOISE_NAMES = ["noise_%s" % r for r in REGIONS]
MODELS = ("mc", "ts")                                     # run.py --model
NUM_STAGES = 120
# MSPPy's cost of spillage (a constant of its model, not a data file)
SPILL_COST = 0.001
# MSPPy's monthly discount factor (``MSLP(..., discount=0.9906)`` in the
# code of its hydro-thermal examples, a constant of its model, not a data
# file): stage t is weighted by DISCOUNT_FACTOR**t.
DISCOUNT_FACTOR = 0.9906
MONTH_COLUMNS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


# --------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------
def data_fingerprint(data_dir: Path = DATA_DIR) -> str:
    """SHA-256 (hex) over the CSV files of ``data_dir`` (all of them, as listed in
    ``data/README.md``, also those the case does not read): for each file in the order of its
    name, the name followed by the bytes. ``run.py`` stores it with every run (``data_sha256`` in
    ``py_<tag>_timing.json``, next to ``discount_factor`` and ``model``), and ``figures.py`` and
    ``bench_channels.py`` use a run only if it carries the fingerprint of the current files and
    the case's discount factor and is a run of the MC model (``stale_run_reason``).
    ``README.md`` and ``LICENSE-MSPPy`` are not included, so editing them does not invalidate
    runs."""
    h = hashlib.sha256()
    files = sorted(Path(data_dir).glob("*.csv"), key=lambda f: f.name)
    if not files:
        raise FileNotFoundError("no CSV files in %s" % data_dir)
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def stale_run_reason(timing, model: str = "mc") -> str | None:
    """None if a run of ``run.py`` belongs to the current case and is a run of ``model`` ("mc" or
    "ts"): its timing record (the content of ``py_<tag>_timing.json``, a dict) carries the
    fingerprint of the current data files (``data_sha256``), the case's discount factor
    (``discount_factor``) and the model (``model``; a record without it is a run of the MC model,
    made before the TS model existed); otherwise the reason why it does not (a run without a
    fingerprint, of other data files, from before the case was discounted, with another discount
    factor, or of the other model). ``figures.py`` and ``bench_channels.py`` call it with the
    default, so they never use a run of the TS model."""
    if model not in MODELS:
        raise ValueError("model must be one of %s, got %r" % (", ".join(MODELS), model))
    stored = timing.get("data_sha256")
    if stored is None:
        return "no data fingerprint (data_sha256)"
    if stored != data_fingerprint():
        return "made with other data files than the current ones"
    gamma = timing.get("discount_factor")
    if gamma is None:
        return "no discount factor (made before the case was discounted)"
    if float(gamma) != DISCOUNT_FACTOR:
        return "discount factor %r, not the case's %r" % (float(gamma), DISCOUNT_FACTOR)
    run_model = timing.get("model", "mc")
    if run_model != model:
        return "a run of the %s model (model %r), not of the %s model" % (str(run_model).upper(), run_model,
                                                                           model.upper())
    return None


def discounted_total(stage_costs, discount_factor: float = DISCOUNT_FACTOR) -> np.ndarray:
    """The discounted sum over the last axis, sum_t discount_factor**t c_t (stage 0 undiscounted),
    of undiscounted stage costs such as ``Simulation.stage_objective`` (paths, T): the policy's
    objective, comparable with the bound of a run with this discount factor."""
    c = np.asarray(stage_costs, dtype=float)
    return (c * discount_factor ** np.arange(c.shape[-1])).sum(axis=-1)


def _read_table(path: Path, sep: str = ","):
    """A CSV file of the data as (header, row labels, values): the header row, the first cell of
    every other row as its label, and the other cells as floats, NaN for ``NA`` or an empty cell.
    The first cell of the header is not a column name (it is empty, holds only a byte-order mark
    or the region number, or is ``YEAR`` in ``hist_*.csv``). Only the csv module and numpy
    are used (the profile-guided build runs the case in an environment without pandas); the
    universal newlines and the ``utf-8-sig`` encoding handle the CRLF line endings, the missing
    final newline and the byte-order mark of some files."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.reader(fh, delimiter=sep) if r]
    if not rows:
        raise ValueError("%s: empty file" % path)
    header, body = rows[0], rows[1:]
    if any(len(r) != len(header) for r in body):
        raise ValueError("%s: a row has another number of cells than the header" % path)

    def value(cell):
        cell = cell.strip()
        return np.nan if cell in ("", "NA") else float(cell)

    values = np.array([[value(c) for c in r[1:]] for r in body], dtype=float).reshape(len(body), len(header) - 1)
    return [c.strip() for c in header], [r[0].strip() for r in body], values


def _numbered(path: Path, n: int, what: str) -> np.ndarray:
    """The values of a table whose row labels and columns are 0..n-1 (in this order)."""
    header, labels, values = _read_table(path)
    if labels != [str(k) for k in range(len(labels))] or header[1:] != [str(k) for k in range(n)]:
        raise ValueError("%s: expected rows 0..%d and columns 0..%d" % (what, len(labels) - 1, n - 1))
    return values


def _columns(table, names, what: str) -> np.ndarray:
    """The columns ``names`` of a table read by ``_read_table``, selected by name, as an array
    (rows, len(names))."""
    header, _, values = table
    columns = header[1:]
    missing = [c for c in names if c not in columns]
    if missing:
        raise ValueError("%s: no column %s" % (what, ", ".join(missing)))
    return values[:, [columns.index(c) for c in names]]


def load_data(data_dir: Path = DATA_DIR) -> dict:
    """The deck of the case from the MSPPy files in ``data_dir``, as numpy arrays in the region
    order SE, S, NE, N (IM fifth where it occurs):

    * ``storage_ub``, ``storage_initial``, ``initial_inflow``, ``hydro_ub``: (4,) from ``hydro.csv``;
    * ``demand``: (12, 4), row m = calendar month m (0 = January);
    * ``deficit_cost``, ``deficit_depth``: (4,), the deficit tiers;
    * ``exchange_ub``, ``exchange_cost``: (5, 5), from row region to column region;
    * ``arcs``: the list of (from, to, capacity, cost) with a positive capacity, row by row;
    * ``thermal``: four arrays (plants, 3) with the columns LB, UB, OBJ.
    """
    data_dir = Path(data_dir)
    header, labels, values = _read_table(data_dir / "hydro.csv")
    columns = header[1:]

    def rows(prefix, column):
        names = ["%s_%d" % (prefix, i) for i in range(4)]
        if column not in columns or any(nm not in labels for nm in names):
            raise ValueError("hydro.csv: expected the rows %s_0..3 and the column %s" % (prefix, column))
        return np.array([values[labels.index(nm), columns.index(column)] for nm in names])

    d = {"storage_ub": rows("StoredEnergy", "UB"), "storage_initial": rows("StoredEnergy", "INITIAL"),
         "initial_inflow": rows("inflow", "INITIAL"), "hydro_ub": rows("hydro", "UB")}
    d["demand"] = _numbered(data_dir / "demand.csv", 4, "demand.csv")
    if d["demand"].shape != (12, 4):
        raise ValueError("demand.csv: expected 12 months x 4 regions, got %s" % (d["demand"].shape,))
    deficit = _columns(_read_table(data_dir / "deficit.csv"), ["OBJ", "DEPTH"], "deficit.csv")
    d["deficit_cost"], d["deficit_depth"] = deficit[:, 0].copy(), deficit[:, 1].copy()
    d["exchange_ub"] = _numbered(data_dir / "exchange.csv", 5, "exchange.csv")
    d["exchange_cost"] = _numbered(data_dir / "exchange_cost.csv", 5, "exchange_cost.csv")
    if d["exchange_ub"].shape != (5, 5) or d["exchange_cost"].shape != (5, 5):
        raise ValueError("exchange.csv, exchange_cost.csv: expected 5 x 5")
    d["arcs"] = [(i, j, float(d["exchange_ub"][i, j]), float(d["exchange_cost"][i, j]))
                 for i in range(5) for j in range(5) if d["exchange_ub"][i, j] > 0]
    d["thermal"] = []
    for i in range(4):
        name = "thermal_%d.csv" % i
        table = _read_table(data_dir / name)
        plants = table[1]
        if plants != [str(k) for k in range(len(plants))]:
            raise ValueError("%s: expected plants 0..%d" % (name, len(plants) - 1))
        d["thermal"].append(_columns(table, ["LB", "UB", "OBJ"], name))
    return d


def load_history(data_dir: Path = DATA_DIR):
    """The inflow record X[y, m, r] (MWm), years in rows, months January..December, regions SE, S,
    NE, N, with NaN where a value is missing (``hist_0..3.csv``), and the list of the years."""
    data_dir = Path(data_dir)
    mats, years = [], None
    for k in range(4):
        name = "hist_%d.csv" % k
        header, labels, a = _read_table(data_dir / name, sep=";")
        if header != ["YEAR"] + MONTH_COLUMNS:
            raise ValueError("%s: expected the columns YEAR, JAN..DEC" % name)
        y = [int(v) for v in labels]
        if not y or y != list(range(y[0], y[0] + len(y))):
            raise ValueError("%s: the years are not consecutive" % name)
        if years is not None and y != years:
            raise ValueError("%s: other years than hist_0.csv" % name)
        years = y
        if not np.all(a[~np.isnan(a)] > 0):
            raise ValueError("%s: non-positive inflow (the log model needs X > 0)" % name)
        mats.append(a)
    return np.stack(mats, axis=-1), years


def load_ts_data(data_dir: Path = DATA_DIR) -> dict:
    """MSPPy's fitted inflow model, the parameters of the TS model, in the region order SE, S, NE,
    N: ``exp_mu`` and ``gamma`` (12, 4) from ``exp_mu.csv`` and ``gamma.csv`` (row m = calendar
    month m, 0 = January), and ``sigma`` (12, 4, 4), the covariance of eta in month m from
    ``sigma_<m>.csv``. MSPPy's ``TS.ipynb`` reads the same rows (``gamma[t % 12]``,
    ``exp_mu[t % 12]``, ``sigma[t % 12]``)."""
    data_dir = Path(data_dir)
    d = {"exp_mu": _numbered(data_dir / "exp_mu.csv", 4, "exp_mu.csv"),
         "gamma": _numbered(data_dir / "gamma.csv", 4, "gamma.csv"),
         "sigma": np.stack([_numbered(data_dir / ("sigma_%d.csv" % m), 4, "sigma_%d.csv" % m) for m in range(12)])}
    if d["exp_mu"].shape != (12, 4) or d["gamma"].shape != (12, 4) or d["sigma"].shape != (12, 4, 4):
        raise ValueError("exp_mu.csv, gamma.csv: expected 12 months x 4 regions; sigma_<m>.csv: 4 x 4")
    if not (np.all(d["exp_mu"] > 0) and np.all(np.isfinite(d["gamma"])) and np.all(np.isfinite(d["sigma"]))):
        raise ValueError("exp_mu.csv must be positive, gamma.csv and sigma_<m>.csv finite")
    return d


DATA = load_data()
TS_DATA = load_ts_data()


def demand(t: int, r: str) -> float:
    """Demand of region r in stage t (calendar month t % 12), MWm."""
    return float(DATA["demand"][t % 12, REGIONS.index(r)])


# --------------------------------------------------------------------------------------------
# model, process, lattice, historical paths
# --------------------------------------------------------------------------------------------
def build_problem(num_stages: int = NUM_STAGES):
    """The T-stage minimisation problem of the MC model (module docstring) with the MSPPy deck;
    its stage costs are undiscounted (pass ``discount_factor=DISCOUNT_FACTOR`` to the optimizer).
    The inflows are ``rand("inflow_<r>")`` of ``build_process``."""
    return _build_problem(num_stages, ts=False)


def build_ts_problem(num_stages: int = NUM_STAGES):
    """The T-stage problem of the TS model (module docstring; MSPPy's ``TS.ipynb``): the problem of
    ``build_problem`` with the inflow states ``a_<r>`` (after the other variables of a stage) in
    the water balances and the rows ``ts_<r>`` (after the other rows) of MSPPy's recursion. Its
    random data are ``rand("noise_<r>")`` of ``build_ts_process``. Undiscounted stage costs, as in
    ``build_problem``."""
    return _build_problem(num_stages, ts=True)


def ts_coefficients(t: int):
    """The coefficients of stage t >= 1 of the TS recursion a_t = noise_t (R_t + C_t a_{t-1}), two
    arrays (4,): C_t = gamma[m] exp_mu[m] / exp_mu[(t-1) % 12] and R_t = (1 - gamma[m]) exp_mu[m],
    m = t % 12 (``TS_DATA``; MSPPy's sampler uses the same rows). ``gamma.csv`` exceeds 1 for SE in
    June and September and for N in October, so R_t < 0 there: a_t is negative (and the stage LP,
    with a_t >= 0 as in MSPPy, infeasible) if a_{t-1} falls below (gamma - 1) / gamma of
    exp_mu[(t-1) % 12]."""
    if t < 1:
        raise ValueError("the recursion starts at stage 1, got t = %d" % t)
    P = TS_DATA
    m, prev = t % 12, (t - 1) % 12
    return P["gamma"][m] * P["exp_mu"][m] / P["exp_mu"][prev], (1.0 - P["gamma"][m]) * P["exp_mu"][m]


def _build_problem(num_stages: int, ts: bool):
    """The stage problems of the MC model (ts False) or of the TS model (ts True). The code of the
    MC model is that of the case before the TS model existed; the TS model only adds to it."""
    D = DATA
    p = DecisionProblem("brazil_ts" if ts else "brazil")
    p.maximize = False
    v_prev = a_prev = None
    for t in range(num_stages):
        v, gh, sp, gt, df = {}, {}, {}, {}, {}
        for i, r in enumerate(REGIONS):
            v[r] = p.add_variable(t, "v_" + r, ub=float(D["storage_ub"][i]))
            gh[r] = p.add_variable(t, "gh_" + r, ub=float(D["hydro_ub"][i]))
            sp[r] = p.add_variable(t, "sp_" + r, obj=SPILL_COST)
        for i, r in enumerate(REGIONS):
            gt[r] = [p.add_variable(t, "gt_%s_%d" % (r, k), lb=float(lb),
                                    ub=float(ub), obj=float(cost))
                     for k, (lb, ub, cost) in enumerate(D["thermal"][i])]
        for i, r in enumerate(REGIONS):
            dem = float(D["demand"][t % 12, i])
            df[r] = [p.add_variable(t, "df_%s_%d" % (r, j + 1),
                                    ub=float(depth) * dem, obj=float(cost))
                     for j, (depth, cost) in enumerate(
                         zip(D["deficit_depth"], D["deficit_cost"]))]
        f = [p.add_variable(t, "f_%s_%s" % (NODES[a], NODES[b]),
                            ub=cap, obj=cost)
             for a, b, cap, cost in D["arcs"]]
        if ts:
            # TS: the inflow of the month
            a_ = {r: p.add_variable(t, "a_" + r) for r in REGIONS}

        # water balance: v + gh + sp - v_prev = inflow (v_prev = initial
        # storage at t = 0); the inflow is rand("inflow_<r>") (MC) or the
        # inflow state a_<r> (TS)
        for i, r in enumerate(REGIONS):
            lhs = v[r] + gh[r] + sp[r]
            rhs = a_[r] if ts else rand("inflow_" + r)
            if t == 0:
                rhs = rhs + float(D["storage_initial"][i])
            else:
                lhs = lhs - v_prev[r]
            p.add_constraint(lhs == rhs, "water_" + r)

        # load balance per region (imports - exports from the arcs) and
        # transshipment balance at IM
        for n, name in enumerate(NODES):
            lhs = None
            if name != "IM":
                lhs = (gh[name] + sum(gt[name][1:], gt[name][0])
                       + sum(df[name][1:], df[name][0]))
            for (a, b, _, _), fa in zip(D["arcs"], f):
                if b == n:
                    lhs = fa if lhs is None else lhs + fa
                if a == n:
                    lhs = -fa if lhs is None else lhs - fa
            if name != "IM":
                p.add_constraint(lhs == float(D["demand"][t % 12, n]),
                                 "load_" + name)
            else:
                p.add_constraint(lhs == 0.0, "transship_IM")

        # TS: MSPPy's recursion of the inflow states (module docstring)
        if ts:
            for i, r in enumerate(REGIONS):
                noise = rand(TS_NOISE_NAMES[i])
                if t == 0:
                    p.add_constraint(
                        a_[r] - noise * float(D["initial_inflow"][i]) == 0.0,
                        "ts_" + r)
                else:
                    c, rhs = ts_coefficients(t)
                    p.add_constraint(
                        a_[r] - (noise * float(c[i])) * a_prev[r]
                        == noise * float(rhs[i]), "ts_" + r)
            a_prev = a_
        v_prev = v
    return p


def build_process(num_stages: int = NUM_STAGES, diagonal: bool = True):
    """GPAR fitted to the inflow record with the library's ``AutoregressiveModel.fit_periodic``:
    monthly OLS of the log inflows on their own lag (``diagonal=True``, the case's variant;
    ``False`` regresses on all four lags), normal errors with the monthly residual covariance;
    the pairs of months that touch a missing value are left out. The parameters of season m
    produce the inflows of calendar month m (0 = January) from those of the month before; stage 0
    is January (season 0) with the initial inflow of ``hydro.csv``."""
    X, _ = load_history()
    return AutoregressiveModel.fit_periodic(
        X, INFLOW_NAMES, period=12, kind="log", cross_lags=not diagonal,
        initial_season=0, initial_state=list(DATA["initial_inflow"]),
        num_stages=num_stages)


def build_lattice(process, nodes_per_stage: int = 100, seed: int = 1,
                  num_stages: int = NUM_STAGES, lattice_paths: int = 100000,
                  num_threads: int | None = None):
    """Lattice with nodes_per_stage nodes per stage (one root), lattice_paths (100 000) placement
    and as many transition paths, squared Euclidean distance on inflow levels."""
    return Lattice.from_process(process, num_stages=num_stages,
                                nodes_per_stage=nodes_per_stage,
                                placement_sample_size=lattice_paths,
                                transition_sample_size=lattice_paths,
                                distance_measure="squared", seed=seed,
                                num_threads=num_threads)


def build_ts_process(num_stages: int = NUM_STAGES):
    """The noise of the TS model, an ``IndependentProcess`` of ``noise_SE``, ..., ``noise_N``: at
    stage t >= 1 (calendar month t % 12) the noise is exp(eta), eta ~ N(0, sigma_<t % 12>)
    (``LognormalDist`` with ``log_cov`` from ``sigma_<m>.csv``; MSPPy's ``sigma[t % 12]``), drawn
    independently from stage to stage; stage 0 is fixed at 1 (``initial_state``), so the TS
    problem starts from the initial inflow of ``hydro.csv``."""
    dists = Seasonal([LognormalDist(log_mean=0.0, log_cov=TS_DATA["sigma"][m]) for m in range(12)])
    return IndependentProcess(TS_NOISE_NAMES, distribution=dists, initial_state=1.0, initial_season=0,
                              num_stages=num_stages)


def build_ts_lattice(process, nodes_per_stage: int = 100, seed: int = 1, num_stages: int = NUM_STAGES,
                     lattice_paths: int = 100000, num_threads: int | None = None):
    """Lattice of the TS noise (``build_ts_process``), built as ``build_lattice`` builds that of
    the MC model: nodes_per_stage nodes per stage (one root, at noise 1), lattice_paths placement
    and as many transition paths, squared Euclidean distance on the noise levels. The process is
    stagewise independent, so every node of a stage gets the same transition probabilities and
    the optimizer keeps one cut pool per stage (``share_cuts``). MSPPy instead draws 100 samples
    per stage (``discretize(n_samples=100, random_state=888)``), each with probability 1/100."""
    if not process.is_stagewise_independent:
        raise ValueError("build_ts_lattice expects the stagewise independent noise of build_ts_process")
    return build_lattice(process, nodes_per_stage=nodes_per_stage, seed=seed, num_stages=num_stages,
                         lattice_paths=lattice_paths, num_threads=num_threads)


def ts_inflows(noise) -> np.ndarray:
    """The inflow states a (paths, T, 4) of the TS model along noise paths (paths, T, 4) in the
    order of ``TS_NOISE_NAMES`` (stage 0 = January): a_0 = noise_0 inflow_0 and, for t >= 1,
    a_t = noise_t (R_t + C_t a_{t-1}) (``ts_coefficients``)."""
    z = np.asarray(noise, dtype=float)
    if z.ndim != 3 or z.shape[2] != len(REGIONS):
        raise ValueError("noise paths must have shape (paths, T, %d)" % len(REGIONS))
    a = np.empty_like(z)
    a[:, 0] = z[:, 0] * DATA["initial_inflow"]
    for t in range(1, z.shape[1]):
        c, rhs = ts_coefficients(t)
        a[:, t] = z[:, t] * (rhs + c * a[:, t - 1])
    return a


def ts_noise(inflows) -> np.ndarray:
    """The noise paths (paths, T, 4) under which the TS model's inflow states equal the given
    inflows (paths, T, 4; stage 0 = January, region order SE, S, NE, N), the inverse of
    ``ts_inflows``: noise_0 = X_0 / inflow_0 and, for t >= 1, noise_t = X_t / (R_t + C_t X_{t-1}),
    i.e. eta_t = log(X_t / ((1 - gamma_m) mu_m + gamma_m mu_m / mu_{m-1} X_{t-1})) with
    mu_m = exp_mu[m] (not the monthly mean of the record; ``ts_coefficients``). For the
    historical windows (``historical_paths``) the policy of the TS model then sees the record's
    inflows from stage 0 on, as the MC model's policy does."""
    x = np.asarray(inflows, dtype=float)
    if x.ndim != 3 or x.shape[2] != len(REGIONS):
        raise ValueError("inflow paths must have shape (paths, T, %d)" % len(REGIONS))
    if not (np.all(np.isfinite(x)) and np.all(x > 0)):
        raise ValueError("the inflows must be positive and finite")
    z = np.empty_like(x)
    z[:, 0] = x[:, 0] / DATA["initial_inflow"]
    for t in range(1, x.shape[1]):
        c, rhs = ts_coefficients(t)
        pred = rhs + c * x[:, t - 1]
        if not np.all(pred > 0):
            raise ValueError("stage %d: the recursion predicts a non-positive inflow (gamma > 1 and a dry "
                             "previous month); no noise reproduces the inflow" % t)
        z[:, t] = x[:, t] / pred
    return z


def historical_paths(num_stages: int = NUM_STAGES):
    """The windows of num_stages months of the inflow record that start in a January and contain
    no missing value: an array (windows, num_stages, 4) in the order SE, S, NE, N, and the list of
    the start years (for T = 120: 64 windows, 1931..1973 and 1984..2004)."""
    X, years = load_history()
    flat = X.reshape(-1, X.shape[-1])                   # months in time order
    starts = [k for k in range(len(years))
              if 12 * k + num_stages <= len(flat) and not np.isnan(flat[12 * k:12 * k + num_stages]).any()]
    if not starts:
        raise ValueError("the record has no complete window of %d months" % num_stages)
    paths = np.stack([flat[12 * k:12 * k + num_stages] for k in starts])
    return paths, [years[k] for k in starts]


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    prob = build_problem()
    print("problem built in %.2f s: %d stages, %d variables and %d constraints per stage"
          % (time.perf_counter() - t0, NUM_STAGES, len(prob.variables) // NUM_STAGES,
             len(prob.constraints) // NUM_STAGES))
    print("thermal plants per region %s, %d arcs" % ([len(a) for a in DATA["thermal"]], len(DATA["arcs"])))
    ts = build_ts_problem()
    print("TS problem: %d variables and %d constraints per stage"
          % (len(ts.variables) // NUM_STAGES, len(ts.constraints) // NUM_STAGES))
    paths, years = historical_paths()
    print("historical windows", paths.shape, years[0], "..", years[-1])
