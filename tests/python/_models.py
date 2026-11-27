"""Test models with deterministic equivalents (shared by the test modules; not a test module).

Every model is written with the public modelling API. The deterministic equivalents are the same
problems written out on the full scenario tree of a lattice and solved with
``scipy.optimize.linprog(method="highs")`` (scipy is needed only for these); an SDDP bound that converges to their optimum checks the
whole pipeline (model compilation, stage LPs, cuts, risk measures, cut selection). The same
builders on the tree of a single path (``chain``) give the deterministic LPs of the static
optimizer (clairvoyant solutions, expected-value problem, lookahead decisions).
"""
import math
import os

import numpy as np

from fast_sddp import (AutoregressiveModel, DecisionProblem, DynamicOptimizer, EmpiricalDist, IndependentProcess,
                       Lattice, NormalDist, rand)

RULES = ("off", "dominance", "level1", "activity")


# ------------------------------------------------------------------------------------ LP helper

class TreeLP:
    """A minimisation LP collected column by column and row by row (deterministic equivalents)."""

    def __init__(self):
        self.lb, self.ub, self.c = [], [], []
        self.rlo, self.rhi, self.entries = [], [], []

    def col(self, lb, ub, cost):
        """Adds a column with bounds [lb, ub] and cost; returns its index."""
        self.lb.append(lb)
        self.ub.append(None if math.isinf(ub) else ub)
        self.c.append(cost)
        return len(self.c) - 1

    def row(self, lo, hi):
        """Adds a row lo <= a x <= hi (lo == hi: an equation); returns its index."""
        self.rlo.append(lo)
        self.rhi.append(hi)
        return len(self.rlo) - 1

    def add(self, r, j, v):
        """Coefficient v of column j in row r."""
        self.entries.append((r, j, v))

    def solve(self):
        """Optimal value and solution (HiGHS, through scipy)."""
        from scipy.optimize import linprog
        n, m = len(self.c), len(self.rlo)
        A = np.zeros((m, n))
        for r, j, v in self.entries:
            A[r, j] += v
        eq = [r for r in range(m) if self.rlo[r] == self.rhi[r]]
        ub_rows, ub_rhs = [], []
        for r in range(m):
            if self.rlo[r] == self.rhi[r]:
                continue
            if not math.isinf(self.rhi[r]):
                ub_rows.append(A[r])
                ub_rhs.append(self.rhi[r])
            if not math.isinf(self.rlo[r]):
                ub_rows.append(-A[r])
                ub_rhs.append(-self.rlo[r])
        res = linprog(self.c, A_ub=np.array(ub_rows) if ub_rows else None, b_ub=ub_rhs or None,
                      A_eq=A[eq] if eq else None, b_eq=[self.rlo[r] for r in eq] if eq else None,
                      bounds=list(zip(self.lb, self.ub)), method="highs")
        if res.status != 0:
            raise RuntimeError("deterministic equivalent not solved: %s" % res.message)
        return res.fun, res.x


def scenario_tree(lattice, T):
    """Nodes of the scenario tree of the lattice's first T stages: (stage, node values, parent tree
    index or -1, path probability), parents before children."""
    tree = [(0, r.values, -1, r.unconditional_probability) for r in lattice.root_nodes]
    nodes = list(lattice.root_nodes)
    k = 0
    while k < len(tree):
        t, _, _, p = tree[k]
        node = nodes[k]
        if t + 1 < T:
            for s in node.successors:
                tree.append((t + 1, s.values, k, p * node.get_transition_probability(s)))
                nodes.append(s)
        k += 1
    return tree


def lattice_paths(lattice, T):
    """Every path of the lattice's first T stages: node values (n, T, dim) and probabilities (n,)."""
    tree = scenario_tree(lattice, T)
    children = {k for _, _, k, _ in tree}
    paths, probs = [], []
    for k, (t, _, _, p) in enumerate(tree):
        if t != T - 1 or k in children:
            continue
        values, j = [], k
        while j >= 0:
            values.append(np.asarray(tree[j][1], dtype=float))
            j = tree[j][2]
        paths.append(values[::-1])
        probs.append(p)
    return np.array(paths), np.array(probs)


def chain(states, t0=0):
    """The scenario tree of one path: states[k] is the state of stage t0 + k."""
    return [(t0 + k, np.atleast_1d(np.asarray(x, dtype=float)), k - 1, 1.0) for k, x in enumerate(states)]


def converge(opt, max_passes=400):
    """iterate(10) until the bound changes by at most 1e-9 in 5 consecutive calls; returns it."""
    last, stable, passes = math.nan, 0, 0
    while passes < max_passes and stable < 5:
        row = opt.iterate(10)
        passes = row["iteration"]
        stable = stable + 1 if abs(row["optimistic_bound"] - last) <= 1e-9 else 0
        last = row["optimistic_bound"]
    return last


def rel_close(test, a, b, rel):
    """Asserts |a - b| <= rel * max(1, |b|)."""
    test.assertLessEqual(abs(a - b), rel * max(1.0, abs(b)), "%r vs %r" % (a, b))


# ------------------------------------------------------------------------------------ inventory

ORDER_COST = (1.0, 1.8, 2.6, 3.4)


def inventory_model(T, demand=None, sense=1.0):
    """Order q_t (cost c_t, <= 15), inventory I_t (holding 0.5, <= 30, the state), unmet demand
    u_t (cost 10): I_t - I_{t-1} - q_t - u_t = -d_t with I_{-1} = 5; d_t is demand[t] or the
    lattice state "d". sense = -1 writes the same problem as a maximisation of negated costs."""
    m = DecisionProblem("inventory")
    m.maximize = sense < 0
    prev = None
    for t in range(T):
        q = m.add_variable(t, "q", ub=15.0, obj=sense * ORDER_COST[t])
        inv = m.add_variable(t, "I", ub=30.0, obj=sense * 0.5)
        u = m.add_variable(t, "u", obj=sense * 10.0)
        lhs = inv - q - u
        if prev is not None:
            lhs = lhs - prev
        if t == 0:
            rhs = 5.0
        else:
            rhs = -rand("d") if demand is None else -float(demand[t])
        m.add_constraint(lhs == rhs, "init" if t == 0 else "bal")
        prev = inv
    return m


def inventory_tree_lp(tree, demand=None, discount=1.0, inv_in=0.0):
    """inventory_model (minimisation) on a scenario tree [(stage, values, parent, probability)],
    parents first. The root's stage t0 may be positive; its incoming inventory is then inv_in.
    Stage t is weighted by probability * discount ** (t - t0). Returns the optimum and the
    solution (q, I, u) of every tree node."""
    lp = TreeLP()
    t0 = tree[0][0]
    cols = []
    for t, x, parent, p in tree:
        w = p * discount ** (t - t0)
        q = lp.col(0, 15, w * ORDER_COST[t])
        inv = lp.col(0, 30, w * 0.5)
        u = lp.col(0, math.inf, w * 10.0)
        d = 0.0 if t == 0 else (float(demand[t]) if demand is not None else float(x[0]))
        rhs = 5.0 if t == 0 else -d
        if parent < 0 and t > 0:
            rhs += inv_in
        r = lp.row(rhs, rhs)
        lp.add(r, inv, 1.0)
        lp.add(r, q, -1.0)
        lp.add(r, u, -1.0)
        if parent >= 0:
            lp.add(r, cols[parent][1], -1.0)
        cols.append((q, inv, u))
    value, sol = lp.solve()
    return value, [[sol[j] for j in c] for c in cols]


def inventory_de(lattice, T, demand=None):
    """Deterministic equivalent of inventory_model on the lattice's scenario tree; returns the
    optimum and the stage-0 decisions (q, I, u)."""
    value, sol = inventory_tree_lp(scenario_tree(lattice, T), demand)
    return value, sol[0]


DEMAND = [2.0, 5.0, 8.0]
DEMAND_PROB = [0.3, 0.4, 0.3]


def independent_lattice(values, probs):
    """One-dimensional lattice "d" with stagewise independent transitions: node values values[t],
    probabilities probs[t] of reaching the nodes of stage t."""
    trans = [np.tile(np.asarray(probs[t + 1], dtype=float), (len(values[t]), 1)) for t in range(len(values) - 1)]
    return Lattice.from_arrays("d", values=[[[v] for v in vals] for vals in values], transitions=trans)


def random_demand_lattice():
    """d = 0 at stage 0, then 2 / 5 / 8 with probabilities 0.3 / 0.4 / 0.3 at stages 1 and 2."""
    return independent_lattice([[0.0], DEMAND, DEMAND], [[1.0], DEMAND_PROB, DEMAND_PROB])


def random_demand_process():
    """The process of random_demand_lattice: d = 0 at stage 0, then independent draws of 2 / 5 / 8
    with probabilities 0.3 / 0.4 / 0.3 (equally likely rows of an empirical distribution)."""
    rows = [v for v, p in zip(DEMAND, DEMAND_PROB) for _ in range(round(10 * p))]
    return IndependentProcess("d", distribution=EmpiricalDist(rows), initial_state=0.0)


# ------------------------------------------------------------------------------------ two reservoirs

def reservoir_model(T):
    """Two reservoirs in cascade: storages s1, s2 in [0, 10], releases h1, h2 in [0, 5], spills
    p1, p2, thermal backup g (cost 5) meeting the demand 6 + t % 4; h1 flows into reservoir 2.
    Inflows are the states "a" and "b", clipped at 0."""
    m = DecisionProblem("reservoirs")
    m.maximize = False
    in_a, in_b = rand.max(rand("a"), 0.0), rand.max(rand("b"), 0.0)
    s1p = s2p = None
    for t in range(T):
        s1, s2 = m.add_variable(t, "s1", ub=10.0), m.add_variable(t, "s2", ub=10.0)
        h1, h2 = m.add_variable(t, "h1", ub=5.0, obj=0.02), m.add_variable(t, "h2", ub=5.0)
        p1, p2 = m.add_variable(t, "p1", obj=0.01), m.add_variable(t, "p2", obj=0.01)
        g = m.add_variable(t, "g", obj=5.0)
        r1, r2 = s1 + h1 + p1, s2 + h2 + p2 - h1
        if t > 0:
            r1, r2 = r1 - s1p, r2 - s2p
        m.add_constraint(r1 == (in_a + 4.0 if t == 0 else in_a), "bal1")
        m.add_constraint(r2 == (in_b + 3.0 if t == 0 else in_b), "bal2")
        m.add_constraint(h1 + h2 + g == 6.0 + t % 4, "demand")
        s1p, s2p = s1, s2
    return m


def reservoir_process():
    """Inflows (a, b): a' = 1.5 + 0.5 a + N(0, 1), b' = 1.0 + 0.5 b + N(0, 0.8^2), from (3, 2)."""
    return AutoregressiveModel(["a", "b"], initial_state=[3.0, 2.0], lag_coefficients=[[0.5, 0.0], [0.0, 0.5]],
                               intercept=[1.5, 1.0], error=NormalDist(mean=[0.0, 0.0], std=[1.0, 0.8]))


def reservoir_lattice(T, K, seed):
    """Lattice of reservoir_process with one root and K nodes per later stage."""
    return Lattice.from_process(reservoir_process(), num_stages=T, nodes_per_stage=[1] + [K] * (T - 1),
                                placement_sample_size=20000, transition_sample_size=20000, seed=seed, num_threads=4)


def reservoir_de(lattice, T):
    """Deterministic equivalent of reservoir_model on the lattice's scenario tree."""
    return reservoir_tree_lp(scenario_tree(lattice, T))


def reservoir_tree_lp(tree):
    """reservoir_model on a scenario tree [(stage, (a, b), parent, probability)] rooted at stage 0;
    returns the optimum."""
    lp = TreeLP()
    stor = []
    for t, x, parent, p in tree:
        s1, s2 = lp.col(0, 10, 0.0), lp.col(0, 10, 0.0)
        h1, h2 = lp.col(0, 5, 0.02 * p), lp.col(0, 5, 0.0)
        p1, p2 = lp.col(0, math.inf, 0.01 * p), lp.col(0, math.inf, 0.01 * p)
        g = lp.col(0, math.inf, 5.0 * p)
        ia = max(x[0], 0.0) + (4.0 if t == 0 else 0.0)
        ib = max(x[1], 0.0) + (3.0 if t == 0 else 0.0)
        r1, r2 = lp.row(ia, ia), lp.row(ib, ib)
        dem = 6.0 + t % 4
        r3 = lp.row(dem, dem)
        for r, j, v in ((r1, s1, 1), (r1, h1, 1), (r1, p1, 1), (r2, s2, 1), (r2, h2, 1), (r2, p2, 1), (r2, h1, -1),
                        (r3, h1, 1), (r3, h2, 1), (r3, g, 1)):
            lp.add(r, j, v)
        if parent >= 0:
            lp.add(r1, stor[parent][0], -1)
            lp.add(r2, stor[parent][1], -1)
        stor.append((s1, s2))
    return lp.solve()[0]


# ------------------------------------------------------------------------------------ state skipping a stage

def capacity_model():
    """Inventory with a capacity cap bought at stage 0 (cost 0.8, <= 10) that only the stage-2
    production y (cost 0.1, y <= cap) uses: the state skips stage 1."""
    m = DecisionProblem("capacity")
    m.maximize = False
    cap = m.add_variable(0, "cap", ub=10.0, obj=0.8)
    prev = None
    for t in range(3):
        q = m.add_variable(t, "q", ub=15.0, obj=ORDER_COST[t])
        inv = m.add_variable(t, "I", ub=30.0, obj=0.5)
        u = m.add_variable(t, "u", obj=10.0)
        lhs = inv - q - u
        if prev is not None:
            lhs = lhs - prev
        if t == 2:
            y = m.add_variable(2, "y", obj=0.1)
            lhs = lhs - y
            m.add_constraint(y - cap <= 0.0, "capacity")
        m.add_constraint(lhs == (5.0 if t == 0 else -rand("d")), "bal")
        prev = inv
    return m


def capacity_de(lattice):
    """Deterministic equivalent of capacity_model; returns the optimum and the capacity bought."""
    lp = TreeLP()
    cap = lp.col(0, 10, 0.8)
    inv = []
    for t, x, parent, p in scenario_tree(lattice, 3):
        q = lp.col(0, 15, p * ORDER_COST[t])
        inv.append(lp.col(0, 30, p * 0.5))
        u = lp.col(0, math.inf, p * 10.0)
        rhs = 5.0 if t == 0 else -float(x[0])
        r = lp.row(rhs, rhs)
        lp.add(r, inv[-1], 1.0)
        lp.add(r, q, -1.0)
        lp.add(r, u, -1.0)
        if parent >= 0:
            lp.add(r, inv[parent], -1.0)
        if t == 2:
            y = lp.col(0, math.inf, p * 0.1)
            lp.add(r, y, -1.0)
            rc = lp.row(-math.inf, 0.0)
            lp.add(rc, y, 1.0)
            lp.add(rc, cap, -1.0)
    value, sol = lp.solve()
    return value, sol[cap]


# ------------------------------------------------------------------------------------ random coefficients

def markov_lattice():
    """Lattice over (d, m, p): demand, retention factor of the inventory, order price; K = 1, 2, 3, 2."""
    values = [[[0.0, 1.0, 1.0]],
              [[3.0, 0.9, 1.6], [6.0, 0.7, 1.1]],
              [[2.0, 1.0, 2.2], [5.0, 0.8, 1.4], [8.0, 0.95, 1.9]],
              [[4.0, 0.85, 2.5], [7.0, 0.9, 1.3]]]
    trans = [[[0.4, 0.6]], [[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]], [[0.5, 0.5], [0.1, 0.9], [0.7, 0.3]]]
    return Lattice.from_arrays(["d", "m", "p"], values=values, transitions=trans)


def random_coef_model(sense):
    """Inventory with the random order price rand(p) in the objective and the random retention
    factor rand(m) on the incoming inventory: I_t - m I_{t-1} - q_t - u_t = -d_t."""
    m = DecisionProblem("random_coefficients")
    m.maximize = sense < 0
    prev = None
    for t in range(4):
        q = m.add_variable(t, "q", ub=15.0, obj=sense * rand("p"))
        inv = m.add_variable(t, "I", ub=30.0, obj=sense * 0.5)
        u = m.add_variable(t, "u", obj=sense * 10.0)
        lhs = inv - q - u
        if prev is not None:
            lhs = lhs - rand("m") * prev
        m.add_constraint(lhs == (5.0 if t == 0 else -rand("d")), "bal")
        prev = inv
    return m


def random_coef_tree_lp(tree, discount=1.0, inv_in=0.0):
    """random_coef_model (minimisation) on a scenario tree [(stage, (d, m, p), parent,
    probability)]; a root at stage t0 > 0 has the incoming inventory inv_in, stage t is weighted
    by probability * discount ** (t - t0). Returns the optimum and the solution (q, I, u) of every
    tree node."""
    lp = TreeLP()
    t0 = tree[0][0]
    cols = []
    for t, x, parent, p in tree:
        w = p * discount ** (t - t0)
        q = lp.col(0, 15, w * x[2])
        inv = lp.col(0, 30, w * 0.5)
        u = lp.col(0, math.inf, w * 10.0)
        rhs = 5.0 if t == 0 else -x[0]
        if parent < 0 and t > 0:
            rhs += x[1] * inv_in
        r = lp.row(rhs, rhs)
        lp.add(r, inv, 1.0)
        lp.add(r, q, -1.0)
        lp.add(r, u, -1.0)
        if parent >= 0:
            lp.add(r, cols[parent][1], -x[1])
        cols.append((q, inv, u))
    value, sol = lp.solve()
    return value, [[sol[j] for j in c] for c in cols]


def random_coef_de(lattice):
    """Deterministic equivalent of random_coef_model (minimisation); optimum and stage-0 decisions."""
    value, sol = random_coef_tree_lp(scenario_tree(lattice, 4))
    return value, sol[0]


def optimizer(problem, process, seed=7, threads=2, **kwargs):
    """DynamicOptimizer with a seed and a thread count (the tests' common settings); `process` is
    the lattice to train on, or a process, which the optimizer attaches (trained on lattice=... if
    given)."""
    return DynamicOptimizer(problem, process, seed=seed, num_threads=threads, **kwargs)


# ------------------------------------------------------------------------------------ hydro-thermal model

# The four-reservoir hydro-thermal system of the tutorial (docs/source/tutorials/hydro_from_data.ipynb)
# and of cases/brazil/case.py: MSPPy's formulation with MSPPy's data (cases/brazil/data), energies in
# MWm, costs per MWm. Its stage LPs are degenerate (alternative optima: thermal plants of equal cost),
# and under nested CVaR its cuts get slopes of several thousand next to storages of 1e5.
HYDRO_REGIONS = ["SE", "S", "NE", "N"]
HYDRO_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cases", "brazil", "data")
_HYDRO_DECK = {}


def _hydro_csv(name, **kwargs):
    import pandas as pd
    return pd.read_csv(os.path.join(HYDRO_DATA, name), encoding="utf-8-sig", **kwargs)


def hydro_history():
    """The inflow record of cases/brazil/data (hist_0..3.csv), shape (years, 12, 4) in the order
    SE, S, NE, N, with NaN where a value is missing (the year 1983 of S, NE and N); None when the
    data are missing."""
    if not all(os.path.exists(os.path.join(HYDRO_DATA, "hist_%d.csv" % k)) for k in range(4)):
        return None
    return np.stack([_hydro_csv("hist_%d.csv" % k, sep=";", index_col=0).to_numpy(dtype=float) for k in range(4)],
                    axis=-1)


def hydro_deck():
    """The deck of the hydro-thermal model from the MSPPy files (read once)."""
    if not _HYDRO_DECK:
        hydro = _hydro_csv("hydro.csv", index_col=0)
        exchange = _hydro_csv("exchange.csv", index_col=0).to_numpy(dtype=float)
        exchange_cost = _hydro_csv("exchange_cost.csv", index_col=0).to_numpy(dtype=float)
        deficit = _hydro_csv("deficit.csv", index_col=0)
        nodes = HYDRO_REGIONS + ["IM"]
        _HYDRO_DECK.update(
            vmax=[hydro.loc["StoredEnergy_%d" % i, "UB"] for i in range(4)],
            v0=[hydro.loc["StoredEnergy_%d" % i, "INITIAL"] for i in range(4)],
            inflow0=[hydro.loc["inflow_%d" % i, "INITIAL"] for i in range(4)],
            ghmax=[hydro.loc["hydro_%d" % i, "UB"] for i in range(4)],
            demand=_hydro_csv("demand.csv", index_col=0).to_numpy(dtype=float),
            deficit=list(zip(deficit["DEPTH"], deficit["OBJ"])),
            thermal=[_hydro_csv("thermal_%d.csv" % i, index_col=0)[["LB", "UB", "OBJ"]].to_numpy(dtype=float)
                     for i in range(4)],
            arcs=[(nodes[i], nodes[j], exchange[i, j], exchange_cost[i, j])
                  for i in range(5) for j in range(5) if exchange[i, j] > 0])
    return _HYDRO_DECK


def hydro_inflow():
    """The tutorial's periodic log-AR(1) inflow model fitted to cases/brazil/data (hist_0..3.csv;
    the pairs of months that touch the missing year are left out), stage 0 in January with MSPPy's
    initial inflow; None when the data are missing."""
    X = hydro_history()
    if X is None:
        return None
    return AutoregressiveModel.fit_periodic(X, ["inflow_" + r for r in HYDRO_REGIONS], period=12, kind="log",
                                            cross_lags=False, initial_season=0,
                                            initial_state=hydro_deck()["inflow0"])


def hydro_model(T):
    """The hydro-thermal model of the tutorial and of cases/brazil/case.py with T monthly stages
    (cost minimisation; stage 0 is January), with the undiscounted stage costs. The tutorial and
    the case pass MSPPy's monthly discount factor 0.9906 to the optimizer (``discount_factor``);
    the tests in test_robustness.py train the model undiscounted."""
    deck = hydro_deck()
    model = DecisionProblem("hydrothermal")
    model.maximize = False
    v_prev = None
    for t in range(T):
        v, gh, sp, gt, df = {}, {}, {}, {}, {}
        for i, r in enumerate(HYDRO_REGIONS):
            v[r] = model.add_variable(t, "v_" + r, ub=deck["vmax"][i])
            gh[r] = model.add_variable(t, "gh_" + r, ub=deck["ghmax"][i])
            sp[r] = model.add_variable(t, "sp_" + r, obj=0.001)
        for i, r in enumerate(HYDRO_REGIONS):
            gt[r] = [model.add_variable(t, "gt_%s_%d" % (r, k), lb=lb, ub=ub, obj=cost)
                     for k, (lb, ub, cost) in enumerate(deck["thermal"][i])]
        for i, r in enumerate(HYDRO_REGIONS):
            df[r] = [model.add_variable(t, "df_%s_%d" % (r, j + 1), ub=depth * deck["demand"][t % 12, i], obj=cost)
                     for j, (depth, cost) in enumerate(deck["deficit"])]
        flow = {(a, b): model.add_variable(t, "f_%s_%s" % (a, b), ub=cap, obj=cost) for a, b, cap, cost in deck["arcs"]}
        for i, r in enumerate(HYDRO_REGIONS):
            if t == 0:
                model.add_constraint(v[r] + gh[r] + sp[r] == rand("inflow_" + r) + deck["v0"][i], "water_" + r)
            else:
                model.add_constraint(v[r] + gh[r] + sp[r] - v_prev[r] == rand("inflow_" + r), "water_" + r)
        for i, r in enumerate(HYDRO_REGIONS):
            net_import = (sum(f for (a, b), f in flow.items() if b == r) -
                          sum(f for (a, b), f in flow.items() if a == r))
            model.add_constraint(gh[r] + sum(gt[r]) + sum(df[r]) + net_import == deck["demand"][t % 12, i], "load_" + r)
        model.add_constraint(sum(f for (a, b), f in flow.items() if b == "IM")
                             == sum(f for (a, b), f in flow.items() if a == "IM"), "transship_IM")
        v_prev = v
    return model
