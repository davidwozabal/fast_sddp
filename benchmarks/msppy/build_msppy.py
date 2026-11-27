"""Generic builder: per-node export (BENCH_DATA/<case>.sddpjl.json, written by sddpjl/export.py) -> MSPPy
Markov-chain MSLP.

Design (mirrors sddpjl/run_sddp.jl):
* One MSPPy stage per lattice stage. MSPPy needs a single Markov state in stage 0; with several
  root nodes a dummy stage 0 with one state and no decisions is prepended and
  the root probabilities become its transition row (the bound is then the probability-weighted
  value over the roots, as in fast_sddp).
* Markov state of (stage, node) = vector of all node-dependent numbers of that stage (objective
  coefficients, constraint coefficients, right-hand sides, node-dependent variable bounds);
  MSPPy writes them into the per-Markov-state model copies via `uncertainty_dependent`.
  MSPPy has no Markov-dependent bounds, so a node-dependent bound becomes a constraint
  `y >= lb(node)` / `y <= ub(node)` with a Markov-dependent right-hand side.
* State variables = the export's slots (num_slots of them at every stage): slot q's outgoing value
  is the variable that creates it at that stage (with its bounds/objective), `out == in` while it
  is passed through, and out fixed at 0 (bounds) when it is inactive. Incoming copies (MSPPy's
  "local copies") are free so the link-constraint duals are the full cut gradients.
* Risk: nested CVaR via MSPPy's set_AVaR(l=cvar_lambda, a=cvar_alpha, method='direct'), i.e. the
  cut at a parent node is (1-l) E + l CVaR_a over the joint conditional distribution of the
  children (same convention as fast_sddp's (1-lambda) E + lambda CVaR with tail prob alpha).
"""
import json
import math
import os
import sys

import gurobipy
import numpy

import compat  # noqa: F401  (gurobipy 12+ addConstr signature)
from msppy.msp import MSLP

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness"))
from common import data_base  # noqa: E402  (stdlib only)

INF = gurobipy.GRB.INFINITY


def load(case):
    base = data_base(case)
    with open(base + ".sddpjl.json") as f:
        data = json.load(f)
    with open(base + ".variants.json") as f:
        variants = json.load(f)
    return data, variants


def _num(c):
    if isinstance(c, str):
        return INF if c == "inf" else -INF
    return float(c)


class _MarkovVector:
    """Collects the node-dependent numbers of one stage: index into the Markov-state vector."""

    def __init__(self, K):
        self.K = K
        self.cols = []

    def add(self, values):
        vals = [float(v) for v in values]
        if len(vals) != self.K or not all(math.isfinite(v) for v in vals):
            raise ValueError("node values must be finite and one per node")
        self.cols.append(vals)
        return len(self.cols) - 1

    def matrix(self):
        if not self.cols:
            return [[0.0] for _ in range(self.K)]           # dimension >= 1 for MSPPy's checks
        return numpy.array(self.cols, dtype=float).T.tolist()


def build(data, vopts, threads=1, gurobi_params=None, cvar_fix=False, tie_count=False):
    """Returns (msp, info). info holds the variable map for reading solutions."""
    T = int(data["T"])
    K = [int(k) for k in data["K"]]
    NSLOT = int(data["num_slots"])
    maximize = bool(data["maximize"])
    fast = vopts.get("fast", {})
    gamma = float(fast.get("discount_factor", 1.0))
    root_probs = [float(p) for p in data["root_probs"]]
    off = 1 if K[0] > 1 else 0                     # dummy stage for several roots
    if off and gamma != 1.0:
        raise NotImplementedError("dummy root stage with discounting would shift the discount exponent")
    TT = T + off
    params = {"Threads": 1}
    params.update(gurobi_params or {})
    msp = MSLP(T=TT, bound=float(data["bound"]), sense=-1 if maximize else 1, discount=gamma,
               outputFlag=0, **params)

    vars_ = data["vars"]
    nv = len(vars_)
    stage_vars = [[] for _ in range(T)]
    for k, v in enumerate(vars_):
        stage_vars[int(v["stage"])].append(k)
    stage_cons = [[] for _ in range(T)]
    for kc, c in enumerate(data["cons"]):
        stage_cons[int(c["stage"])].append(kc)
    slot = [-1] * nv
    last_use = [-1] * nv
    for k, v in enumerate(vars_):
        if "slot" in v:
            slot[k] = int(v["slot"])
            last_use[k] = int(v["last_use"])
    # status[s][q]: 0 inactive (out fixed at 0), -1 pass-through, k+1 created by variable k
    status = [[0] * NSLOT for _ in range(T)]
    for k in range(nv):
        if slot[k] < 0:
            continue
        s0 = int(vars_[k]["stage"])
        status[s0][slot[k]] = k + 1
        for s in range(s0 + 1, last_use[k]):
            status[s][slot[k]] = -1

    Markov_states = []
    transition = []
    if off:
        Markov_states.append([[0.0]])
        transition.append([[1.0]])
        transition.append([root_probs])
    else:
        transition.append([[1.0]])
    for s in range(T - 1):
        M = numpy.zeros((K[s], K[s + 1]))
        tr = data["trans"][s]
        for i, j, p in zip(tr["i"], tr["j"], tr["p"]):
            M[i, j] += p
        transition.append(M.tolist())

    stage_var_handles = []          # per original stage: {export var index: gurobi var} (template)
    rand_obj = []                   # per MSPPy stage: [(var name, Markov index)] for the CVaR fix
    if off:                          # dummy stage: all slots out = 0
        m = msp.models[0]
        for q in range(NSLOT):
            out, inc = m.addStateVar(lb=0.0, ub=0.0, name="x%d" % q)
            inc.lb, inc.ub = -INF, INF
        m.update()
        rand_obj.append([])
    for s in range(T):
        t = s + off
        m = msp.models[t]
        mv = _MarkovVector(K[s])
        xo, xi = [None] * NSLOT, [None] * NSLOT
        y = {}
        robj = []
        for q in range(NSLOT):
            out, inc = m.addStateVar(lb=-INF, ub=INF, name="x%d" % q)
            inc.lb, inc.ub = -INF, INF                 # free incoming copy: full duals on the link rows
            xo[q], xi[q] = out, inc
            st = status[s][q]
            if st == 0:
                out.lb, out.ub = 0.0, 0.0
            elif st == -1:
                m.addConstr(out - inc == 0, name="pass%d" % q)
        m.update()
        bound_rows = []
        for k in stage_vars[s]:
            v = vars_[k]
            if slot[k] >= 0:
                yk = xo[slot[k]]
            else:
                yk = m.addVar(lb=-INF, ub=INF, name="v%d" % k)
            y[k] = yk
            lb, ub, obj = v["lb"], v["ub"], v["obj"]
            yk.lb = -INF if isinstance(lb, dict) else _num(lb)
            yk.ub = INF if isinstance(ub, dict) else _num(ub)
            if isinstance(lb, dict):
                bound_rows.append((yk, ">", mv.add(lb["node"]), k))
            if isinstance(ub, dict):
                bound_rows.append((yk, "<", mv.add(ub["node"]), k))
            if isinstance(obj, dict):
                d = mv.add(obj["node"])
                yk.obj = obj["node"][0]
                m.uncertainty_obj_dependent[yk] = d
                m.Markovian_dim_index.append(d)
                robj.append((yk.varName, d))
            else:
                yk.obj = _num(obj)
        m.update()
        for yk, sense, d, k in bound_rows:
            val = mv.cols[d][0]
            if sense == ">":
                m.addConstr(yk >= val, name="lb%d" % k, uncertainty_dependent={"rhs": d})
            else:
                m.addConstr(yk <= val, name="ub%d" % k, uncertainty_dependent={"rhs": d})

        def ref(k):
            return y[k] if int(vars_[k]["stage"]) == s else xi[slot[k]]

        for kc in stage_cons[s]:
            c = data["cons"][kc]
            coef = {}                                   # aggregate duplicate references
            for kv, a in c["terms"]:
                g = ref(int(kv))
                key = id(g)                             # gurobipy caches Var objects
                if isinstance(a, dict):
                    a = numpy.array(a["node"], dtype=float)
                else:
                    a = float(a)
                if key in coef:
                    coef[key] = (g, coef[key][1] + a)
                else:
                    coef[key] = (g, a)
            dep = {}
            expr = gurobipy.LinExpr()
            for g, a in coef.values():
                if isinstance(a, numpy.ndarray):
                    if numpy.all(a == a[0]):
                        a = float(a[0])
                    else:
                        d = mv.add(a.tolist())
                        dep[g] = d
                        a = float(a[0])
                expr.add(g, a)
            rhs = c["rhs"]
            if isinstance(rhs, dict):
                dep["rhs"] = mv.add(rhs["node"])
                r = float(rhs["node"][0])
            else:
                r = _num(rhs)
            if c["sense"] == "<=":
                cons = expr <= r
            elif c["sense"] == ">=":
                cons = expr >= r
            else:
                cons = expr == r
            m.addConstr(cons, name="c%d" % kc, uncertainty_dependent=dep if dep else None)
        if s == 0 and float(data.get("obj_const", 0.0)) != 0.0:
            m.setAttr("ObjCon", float(data["obj_const"]))
        m.update()
        Markov_states.append(mv.matrix())
        stage_var_handles.append({k: y[k].varName for k in stage_vars[s]})
        rand_obj.append(robj)

    msp.add_MC_uncertainty(Markov_states=Markov_states, transition_matrix=transition)

    risk = None
    if str(fast.get("risk_measure", "")).lower() == "nested_cvar":
        lam = float(fast["cvar_lambda"])
        alpha = float(fast["cvar_alpha"])
        lvec = [lam] * (TT - 1)
        if off:
            lvec[0] = 0.0          # roots: probability-weighted (fast_sddp's bound over the roots)
        msp.set_AVaR(l=lvec, a=[alpha] * (TT - 1), method="direct")
        risk = {"l": lvec, "a": alpha, "cvar_fix": bool(cvar_fix)}
        if cvar_fix:                 # see measure_fix.py (ties at the VaR -> invalid cut weights)
            import functools
            import measure_fix
            for t in range(1, TT):
                m = msp.models[t]
                m.measure = functools.partial(measure_fix.Expectation_AVaR, **m.measure.keywords)
        elif tie_count:              # check runs: MSPPy's own cuts, count calls the fix would change
            import functools
            import multiprocessing
            import measure_fix
            from msppy.utils.measure import Expectation_AVaR as orig
            counter = multiprocessing.Array("l", [0, 0])
            risk["tie_counter"] = counter
            wrapped = measure_fix.make_counting(orig, counter)
            for t in range(1, TT):
                m = msp.models[t]
                m.measure = functools.partial(wrapped, **m.measure.keywords)
        # MSPPy bug workaround: set_AVaR(direct) adds `stage_cost == objective - discount*alpha`
        # to the template models before they are copied per Markov state, with the template's
        # objective coefficients; Markov-dependent objective coefficients only update the Obj
        # attribute, so the reported stage costs (forward pv, Evaluation) would use node 0's
        # prices. Register the same Markov dependence on the stage_cost row's coefficients.
        for t in range(TT):
            if not rand_obj[t]:
                continue
            m = msp.models[t]
            row = m._model.getConstrs()[-1]
            assert m._model.getCoeff(row, m.getVarByName("stage_cost")) == -1.0
            row.ConstrName = "stage_cost_def"           # named: MSPPy copies rows by name
            for name, d in rand_obj[t]:
                m.uncertainty_coef_dependent[(row, m.getVarByName(name))] = d
            m._model.update()
    info = {"off": off, "TT": TT, "T": T, "K": K, "NSLOT": NSLOT, "stage_vars": stage_var_handles,
            "names": [v["name"] for v in vars_], "root_probs": root_probs, "risk": risk,
            "gamma": gamma, "maximize": maximize}
    return msp, info
