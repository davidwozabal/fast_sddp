"""Exports a benchmark case (fast_sddp model + lattice + evaluation paths) per node, for SDDP.jl,
MSPPy and StOpt. Every random coefficient is evaluated at every node of its stage with fast_sddp's
own evaluator, so the other libraries receive plain numbers per node.
Usage: $FAST_PYTHON sddpjl/export.py <case>   (after harness/prepare.py <case>)
Writes BENCH_DATA/<case>.sddpjl.json and <case>.variants.json (the case's variants, as variants.py)."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness"))
from common import data_base, import_fast_sddp, load_case
fast_sddp = import_fast_sddp()
from fast_sddp.model import RandomVariable, _eval
from fast_sddp.lattice import _span

name = sys.argv[1]
case = load_case(name)
base = data_base(name)
lat = fast_sddp.Lattice.load(base + ".fsl")
prob = case.build_problem(fast_sddp)
d = prob.to_dict()
T = lat.num_stages
K = list(lat.nodes_per_stage)
nodes = [lat.get_nodes(t) for t in range(T)]


def coef(c, stage):
    """A number (None for an infinite bound handled by the caller) or {"node": [...]} per node."""
    if isinstance(c, (int, float, str)):
        v = float(c)
        return v
    rv = RandomVariable._from_data(c)
    vals = [float(_eval(rv, nd)) for nd in nodes[stage]]
    if all(v == vals[0] for v in vals):
        return vals[0]
    return {"node": vals}


def jnum(v):
    if isinstance(v, dict):
        return v
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


var_index = {}
vars_out = []
for k, v in enumerate(d["variables"]):
    key = (v["stage"], v["name"])
    if key in var_index:
        raise SystemExit("duplicate variable %s" % (key,))
    var_index[key] = k
    s = v["stage"]
    vars_out.append({"stage": s, "name": v["name"], "lb": jnum(coef(v["lb"], s)), "ub": jnum(coef(v["ub"], s)),
                     "obj": jnum(coef(v["obj"], s))})
cons_out = []
resources = set()
for c in d["constraints"]:
    s = c["stage"]
    terms = []
    for tm in c["terms"]:
        k = var_index[(tm["stage"], tm["name"])]
        if tm["stage"] < s:
            resources.add(k)
        terms.append([k, jnum(coef(tm["coef"], s))])
    cons_out.append({"stage": s, "sense": c["sense"], "terms": terms, "rhs": jnum(coef(c["rhs"], s))})
# Resources share SDDP.jl state slots when their lifetimes do not overlap: resource r lives from
# its own stage s_r (it is the slot's outgoing value there) to its last use u_r (read as the
# slot's incoming value), so slot q holds it over [s_r, u_r). Greedy interval colouring.
last_use = {}
for c in cons_out:
    for k, _ in c["terms"]:
        if k in resources and vars_out[k]["stage"] < c["stage"]:
            last_use[k] = max(last_use.get(k, -1), c["stage"])
slot_end = []                                    # per slot: stage from which it is free
slot_of = {}
for k in sorted(resources, key=lambda k: (vars_out[k]["stage"], last_use[k], k)):
    s_r = vars_out[k]["stage"]
    for q, end in enumerate(slot_end):
        if end <= s_r:
            slot_of[k] = q
            slot_end[q] = last_use[k]
            break
    else:
        slot_of[k] = len(slot_end)
        slot_end.append(last_use[k])
for k in resources:
    vars_out[k]["slot"] = slot_of[k]
    vars_out[k]["last_use"] = last_use[k]
oc = d["objective_constant"]
if not isinstance(oc, (int, float, str)):
    raise SystemExit("random objective constant not supported")

trans = []
for t in range(T - 1):
    csr = lat._fwd(t)
    I, J, P = [], [], []
    for i in range(K[t]):
        b, e = _span(csr, i)
        for jj, pp in zip(csr[1][b:e], csr[2][b:e]):
            I.append(i); J.append(int(jj)); P.append(float(pp))
    trans.append({"i": I, "j": J, "p": P})
root_probs = [float(p) for p in lat._probs(0)]

# Bound on the cost-to-go for SDDP.jl: per stage the best objective contribution over nodes from the
# variable bounds (user sense), then the extreme partial sum over the remaining stages and 0.
maximize = bool(d["maximize"])
best = []
for t in range(T):
    vt = [v for v in vars_out if v["stage"] == t]
    vals = []
    for i in range(K[t]):
        tot = 0.0
        for v in vt:
            def at(x):
                if isinstance(x, dict):
                    return x["node"][i]
                return float(x) if not isinstance(x, str) else (math.inf if x == "inf" else -math.inf)
            c, lb, ub = at(v["obj"]), at(v["lb"]), at(v["ub"])
            if c == 0.0:
                continue
            cand = [c * lb, c * ub]
            tot += max(cand) if maximize else min(cand)
        vals.append(tot)
    best.append(max(vals) if maximize else min(vals))
bound = 0.0
acc = 0.0
for t in range(T - 1, 0, -1):
    acc += best[t]
    bound = max(bound, acc) if maximize else min(bound, acc)
if not math.isfinite(bound):
    bound = getattr(case, "SDDPJL_BOUND", None)
    if bound is None:
        raise SystemExit("no finite cost-to-go bound: set SDDPJL_BOUND in the case module")

# Evaluation paths as node indices (the paths are node values of the lattice).
paths = np.load(base + "_paths.npy")
lookup = [{tuple(nd.values): i for i, nd in enumerate(nodes[t])} for t in range(T)]
idx = []
for p in paths:
    row = []
    for t in range(T):
        key = tuple(float(x) for x in p[t])
        if key not in lookup[t]:
            raise SystemExit("path value not a node at stage %d" % t)
        row.append(lookup[t][key])
    idx.append(row)

out = {"case": name, "maximize": maximize, "T": T, "K": K, "root_probs": root_probs, "trans": trans,
       "vars": vars_out, "cons": cons_out, "resources": sorted(resources), "num_slots": len(slot_end), "obj_const": float(oc),
       "bound": bound, "paths": idx}
with open(base + ".sddpjl.json", "w") as f:
    json.dump(out, f)
with open(base + ".variants.json", "w") as f:
    json.dump(case.variants(), f)
print(name, "T", T, "nodes", sum(K), "vars", len(vars_out), "cons", len(cons_out), "resources", len(resources), "slots", len(slot_end),
      "bound", bound)
