"""The battery case of the benchmarks of the paper.

A battery trades on a power market in twelve stages of five minutes, one
hour in all. In every stage it can buy energy at the price of the stage
and charge it, losing the share Q, and it can release stored energy and
sell it at the same price. Charging and releasing are limited by the
power capacity C, the storage by the storage capacity K. The price follows
a linear autoregressive process.

The model, the price process and the lattice are those of the benchmark
case benchmarks/cases/battery.py. The script trains the two variants of
the benchmarks, risk neutral and with the nested risk measure, with their
iteration counts and the seed 1. It evaluates both policies on 10,000 new
paths of the price process. Run it from the repository root:

    python3 docs/source/examples/battery.py
"""
import math

import numpy as np

from fast_sddp import (
    AutoregressiveModel,
    DecisionProblem,
    DynamicOptimizer,
    Lattice,
    NormalDist,
    rand,
)

# ---------------------------------------------------------------- data
T = 12          # stages 0, ..., T - 1 (five minutes each)
Q = 0.1         # share of the charged energy that is lost
K = 100.0       # storage capacity
C = 25.0        # power capacity: the most energy charged or released
S0 = 25.0       # storage before stage 0
# price P_t = PHI P_{t-1} + eps_t with eps_t ~ N(MU, SIGMA^2), P_0 = P0
MU, SIGMA, PHI, P0 = 2.0, 2.0, 0.9, 20.0
NODES = 100     # nodes per stage of the lattice

# ---------------------------------------------------------------- model
model = DecisionProblem("BatteryStorage")
model.maximize = True
previous = S0
for t in range(T):
    s = model.add_variable(t, "storage", lb=0.0, ub=K)
    c = model.add_variable(t, "charge", lb=0.0, ub=C)
    r = model.add_variable(t, "release", lb=0.0, ub=C)
    s == previous + (1.0 - Q) * c - r   # storage balance (a constraint)
    previous = s
    model.obj += rand("price") * (r - c)    # sales minus purchases

# ---------------------------------------------------------------- price
price = AutoregressiveModel(
    "price",
    initial_state=P0,
    lag_coefficients=PHI,
    error=NormalDist(mean=MU, std=SIGMA),
)
lattice = Lattice.from_process(
    price,
    num_stages=T,
    nodes_per_stage=NODES,
    placement_sample_size=100_000,
    transition_sample_size=100_000,
    seed=1,
)

# ---------------------------------------------------------------- training
# The two variants of the benchmarks, with the seed 1. With min_iterations
# equal to max_iterations, each runs exactly this many iterations.
neutral = DynamicOptimizer(
    model, lattice, seed=1, min_iterations=300, max_iterations=300
)
cvar = DynamicOptimizer(
    model,
    lattice,
    seed=1,
    min_iterations=1000,
    max_iterations=1000,
    risk_measure="nested_cvar",
    cvar_alpha=0.1,
    cvar_lambda=0.25,
)
for name, opt in [("risk neutral", neutral), ("nested CVaR", cvar)]:
    status = opt.solve()
    first = opt.policy.get_first_stage_solution().decisions
    # 10,000 new paths of the price process, not of the lattice
    sim = opt.policy.simulate(10_000, process=price, seed=2)
    profit = sim.total_objective
    print(name)
    print("  status:", status)
    print("  iterations:", len(opt.summary))
    print("  optimistic bound: %.4f" % opt.optimistic_bound())
    print("  stage 0: charge %.4f, release %.4f, storage %.4f"
          % (first["charge"], first["release"], first["storage"]))
    print("  mean profit: %.4f (standard error %.4f)"
          % (profit.mean(), profit.std(ddof=1) / math.sqrt(profit.size)))
    print("  mean of the lowest 10 %% of the profits: %.4f"
          % np.sort(profit)[: profit.size // 10].mean())
