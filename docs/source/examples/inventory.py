"""The inventory case of the benchmarks of the paper.

A retailer buys a product at the cost C per unit and sells it at the price
P per unit, at most the random demand D_t of a stage and at most the stock
it holds at the start of the stage. Stock that it carries into a stage and
does not sell there costs the holding cost H per unit. The demand is
stagewise independent and lognormal.

The model, the demand process and the lattice are those of the benchmark
case benchmarks/cases/getting_started.py. The script trains the two
variants of the benchmarks, risk neutral and with the nested risk measure,
with their iteration counts and the seed 1. It evaluates both policies on
10,000 new paths of the demand process. Run it from the repository root:

    python3 docs/source/examples/inventory.py
"""
import math

import numpy as np

from fast_sddp import (
    DecisionProblem,
    DynamicOptimizer,
    IndependentProcess,
    Lattice,
    LognormalDist,
    rand,
)

# ---------------------------------------------------------------- data
T = 12                  # stages 0, ..., T - 1
P = 1.1                 # sales price
C = 0.9                 # purchase cost
H = 0.1                 # holding cost
MU, SIGMA = 3.0, 0.2    # mean and standard deviation of ln D_t
NODES = 100             # nodes per stage of the lattice

# ---------------------------------------------------------------- model
model = DecisionProblem("Inventory")
model.maximize = True
I = [None] * T          # I[t]: stock at the end of stage t
b = [None] * T          # b[t]: purchases in stage t
s = [None] * T          # s[t]: sales in stage t
I[0] = model.add_variable(0, "I")
for t in range(1, T):
    I[t] = model.add_variable(t, "I")
    b[t] = model.add_variable(t, "b")
    s[t] = model.add_variable(t, "s")
# Each term counts in the stage of its variable: -H I[t - 1] in stage t - 1.
model.obj = -C * I[0] + sum(
    P * s[t] - C * b[t] - H * (I[t - 1] - s[t]) for t in range(1, T)
)
for t in range(1, T):
    I[t] == I[t - 1] + b[t] - s[t]  # with an expression: a constraint
    s[t] <= I[t - 1]                # with a variable: a constraint
    s[t] <= rand("D")               # with a random value: the bound D_t

# ---------------------------------------------------------------- demand
# ln D_t ~ N(MU, SIGMA^2), independent for t = 1, ..., T - 1. The stage-0
# value is the mean exp(MU + SIGMA^2 / 2), which the model does not use.
demand = IndependentProcess(
    "D",
    distribution=LognormalDist(log_mean=MU, log_std=SIGMA),
    initial_state=[math.exp(MU + SIGMA ** 2 / 2)],
)
lattice = Lattice.from_process(
    demand,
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
    model, lattice, seed=1, min_iterations=200, max_iterations=200
)
cvar = DynamicOptimizer(
    model,
    lattice,
    seed=1,
    min_iterations=300,
    max_iterations=300,
    risk_measure="nested_cvar",
    cvar_alpha=0.1,
    cvar_lambda=0.25,
)
for name, opt in [("risk neutral", neutral), ("nested CVaR", cvar)]:
    status = opt.solve()
    first = opt.policy.get_first_stage_solution().decisions
    # 10,000 new paths of the demand process, not of the lattice
    sim = opt.policy.simulate(10_000, process=demand, seed=2)
    profit = sim.total_objective
    print(name)
    print("  status:", status)
    print("  iterations:", len(opt.summary))
    print("  optimistic bound: %.4f" % opt.optimistic_bound())
    print("  initial stock I_0: %.4f" % first["I"])
    print("  mean profit: %.4f (standard error %.4f)"
          % (profit.mean(), profit.std(ddof=1) / math.sqrt(profit.size)))
    print("  mean of the lowest 10 %% of the profits: %.4f"
          % np.sort(profit)[: profit.size // 10].mean())
