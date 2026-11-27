"""The aggregate planning case of the benchmarks of the paper.

A firm chooses a production capacity at stage 0, at the cost C_K per unit
of capacity, and an initial stock of at most the capacity, produced at the
cost C_P per unit. In every later stage it produces at most the capacity,
at the cost C_P per unit, and sells at the price P per unit, at most the
random demand D_t and at most the stock left after the sales. The demand
follows a geometric random walk without drift.

The model, the demand process and the lattice are those of the benchmark
case benchmarks/cases/aggregate.py. The script trains the two variants of
the benchmarks, risk neutral and with the nested risk measure, with their
iteration counts and the seed 1. It evaluates both policies on 10,000 new
paths of the demand process. Run it from the repository root:

    python3 docs/source/examples/aggregate_planning.py
"""
import math

import numpy as np

from fast_sddp import (
    AutoregressiveModel,
    DecisionProblem,
    DynamicOptimizer,
    Lattice,
    LognormalDist,
    rand,
)

# ---------------------------------------------------------------- data
T = 12          # stages 0, ..., T - 1 (months)
C_K = 15.0      # capacity cost
C_P = 3.0       # production cost
P = 5.0         # sales price
SIGMA = 0.2     # standard deviation of the logarithm of the growth factor
D0 = 5.0        # demand at stage 0
NODES = 100     # nodes per stage of the lattice

# ---------------------------------------------------------------- model
model = DecisionProblem("AggregatePlanning")
model.maximize = True
cap = model.add_variable(0, "C", obj=-C_K)      # capacity
stock = model.add_variable(0, "I", obj=-C_P)    # initial stock I_0
stock <= cap            # with a variable: a constraint, I_0 <= C
for t in range(1, T):
    inv = model.add_variable(t, "I")            # stock I_t after the sales
    x = model.add_variable(t, "x", obj=-C_P)    # production
    s = model.add_variable(t, "s", obj=P)       # sales
    inv == stock - s + x    # inventory balance
    stock = inv             # the stock carried to stage t + 1
    s <= rand("D")          # with a random value: the bound D_t
    s <= stock              # s_t <= I_t, the stock after the sales
    x <= cap                # the stage-0 capacity, carried to stage t

# ---------------------------------------------------------------- demand
# D_t = D_{t-1} e_t with ln e_t ~ N(-SIGMA^2 / 2, SIGMA^2) independent, so
# that E e_t = 1. With kind="geometric" the error is the factor e_t.
demand = AutoregressiveModel(
    "D",
    initial_state=D0,
    lag_coefficients=1.0,
    error=LognormalDist(log_mean=-SIGMA ** 2 / 2.0, log_std=SIGMA),
    kind="geometric",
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
    model, lattice, seed=1, min_iterations=500, max_iterations=500
)
cvar = DynamicOptimizer(
    model,
    lattice,
    seed=1,
    min_iterations=800,
    max_iterations=800,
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
    print("  capacity C: %.4f, initial stock I_0: %.4f"
          % (first["C"], first["I"]))
    print("  mean profit: %.4f (standard error %.4f)"
          % (profit.mean(), profit.std(ddof=1) / math.sqrt(profit.size)))
    print("  mean of the lowest 10 %% of the profits: %.4f"
          % np.sort(profit)[: profit.size // 10].mean())
