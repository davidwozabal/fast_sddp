"""Quick start: a multistage inventory problem solved with fast_sddp.

Every month a retailer buys goods at price c, sells up to the random demand D at price p and
carries unsold goods to the next month at holding cost h per unit. The demand follows a geometric
random walk: its logarithm moves by a normal step every month, so a month of high demand tends to
be followed by another one. The retailer maximises the expected profit over T months.

Run from the repository root (after building the extension):

    PYTHONPATH=python python3 docs/source/examples/quickstart.py
"""
import logging

from fast_sddp import AutoregressiveModel, DecisionProblem, DynamicOptimizer, NormalDist, rand

logging.basicConfig(level=logging.WARNING)

# ---------------------------------------------------------------------------- data
T = 12          # stages (months), stage 0 is the initial purchase
p = 1.1         # selling price
c = 0.9         # purchase price
h = 0.1         # holding cost per unit carried to the next month

# ---------------------------------------------------------------------------- decision problem
model = DecisionProblem("inventory")   # maximises by default

I = [None] * T   # inventory at the end of month t (the state carried to month t + 1)
b = [None] * T   # purchases in month t
s = [None] * T   # sales in month t

I[0] = model.add_variable(0, "I", ub=100)
for t in range(1, T):
    I[t] = model.add_variable(t, "I", ub=100)
    b[t] = model.add_variable(t, "b")
    s[t] = model.add_variable(t, "s")

# Objective: initial purchase, then revenue minus purchases and holding costs of every month.
model.obj = -c * I[0] + sum(p * s[t] - c * b[t] - h * (I[t - 1] - s[t]) for t in range(1, T))

for t in range(1, T):
    I[t] == I[t - 1] + b[t] - s[t]     # inventory balance (links month t - 1 and month t)
    s[t] <= I[t - 1]                   # sell only what was in stock at the start of the month
    s[t] <= rand("D")                  # ... and at most the demand: a random upper bound

# ---------------------------------------------------------------------------- uncertainty
# Geometric random walk: ln D_t = ln D_{t-1} + e_t with steps e_t ~ N(-0.02, 0.2^2), from D_0 = 20.
# The step mean -0.2^2 / 2 keeps the expected demand at 20 in every month while the spread grows.
# The name "D" connects the process to rand("D").
demand = AutoregressiveModel(
    "D",
    initial_state=20.0,                        # D_0
    lag_coefficients=1.0,                      # weight of ln D_{t-1}: 1 = random walk
    error=NormalDist(mean=-0.02, std=0.2),     # distribution of the step e_t
    kind="log",                                # the recursion acts on ln D
)

# ---------------------------------------------------------------------------- optimisation
# Passing a process builds a scenario lattice with nodes_per_stage nodes per stage first. Training stops
# when a test on the run's test paths certifies, with a one-sided confidence bound of the policy's
# expected profit, that the policy is within gap_tolerance (1 %) of the bound. Test j has the level
# 1 - 0.05 / (j (j + 1)) (97.5 % for the first test), so that the run as a whole holds 95 %.
opt = DynamicOptimizer(model, demand, nodes_per_stage=50, seed=1, gap_tolerance=0.01)
status = opt.solve()
summary = opt.summary
print("status:", status)
print(summary[["optimistic_bound", "policy_value", "std_error", "test_value", "num_cuts"]].tail(3))

# ---------------------------------------------------------------------------- the policy
first = opt.policy.get_first_stage_solution()
print("initial purchase I(t=0): %.2f" % first.decisions["I"])
print("marginal value of stock carried into month 1: %.3f" % first.shadow_prices["I"])

# Out of sample: 1000 fresh paths of the demand process (not of the lattice).
sim = opt.policy.simulate(sample_size=1000, process=demand, seed=2)
print("simulated expected profit: %.2f (bound %.2f)" % (sim.total_objective.mean(), opt.optimistic_bound()))
print(sim.df.loc[0, ["state", "decisions"]].round(2).head(6))   # demand and decisions along path 0
