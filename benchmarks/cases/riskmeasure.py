"""Newsvendor with a risk measure.

Two stages. Stage 0: buy b >= 0 newspapers at cost c = 0.2 per unit. Stage 1: sell s at price
p = 1, s free (lb = -inf, so that the lattice solution matches the analytic one even for negative
demand),
    s <= b                (constraint, b is the stage-0 resource)
    s <= D                (random upper bound of s)
maximize -c b + E[p s]. Undiscounted (discount factor 1, set explicitly).

Demand: D ~ N(mu = 10, sigma = 2.5), stagewise independent (IndependentProcess with
NormalDist(mean=10, std=2.5) and initial_state=[mu]). The lattice has 100 nodes at stage 1 and one
node at stage 0 (the demand mean). The stage-0 demand appears nowhere in the problem.

Analytic solutions (continuous normal demand): risk neutral b* = F^{-1}((p - c)/p) = 12.1041. Nested
CVaR, alpha = 0.1, lambda = 0.5, i.e. maximize (1 - lambda) E + lambda CVaR_alpha of the profit: for
b* above the alpha-quantile of D, (1 - lambda)(p (1 - F(b)) - c) - lambda c = 0, so
F(b*) = 1 - c/(p (1 - lambda)) = 0.6 and b* = 10.6334. On the lattice the optimum is a lattice
node: 12.134512 (bound 7.2988962) and 10.626420 (bound 5.3279341).

Risk measure of the "cvar" variant: risk_measure="nested_cvar", cvar_alpha=0.1, cvar_lambda=0.5.
"""
PRICE = 1.0
COST = 0.2
MU = 10.0
SIGMA = 2.5
T = 2
NODES = 100          # nodes at stage 1
ALPHA = 0.1
LAMBDA = 0.5


def build_problem(lib):
    problem = lib.DecisionProblem("Newsvendor")
    problem.maximize = True
    buy = problem.add_variable(0, "buy", lb=0)
    sell = problem.add_variable(1, "sell", lb=float("-inf"))
    problem.obj = PRICE * sell - COST * buy
    sell <= buy                    # constraint (variable on the right)
    sell <= lib.rand("demand")     # random upper bound
    return problem


def build_process(fs):
    return fs.IndependentProcess("demand", distribution=fs.NormalDist(mean=MU, std=SIGMA), initial_state=[MU])


def build_lattice(fs):
    return fs.Lattice.from_process(build_process(fs), num_stages=T, nodes_per_stage=NODES,
                                   placement_sample_size=100_000, transition_sample_size=100_000,
                                   seed=1, num_threads=2)


def variants():
    disc = {"discount_factor": 1.0}
    cvar_fast = dict(disc, risk_measure="nested_cvar", cvar_alpha=ALPHA, cvar_lambda=LAMBDA)
    return {
        "neutral": {"iterations": 50, "interval": 5, "fast": dict(disc)},
        "cvar": {"iterations": 100, "interval": 5, "fast": dict(cvar_fast)},
    }
