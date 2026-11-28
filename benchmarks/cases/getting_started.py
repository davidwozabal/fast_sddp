"""Inventory management.

T = 12 stages (0..11), purchase cost c = 0.9, sales price p = 1.1, holding cost h = 0.1, maximized,
undiscounted (discount factor 1, set explicitly). Stage 0: initial inventory I_0 >= 0 bought at
cost c. Stages t = 1..11: inventory I_t, purchases b_t, sales s_t (all >= 0, the default bounds),
    I_t = I_{t-1} + b_t - s_t,     s_t <= I_{t-1},     s_t <= D_t (random upper bound),
objective (one expression)
    -c I_0 + sum_{t=1}^{11} (p s_t - c b_t - h (I_{t-1} - s_t)).
An objective term is booked at the stage of its variable, so the holding cost of I_{t-1} counts at
stage t - 1 (h s_t at stage t). Stock left at stage 11 is worth nothing (and is not charged holding
cost), so b_11 = 0.

Demand: stagewise independent lognormal, ln D_t ~ N(3, 0.2^2) (IndependentProcess with
LognormalDist(log_mean=3, log_std=0.2) and initial_state = [E D] = [exp(3.02)]). The lattice has 100
nodes per stage at stages 1..11 and one node at stage 0 (the demand mean). The stage-0 demand
appears nowhere in the problem.
"""
import math

T = 12
P = 1.1             # sales price
C = 0.9             # purchase cost
H = 0.1             # holding cost
MU, SIGMA = 3.0, 0.2
NODES = 100         # nodes per stage


def build_problem(lib):
    model = lib.DecisionProblem("Inventory")
    model.maximize = True
    b, s, I = ([None] * T for _ in range(3))
    D_t = lib.rand("D")
    I[0] = model.add_variable(0, "I", lb=0)
    for t in range(1, T):
        I[t] = model.add_variable(t, "I", lb=0)
        b[t] = model.add_variable(t, "b", lb=0)
        s[t] = model.add_variable(t, "s", lb=0)
    model.obj = -C * I[0] + sum((P * s[t] - C * b[t] - H * (I[t - 1] - s[t])) for t in range(1, T))
    for t in range(1, T):
        I[t] == I[t - 1] + b[t] - s[t]      # expressions on the right: constraints
        s[t] <= I[t - 1]
        s[t] <= D_t                          # random upper bound
    return model


def build_process(fs):
    return fs.IndependentProcess("D", distribution=fs.LognormalDist(log_mean=MU, log_std=SIGMA),
                                 initial_state=[math.exp(MU + SIGMA ** 2 / 2)])


def build_lattice(fs):
    return fs.Lattice.from_process(build_process(fs), num_stages=T, nodes_per_stage=NODES,
                                   placement_sample_size=100_000, transition_sample_size=100_000,
                                   seed=1, num_threads=2)


def variants():
    disc = {"discount_factor": 1.0}
    return {
        "neutral": {"iterations": 200, "interval": 10, "fast": dict(disc)},
        # fast_sddp shares one cut pool per stage of a stagewise independent lattice (share_cuts,
        # default True). The same algorithm with one pool per node (100x the cuts), for the timing
        # comparison.
        "neutral_pernode": {"iterations": 200, "interval": 10, "fast": dict(disc, share_cuts=False)},
        # Nested CVaR with the parameters of the brazil50 template, to compare the risk measures on a
        # maximization problem (lower tail of profits).
        "cvar": {"iterations": 300, "interval": 10,
                 "fast": dict(disc, risk_measure="nested_cvar", cvar_alpha=0.1, cvar_lambda=0.25)},
    }
