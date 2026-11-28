"""Aggregate planning with capacity investment.

T = 12 monthly stages (0..11), capacity cost c_k = 15, production cost c_p = 3, sales price p = 5,
maximized, undiscounted (discount factor 1, set explicitly).
Stage 0: capacity C >= 0 (reward -c_k C) and initial stock I_0 >= 0 produced at cost c_p, with
I_0 <= C. Stages t = 1..11: inventory I_t, production x_t (cost c_p), sales s_t (price p), all >= 0,
    I_t = I_{t-1} - s_t + x_t,    s_t <= D_t (random bound),    s_t <= I_t,    x_t <= C.
C is a stage-0 variable used in the constraints of every later stage (carried through the stages as
a resource). Stock left after stage 11 is worth nothing.

Note on s_t <= I_t: the sales are bounded by the stock after the sales of the same stage
(2 s_t <= I_{t-1} + x_t), not by the opening stock I_{t-1}.

Demand: driftless geometric random walk D_t = D_{t-1} e_t, e_t lognormal with log-mean -sigma^2/2
and log-sd sigma = 0.2 (E e_t = 1), D_0 = 5 (deterministic first stage): kind="geometric" with
LognormalDist (log-space parameters, checked by sampling: the one-step log-ratio has mean -0.02 and
sd 0.2). The lattice has 100 nodes per stage (stage 0: one node).
"""
T = 12              # stages (months)
C_K = 15.0          # capacity cost
C_P = 3.0           # production cost
P = 5.0             # sales price
SIGMA = 0.2         # log-sd of the demand growth factor
D0 = 5.0            # initial demand
NODES = 100         # nodes per stage


def build_problem(lib):
    model = lib.DecisionProblem("AggregatePlanning")
    model.maximize = True
    cap = model.add_variable(0, "C", lb=0, obj=-C_K)
    stock = model.add_variable(0, "I", lb=0, obj=-C_P)
    stock <= cap                                   # variable on the right: a constraint
    for t in range(1, T):
        inv = model.add_variable(t, "I", lb=0)
        x = model.add_variable(t, "x", lb=0, obj=-C_P)
        s = model.add_variable(t, "s", lb=0, obj=P)
        inv == stock - s + x                       # inventory balance
        stock = inv
        s <= lib.rand("D")                         # random upper bound of the sales
        s <= stock                                 # s_t <= I_t (see module doc)
        x <= cap                                   # production capacity (stage-0 resource)
    return model


def build_process(fs):
    return fs.AutoregressiveModel("D", initial_state=D0, lag_coefficients=1.0,
                                  error=fs.LognormalDist(log_mean=-SIGMA ** 2 / 2.0, log_std=SIGMA), kind="geometric")


def build_lattice(fs):
    return fs.Lattice.from_process(build_process(fs), num_stages=T, nodes_per_stage=NODES,
                                   placement_sample_size=100_000, transition_sample_size=100_000,
                                   seed=1, num_threads=2)


def variants():
    disc = {"discount_factor": 1.0}
    return {
        "neutral": {"iterations": 500, "interval": 10, "fast": dict(disc)},
        # Nested CVaR with the parameters of the brazil50 template, to compare the risk measures on a
        # maximization problem (lower tail of profits).
        "cvar": {"iterations": 800, "interval": 10,
                 "fast": dict(disc, risk_measure="nested_cvar", cvar_alpha=0.1, cvar_lambda=0.25)},
    }
