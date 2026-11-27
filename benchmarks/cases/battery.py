"""Battery storage arbitrage.

12 five-minute stages (one hour), one battery with storage capacity K=100, power capacity C=25 for
both charging and releasing, 10 % charging loss (s_t = s_{t-1} + 0.9 c_t - r_t), storage 25 before
stage 0 (s_t is the level after the trades of stage t, t = 0, ..., 11), reward
sum_t price_t (r_t - c_t), maximised. Nothing is valued at the end of the horizon.

Price: univariate linear AR(1) p_t = 0.9 p_{t-1} + e_t, e_t ~ N(2, 2^2) (mean 2, standard
deviation 2), p_0 = 20 (deterministic first stage). The lattice has 100 nodes per stage (stage 0:
one node).
"""
T = 12          # stages (5-minute intervals of one hour)
Q = 0.1         # power loss when charging
K = 100.0       # storage capacity
C = 25.0        # power capacity (charge and release)
S0 = 25.0       # initial storage
MU, SIGMA, PHI, P0 = 2.0, 2.0, 0.9, 20.0    # AR(1) price: p' = PHI p + N(MU, SIGMA^2), p_0 = P0
NODES = 100     # nodes per stage


def build_problem(lib):
    model = lib.DecisionProblem("BatteryStorage")
    model.maximize = True
    previous = S0
    for t in range(T):
        s = model.add_variable(t, "storage", lb=0.0, ub=K)
        c = model.add_variable(t, "charge", lb=0.0, ub=C)
        r = model.add_variable(t, "release", lb=0.0, ub=C)
        s == previous + (1.0 - Q) * c - r          # registers the balance constraint
        previous = s
        model.obj += lib.rand("price") * (r - c)
    return model


def build_process(fs):
    return fs.AutoregressiveModel("price", initial_state=P0, lag_coefficients=PHI,
                                  error=fs.NormalDist(mean=MU, std=SIGMA))


def build_lattice(fs):
    return fs.Lattice.from_process(build_process(fs), num_stages=T, nodes_per_stage=NODES,
                                   placement_sample_size=100_000, transition_sample_size=100_000,
                                   seed=1, num_threads=2)


def variants():
    return {
        "neutral": {"iterations": 300, "interval": 10, "fast": {}},
        # Nested CVaR with the parameters of the brazil50 template, to compare the risk measures on a
        # maximisation problem (lower tail of rewards).
        "cvar": {"iterations": 1000, "interval": 10,
                 "fast": {"risk_measure": "nested_cvar", "cvar_alpha": 0.1, "cvar_lambda": 0.25}},
    }
