"""Spot-based gas storage valuation.

Two-factor Schwartz-Smith spot price (hidden AR(1) factors s0 (mean reverting) and s1 (random walk
with drift), price = exp(s0 + s1) from stage 1 on, 27 at stage 0), 12 monthly stages (30 days each), a lattice on the exposed
hidden states (distance weights 1, 1, 0, fourth-power distance) with 100 nodes per stage, and a
storage that buys at (1 + spread/2) * price and sells at (1 - spread/2) * price, maximizing the
expected (undiscounted) trading profit.
"""
from math import exp, sqrt

NUM_STAGES = 12
DAYS_PER_STAGE = 30
NODES_PER_STAGE = 100
DISTANCE_MEASURE = "fourth"

# Decision model parameters
INITIAL_STORAGE = 0.0
MAX_STORAGE = 1.0
MAX_INJECT = 0.3
MAX_WITHDRAW = 0.3
LOSS = 0.01
PRICE_SPREAD = 0.02


def process_parameters(days_per_stage=DAYS_PER_STAGE):
    """Schwartz-Smith parameters."""
    beta = 0.117441 * days_per_stage
    mu = [0., 0.000124 * days_per_stage]
    sigma_y = sqrt(0.032343 * 0.032343 * days_per_stage)
    sigma_z = sqrt(0.003316 * 0.003316 * days_per_stage)
    cov = [[(1 - exp(-2 * beta)) * sigma_y * sigma_y / (2 * beta), 0.], [0., sigma_z * sigma_z]]
    return beta, mu, cov


def build_process(fs):
    """The state-space model of the price: hidden states exposed (names s0, s1, price)."""
    beta, mu, cov = process_parameters()
    ar_model = fs.AutoregressiveModel(["s0", "s1"], initial_state=[0.0152, 3.3094],
                                      lag_coefficients=[[exp(-beta), 0], [0, 1]], error=fs.NormalDist(mean=mu, cov=cov))
    return fs.StateSpaceModel(["price"], hidden=ar_model, initial_output=[27.], output_matrix=[[1, 1]],
                              kind="geometric", expose_hidden=True)


def build_problem(lib):
    model = lib.DecisionProblem()
    model.maximize = True
    rand = lib.rand
    initial_storage = INITIAL_STORAGE
    for t in range(NUM_STAGES):
        inject = model.add_variable(t, "inject", lb=0.0, ub=MAX_INJECT)
        withdraw = model.add_variable(t, "withdraw", lb=0.0, ub=MAX_WITHDRAW)
        storage = model.add_variable(t, "storage", lb=0.0, ub=MAX_STORAGE)
        model.add_constraint(storage == initial_storage + (1 - LOSS) * inject - (1 + LOSS) * withdraw, "balance")
        initial_storage = storage
        model.obj += (1. - PRICE_SPREAD / 2.) * rand("price") * withdraw \
            - (1. + PRICE_SPREAD / 2.) * rand("price") * inject
    return model


def build_lattice(fs):
    return fs.Lattice.from_process(build_process(fs), num_stages=NUM_STAGES, nodes_per_stage=NODES_PER_STAGE,
                                   placement_sample_size=100000, transition_sample_size=100000,
                                   distance_measure=DISTANCE_MEASURE, distance_weights=[1, 1, 0],
                                   num_threads=2, seed=1)


def variants():
    return {
        "neutral": {"iterations": 200, "interval": 10, "fast": {}},
        "cvar": {"iterations": 1500, "interval": 10,
                 "fast": {"risk_measure": "nested_cvar", "cvar_alpha": 0.1, "cvar_lambda": 0.5}},
    }
