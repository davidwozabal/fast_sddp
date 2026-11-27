"""Gas storage: the gas storage case of the benchmarks.

A storage facility trades natural gas on the spot market over twelve months.
It buys at the spot price plus half the bid-ask spread, sells at the price
minus half the spread and loses 1 % of every injection and withdrawal. The
spot price follows the two-factor model of Schwartz and Smith (2000), and the
lattice is built on the two factors. The script builds the process, the
lattice and the model as benchmarks/cases/gas.py does and trains the two
variants of the benchmarks: risk neutral and with the nested risk measure
(1 - lambda) E + lambda CVaR_alpha.

Run it from the repository root:

    python3 docs/source/examples/gas_storage.py
"""
from math import exp, sqrt

import numpy as np

from fast_sddp import (AutoregressiveModel, DecisionProblem, DynamicOptimizer,
                       Lattice, NormalDist, StateSpaceModel, rand)

# ------------------------------------------------------------------- data
T = 12                  # stages 0 .. 11, one month each
DAYS = 30               # days per stage
S_INIT = 0.0            # storage level before stage 0
S_MAX = 1.0             # capacity
U_MAX = 0.3             # largest injection per stage
W_MAX = 0.3             # largest withdrawal per stage
LOSS = 0.01             # share of an injection or a withdrawal that is lost
SPREAD = 0.02           # bid-ask spread, relative to the spot price

# Schwartz-Smith model: ln(price) = chi + zeta, parameters per day
KAPPA = 0.117441        # mean reversion of the short-term factor chi
SIGMA_CHI = 0.032343    # volatility of chi
MU_ZETA = 0.000124      # drift of the long-term factor zeta
SIGMA_ZETA = 0.003316   # volatility of zeta
CHI_0 = 0.0152          # chi at stage 0
ZETA_0 = 3.3094         # zeta at stage 0
PRICE_0 = 27.0          # spot price at stage 0

# ------------------------------------------------ lattice, training, tests
NODES = 100             # lattice nodes per stage (stages 1 .. 11)
SAMPLE_SIZE = 100_000   # paths of the placement and of the transitions
SEED = 1                # seed of the lattice and of the training
VARIANTS = {            # the variants of the benchmarks
    "risk neutral": dict(iterations=200),
    "nested CVaR": dict(iterations=1500, risk_measure="nested_cvar",
                        cvar_alpha=0.1, cvar_lambda=0.5),
}
NEW_PATHS = 10_000      # new paths on which the policies are evaluated
NEW_SEED = 2            # their seed
TAIL = 0.1              # share of the lowest profits in the tail mean


def stage_parameters(days=DAYS):
    """The factor model over one stage of `days` days (exact discretisation):
    the mean reversion kappa * days, and the means and the covariance matrix
    of the shocks of (chi, zeta)."""
    beta = KAPPA * days
    sd_chi = sqrt(SIGMA_CHI * SIGMA_CHI * days)       # sigma_chi sqrt(days)
    sd_zeta = sqrt(SIGMA_ZETA * SIGMA_ZETA * days)    # sigma_zeta sqrt(days)
    var_chi = (1 - exp(-2 * beta)) * sd_chi * sd_chi / (2 * beta)
    mean = [0.0, MU_ZETA * days]
    cov = [[var_chi, 0.0], [0.0, sd_zeta * sd_zeta]]
    return beta, mean, cov


def build_process():
    """The spot price exp(chi + zeta) with the factors in the state: the
    state variables are s0 (chi), s1 (zeta) and price."""
    beta, mean, cov = stage_parameters()
    factors = AutoregressiveModel(
        ["s0", "s1"],
        initial_state=[CHI_0, ZETA_0],
        lag_coefficients=[[exp(-beta), 0], [0, 1]],
        error=NormalDist(mean=mean, cov=cov),
    )
    return StateSpaceModel(
        ["price"],
        hidden=factors,
        initial_output=[PRICE_0],
        output_matrix=[[1, 1]],          # ln(price) = s0 + s1
        kind="geometric",
        expose_hidden=True,
    )


def build_lattice(process):
    """NODES nodes per stage, placed by the fourth-power distance on the
    factors s0 and s1 (the price has the distance weight 0)."""
    return Lattice.from_process(
        process,
        num_stages=T,
        nodes_per_stage=NODES,
        placement_sample_size=SAMPLE_SIZE,
        transition_sample_size=SAMPLE_SIZE,
        distance_measure="fourth",
        distance_weights=[1, 1, 0],
        seed=SEED,
    )


def build_problem():
    """The storage over the stages 0 .. T-1: profit of the trades."""
    model = DecisionProblem("gas_storage")      # maximises by default
    level = S_INIT                              # storage level before t
    for t in range(T):
        inject = model.add_variable(t, "inject", ub=U_MAX)
        withdraw = model.add_variable(t, "withdraw", ub=W_MAX)
        storage = model.add_variable(t, "storage", ub=S_MAX)
        model.add_constraint(
            storage == level + (1 - LOSS) * inject - (1 + LOSS) * withdraw,
            "balance",
        )
        model.obj += ((1 - SPREAD / 2) * rand("price") * withdraw
                      - (1 + SPREAD / 2) * rand("price") * inject)
        level = storage
    return model


def train(problem, lattice, iterations, **risk):
    """A fixed number of iterations, as in the benchmarks."""
    opt = DynamicOptimizer(problem, lattice, min_iterations=iterations,
                           max_iterations=iterations, seed=SEED, **risk)
    return opt, opt.solve()


def show(label, value, error=None):
    """One line of the output, with the standard error if given."""
    line = "  %-38s %7.4f" % (label, value)
    if error is not None:
        line += " (standard error %.4f)" % error
    print(line)


def main():
    process = build_process()
    lattice = build_lattice(process)
    problem = build_problem()
    print("lattice: %d stages, %d nodes" % (lattice.num_stages,
                                           lattice.num_nodes))
    print("nodes per stage:", lattice.nodes_per_stage)
    for name, options in VARIANTS.items():
        options = dict(options)
        opt, status = train(problem, lattice, options.pop("iterations"),
                            **options)
        print("\n%s, %d iterations: %s" % (name, len(opt.summary), status))
        show("optimistic bound", opt.optimistic_bound())
        # The same seed gives the same paths for both policies.
        on_lattice = opt.policy.simulate(NEW_PATHS, seed=NEW_SEED)
        on_process = opt.policy.simulate(NEW_PATHS, seed=NEW_SEED,
                                         process=process)
        for label, sim in (("lattice", on_lattice), ("process", on_process)):
            profit = sim.total_objective
            show("mean profit, %s new %s paths"
                 % (format(NEW_PATHS, ","), label), profit.mean(),
                 profit.std(ddof=1) / np.sqrt(NEW_PATHS))
        lowest = np.sort(on_process.total_objective)
        lowest = lowest[:round(TAIL * NEW_PATHS)]
        show("mean of their lowest %.0f %%" % (100 * TAIL), lowest.mean())


if __name__ == "__main__":
    main()
