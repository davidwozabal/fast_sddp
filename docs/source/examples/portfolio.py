"""Portfolio selection with 100 stocks: the portfolio case of the benchmarks.

MSPPy's portfolio example on MSPPy's data, with all 100 stocks. An investor
holds 100 in the bank at stage 0, rebalances every week over twelve weeks
against proportional transaction costs and maximises the terminal wealth
under the nested risk measure (1 - lambda) E + lambda CVaR_alpha. The returns
follow a single-index model whose market return is an AR(1) process with
GARCH(1,1) errors. The script builds the market paths, the lattice and the
model as benchmarks/cases/portfolio100_m20_i50.py does: the product of a
lattice of the market state with 20 nodes per stage and a lattice of drawn
idiosyncratic returns with 50 nodes per stage, 1,000 nodes per stage.

The data are read from cases/portfolio/data/ of the repository, or from the
folder that the environment variable FAST_SDDP_PORTFOLIO_DATA names. Run the
script from the repository root:

    python3 docs/source/examples/portfolio.py
"""
import csv
import os
from pathlib import Path

import numpy as np

from fast_sddp import (DecisionProblem, DynamicOptimizer, Lattice,
                       TimeSeriesSample, rand)

DATA = Path(os.environ.get("FAST_SDDP_PORTFOLIO_DATA")
            or Path(__file__).resolve().parents[3] / "cases/portfolio/data")

# ------------------------------------------------------------------- data
T = 13                  # stages 0 .. 12: today and twelve weeks
FEE = 0.001             # proportional transaction cost of purchases and sales
RF = 0.0005             # risk-free return per week
R_M0 = -0.006           # market return of stage 0 (MSPPy's generator)
CASH0 = 100.0           # initial wealth, in the bank
CVAR_ALPHA = 0.25       # tail probability alpha of the CVaR
CVAR_LAMBDA = 0.2       # weight lambda of the CVaR

# ------------------------------------------------ lattice, training, tests
MARKET_NODES = 20       # nodes per stage of the market lattice
NOISE_NODES = 50        # nodes per stage of the idiosyncratic lattice (even)
PLACEMENT_PATHS = 100_000   # market paths of the placement
TRANSITION_PATHS = 100_000  # market paths of the transitions
MARKET_SEED = 1         # seed of the market paths and of the market lattice
NOISE_SEED = 2          # seed of the idiosyncratic returns of the lattice
SEED = 1                # seed of the training
ITERATIONS = 50         # the paper: 100 iterations, and one hour
NEW_PATHS = 2_000       # new paths of the process for the evaluation
NEW_SEEDS = (3, 4)      # their seeds: market returns, idiosyncratic returns


def read_data(folder=DATA):
    """MSPPy's data: the tickers and the coefficients alpha, beta and sigma
    of the 100 stocks (coefficients.csv), and the parameters mu, phi, omega,
    theta_1 and theta_2 of the market return (the rows Const, y[1], omega,
    alpha[1] and beta[1] of parameters.csv)."""
    with open(folder / "coefficients.csv") as f:
        rows = list(csv.DictReader(f))
    tickers = [row[""] for row in rows]         # the first column
    alpha, beta, sigma = (np.array([float(row[c]) for row in rows])
                          for c in ("alpha", "beta", "epsilon"))
    with open(folder / "parameters.csv") as f:
        market = tuple(float(row["params"]) for row in csv.DictReader(f))
    return tickers, alpha, beta, sigma, market


def simulate_market(num_paths, seed, market):
    """Paths (num_paths, T, 2) of the market state: the market return r_M
    of the week that ends at stage t and the conditional variance s2 of the
    market return of the next week (AR(1) with GARCH(1,1) errors)."""
    mu, phi, omega, theta_1, theta_2 = market
    rng = np.random.default_rng(seed)
    out = np.empty((num_paths, T, 2))
    r = out[:, :, 0]
    shock = np.zeros((num_paths, T))          # 0 at stage 0
    var = np.empty((num_paths, T + 1))        # variance of the shock
    r[:, 0], var[:, 0] = R_M0, omega / (1 - theta_1 - theta_2)
    for t in range(1, T + 1):
        var[:, t] = (omega + theta_1 * shock[:, t - 1] ** 2
                     + theta_2 * var[:, t - 1])
        if t < T:
            shock[:, t] = np.sqrt(var[:, t]) * rng.standard_normal(num_paths)
            r[:, t] = mu + phi * r[:, t - 1] + shock[:, t]
    out[:, :, 1] = var[:, 1:]
    return out


def market_lattice(market):
    """MARKET_NODES nodes per stage on (r_M, s2), weighted by the inverse
    variances of the weekly values. Each simulated path is used once."""
    num_paths = MARKET_NODES + PLACEMENT_PATHS + TRANSITION_PATHS
    paths = simulate_market(num_paths, MARKET_SEED, market)
    weights = 1 / paths[:, 1:].reshape(-1, 2).var(axis=0)
    return Lattice.from_process(
        TimeSeriesSample(paths, ["r_M", "s2"]),
        num_stages=T,
        nodes_per_stage=MARKET_NODES,
        placement_sample_size=PLACEMENT_PATHS,
        transition_sample_size=TRANSITION_PATHS,
        distance_weights=weights,
        seed=MARKET_SEED,
    )


def noise_lattice(tickers, alpha, sigma):
    """NOISE_NODES nodes per stage: NOISE_NODES / 2 draws z of 100 standard
    normals and their negatives, eps = alpha +/- sigma z, each with the
    probability 1 / NOISE_NODES from every node (stagewise independent).
    Stage 0 has one node, eps = alpha (not used by the model)."""
    rng = np.random.default_rng(NOISE_SEED)
    values = [alpha[None, :]]
    for _ in range(1, T):
        z = rng.standard_normal((NOISE_NODES // 2, len(alpha)))
        values.append(alpha + sigma * np.vstack([z, -z]))
    rows = [np.full((len(values[t]), NOISE_NODES), 1.0 / NOISE_NODES)
            for t in range(T - 1)]
    return Lattice.from_arrays(["eps_" + i for i in tickers],
                               values=values, transitions=rows)


def build_lattice(data):
    tickers, alpha, _, sigma, market = data
    return Lattice.combine(market_lattice(market),
                           noise_lattice(tickers, alpha, sigma))


def build_problem(data):
    """Trades at the stages 0 .. T-2, the terminal wealth at stage T-1."""
    tickers, _, beta, _, _ = data
    # gross return of stock i: 1 + r_f + beta_i (r_M - r_f) + eps_i
    gross = {i: (1 + RF - beta_i * RF) + beta_i * rand("r_M")
             + rand("eps_" + i) for i, beta_i in zip(tickers, beta)}
    model = DecisionProblem("portfolio")        # maximises by default
    held = bank = None                          # positions after trading
    for t in range(T):
        if t == T - 1:
            wealth = model.add_variable(t, "wealth", obj=1.0)
            model.add_constraint(
                wealth == sum(gross[i] * held[i] for i in tickers)
                + (1 + RF) * bank,
                "wealth",
            )
            break
        x = {i: model.add_variable(t, "x_" + i) for i in tickers}
        buy = {i: model.add_variable(t, "buy_" + i) for i in tickers}
        sell = {i: model.add_variable(t, "sell_" + i) for i in tickers}
        cash = model.add_variable(t, "bank")
        for i in tickers:
            carried = 0.0 if t == 0 else gross[i] * held[i]
            model.add_constraint(x[i] == carried + buy[i] - sell[i],
                                 "trade_" + i)
        previous = CASH0 if t == 0 else (1 + RF) * bank
        model.add_constraint(
            cash == previous - (1 + FEE) * sum(buy.values())
            + (1 - FEE) * sum(sell.values()),
            "bank",
        )
        held, bank = x, cash
    return model


def train(problem, lattice, iterations):
    """A fixed number of iterations: the convergence check is not
    available for a nested risk measure."""
    opt = DynamicOptimizer(problem, lattice, risk_measure="nested_cvar",
                           cvar_alpha=CVAR_ALPHA, cvar_lambda=CVAR_LAMBDA,
                           min_iterations=iterations,
                           max_iterations=iterations, seed=SEED)
    return opt, opt.solve()


def new_paths(data):
    """NEW_PATHS paths of the process in the order of the lattice's state
    variables: r_M, s2 and the idiosyncratic returns eps."""
    _, alpha, _, sigma, market = data
    rng = np.random.default_rng(NEW_SEEDS[1])
    eps = alpha + sigma * rng.standard_normal((NEW_PATHS, T, len(alpha)))
    eps[:, 0] = alpha                           # stage 0 as in the lattice
    return np.concatenate(
        [simulate_market(NEW_PATHS, NEW_SEEDS[0], market), eps], axis=2)


def main():
    data = read_data()
    lattice = build_lattice(data)
    print("lattice: %d stages, %d state variables, %d nodes per stage"
          " after stage 0" % (lattice.num_stages, len(lattice.names),
                              lattice.nodes_per_stage[1]))
    opt, status = train(build_problem(data), lattice, ITERATIONS)
    print("training: %d iterations, %s" % (len(opt.summary), status))
    print("optimistic bound: %.4f" % opt.optimistic_bound())

    decisions = opt.policy.get_first_stage_solution().decisions
    held = {i: decisions["x_" + i] for i in data[0]}
    print("stage 0: bank %.2f, stocks above 0.01:" % decisions["bank"])
    for i in sorted(held, key=held.get, reverse=True):
        if held[i] > 0.01:
            print("  %-5s %6.2f" % (i, held[i]))

    wealth = opt.policy.simulate_paths(new_paths(data)).total_objective
    lowest = np.sort(wealth)[:round(CVAR_ALPHA * NEW_PATHS)]
    print("terminal wealth on %s new paths of the process:"
          % format(NEW_PATHS, ","))
    print("  mean %.2f (standard error %.2f)"
          % (wealth.mean(), wealth.std(ddof=1) / np.sqrt(NEW_PATHS)))
    print("  mean of the lowest %.0f %%: %.2f"
          % (100 * CVAR_ALPHA, lowest.mean()))
    print("  bank only: %.2f" % (CASH0 * (1 + RF) ** (T - 1)))


if __name__ == "__main__":
    main()
