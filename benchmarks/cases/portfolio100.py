"""MSPPy's portfolio example with all 100 stocks, 13 weekly stages (today and twelve weeks), nested CVaR, on the
product of a market lattice and a lattice of idiosyncratic returns (100 nodes per stage).

MSPPy's portfolio example (Ding, Ahmed and Shapiro, MSPPy, BSD 3-Clause) with all 100 stocks of
cases/portfolio/data. The tutorial docs/source/tutorials/portfolio.ipynb treats this case in detail and builds
the same lattice and model (the lattice is identical bit for bit). At stage 0 the investor holds 100 in the bank
and buys; at stages 1 .. T - 2 the positions have grown by the gross returns of the week, the bank account by
1 + r_f, and the investor rebalances against the proportional transaction cost f = 0.001; at the last stage
the wealth is counted. The objective is the nested risk measure (1 - lambda) E + lambda CVaR_alpha of the
terminal wealth, alpha = 0.25 and lambda = 0.2 (MSPPy's example uses lambda = 0.5, which makes the bank
optimal, and the risk-neutral problem is trivial: every library reaches its bound within a few iterations). The resources are the 100 positions and the bank account (101).

Returns: MSPPy's single-index model, R_it = 1 + r_f + beta_i (r_Mt - r_f) + eps_it with eps_it ~ N(alpha_i,
sigma_i^2) independent across stocks and of the market (coefficients.csv), and an AR(1)-GARCH(1,1) market
return r_Mt (parameters.csv), r_M0 = -0.006, the stage-0 variance the unconditional one. The stage problems
compute R_it from the state variables r_M and eps_<stock> of the node.

Lattice: Lattice.combine of two independent lattices, K_M x N_S = 100 nodes per stage.
1. Market: Lattice.from_process on the market state (r_M and the conditional variance s2 of the next week's
   market return) with K_M nodes per stage: 200,010 simulated paths (10 initial nodes, 100,000 for the
   placement and 100,000 for the transitions), distance weights the inverse variances of the weekly values,
   seed 1.
2. Idiosyncratic returns: Lattice.from_arrays with N_S drawn nodes per stage, N_S / 2 draws z of the 100
   standard normals and their negatives, eps_i = alpha_i +/- sigma_i z, probability 1 / N_S each and the same
   row for every node (stagewise independent), seed 2. Stage 0 has one node, eps_i = alpha_i (not used).
A single lattice on the joint state of 102 coordinates keeps only about 15 of 100 nodes per stage.
PORTFOLIO_DATA_DIR overrides the data folder (default <repository>/cases/portfolio/data)."""
import os

T = 13                         # stages 0 .. 12
K_M = 10                       # market nodes per stage
N_S = 10                       # idiosyncratic nodes per stage (N_S / 2 draws and their negatives)
FEE = 0.001                    # proportional transaction cost of purchases and sales
RF = 0.0005                    # risk-free return per week
R_M0 = -0.006                  # market return of stage 0 (MSPPy's generator)
CASH0 = 100.0                  # initial wealth, in the bank
CVAR_ALPHA = 0.25              # nested (1 - lambda) E + lambda CVaR_alpha of the terminal wealth
CVAR_LAMBDA = 0.2
MARKET_PATHS = K_M + 100_000 + 100_000
MARKET_SEED = 1
NOISE_SEED = 2
# Bound of the future value for SDDP.jl (sddpjl/export.py; a maximization, so an upper bound of the terminal
# wealth): no path can exceed 100 times the product over the stages 1 .. 12 of the largest gross return of any
# stock at any node of the stage, 757.1 on the lattice of these seeds.
SDDPJL_BOUND = 1.0e3


def data_dir():
    return os.environ.get("PORTFOLIO_DATA_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "cases", "portfolio", "data")


def _data():
    """(tickers, alpha, beta, sigma, (mu, phi, omega, alpha_1, alpha_2)) from MSPPy's CSV files."""
    import csv
    import numpy as np
    with open(os.path.join(data_dir(), "coefficients.csv")) as f:
        rows = list(csv.DictReader(f))
    key = next(iter(rows[0]))                                   # the index column (tickers)
    tickers = [r[key] for r in rows]
    alpha, beta, sigma = (np.array([float(r[c]) for r in rows]) for c in ("alpha", "beta", "epsilon"))
    with open(os.path.join(data_dir(), "parameters.csv")) as f:
        params = [float(r["params"]) for r in csv.DictReader(f)]
    return tickers, alpha, beta, sigma, tuple(params)


def names():
    return ["r_M", "s2"] + ["eps_" + a for a in _data()[0]]


def build_problem(lib, fee=FEE):
    assets, _, beta, _, _ = _data()
    # R_it = 1 + r_f + beta_i (r_Mt - r_f) + eps_it, evaluated per node from the node's r_M and eps_i
    gross = {a: (1 + RF - b * RF) + b * lib.rand("r_M") + lib.rand("eps_" + a) for a, b in zip(assets, beta)}
    model = lib.DecisionProblem("portfolio100")
    held = bank = None                                         # positions after trading at t - 1
    for t in range(T):
        if t == T - 1:
            wealth = model.add_variable(t, "wealth", lb=0, obj=1.0)
            model.add_constraint(wealth == sum(gross[a] * held[a] for a in assets) + (1 + RF) * bank, "wealth")
            break
        x_t = {a: model.add_variable(t, "x_" + a, lb=0) for a in assets}
        buy = {a: model.add_variable(t, "buy_" + a, lb=0) for a in assets}
        sell = {a: model.add_variable(t, "sell_" + a, lb=0) for a in assets}
        cash = model.add_variable(t, "bank", lb=0)
        for a in assets:
            carried = 0.0 if t == 0 else gross[a] * held[a]
            model.add_constraint(x_t[a] == carried + buy[a] - sell[a], "trade_" + a)
        previous = CASH0 if t == 0 else (1 + RF) * bank
        model.add_constraint(cash == previous - (1 + fee) * sum(buy.values()) + (1 - fee) * sum(sell.values()), "bank")
        held, bank = x_t, cash
    return model


def simulate_market(num_paths, num_stages, seed):
    """Paths (num_paths, num_stages, 2) of the market state, as the tutorial's simulate: the market return r_M of
    the week that ends at stage t and the conditional variance s2 of the next week's market return."""
    import numpy as np
    mu, phi, omega, a1, a2 = _data()[4]
    rng = np.random.default_rng(seed)
    out = np.empty((num_paths, num_stages, 2))
    r = out[:, :, 0]
    shock = np.zeros((num_paths, num_stages))
    var = np.empty((num_paths, num_stages + 1))
    r[:, 0], var[:, 0] = R_M0, omega / (1 - a1 - a2)
    for t in range(1, num_stages + 1):
        var[:, t] = omega + a1 * shock[:, t - 1] ** 2 + a2 * var[:, t - 1]
        if t < num_stages:
            shock[:, t] = np.sqrt(var[:, t]) * rng.standard_normal(num_paths)
            r[:, t] = mu + phi * r[:, t - 1] + shock[:, t]
    out[:, :, 1] = var[:, 1:]
    return out


def noise_lattice(fs):
    """The lattice of the idiosyncratic returns eps_i: N_S drawn nodes per stage, stagewise independent."""
    import numpy as np
    tickers, alpha, _, sigma, _ = _data()
    rng = np.random.default_rng(NOISE_SEED)
    values = [alpha[None, :]]
    for _ in range(1, T):
        z = rng.standard_normal((N_S // 2, len(alpha)))
        values.append(alpha + sigma * np.vstack([z, -z]))
    rows = [np.full((len(values[t]), N_S), 1.0 / N_S) for t in range(T - 1)]
    return fs.Lattice.from_arrays(["eps_" + a for a in tickers], values=values, transitions=rows)


def market_lattice(fs):
    sample = fs.TimeSeriesSample(simulate_market(MARKET_PATHS, T, MARKET_SEED), ["r_M", "s2"])
    x = sample.values
    weights = 1 / x[:, 1:].reshape(-1, 2).var(axis=0)          # inverse variances of the weeks
    return fs.Lattice.from_process(sample, num_stages=T, nodes_per_stage=K_M, placement_sample_size=100_000,
                                   transition_sample_size=100_000, distance_weights=weights, seed=MARKET_SEED,
                                   num_threads=4)


def build_lattice(fs):
    return fs.Lattice.combine(market_lattice(fs), noise_lattice(fs))


def variants():
    fast = {"risk_measure": "nested_cvar", "cvar_alpha": CVAR_ALPHA, "cvar_lambda": CVAR_LAMBDA}
    return {"cvar": {"iterations": 300, "interval": 10, "fast": fast}}


def with_fee(fee):
    """This case with the proportional transaction cost `fee` instead of FEE, as the cases portfolio100_f05
    (0.005) and portfolio100_f1 (0.01) (harness/common.py, load_case): the same model otherwise, the same lattice
    (bit for bit, it does not depend on the fee) and the same variants."""
    import types

    def build_problem_fee(lib):
        return build_problem(lib, fee)
    return types.SimpleNamespace(T=T, FEE=fee, SDDPJL_BOUND=SDDPJL_BOUND, names=names, data_dir=data_dir,
                                 build_problem=build_problem_fee, build_lattice=build_lattice, variants=variants)
