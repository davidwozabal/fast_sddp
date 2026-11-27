"""portfolio100 with other numbers of nodes per stage: the product of k_m market nodes (the systematic part of the returns) and
n_s nodes of the idiosyncratic returns, so k_m x n_s nodes per stage. Everything else is as in portfolio100: the fee of 0.1 %, the
model, the variants, the simulation of the market, the sample sizes of the placement and the transitions, the distance weights and
the seeds. With k_m = n_s = 10 the lattice is that of portfolio100, bit for bit.

The cases portfolio100_m50_i20 (50 x 20) and portfolio100_m20_i50 (20 x 50) use it, with 1,000 nodes per stage.

More draws widen the returns, so the SDDPJL_BOUND of portfolio100 does not carry over: portfolio100_m20_i50 has its own
(1.5e3 above 1279.6), portfolio100_m50_i20 has none."""
from cases import portfolio100 as base

PLACEMENT_PATHS = 100_000
TRANSITION_PATHS = 100_000


def market_lattice(fs, k_m):
    """portfolio100.market_lattice with k_m nodes per stage: k_m + 100,000 + 100,000 simulated paths."""
    sample = fs.TimeSeriesSample(base.simulate_market(k_m + PLACEMENT_PATHS + TRANSITION_PATHS, base.T, base.MARKET_SEED), ["r_M", "s2"])
    x = sample.values
    weights = 1 / x[:, 1:].reshape(-1, 2).var(axis=0)          # inverse variances of the weeks
    return fs.Lattice.from_process(sample, num_stages=base.T, nodes_per_stage=k_m, placement_sample_size=PLACEMENT_PATHS,
                                   transition_sample_size=TRANSITION_PATHS, distance_weights=weights, seed=base.MARKET_SEED,
                                   num_threads=4)


def noise_lattice(fs, n_s):
    """portfolio100.noise_lattice with n_s nodes per stage: n_s / 2 draws and their negatives, stagewise independent."""
    import numpy as np
    tickers, alpha, _, sigma, _ = base._data()
    rng = np.random.default_rng(base.NOISE_SEED)
    values = [alpha[None, :]]
    for _ in range(1, base.T):
        z = rng.standard_normal((n_s // 2, len(alpha)))
        values.append(alpha + sigma * np.vstack([z, -z]))
    rows = [np.full((len(values[t]), n_s), 1.0 / n_s) for t in range(base.T - 1)]
    return fs.Lattice.from_arrays(["eps_" + a for a in tickers], values=values, transitions=rows)


def lattice_builder(k_m, n_s):
    """The build_lattice(fs) of a case with k_m market nodes and n_s idiosyncratic nodes per stage."""
    def build_lattice(fs):
        return fs.Lattice.combine(market_lattice(fs, k_m), noise_lattice(fs, n_s))
    return build_lattice
