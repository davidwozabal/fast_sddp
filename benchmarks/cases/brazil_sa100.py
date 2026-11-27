"""The Brazilian 4-region hydrothermal case on MSPPy's own Markov chain SA100, 120 stages x 100 nodes.

The decision problem and the discount factor (0.9906) are those of brazil50 (the case module of
cases/brazil in this repository, MSPPy's formulation and data); only the lattice differs. Its nodes and
transition probabilities are MSPPy's chain SA100 (Ding, Ahmed and Shapiro; MSPPy, BSD 3-Clause, commit
bdb10ef7, doc/source/examples/hydro_thermal/data/SA100, fitted by stochastic approximation): stage t has
the states of Markov_states_<t>.csv (one row per state, the inflows of SE, S, NE and N in this order, the
order of cases/brazil; one state at stage 0) and the transitions from stage t to t + 1 are the rows of
transition_matrix_<t+1>.csv. harness/fetch_sa100.sh fetches the files into BENCH_DATA/msppy_sa100
(MSPPY_SA100_DIR overrides the folder). Risk neutral only. Reference: MSPPy's paper, Table 3 (SA100, 100
iterations, 4,771 s)."""
import os

from cases import brazil50

T, K = 120, 100
DISCOUNT_FACTOR = brazil50.DISCOUNT_FACTOR


def data_dir():
    if os.environ.get("MSPPY_SA100_DIR"):
        return os.environ["MSPPY_SA100_DIR"]
    bench = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(os.environ.get("BENCH_DATA") or os.path.join(bench, "data"), "msppy_sa100")


def _table(name):
    """A CSV written by pandas (header row, index column) as an array without the index."""
    import numpy as np
    path = os.path.join(data_dir(), name)
    if not os.path.exists(path):
        raise SystemExit("brazil_sa100: %s not found (run harness/fetch_sa100.sh)" % path)
    return np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=1))[:, 1:]


def build_problem(lib):
    return brazil50.build_problem(lib)


def build_lattice(fs):
    case = brazil50._case()
    values = [_table("Markov_states_%d.csv" % t) for t in range(T)]
    transitions = [_table("transition_matrix_%d.csv" % (t + 1)) for t in range(T - 1)]
    return fs.Lattice.from_arrays(case.INFLOW_NAMES, values=values, transitions=transitions)


def variants():
    disc = {"discount_factor": DISCOUNT_FACTOR}
    return {"neutral": {"iterations": 100, "interval": 10, "fast": dict(disc)}}
