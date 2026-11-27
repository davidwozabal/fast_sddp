"""portfolio100 with 50 market (systematic) nodes and 20 idiosyncratic nodes, so 1,000 nodes per stage (cases/portfolio100_nodes.py)."""
from cases.portfolio100 import FEE, T, build_problem, data_dir, names, variants  # noqa: F401
from cases.portfolio100_nodes import lattice_builder

K_M, N_S = 50, 20
build_lattice = lattice_builder(K_M, N_S)
