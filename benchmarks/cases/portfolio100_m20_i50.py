"""portfolio100 with 20 market (systematic) nodes and 50 idiosyncratic nodes, so 1,000 nodes per stage (cases/portfolio100_nodes.py)."""
from cases.portfolio100 import FEE, T, build_problem, data_dir, names, variants  # noqa: F401
from cases.portfolio100_nodes import lattice_builder

K_M, N_S = 20, 50
build_lattice = lattice_builder(K_M, N_S)
# Bound of the future value for SDDP.jl and MSPPy (sddpjl/export.py), as in portfolio100: no path can exceed 100 times the
# product over the stages 1 .. 12 of the largest gross return (or 1 + r_f) at any node of the stage, 1279.6 on this lattice.
SDDPJL_BOUND = 1.5e3
