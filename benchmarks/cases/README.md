# The test problems of the benchmarks

Each module of this folder defines one case: `build_problem(lib)`, `build_lattice(fs)` and
`variants()`. The module docstrings describe the model and the lattice in words. The documentation
specifies every test problem of the paper in full, with its mathematical formulation, its random
data, its lattice and its risk measures:

| module | test problem of the paper | formulation in the documentation |
|---|---|---|
| `brazil50.py` | Brazil 120 | [The Brazilian hydro-thermal system](https://davidwozabal.github.io/fast_sddp/examples/brazil.html) |
| `brazil_small.py` | Brazil 24 | [The Brazilian hydro-thermal system](https://davidwozabal.github.io/fast_sddp/examples/brazil.html) |
| `brazil_sa100.py` | Brazil SA100 | [The Brazilian hydro-thermal system](https://davidwozabal.github.io/fast_sddp/examples/brazil.html) |
| `portfolio100_m20_i50.py` | Portfolio | [Portfolio](https://davidwozabal.github.io/fast_sddp/examples/portfolio.html) |
| `gas.py` | Gas storage | [Gas storage](https://davidwozabal.github.io/fast_sddp/examples/gas_storage.html) |
| `battery.py` | Battery | [Battery](https://davidwozabal.github.io/fast_sddp/examples/battery.html) |
| `aggregate.py` | Aggregate planning | [Aggregate planning](https://davidwozabal.github.io/fast_sddp/examples/aggregate_planning.html) |
| `getting_started.py` | Inventory | [Inventory](https://davidwozabal.github.io/fast_sddp/examples/inventory.html) |

The other modules:

1. `portfolio100.py` is the portfolio problem on a lattice with 100 nodes per stage. The case of
   the paper, `portfolio100_m20_i50.py`, takes its model from this module.
2. `portfolio100_m50_i20.py` is the portfolio problem with 50 market nodes and 20 nodes of
   idiosyncratic returns per stage, instead of 20 and 50.
3. `portfolio100_nodes.py` builds the lattices of these two cases.
4. `riskmeasure.py` is a newsvendor problem with a closed-form optimum. It is not a test problem
   of the paper. Its module docstring specifies it.

Brazil 120 with other numbers of nodes per stage (the appendix of the paper) has no module of its
own: the harness builds it from `brazil50.py` (`brazil50_k<K>`, `harness/common.py`).
