# Cases

This folder holds the two test problems of the paper that come with data files:

1. `brazil/`: the Brazilian hydro-thermal system, with its data, its model (`brazil/case.py`) and
   its own runner ([brazil/README.md](brazil/README.md)).
2. `portfolio/data/`: the data of the portfolio case
   ([portfolio/data/README.md](portfolio/data/README.md)).

The other test problems need no data files. The code of all test problems, as the benchmarks ran
them, is in [benchmarks/cases](../benchmarks/cases/README.md).

The documentation specifies every test problem of the paper, with its mathematical formulation,
its random data, its lattice and a script that builds and solves it:

| test problem of the paper | formulation in the documentation |
|---|---|
| Brazil 120, Brazil 24, Brazil SA100 | [The Brazilian hydro-thermal system](https://davidwozabal.github.io/fast_sddp/examples/brazil.html) |
| Portfolio | [Portfolio](https://davidwozabal.github.io/fast_sddp/examples/portfolio.html) |
| Gas storage | [Gas storage](https://davidwozabal.github.io/fast_sddp/examples/gas_storage.html) |
| Battery | [Battery](https://davidwozabal.github.io/fast_sddp/examples/battery.html) |
| Aggregate planning | [Aggregate planning](https://davidwozabal.github.io/fast_sddp/examples/aggregate_planning.html) |
| Inventory | [Inventory](https://davidwozabal.github.io/fast_sddp/examples/inventory.html) |
