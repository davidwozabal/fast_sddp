# fast_sddp

Stochastic dual dynamic programming (SDDP) on scenario lattices (Markov-chain SDDP), with a C++ core
on a warm-started Clp dual simplex and a Python modelling layer.

**Documentation: <https://davidwozabal.github.io/fast_sddp/>** (installation, quick start, user
guide, tutorials and the API reference of every class).

## Installation

fast_sddp needs Python 3.11 to 3.15 on Linux, macOS or Windows. pip installs its Python dependencies
(NumPy, pandas and matplotlib). The package is not on PyPI yet. Until then, install it from this
repository:

```bash
python3 -m pip install git+https://github.com/davidwozabal/fast_sddp.git
```

or from a clone:

```bash
git clone https://github.com/davidwozabal/fast_sddp.git
cd fast_sddp
python3 -m pip install .
```

Both build the package from source. The first build compiles the versions of CoinUtils and Clp
pinned in `build/coin_versions.txt` into `.coin/`, which takes about a minute, and links them
statically into the extension. On macOS and Linux it then makes the profile of the profile-guided
build, which takes a few more minutes. It needs a C/C++ compiler, `make`, `tar` and `curl`
(Windows: Visual Studio 2019 or newer with its C++ workload). `docs/source/installation.rst` lists
the options of the build.

## Quick start

A retailer buys goods every month, sells up to the random demand and carries the rest into the next
month. The demand follows a geometric random walk. The model maximises the expected profit over
twelve months:

```python
from fast_sddp import AutoregressiveModel, DecisionProblem, DynamicOptimizer, NormalDist, rand

T, p, c, h = 12, 1.1, 0.9, 0.1     # months, selling price, purchase price, holding cost per unit

model = DecisionProblem("inventory")         # maximises by default
I, b, s = [None] * T, [None] * T, [None] * T   # inventory at the end of month t, purchases, sales
I[0] = model.add_variable(0, "I", ub=100)
for t in range(1, T):
    I[t] = model.add_variable(t, "I", ub=100)
    b[t] = model.add_variable(t, "b")
    s[t] = model.add_variable(t, "s")
model.obj = -c * I[0] + sum(p * s[t] - c * b[t] - h * (I[t - 1] - s[t]) for t in range(1, T))
for t in range(1, T):
    I[t] == I[t - 1] + b[t] - s[t]           # inventory balance
    s[t] <= I[t - 1]                         # sell only what is in stock
    s[t] <= rand("D")                        # and at most the random demand D

# ln D_t = ln D_{t-1} + e_t with steps e_t ~ N(-0.02, 0.2^2), from D_0 = 20
demand = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=1.0,
                             error=NormalDist(mean=-0.02, std=0.2), kind="log")

# a lattice with 50 nodes per stage, trained until a test certifies a gap of at most 1 %
opt = DynamicOptimizer(model, demand, nodes_per_stage=50, seed=1, gap_tolerance=0.01)
print(opt.solve(), opt.optimistic_bound())
sim = opt.policy.simulate(sample_size=1000, process=demand, seed=2)   # 1,000 new demand paths
print(sim.total_objective.mean())
```

The commented version is `docs/source/examples/quickstart.py`, explained step by step in the
[quick start](https://davidwozabal.github.io/fast_sddp/quickstart.html) of the documentation.

## Documentation

The documentation at <https://davidwozabal.github.io/fast_sddp/> is built from `docs/source/` by
the workflow `.github/workflows/docs.yml` on every push to `main`. It builds locally without
compiling the extension:

```bash
python3 -m pip install -r docs/requirements.txt
make -C docs html            # writes docs/_build/html/index.html
```

## Tests

```bash
python3 -m pip install numpy pandas matplotlib pybind11 setuptools
python3 setup.py build_ext --inplace
PYTHONPATH=python python3 -m unittest discover -s tests/python
make test                    # the tests of the C++ core
```

## Layout

1. `include/fsddp/` and `src/`: the C++ core (processes, lattices, models, stage LPs, SDDP,
   policies, simulation).
2. `python/fast_sddp/`: the Python package, `python/src/_fast_sddp.cpp` its pybind11 module.
3. `tests/cpp/` and `tests/python/`: the tests.
4. `cases/`: the data of the Brazilian hydro-thermal case and of the portfolio case, from MSPPy
   (BSD 3-clause license, `cases/brazil/data/LICENSE-MSPPy`).
5. `benchmarks/`: the numerical studies of the paper (next section).

## The numerical studies of the paper

1. `benchmarks/cases/`: the test problems.
2. `benchmarks/harness/`: the scripts that run fast_sddp on a test problem and write a result file.
   `benchmarks/sddpjl/`, `benchmarks/msppy/` and `benchmarks/stopt/` do the same for SDDP.jl, MSPPy
   and StOpt.
3. `benchmarks/results_m1/`: the result files of the runs on an Apple M1 that the tables and figures
   of the paper are made from.
4. `benchmarks/reproduce/`: reruns every run behind the tables and figures, with the cases, seeds
   and settings of the paper, and compares the new runs with the stored ones. On the same kind of
   machine fast_sddp's values repeat bit for bit from rerun to rerun and agree with the stored ones
   up to the last bits. Times depend on the machine. All runs take three to four days on an M1.
5. `benchmarks/tables/` and `benchmarks/figures/`: scripts that rebuild every table and figure of
   the paper from the result files. The tables and the figure of the bounds need no solver:

   ```bash
   python3 -I benchmarks/tables/make_tables.py                            # writes benchmarks/tables/out/
   python3 benchmarks/figures/make_bounds_figure.py                       # the figure of the bounds
   PYTHONPATH=python python3 benchmarks/figures/make_quickstart_figure.py # the quick start
   ```

`benchmarks/README.md` describes how to rerun the experiments.

## License

fast_sddp is licensed under the MIT License ([LICENSE](LICENSE)). The wheels contain Clp and
CoinUtils (Eclipse Public License), pybind11 and, on Windows, mimalloc.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists them with their licenses and where to obtain
their source code.
