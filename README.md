# fast_sddp

Stochastic dual dynamic programming (SDDP) on scenario lattices (Markov-chain SDDP), with a C++ core
on a warm-started Clp dual simplex and a Python modeling layer.

**Documentation: <https://davidwozabal.github.io/fast_sddp/>** (installation, quick start, user
guide, tutorials and the API reference of every class).

## Installation

fast_sddp needs Python 3.11 to 3.15 on Linux, macOS or Windows. Install it from PyPI:

```bash
python3 -m pip install fast_sddp
```

pip installs its Python dependencies (NumPy, pandas and matplotlib). PyPI has wheels for Linux
(x86_64 and aarch64, glibc 2.28 or newer), macOS 11 or newer (arm64 and x86_64) and Windows
(x86_64). They contain the compiled extension with Clp, so no compiler is needed.

The newest code of this repository, which may be ahead of the release on PyPI, installs with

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
statically into the extension. With clang (clang-cl on Windows) it then makes the profile of the
profile-guided build, which takes a few more minutes.

The build needs a C/C++ compiler, `make`, `tar` and `curl`. On Windows it needs Visual Studio 2019
or newer with its C++ workload and a CMake that knows that Visual Studio version. With the clang
components of Visual Studio it compiles with clang-cl, without them with MSVC, whose LP solves are
slower. The [installation page](https://davidwozabal.github.io/fast_sddp/installation.html) lists
the options of the build.

## Quick start

A retailer buys goods every month, sells up to the random demand and carries the rest into the next
month. The demand follows a geometric random walk. The model maximizes the expected profit over
twelve months:

```python
from fast_sddp import (AutoregressiveModel, DecisionProblem,
                       DynamicOptimizer, NormalDist, rand)

T = 12            # months
p, c = 1.1, 0.9   # selling price and purchase price per unit
h = 0.1           # holding cost per unit carried into a month and not sold

model = DecisionProblem("inventory")          # maximizes by default
I, b, s = [None] * T, [None] * T, [None] * T
I[0] = model.add_variable(0, "I", lb=0, ub=100)     # inventory, end of month 0
for t in range(1, T):
    I[t] = model.add_variable(t, "I", lb=0, ub=100)  # inventory, end of month t
    b[t] = model.add_variable(t, "b", lb=0)          # purchases
    s[t] = model.add_variable(t, "s", lb=0)          # sales
model.obj = -c * I[0] + sum(p * s[t] - c * b[t] - h * (I[t - 1] - s[t])
                            for t in range(1, T))
for t in range(1, T):
    I[t] == I[t - 1] + b[t] - s[t]   # inventory balance
    s[t] <= I[t - 1]                 # sell only what is in stock
    s[t] <= rand("D")                # and at most the random demand D

# ln D_t = ln D_{t-1} + e_t with steps e_t ~ N(-0.02, 0.2^2), from D_0 = 20
demand = AutoregressiveModel("D", initial_state=20.0, lag_coefficients=1.0,
                             error=NormalDist(mean=-0.02, std=0.2),
                             kind="log")

# a lattice with 50 nodes per stage, trained until a test certifies a gap
# of at most 1 %
opt = DynamicOptimizer(model, demand, nodes_per_stage=50, seed=1,
                       gap_tolerance=0.01)
print(opt.solve(), opt.optimistic_bound())
# the policy on 1,000 new paths of the demand process
sim = opt.policy.simulate(sample_size=1000, process=demand, seed=2)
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
python3 -m pip install -e ".[test]"   # an editable install, with scipy
python3 -m unittest discover -s tests/python
make test                             # the tests of the C++ core
```

The editable install compiles the extension into the source tree, so the tests and the scripts of
the repository use the code as it is. After a change of the C++ code, run the install again.
`FSDDP_PGO=off` in front of it skips the profile-guided build, which makes a build about a minute
long instead of a few minutes.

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
   machine fast_sddp's values repeat bit for bit from rerun to rerun. They agree with the stored
   ones bit for bit on the small cases. On the Brazilian cases the bounds agree to a relative
   2e-14 and the simulated policy values to about 1e-7, since later versions of the library round
   some sums differently. Times depend on the machine. All runs take three to four days on an
   M1.
5. `benchmarks/tables/` and `benchmarks/figures/`: scripts that rebuild every table and figure of
   the paper from the result files. The tables and the figure of the bounds need no solver:

   ```bash
   # the tables, written to benchmarks/tables/out/
   python3 -I benchmarks/tables/make_tables.py
   # the figure of the bounds
   python3 benchmarks/figures/make_bounds_figure.py
   # the figure of the quick start (needs fast_sddp installed)
   python3 benchmarks/figures/make_quickstart_figure.py
   ```

`benchmarks/README.md` describes how to rerun the experiments.

## License

fast_sddp is licensed under the MIT License
([LICENSE](https://github.com/davidwozabal/fast_sddp/blob/main/LICENSE)). The wheels contain Clp
and CoinUtils (Eclipse Public License), pybind11 and, on Windows, mimalloc.
[THIRD_PARTY_NOTICES.md](https://github.com/davidwozabal/fast_sddp/blob/main/THIRD_PARTY_NOTICES.md)
lists them with their licenses and where to obtain their source code.
