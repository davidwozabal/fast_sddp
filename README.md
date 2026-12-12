<p align="center">
  <img src="docs/source/_static/logo.png" alt="fast_sddp" width="480">
</p>

<p align="center">
  <b>A fast and reliable open-source SDDP library for Markovian stochastic programs</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.08576">Paper (arXiv:2612.08576)</a> |
  <a href="https://davidwozabal.github.io/fast_sddp/">Documentation</a> |
  <a href="https://pypi.org/project/fast-sddp/">PyPI</a> |
  <a href="https://doi.org/10.5281/zenodo.25121810">Zenodo</a>
</p>

<samp>fast_sddp</samp> is an open-source library for stochastic dual dynamic programming (SDDP), the
method of choice for multi-stage stochastic programs with many stages. It solves linear problems
with Markovian uncertainty represented by scenario lattices. Its core is written in C++ and uses the
free LP solver Clp, and a modeling language in Python hides the complexities of the decomposition
from the user.

The library is designed for speed and a small memory footprint, and it is numerically robust. For
a given seed, it produces bit-identical results for any number of threads. Its convergence checks
give valid statistical certificates of the optimality gap, even when convergence is tested several
times, and a control variate reduces the variance of the estimated policy value by several orders
of magnitude. No commercial solver license is needed.

The paper
[fast_sddp: A Fast and Reliable Open-Source SDDP Library for Markovian Stochastic Programs](https://arxiv.org/abs/2612.08576)
describes the design of the library.

Install <samp>fast_sddp</samp> with `python3 -m pip install fast_sddp` (Python 3.11 to 3.15 on
Linux, macOS and Windows), or build it from source as the
[installation page](https://davidwozabal.github.io/fast_sddp/installation.html) of the documentation
describes.

## Quick start

A problem is written in Python, in the modeling language of <samp>fast_sddp</samp>:

1. Decision variables are assigned to stages.
2. Random data enter through named random variables such as `rand("D")`, which refer to the state
   variables of a stochastic process.
3. Arithmetic operations on variables create linear expressions, and comparisons between
   expressions form constraints.
4. <samp>fast_sddp</samp> identifies the resource state, i.e., the decision variables that appear in
   the constraints of later stages, and constructs the stage problems, the coupling constraints and
   the cuts automatically. Users do not need to concern themselves with the details of the
   decomposition.
5. The stochastic process is built from standard distributions and processes, or from scenarios
   simulated by an external source. <samp>fast_sddp</samp> discretizes it into a scenario lattice.

As an example, consider a retailer who buys goods every month, sells up to the random demand and
carries the rest into the next month. We assume that the demand follows a geometric random walk.
The model maximizes the expected profit over twelve months:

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

<samp>fast_sddp</samp> discretizes the demand process into a scenario lattice, trains the policy on
this lattice and evaluates it on 1,000 new paths sampled from the demand process. The inventory `I`
is the resource state, since it appears in the constraints of the next month. The script prints the
status `BOUNDS_CONVERGED`, the optimistic bound 38.60 and the mean profit 37.90 on the new paths.

Solutions and simulations provide decisions, stage objectives, dual values and shadow prices of
the state variables as data frames. The library also has plotting functions for lattices,
decisions, states and shadow prices.

The documentation continues from here:

1. The [quick start](https://davidwozabal.github.io/fast_sddp/quickstart.html) explains this
   example step by step. Its script is `docs/source/examples/quickstart.py`.
2. The [user guide](https://davidwozabal.github.io/fast_sddp/user_guide/index.html) describes the
   modeling language, the stochastic processes, the optimizer and the policies.
3. The [tutorials](https://davidwozabal.github.io/fast_sddp/tutorials/index.html) work through
   five applications.
4. The [API reference](https://davidwozabal.github.io/fast_sddp/api.html) documents every class.

## Case Studies

The case studies are those of the paper ([arXiv:2612.08576](https://arxiv.org/abs/2612.08576),
Section 4). They compare <samp>fast_sddp</samp> with SDDP.jl, MSPPy and StOpt on eight test problems
from energy, finance and operations management.

The [examples](https://davidwozabal.github.io/fast_sddp/examples/index.html) of the documentation
specify every test problem, with its mathematical formulation, its random data, its lattice and a
script that builds and solves it:

1. [The Brazilian hydro-thermal system](https://davidwozabal.github.io/fast_sddp/examples/brazil.html),
   with the three test problems Brazil 120, Brazil 24 and Brazil SA100.
2. [Portfolio](https://davidwozabal.github.io/fast_sddp/examples/portfolio.html).
3. [Gas storage](https://davidwozabal.github.io/fast_sddp/examples/gas_storage.html).
4. [Battery](https://davidwozabal.github.io/fast_sddp/examples/battery.html).
5. [Aggregate planning](https://davidwozabal.github.io/fast_sddp/examples/aggregate_planning.html).
6. [Inventory](https://davidwozabal.github.io/fast_sddp/examples/inventory.html).

The code and the results of the case studies are in `benchmarks/`:

1. `benchmarks/cases/`: the test problems.
2. `benchmarks/harness/`: the scripts that run <samp>fast_sddp</samp> on a test problem and write a
   result file. `benchmarks/sddpjl/`, `benchmarks/msppy/` and `benchmarks/stopt/` do the same for
   SDDP.jl, MSPPy and StOpt.
3. `benchmarks/results_m1/`: the result files of the runs on an Apple M1 that the tables and figures
   of the paper are made from.
4. `benchmarks/reproduce/`: reruns every run behind the tables and figures, with the cases, seeds
   and settings of the paper, and compares the new runs with the stored ones. On the same kind of
   machine <samp>fast_sddp</samp>'s values repeat bit for bit from rerun to rerun. They agree with
   the stored ones bit for bit on the small cases. On the Brazilian cases the bounds agree to a
   relative 2e-14 and the simulated policy values to about 1e-7, since later versions of the library
   round some sums differently. Times depend on the machine. All runs take three to four days on an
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

[benchmarks/README.md](benchmarks/README.md) describes how to rerun the experiments.

## Layout

1. `include/fsddp/` and `src/`: the C++ core (processes, lattices, models, stage LPs, SDDP,
   policies, simulation).
2. `python/fast_sddp/`: the Python package, `python/src/_fast_sddp.cpp` its pybind11 module.
3. `tests/cpp/` and `tests/python/`: the tests.
4. `docs/source/`: the sources of the documentation at <https://davidwozabal.github.io/fast_sddp/>.
5. `cases/`: the data of the Brazilian hydro-thermal case and of the portfolio case, from MSPPy
   (BSD 3-clause license, `cases/brazil/data/LICENSE-MSPPy`).
6. `benchmarks/`: the case studies of the paper (previous section).

## Citation

If you use <samp>fast_sddp</samp> in your work, please cite the paper:

```bibtex
@misc{Wozabal2026,
  author        = {David Wozabal},
  title         = {fast\_sddp: A Fast and Reliable Open-Source {SDDP} Library for
                   {M}arkovian Stochastic Programs},
  year          = {2026},
  eprint        = {2612.08576},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  url           = {https://arxiv.org/abs/2612.08576}
}
```

The code that matches the paper is release 0.1.1. It is archived on Zenodo with the DOI
[10.5281/zenodo.25121811](https://doi.org/10.5281/zenodo.25121811). The DOI
[10.5281/zenodo.25121810](https://doi.org/10.5281/zenodo.25121810) stands for all releases and
resolves to the newest one.

## License

<samp>fast_sddp</samp> is licensed under the MIT License ([LICENSE](LICENSE)). The wheels contain
Clp and CoinUtils (Eclipse Public License), pybind11 and, on Windows, mimalloc.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists them with their licenses and where to obtain
their source code.
