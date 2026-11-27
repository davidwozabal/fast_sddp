# Documentation

The user documentation is a Sphinx site in `docs/source/`:

| Path | Content |
|------|---------|
| `docs/source/conf.py` | Sphinx configuration (theme furo; autodoc, autosummary, napoleon, viewcode, intersphinx, mathjax) |
| `docs/source/index.rst`, `installation.rst`, `quickstart.rst`, `examples.rst` | introduction, installation, quick start, examples |
| `docs/source/user_guide/` | user guide: modelling, processes and lattices, optimizer, policies, persistence |
| `docs/source/tutorials/` | tutorials: Jupyter notebooks stored with their outputs, rendered by myst-nb without execution (`nb_execution_mode = "off"`); `index.rst` lists them |
| `docs/source/api.rst` | API reference; one page per public object is generated into `docs/source/generated/` |
| `docs/source/examples/quickstart.py` | the quick-start script, included in the page and run by `tests/python/test_docs_examples.py` |
| `docs/source/_templates/autosummary/` | page templates of the API reference |
| `docs/requirements.txt` | packages needed for a documentation build |

The API reference is generated from the NumPy-style docstrings in `python/fast_sddp/*.py`. The
extension module `fast_sddp._fast_sddp` is replaced by a mock during the build
(`autodoc_mock_imports` in `conf.py`), so the documentation builds without a compiler, Coin-OR or
a built extension. This works because importing the package makes no calls into the extension;
keep it that way (no module-level calls into `_fast_sddp`). Docstring examples are written in
doctest form and run against the real extension by `tests/python/test_docstring_examples.py`
(part of the Python test suite; every example runs with empty globals, so it must import what it
uses; examples that need polars or scipy are skipped when the package is missing). To run them
alone:

```bash
PYTHONPATH=python python3 -m unittest tests/python/test_docstring_examples.py
```

### Docstring conventions

NumPy style, rendered by napoleon. Every public class and function, and every public method and
property, has a docstring; classes and main methods have the sections that apply, in this order:
summary, extended description (what it does and when to use it), `Parameters` (type, default,
allowed values, units, sign conventions), `Returns` (for arrays: shape, dtype, and whether the
array is a copy or a view), `Raises`, `Warns`, `See Also`, `Notes` (algorithms, performance:
GIL release, threads, copies), `Examples`. Examples run as doctests when they take at most a
few seconds; otherwise (and for matplotlib) they are literal blocks (`::`) or carry
`# doctest: +SKIP`. Numbers that depend on the LP solver's last digits are not printed; examples
compare them or round them. Inside the package docstrings, cross-references use the names of
the `fast_sddp` namespace (`:class:`Lattice``), and module docstrings use the full path
(`:class:`~fast_sddp.Lattice``).

### Tutorials

The notebooks in `docs/source/tutorials/` are committed with their outputs, and every number in
their text is taken from those outputs. After a change to a notebook or to behaviour it shows,
re-execute it in place (in a virtual environment with the package importable, jupyter's
`nbclient` and `ipykernel`, matplotlib, pandas and polars) and update the text where numbers
changed:

```bash
cd docs/source/tutorials
PYTHONPATH=../../../python python -m nbconvert --to notebook --execute --inplace hydro_from_data.ipynb
```

`hydro_from_data.ipynb` prints its execution time in its last cell: 767 s for the stored outputs
(MSPPy's data and discount factor, an Apple M1 with other programs running). Its convergence check
uses a window of 100 iterations (`window_size=100`, as the user guide recommends for runs of
thousands of iterations). Its risk-neutral training stops after 4424 iterations and 11 tests
(37000 test paths), and the risk-averse policy of section 7.3 trains as many iterations. With the
default window of 20 the same check stopped it after 3827 iterations and 16 tests (50000 test
paths, 648 s for the notebook). All five tutorials were executed on the M1. Their stage LPs have
alternative optima, so on other machines cut counts, bounds in the last digits and, in the hydro
tutorial, the first-stage decisions can differ from the stored outputs. The hydro tutorial
reads its data, MSPPy's example data, from `cases/brazil/data/` (or from
`$FAST_SDDP_BRAZIL_DATA`).

(`python -m nbconvert` uses the environment's own nbconvert; `python -m jupyter nbconvert` runs the
first `jupyter-nbconvert` on the `PATH`, which can belong to another Python.)

`portfolio.ipynb` reads the data of MSPPy's portfolio example from `cases/portfolio/data/` (or
from `$FAST_SDDP_PORTFOLIO_DATA`). It treats the portfolio case of the benchmarks (all 100 stocks,
the product lattice of `Lattice.combine`) and prints 251 s in its last cell for the stored outputs
(an Apple M1 with 4 threads, with other programs running; Python 3.11 in a virtual
environment with nbconvert and ipykernel and the numpy, pandas and matplotlib versions of the benchmark
environment). It needs neither polars nor scipy.

## Building locally

In a virtual environment (never in the system Python):

```bash
python3 -m venv .venv-docs
.venv-docs/bin/pip install -r docs/requirements.txt
make -C docs html SPHINXBUILD="$PWD/.venv-docs/bin/sphinx-build"
open docs/_build/html/index.html          # macOS; xdg-open on Linux
```

`make -C docs html` runs `sphinx-build -W --keep-going -n`: every warning, including unresolved
cross-references, fails the build (all warnings are reported first). `make -C docs clean`
removes `docs/_build/` and the generated API pages (both are ignored by git). The intersphinx
links to the Python, NumPy, pandas, matplotlib, polars and SciPy documentation need network
access; without it the build reports warnings for those inventories. polars documents
`DataFrame` as a page rather than as an object of its inventory, so the type `polars.DataFrame`
is mapped to that page in `napoleon_type_aliases` (`conf.py`).

## Hosting

The documentation is hosted on GitHub Pages at <https://davidwozabal.github.io/fast_sddp/>.
`.github/workflows/docs.yml` builds the site (the requirements of `docs/requirements.txt`, mocked
extension, warnings are errors) and deploys it, on every push to `main` that changes `docs/`,
`python/fast_sddp/` or the workflow, and when started by hand (Actions tab -> docs -> Run
workflow). The public repository has Pages enabled with Settings -> Pages -> Build and deployment
-> Source: **GitHub Actions** (on a private repository Pages needs a paid plan). `README.md` and
`[project.urls]` in `pyproject.toml` link to the site, so that PyPI will too.

Still to do: a `pull_request` trigger of the build job (without the deploy job) would catch
documentation warnings in review, and the installation instructions for downloaded wheels in
`docs/source/installation.rst` are to be replaced once the wheels are on PyPI.
