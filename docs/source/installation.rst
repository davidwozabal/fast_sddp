Installation
============

fast_sddp consists of a C++ core, a compiled extension module (``fast_sddp._fast_sddp``) and the
Python package ``fast_sddp``. The only external library of the core is Coin-OR Clp (with CoinUtils),
which is always linked statically: an installed package has no run-time dependency on Coin-OR.

The Python dependencies are NumPy, pandas (summaries, simulations as data frames, CSV files) and
matplotlib (plots). pip installs them with the package. pandas and matplotlib are imported only when
a data frame or a plot is requested. `polars <https://pola.rs>`_ is optional: when it is installed,
simulations, lattices, samples and summaries can also be returned as polars data frames
(``to_polars``).

Requirements: Python 3.11 to 3.15 on Linux (x86_64, aarch64; glibc 2.28 or newer), macOS 11 or
newer (arm64, x86_64) or Windows (x86_64).

Binary wheels
-------------

Binary wheels are built for every supported platform and Python version by the ``wheels``
workflow of the repository (``.github/workflows/wheels.yml``), with Clp linked statically and
the fastest build of the platform (link-time and profile-guided optimization, see
``docs/dev/BUILDING.md``). Once the package is published on PyPI, install it with

.. code-block:: bash

   python3 -m pip install fast_sddp

Until then, install it from the repository, which builds it from source (below):

.. code-block:: bash

   python3 -m pip install git+https://github.com/davidwozabal/fast_sddp.git

or download the wheel for your platform from the artifacts of a ``wheels`` workflow run (this
needs a GitHub account) and install the file:

.. code-block:: bash

   python3 -m pip install fast_sddp-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl

The wheels are compiled for the baseline of their platform (no ``-march=native``). Machine-tuned
builds are made from source (below).

Building from source
--------------------

The complete build instructions, including Windows, CMake and the wheel matrix, are in
``docs/dev/BUILDING.md`` of the repository.

A build from source compiles Coin-OR as well:

1. It takes the CoinUtils and Clp versions pinned in ``build/coin_versions.txt`` (the ones the
   wheels contain).
2. It downloads their sources from `github.com/coin-or <https://github.com/coin-or>`_.
3. It compiles them into ``.coin/`` in the source tree.

This happens once per compiler and tuning. Later builds reuse it.

It needs a C/C++ compiler, ``make``, ``tar`` and, for the download, ``curl``. On macOS the Xcode
command line tools and the system provide them. On Windows it needs Visual Studio 2019 or newer with
its C++ workload, preferably with its clang components, and a CMake that knows that Visual Studio
version.

The build takes a few minutes the first time (one to one and a half minutes for ``pip install .`` on
an Apple M1, of which Coin-OR takes 40 to 50 seconds).

In short, on macOS and Linux:

1. Build and install the package from the source tree:

   .. code-block:: bash

      python3 -m pip install .

   pip shows the progress of the Coin-OR build with ``pip install -v .``.

2. Or, for development, install the package editable and run the tests:

   .. code-block:: bash

      python3 -m pip install -e ".[test]"
      python3 -m unittest discover -s tests/python

   The editable install compiles the extension into the source tree (``python/fast_sddp/``), so
   Python uses the code of the repository as it is. After a change of the C++ code, run the
   install again. ``FSDDP_PGO=off`` in front of it skips the profile-guided build, which makes a
   build about a minute long instead of a few minutes.

3. Optionally, build and run the C++ tests: ``make test``.

Environment variables of the extension build:

``COIN_PREFIX``
   An existing Coin-OR installation (static or shared CoinUtils and Clp) to use as it is, instead
   of the pinned build.

``COIN_SRC_DIR``, ``COIN_OFFLINE=1``
   Local Coin-OR sources (release tarballs or git clones of the coin-or repositories) for builds
   without network access; ``COIN_OFFLINE=1`` forbids the download. pip itself then needs
   ``--no-build-isolation`` (with ``setuptools>=64``, ``pybind11>=2.12``, numpy, pandas and
   matplotlib installed beforehand), since it otherwise downloads the build requirements first:
   ``COIN_SRC_DIR=$HOME/coin-tarballs COIN_OFFLINE=1 python3 -m pip install --no-build-isolation .``

``FSDDP_NATIVE=1``
   Compile the extension and Coin-OR for the build machine (``-march=native`` or
   ``-mcpu=native``). The result may not run on other machines.

``FSDDP_MIMALLOC``
   1. ``auto`` (default): on Windows, a mimalloc prefix built by
      ``build/build_mimalloc_windows.ps1`` if present, ``C:\coin\mimalloc`` by default, linked
      inside the module only. On macOS and Linux, none.
   2. ``0``: never.
   3. On macOS and Linux, the path of a mimalloc prefix, object file or static archive.

   On macOS and Linux mimalloc is an opt-in for experiments: it gains about 1 %, and on macOS the
   object replaces the allocator of the whole Python process.

A machine-tuned installation from the source distribution, which carries the Coin-OR pin and build
scripts:

.. code-block:: bash

   FSDDP_NATIVE=1 python3 -m pip install --no-binary fast_sddp fast_sddp

Checking the installation
-------------------------

.. code-block:: python

   import fast_sddp
   print(fast_sddp.__version__)

   from fast_sddp import (DecisionProblem, DynamicOptimizer,
                          IndependentProcess, NormalDist)
   m = DecisionProblem()
   x = m.add_variable(0, "x", lb=0, ub=10, obj=1.0)
   y = m.add_variable(1, "y", lb=0, ub="D", obj=1.0)
   y <= x
   demand = IndependentProcess("D",
                               distribution=NormalDist(mean=5.0, std=1.0),
                               initial_state=5.0)
   opt = DynamicOptimizer(m, demand, nodes_per_stage=5, max_iterations=10)
   print(opt.solve(), opt.optimistic_bound())

Logging
-------

The core reports its progress (lattice construction, one line per summary row that
:paramref:`~fast_sddp.DynamicOptimizer.params.log_interval` selects) and warnings to the standard :mod:`logging` logger ``"fast_sddp"``.
Nothing is shown until logging is configured:

.. code-block:: python

   import logging
   logging.basicConfig(level=logging.INFO)

:func:`fast_sddp.set_log_level` selects which messages the core produces (0 warnings, 1 also
information, the default, 2 also debug messages).
