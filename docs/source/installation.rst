Installation
============

:tt:`fast_sddp` consists of a C++ core, a compiled extension module (``fast_sddp._fast_sddp``) and the
Python package ``fast_sddp``. The only external library of the core is Coin-OR Clp (with CoinUtils),
which is always linked statically: an installed package has no run-time dependency on Coin-OR.

The Python dependencies are NumPy, pandas (summaries, simulations as data frames, CSV files) and
matplotlib (plots). pip installs them with the package. pandas and matplotlib are imported only when
a data frame or a plot is requested. `polars <https://pola.rs>`_ is optional: when it is installed,
simulations, lattices, samples and summaries can also be returned as polars data frames
(``to_polars``).

Requirements: Python 3.11 to 3.15 on Linux (x86_64 and aarch64, glibc 2.28 or newer), macOS 11
or newer (arm64 and x86_64) or Windows (x86_64).

Installing from PyPI
--------------------

PyPI has binary wheels for every supported platform and Python version:

.. code-block:: bash

   python3 -m pip install fast_sddp

The wheels contain the compiled extension with Clp, so no compiler and no further software are
needed.

The wheels are built with link-time and profile-guided optimization, like the fastest build from
source (below). They are compiled for the baseline processor of their platform, so a wheel runs
on every machine of its platform. A build that is tuned to one machine is made from source with
``FSDDP_NATIVE=1`` (below).

Installing the newest code
--------------------------

The newest code of the repository, which may be ahead of the release on PyPI, installs with

.. code-block:: bash

   python3 -m pip install git+https://github.com/davidwozabal/fast_sddp.git

or from a clone:

.. code-block:: bash

   git clone https://github.com/davidwozabal/fast_sddp.git
   cd fast_sddp
   python3 -m pip install .

Both build the package from source (next section).

Building from source
--------------------

A build from source compiles Coin-OR as well:

1. It takes the CoinUtils and Clp versions pinned in ``build/coin_versions.txt`` (the ones the
   wheels contain).
2. It downloads their sources from `github.com/coin-or <https://github.com/coin-or>`_.
3. It compiles them into ``.coin/`` in the source tree and links them statically into the
   extension.

This happens once per compiler and tuning. Later builds reuse it.

By default the build is the fastest one that the tools of the machine allow. With clang (clang-cl
on Windows) this is the build of the wheels:

1. Link-time optimization across Clp and :tt:`fast_sddp`.
2. Profile-guided optimization. The build first compiles an instrumented version and runs a
   training workload on it. It then compiles the final version with the profile of that run. The
   profile is kept in ``build/pgo/`` and reused until the sources change.

Without clang the build skips what the compiler cannot do and says so.

The first build takes a few minutes: about a minute for Coin-OR and a few more minutes for the
profile. With ``FSDDP_PGO=off`` in front of the command, a build takes about a minute.
``pip install -v .`` shows the progress.

The complete build instructions, including CMake and the options of the build scripts, are in
`docs/dev/BUILDING.md <https://github.com/davidwozabal/fast_sddp/blob/main/docs/dev/BUILDING.md>`_
of the repository.

Platforms
~~~~~~~~~

The commands are the same on every platform. The tools that the build needs differ:

macOS
   The Xcode command line tools (``xcode-select --install``). They contain Apple's clang,
   ``make``, ``tar``, ``curl`` and ``llvm-profdata``, so the build is the fastest one. The
   extension is built for the architecture of the machine and runs on macOS 11 or newer.

Linux
   A C/C++ compiler, ``make``, ``tar`` and ``curl``. If ``clang`` and ``clang++`` are on the
   ``PATH``, the build uses them, and with ``llvm-profdata`` it is the fastest one. Without clang
   the build uses the compiler of the Python installation, normally GCC. A GCC build has neither
   link-time optimization across Clp nor a profile. In one measurement on an x86_64 machine it
   trained about 5 % slower than the clang build.

Windows
   1. Visual Studio 2019 or newer, or its Build Tools, with the C++ workload.
   2. A CMake (3.18 or newer) on the ``PATH`` that knows that Visual Studio version. Visual
      Studio 2026 needs CMake 4.2 or newer.
   3. For the fastest build, the Visual Studio components "C++ Clang Compiler for Windows" and
      "MSBuild support for LLVM (clang-cl) toolset". The build then compiles with clang-cl.
      Without them it falls back to MSVC with a warning. The LP solves of an MSVC build are
      slower. ``FSDDP_WIN_COMPILER=clang-cl`` stops the build instead of falling back.
   4. PowerShell, which downloads and builds Coin-OR. ``make`` and ``curl`` are not needed, and
      no developer prompt is needed either.

   The Windows wheels also contain the allocator mimalloc, inside the extension only. A build
   from source uses mimalloc only if ``build\build_mimalloc_windows.ps1`` has built it before
   (into ``C:\coin\mimalloc``).

Development
~~~~~~~~~~~

1. For development, install the package editable and run the tests:

   .. code-block:: bash

      python3 -m pip install -e ".[test]"   # an editable install, with scipy
      python3 -m unittest discover -s tests/python

   The editable install compiles the extension into the source tree (``python/fast_sddp/``), so
   the tests and the scripts of the repository use the code as it is. After a change of the C++
   code, run the install again. ``FSDDP_PGO=off`` in front of it skips the profile-guided build,
   which makes a build about a minute long instead of a few minutes.

2. Build and run the tests of the C++ core with ``make test`` (macOS and Linux). On Windows they
   run through CMake (``docs/dev/BUILDING.md``).

3. The documentation builds without compiling the extension:

   .. code-block:: bash

      python3 -m pip install -r docs/requirements.txt
      make -C docs html            # writes docs/_build/html/index.html

   The workflow ``.github/workflows/docs.yml`` builds it on every push to ``main`` and publishes
   it at `davidwozabal.github.io/fast_sddp <https://davidwozabal.github.io/fast_sddp/>`_.

Options of the build
~~~~~~~~~~~~~~~~~~~~

The build reads these environment variables:

``FSDDP_PGO``
   Profile-guided optimization, with clang and clang-cl.

   1. ``auto`` (default): with a profile where the tools exist (clang or clang-cl,
      ``llvm-profdata`` and NumPy), else without one and with a message.
   2. ``on``: with a profile. The build stops if it cannot make one.
   3. ``off``: without a profile, for quick builds.

``FSDDP_NATIVE=1``
   Compile the extension and Coin-OR for the build machine (``-march=native`` or
   ``-mcpu=native``). The result may not run on other machines. The gain is small: Clp barely
   uses vector instructions, and on an Apple M1 no difference was measured.

``FSDDP_COMPILER``
   Linux only.

   1. ``auto`` (default): ``clang`` and ``clang++`` from the ``PATH`` if they exist and neither
      ``CC`` nor ``CXX`` is set.
   2. ``system``: the compiler of the Python installation, normally GCC.
   3. ``clang``: clang. The build stops without it.

``FSDDP_WIN_COMPILER``
   Windows only.

   1. ``auto`` (default): clang-cl if it is installed, else MSVC with a warning.
   2. ``clang-cl``: clang-cl. The build stops without it.
   3. ``msvc``: MSVC.

``COIN_PREFIX``
   An existing Coin-OR installation (static or shared CoinUtils and Clp) to use as it is, instead
   of the pinned build.

``COIN_SRC_DIR``, ``COIN_OFFLINE=1``
   Local Coin-OR sources (release tarballs or git clones of the coin-or repositories) for builds
   without network access. ``COIN_OFFLINE=1`` forbids the download. pip itself then needs
   ``--no-build-isolation`` (with ``setuptools>=77``, ``pybind11>=2.12``, numpy, pandas and
   matplotlib installed beforehand), since it otherwise downloads the build requirements first:
   ``COIN_SRC_DIR=$HOME/coin-tarballs COIN_OFFLINE=1 python3 -m pip install --no-build-isolation .``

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
