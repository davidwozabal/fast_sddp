# Building <samp>fast_sddp</samp>

<samp>fast_sddp</samp> is a C++17 core (`include/fsddp/`, `src/`) with a pybind11 extension module
(`python/src/_fast_sddp.cpp`) and a pure-Python layer (`python/fast_sddp/`). Its only external
library is Coin-OR Clp (with CoinUtils), which is always linked **statically**: the extension
module, the test binaries and wheels have no run-time dependency on Coin-OR.

There are three build descriptions for the same sources:

| File | Builds | Used for |
|------|--------|----------|
| `Makefile` | core library, C++ tests | C++ development on macOS and Linux |
| `setup.py` + `pyproject.toml` | Python extension, wheels, sdist | Python development, `pip`, cibuildwheel |
| `CMakeLists.txt` | core library, C++ tests (ctest), Python extension | all three platforms, IDEs, Windows development |

## 1. Coin-OR (CoinUtils and Clp)

Coin-OR is compiled by <samp>fast_sddp</samp>'s own build. One file, `build/coin_versions.txt`, pins
the CoinUtils and Clp sources; `build/build_coin_unix.sh` (macOS, Linux) and
`build/build_coin_windows.ps1` (Windows) build them as optimized static libraries. The Makefile,
`setup.py` (and with it `pip install .`) and `CMakeLists.txt` run these scripts themselves when no
`COIN_PREFIX` is given, and the CI and wheel workflows build through the Makefile and `setup.py`
(section 4). Local builds, CI and wheels therefore link the same Clp, built with the same flags.

### Versions

| Variant | CoinUtils | Clp | |
|---|---|---|---|
| `release` (default) | `releases/2.11.13` | `releases/1.17.11` | the latest releases of the stable branches, both of 2026-03-11 |
| `master` | `13b2520d` (2026-02-22) | `d5cb0dd3` (2026-02-27) | the master branches (Clp 1.18 development line) |

A ref is a release tag of the github.com/coin-or repositories or a full 40-character commit hash.
`COIN_VARIANT=master` selects the other variant for one build (the Makefile, `setup.py`, CMake and
the scripts read it); the `default` line of the file switches every route at once. `COINUTILS_REF`
and `CLP_REF` override the refs for experiments (the prefix name then starts with `custom`).

Release against master. Master branched off `stable/1.17` in June 2019; since then 302 commits
changed Clp's sources on master and 74 on the stable branch. The hot files differ substantially
(`ClpSimplex.cpp` +1253 lines, `ClpPackedMatrix.cpp` +2650, `ClpSimplexDual.cpp` 397 lines changed,
CoinUtils' `CoinFactorization1-4.cpp` about 1500 lines changed, partly reformatting). Some of
master's dual simplex fixes were backported into 1.17.11 (which equals the stable branch of
2026-01-11), others were not, for example "fix for nearly looping dual" (2024-09), "error that
showed up on difficult dual simplex" (2025-03), "clean up solves with possible dual
infeasibilities" (2025-05) and "a bit more cautious on declaring infeasible" (2025-08); master also
switches on long-standing experimental options (`CLP_CHECK_SCALING`, `CLP_MOVEMENT`, 2024-11).
Master's build system (BuildTools 0.8) installs the headers into `include/coin-or`, the releases'
into `include/coin`. Both variants pass all C++ and Python tests; on the nested-CVaR model of
`tests/python/test_robustness.py`, Clp 1.17.11 solves every stage LP at the first attempt, while
the master snapshot needs the recovery ladder once (same bound). The release stays the default
until a timing benchmark decides.

### How the scripts build

* Sources: the release tags hold project trees (`Clp/Clp/src` next to a top-level `configure`),
  so the CoinUtils package is placed inside the Clp tree and both are configured and built in
  one pass; the master branches hold one package each, so CoinUtils is built first and Clp
  against it. Both are installed into a staging directory and then copied into the prefix.
* Flags: `-O3 -fPIC -DNDEBUG`, plus `-fno-semantic-interposition` with GCC and
  `-mcpu=native`/`-march=native` with `NATIVE=1` (section 5); on Windows
  `/MD /O2 /Ob3 /Oi /Ot /Oy /GS- /EHsc /DNDEBUG`, with `-Native` also `/arch:AVX2`.
  LAPACK, BLAS, zlib, bzlib, readline and the optional third-party packages are disabled, so the
  archives depend only on the C++ runtime and libm.
* Checks: the generated makefiles must compile with `-O3`, and after the build every compile
  command in the build log must contain `-O3` (and the flags of a variant below); on Windows the
  generated projects must compile with `/O2`. Link-time optimization flags never reach the
  configure step (the script refuses them in `CFLAGS`, `CXXFLAGS` and `EXTRA_FLAGS`): an earlier
  Coin-OR build with `-flto` among its configure flags produced unoptimized code and LP solves 2.7
  times slower. With Apple clang 17 neither the configure step nor the final link reproduced
  this (configure keeps `-O3`; bitcode archives linked with or without `-O3` give the same
  optimized code), but the rule and the checks stay.
* Stamp: `<prefix>/share/fsddp-coin-stamp` records the refs, the compiler's version line, the
  system, the flags, the macOS deployment target and the build recipe, a hash of the script
  (Windows: toolset, the version of the Visual Studio installation used, flags and a hash of the
  script, `windows_toolset.ps1` and the CMake overlays). A second run with the same settings does
  nothing (`--force`, `COIN_REBUILD=1` or `-Rebuild` rebuild); a stamp that says `incomplete` (a copy into the prefix
  that did not finish) or describes other settings is rebuilt. A prefix that holds a Coin-OR
  installation without this stamp (for example a hand-made `/opt/coin`) is never replaced unless
  `--force` or `-Rebuild` is given.

### Repository-local prefixes

Without `COIN_PREFIX`, the build goes to `.coin/<variant>-<tuning>-<key>` in the repository
(gitignored): `<tuning>` is `native` or `portable` (plus `-lto`, `-pgogen` or `-pgo` for the
variants below) and `<key>` the first 10 hex digits of the SHA-256 of the stamp text. Each
combination of versions, compiler, flags and build recipe has its own prefix, so routes with the
same settings share one build, and a changed pin, compiler, flag or build script builds into a
new directory instead of reusing a stale one. Typical prefixes on a Mac:

| Route | Tuning | Prefix |
|---|---|---|
| `make` (`NATIVE=1` by default) | native | `.coin/release-native-<key>` |
| `setup.py`, `pip install .`, CMake (`FSDDP_NATIVE=0` by default) | portable | `.coin/release-portable-<key>` |

`make coin` builds the prefix of the current settings explicitly, `make coin-info` prints the
prefix and its stamp, `make coin-clean` removes all repository-local builds (not the downloaded
sources and not `.coin/mimalloc`). `COIN_ROOT` moves the root directory (the wheel workflow uses it to put the build of
the Linux container into the cached workspace). `bash build/build_coin_unix.sh --print-prefix`
(Windows `-PrintPrefix`) prints the prefix of the current environment without building.

### Sources and offline builds

The scripts look for the sources of each package in this order:

1. `COINUTILS_SRC`, `CLP_SRC`: a tarball, a git clone or a source tree for one package (an
   error if it cannot provide the ref);
2. `COIN_SRC_DIR`: a tarball `<Repo>-<ref>.tar.gz` (the ref with `/` replaced by `-`, as in
   `Clp-releases-1.17.11.tar.gz`) or a directory `<Repo>/`, which may be a git clone holding the
   ref (exported read-only with `git archive`, so uncommitted changes and build files in the
   clone do not matter) or an unpacked source tree (for release tags its `configure.ac` version
   is checked);
3. the download cache `.coin/src` (`<COIN_ROOT>/src`);
4. a download from `https://github.com/coin-or/<Repo>/archive/...` into that cache, unless
   `COIN_OFFLINE=1`.

Examples:

```bash
COIN_SRC_DIR=$HOME/git/coin make test              # clones of github.com/coin-or/{CoinUtils,Clp}
COIN_SRC_DIR=$HOME/coin-tarballs COIN_OFFLINE=1 python3 -m pip install --no-build-isolation .
```

The release tags must be present in such a clone (`git fetch --tags`); otherwise the script falls
back to the cache or a download (and stops with `COIN_OFFLINE=1`). Without network access, pip
needs `--no-build-isolation` and the build requirements installed in the interpreter beforehand
(`setuptools>=77`, `pybind11>=2.12`, and the runtime dependencies numpy, pandas and matplotlib):
with build isolation pip first downloads the build requirements from the package index, before
`setup.py` runs.

### An existing prefix

`make COIN_PREFIX=/opt/coin test`, `COIN_PREFIX=/opt/coin python3 setup.py build_ext --inplace` and
`cmake -DCOIN_PREFIX=/opt/coin` use the given prefix as it is, whether these scripts built it or
not (the Makefile also reads the system libraries from its pkg-config files, for example
`-lz -lbz2 -framework Accelerate`). `setup.py` and CMake print the versions from its stamp, or that
they are unknown; `make coin-info COIN_PREFIX=...` does the same. The scripts build into a given
prefix as well:

```bash
bash build/build_coin_unix.sh $HOME/coin                      # sudo if the prefix is not writable
NATIVE=1 COIN_VARIANT=master bash build/build_coin_unix.sh $HOME/coin-master
```

```powershell
powershell -ExecutionPolicy Bypass -File build\build_coin_windows.ps1 -Prefix C:\coin
powershell -ExecutionPolicy Bypass -File build\build_coin_windows.ps1 -Toolset MSVC   # not clang-cl
powershell -ExecutionPolicy Bypass -File build\build_coin_windows.ps1 -VsInstance "C:\Program Files\Microsoft Visual Studio\2022\Community"
```

Further variables of `build_coin_unix.sh`: `COIN_WORK_DIR` (keep the sources, build trees and the
build log there), `CC`, `CXX`, `EXTRA_FLAGS`, `JOBS`, `SUDO`, `COIN_VERBOSE=1` (compiler output on
the terminal; it always goes to the build log, whose last lines are shown when the build fails).
Requirements: a C/C++ compiler (the Xcode command line tools on macOS), `make`, `tar`, and `curl`
unless all sources are local.

### Build time

On the M1 (8 cores, other jobs running): the release pair 39-53 s (the upper end with the
download), the master pair 36 s, each variant below 41-46 s. From a clean checkout, `make test`
takes 60-70 s (Coin-OR, then library and tests) and `pip install .` about one minute with local
sources (Coin-OR 39 s, the extension about 25 s; about 1.5 minutes with the download and a loaded
machine); later builds reuse the prefix.

### The default: the fastest build (clang, LTO across Clp and <samp>fast_sddp</samp>, profile-guided optimization)

Run time counts, build time does not. On macOS and Linux every route builds
the fastest variant by default where the tools exist: clang, Coin-OR compiled to ThinLTO bitcode
and linked with LTO across Clp and <samp>fast_sddp</samp>, and profile-guided optimization (PGO) of both. On
Windows `setup.py` builds the same variant with clang-cl and lld-link (below). On
the Brazilian case (K = 100, 300 iterations, 4 threads, Linux x86-64 cloud machine,
measured with an earlier version of the case, before its switch to MSPPy's data) this build trains 5.3 % faster than GCC's default build (CPU time 6.8 % lower;
clang without LTO across Clp 1.5 %, with it 1.6 %), on the M1 1.9 %; every variant gives
the same results.

* `COIN_LTO` (`setup.py`, the Makefile; `FSDDP_COIN_LTO` in CMake): Coin-OR is compiled to ThinLTO
  bitcode (`-flto=thin` added to the compiler commands of the make step), so that the link of the
  extension (`FSDDP_LTO=1`) or of the C++ tests (`LTO=1` follows `COIN_LTO`) optimizes across Clp
  and <samp>fast_sddp</samp>, for example inlining Clp's accessors into the stage LP code. On by
  default with clang; `COIN_LTO=0` builds ordinary archives (GCC always does). Besides the
  compile-command check, the script turns `ClpSimplexDual.o` of the archive into LLVM IR and stops
  if any function carries `optnone` (the attribute of code compiled at `-O0`), except the hook
  `__llvm_profile_runtime_user` that Apple's clang defines, always `optnone`, in every unit of an
  instrumented build (`COIN_PGO=generate`). The C++ tests link with a ThinLTO cache
  (`build/lto-cache`, macOS). On Windows (`setup.py` with clang-cl and lld-link)
  `build_coin_windows.ps1` compiles Coin-OR with `-flto=thin` and archives it with `llvm-lib`
  (MSBuild's `LibToolExe` and `LibToolPath`, given on its command line), since `lib.exe` cannot read
  bitcode. The link of the extension runs the LTO code generation at `/opt:lldlto=3`, as `-O3` does
  on macOS and Linux.
* PGO (`setup.py`, `FSDDP_PGO=auto`, the default): before the build, `setup.py` looks for
  `build/pgo/auto-<key>.profdata`, where the key hashes the compiler version, the tuning, the
  Coin-OR pin and build recipe, the C++ sources, the workload, the case it runs
  (`cases/brazil/case.py` and the CSV files of its data) and the modules of the Python package.
  If it is missing, a nested
  `setup.py build_ext` builds the extension and Coin-OR instrumented (`FSDDP_PGO=generate`,
  `COIN_PGO=generate`) into `build/pgo/auto-<key>/`, `build/pgo_workload.py` runs on that build
  (Brazilian case: lattice with 50 nodes per stage, 150 risk-neutral iterations and a
  simulation, 30 iterations with experience replay, 40 iterations of nested CVaR; about five
  minutes on four cores with an earlier version of the case, not yet timed with MSPPy's data),
  and `llvm-profdata` (the one of the compiler's LLVM; `LLVM_PROFDATA` overrides) merges the raw
  profiles. The build then uses the profile (`-fprofile-instr-use`) for the extension and for
  Coin-OR (its own prefix per profile). Later builds of the same sources and settings reuse the
  profile, so only a source change pays the cycle again. On Windows the instrumented link adds
  the profile runtime of clang-cl's LLVM (`clang_rt.profile*.lib` under `lib\clang\<version>\lib`),
  and `llvm-profdata` must be the one next to clang-cl or one of the same major version (a newer
  LLVM can write an indexed profile that clang-cl cannot read).
  Without clang (clang-cl on Windows), `llvm-profdata` or numpy, or if a step fails, `auto` builds without a profile
  and says why; `FSDDP_PGO=on` requires the profile (the wheels), `off` skips it (quick
  development builds), `generate` and `use:<file>` are the two halves by hand.
  `bash build/build_pgo.sh` removes the profiles and builds in place with `FSDDP_PGO=on`. The
  Makefile and CMake take a profile made this way (`make PGO=build/pgo/auto-<key>.profdata`,
  `-DFSDDP_PGO_PROFILE=...`; the same compiler), but make none themselves: the workload runs the
  Python package.
* Compiler (`setup.py`, Linux): `FSDDP_COMPILER=auto` (default) builds with `clang` and `clang++`
  from the PATH unless `CC` or `CXX` is set; `system` keeps the compiler of the Python build
  (normally GCC), `clang` requires clang. macOS uses Apple's clang, Windows clang-cl (below).

### Windows

Requirements: Visual Studio 2019 or newer, or its Build Tools (GitHub's `windows-latest` runners
have Visual Studio 2026), with the C++ workload and, for the default compiler, the components
"C++ Clang Compiler for Windows" and "MSBuild support for LLVM (clang-cl) toolset" (preinstalled
on GitHub's Windows runners); a CMake on the PATH (3.18+) that knows that Visual Studio version
(Visual Studio 2026 needs CMake 4.2 or newer); git only for `COIN_SRC_DIR` clones. The script
replaces the Coin-OR build systems with the CMake files in `build/cmake_overlays/`, which compile
every `src/*.cpp` that the autotools build puts into the libraries, for the release and the
master layout alike.

No Visual Studio version is written into the scripts (`build/windows_toolset.ps1`, shared with
the mimalloc script). They take the installation given with `-VsInstance`, else the newest one
with the x64 C++ tools, prereleases included, found with vswhere (the query setuptools uses to
select the extension's compiler). `setup.py` passes the installation of the MSVC that setuptools
selected, `CMakeLists.txt` the instance of its Visual Studio generator or of the developer prompt
it runs in (`VSINSTALLDIR`), so Coin-OR and the extension come from the same installation. The
build goes through the Visual Studio generator of that installation's major version, as the CMake
on the PATH names it (`Visual Studio 17 2022`, `Visual Studio 18 2026`, ..., read from
`cmake -E capabilities`), pinned to the installation with `CMAKE_GENERATOR_INSTANCE`; no
developer prompt is needed, and a CMake older than the Visual Studio stops with a message naming
the generators it knows. The toolset is `ClangCL` (clang-cl) when the installation has both
clang components, else MSVC with a warning (section 5); `-Toolset ClangCL` without them is an
error. The libraries contain no link-time-optimization objects, so they link into an extension
built by clang-cl or MSVC alike. `setup.py` passes `-Native` with `FSDDP_NATIVE=1`,
`-Toolset ClangCL` with `FSDDP_WIN_COMPILER=clang-cl` and `-Toolset MSVC` with
`FSDDP_WIN_COMPILER=msvc`; CMake passes `-Toolset MSVC` when it compiles with MSVC. For the
release layout the overlays compile the same files as the explicit lists they had before (checked
against the sources and against the libraries' Visual Studio projects).

**clang-cl: preferred locally, required for the wheels.** A developer build (`FSDDP_WIN_COMPILER`
unset or `auto`, the scripts' default `-Toolset auto`) takes clang-cl when it is installed and
otherwise falls back to MSVC with a warning, so that a machine without the clang components still
builds. The Windows wheels must not fall back silently: a runner image without the clang
components would give wheels with MSVC code, whose LP solves are slower, and a passing run.
`pyproject.toml` therefore requests clang-cl explicitly everywhere: `before-all` runs
`build_mimalloc_windows.ps1 -Toolset ClangCL`, the environment sets `FSDDP_WIN_COMPILER=clang-cl`,
with which `setup.py` builds Coin-OR with `-Toolset ClangCL` and stops if it finds no clang-cl
for the extension (or, with `FSDDP_LTO=1`, no `lld-link` next to it), and the cache-key step of
`wheels.yml` asks `build_coin_windows.ps1 -Toolset ClangCL -PrintPrefix`. Each of these fails on
a runner without the components. A local build that must use clang-cl does the same:

```powershell
$env:FSDDP_WIN_COMPILER = "clang-cl"; python setup.py build_ext --inplace   # stops without clang-cl
```

### mimalloc

```bash
bash build/build_mimalloc_unix.sh                  # into .coin/mimalloc ($COIN_PREFIX/mimalloc if COIN_PREFIX is set)
bash build/build_mimalloc_unix.sh $HOME/coin/mimalloc
```

```powershell
powershell -ExecutionPolicy Bypass -File build\build_mimalloc_windows.ps1            # into C:\coin\mimalloc
powershell -ExecutionPolicy Bypass -File build\build_mimalloc_windows.ps1 -Toolset ClangCL   # as the wheels: no MSVC fallback
```

Pinned release `v3.4.5`, built with CMake (3.18+). On macOS the prefix receives `lib/mimalloc.o`
(the configuration of Homebrew's mimalloc), on Linux `lib/libmimalloc.a` and on Windows
`lib\mimalloc.lib` (static, no malloc override) plus the headers; section 5 explains the
difference. Only the Windows build uses it by default: `setup.py` picks up the script's default
prefix there (`MIMALLOC_PREFIX`, else `<COIN_PREFIX>\mimalloc`, else `C:\coin\mimalloc`). On macOS
and Linux the Python extension uses
the system allocator, and mimalloc is an explicit opt-in (`FSDDP_MIMALLOC=<prefix or file>`,
for experiments; section 5 has the reason). The Makefile's C++ test executables still link it
when present (no Python involved): from the script's default prefix (`MIMALLOC_PREFIX`, else
`<COIN_PREFIX>/mimalloc` for a given `COIN_PREFIX`, else `<COIN_ROOT>/mimalloc`, i.e.
`.coin/mimalloc`, which lies outside the hash-named Coin-OR prefixes and survives a new Coin-OR
build), on macOS else Homebrew's `mimalloc.o`.

## 2. Developer builds

### C++ (Makefile, macOS and Linux)

```bash
make test                         # pinned Coin-OR (first time), library + tests, then run all tests
make COIN_VARIANT=master test     # the master variant of build/coin_versions.txt
make COIN_PREFIX=$HOME/coin test  # an existing Coin-OR prefix
make NATIVE=0 test                # portable code, fast_sddp and Coin-OR (default NATIVE=1: -mcpu/-march=native)
make COIN_LTO=0 test              # Coin-OR as ordinary archives (default with clang: ThinLTO bitcode)
make PGO=build/pgo/auto-<key>.profdata test   # with a profile of setup.py's PGO build (clang)
make MIMALLOC=0 test              # without mimalloc (macOS default: Homebrew's mimalloc.o if installed;
                                  # the test executables only, the Python extension is not affected)
make MIMALLOC=/path/mimalloc.o    # any mimalloc object file
make coin                         # only the pinned Coin-OR of these settings
make coin-info                    # its prefix and stamp
make clean                        # fast_sddp's objects and binaries (Coin-OR stays)
make coin-clean                   # all repository-local Coin-OR builds (the downloads stay)
```

The Makefile tracks header dependencies (`-MMD`) and rebuilds everything when the compiler, the
flags or the Coin-OR prefix change (`build/obj/config.txt`, rewritten only when its text changes).
It runs `build/build_coin_unix.sh` for the repository-local prefix on every invocation (a no-op
when the prefix holds the build), and nothing at parse time: `make -n` builds nothing. It reads the
system libraries Coin-OR needs from `<prefix>/lib/pkgconfig/{coinutils,clp}.pc` (for example
`-lz -lbz2 -framework Accelerate` for a prefix built with those packages; nothing beyond `-lm` for
the builds of section 1) and accepts both header layouts (`include/coin-or` and `include/coin`).
Paths with spaces do not work in make, so `COIN_ROOT` and `COIN_PREFIX` must not contain any (the
default `.coin` is relative).

### Python extension (setup.py)

```bash
python3 -m pip install -e ".[test]"   # editable: the extension lands in python/fast_sddp/
python3 -m unittest discover -s tests/python
```

The editable install runs `setup.py build_ext` and puts the compiled extension next to the
package's sources, so Python uses the source tree. Without an install, build in place and tell
Python where the package is, since it lives in `python/` and not at the repository root:

```bash
python3 setup.py build_ext --inplace                 # the fastest build (section 1), profile made once
FSDDP_PGO=off python3 setup.py build_ext --inplace   # quick development build without PGO
PYTHONPATH=python python3 -m unittest discover -s tests/python
```

Environment variables:

| Variable | Meaning |
|----------|---------|
| `COIN_PREFIX` (alias `CLP_PREFIX`) | An existing Coin-OR prefix, used as it is. Static archives are preferred; with shared libraries only (distribution packages, `COIN_PREFIX=/usr`) the extension links them dynamically. Default: the pinned Coin-OR, built for the compiler and `FSDDP_NATIVE` setting of the extension into `.coin/` (section 1); the variables of the build scripts apply (`COIN_VARIANT`, `COIN_SRC_DIR`, `COINUTILS_SRC`, `CLP_SRC`, `COIN_OFFLINE`, `COIN_ROOT`, `JOBS`). |
| `FSDDP_NATIVE=1` | Tune for the build machine (`-mcpu=native` on arm64, `-march=native` on x86-64; on Windows `-march=native` through clang-cl, `/arch:AVX2` with MSVC), the extension and the Coin-OR it builds. Default off, so that the result runs on any machine of the platform. |
| `FSDDP_LTO` | `1` (default): link-time optimization of the extension's own sources (`-flto=thin` with clang, `-flto=auto` with GCC, `-flto=thin` plus `lld-link` with clang-cl, `/GL` plus `/LTCG` with MSVC). `0`: none. Coin-OR enters as machine code unless `COIN_LTO=1`. |
| `FSDDP_COMPILER` | Linux: `auto` (default) clang and clang++ from the PATH unless `CC` or `CXX` is set; `system` the compiler of the Python build; `clang` required (section 1, the default). |
| `COIN_LTO` | (clang, macOS and Linux) the Coin-OR built here is ThinLTO bitcode, so that the link optimizes across Clp and <samp>fast_sddp</samp>. `auto` (default): with clang and `FSDDP_LTO=1`; `1` required; `0` ordinary archives (section 1). |
| `FSDDP_PGO` | (clang, macOS and Linux) profile-guided optimization of the extension and of the Coin-OR built here: `auto` (default) the profile of `build/pgo/auto-<key>.profdata`, made first when missing, or none with a message where impossible; `on` required; `off` none; `generate` (instrumented) or `use:<file.profdata>` by hand (section 1). `LLVM_PROFDATA` names llvm-profdata. |
| `FSDDP_MIMALLOC` | `auto` (default): Windows: the prefix `<COIN_PREFIX>\mimalloc` if it holds a build of `build_mimalloc_windows.ps1`, else nothing; macOS and Linux: nothing (system allocator). `0`: never. A directory: a prefix of `build_mimalloc_*` (the build stops if it is incomplete; on Windows its stamp file must say `kind=static-no-override`). A file (macOS and Linux only): an object file or static archive that defines `operator new`/`delete` itself (archives are linked whole, since their `operator new`/`delete` are otherwise dropped). **On macOS and Linux mimalloc is an opt-in for experiments**: it gains about 1 %, and on macOS the object replaces the malloc zone of the whole Python process; such a build crashed on `import matplotlib.pyplot; import fast_sddp` before the extension had a pybind11 registry of its own (section 5). On macOS the build prints a warning. |
| `FSDDP_WIN_COMPILER` | Windows: `auto` (default): clang-cl for the extension (the clang of the Visual Studio installation whose MSVC setuptools selected first, then that of other Visual Studio installations, `C:\Program Files\LLVM`, the PATH, or the directory in `FSDDP_LLVM_DIR` before all of them; MSVC with a warning if none is found, and LTO off with a warning if `lld-link` is missing) and Coin-OR with `-Toolset auto`. `clang-cl`: the same, required: Coin-OR with `-Toolset ClangCL`, and the build stops instead of falling back (set for the wheels; section 1, Windows). `msvc`: MSVC for both. |
| `FSDDP_EXTRA_COMPILE_ARGS` | Further compiler arguments, appended last (experiments, for example `-O2`). |

The build prints the Coin-OR prefix and versions, the chosen allocator, compile and link
arguments (lines starting with `fast-sddp:`). A change of any of them (another `COIN_PREFIX` or
`COIN_VARIANT`, a flag) rebuilds the whole extension: setuptools only compares time stamps, so
`setup.py` writes the configuration to `fast_sddp-build-config.txt` in the build directory
whenever it changes and makes the extension depend on it and on the Coin-OR archives. setuptools'
own build products go to `build/py/` (an sdist leaves out its build directory, and `build/` also
holds the Coin-OR pin and scripts that the sdist must carry, see `MANIFEST.in`).

On macOS the extension targets macOS 11.0 and is built for the machine's architecture only (a
universal2 python.org interpreter would otherwise compile everything twice); the wheel tag names
that architecture. The Coin-OR archives must target the same or an older macOS version
(`build_coin_unix.sh` uses `MACOSX_DEPLOYMENT_TARGET`, default 11.0).

Wheels for local use: `python3 -m pip wheel . --no-deps -w wheelhouse` (add
`--no-build-isolation` to use the interpreter's setuptools and pybind11).

### CMake (all platforms)

```bash
cmake -S . -B build-cmake                                    # add -G Ninja if preferred
cmake --build build-cmake --config Release -j
ctest --test-dir build-cmake -C Release --output-on-failure
```

The configure step builds the pinned Coin-OR (or finds it) in `.coin/` for the compilers and the
`FSDDP_NATIVE` setting of the build, by calling `build_coin_unix.sh` or `build_coin_windows.ps1`;
`-DCOIN_PREFIX=<dir>` (or the environment variable) uses an existing prefix instead. A change of
`build/coin_versions.txt` re-runs the configure step. Options: `FSDDP_NATIVE` (OFF,
<samp>fast_sddp</samp> and the Coin-OR it builds), `FSDDP_LTO` (ON: link-time optimization of
<samp>fast_sddp</samp>'s targets), `FSDDP_BUILD_TESTS`, `FSDDP_BUILD_PYTHON` (ON),
`FSDDP_PYTHON_INPLACE` (OFF: the module goes to `build-cmake/python/fast_sddp/`; ON: into
`python/fast_sddp/`), `FSDDP_MIMALLOC` (path). pybind11 is taken from the Python interpreter CMake
finds (`-DPython_EXECUTABLE=...` selects one; `pip install pybind11` provides it). The tests run in
`build-cmake/testrun/`.

## 3. Wheels and binaries

Wheels are built with [cibuildwheel](https://cibuildwheel.pypa.io) from the settings in
`[tool.cibuildwheel]` of `pyproject.toml`:

| Platform | Runner | Wheels |
|----------|--------|--------|
| Linux x86_64 | `ubuntu-latest`, manylinux_2_28 container | cp311–cp315 `manylinux_2_28_x86_64` |
| Linux aarch64 | `ubuntu-24.04-arm`, manylinux_2_28 container | cp311–cp315 `manylinux_2_28_aarch64` |
| macOS arm64 | `macos-15` | cp311–cp315 `macosx_11_0_arm64` |
| macOS x86_64 | `macos-15-intel` | cp311–cp315 `macosx_11_0_x86_64` |
| Windows x86_64 | `windows-latest` | cp311–cp315 `win_amd64` |

That is 25 wheels per release (5 Python versions x 5 platforms) plus the sdist. One manylinux
wheel per Python version and architecture covers practically all Linux distributions: manylinux_2_28
needs glibc 2.28 or newer (Debian 10+, Ubuntu 18.10+, RHEL/Alma/Rocky 8+, Fedora 29+); Coin-OR is
inside the extension, and the manylinux toolchain plus `auditwheel` keep the remaining dependencies
(glibc, libstdc++, libm) within that baseline, so no per-distribution builds are needed. musl distributions (Alpine) would need extra `musllinux` wheels and are skipped.

Each job builds the extension for every Python version (LTO; clang-cl and module-local mimalloc on
Windows, the system allocator on macOS and Linux; section 5); for the first one `setup.py` builds
the pinned Coin-OR with portable flags into `.coin/`, as in a developer build (section 1), and
the other Python versions reuse it. The wheels of all platforms are the fastest build of section 1
with `FSDDP_PGO=on` (a missing tool fails the job): Coin-OR as ThinLTO bitcode and profile-guided
optimization, the profile made by the first wheel of the job (instrumented build and
`build/pgo_workload.py`, a few minutes; numpy is a build requirement for it) and reused by the
others. On Linux `before-all` runs `build/manylinux_clang.sh`, which installs clang, llvm
(llvm-profdata) and lld from the image's package manager; the wheels are built with clang
(`FSDDP_COMPILER=clang`) and linked with lld (`LDFLAGS=-fuse-ld=lld`, which also reaches the
Coin-OR build). The Windows wheels are made the same way with clang-cl and lld-link (Coin-OR
through `build_coin_windows.ps1` with `COIN_LTO=1` and `COIN_PGO`). On GitHub's `windows-latest`
runner (Visual Studio 2026, whose clang is version 22, in November 2026) the Windows job took
22 minutes: 11 for the first wheel with its test (the profile, Coin-OR instrumented and
optimized, the extension) and under 2 for each further one. Since cibuildwheel 4, `delvewheel`
repairs the Windows wheels: it copies DLLs that the extension needs and Windows does not always
provide into the wheel, which is `msvcp140.dll`, the C++ runtime (Coin-OR and mimalloc are
linked statically). On Windows `before-all` builds mimalloc into
`C:\coin\mimalloc`, and clang-cl is required: Coin-OR, mimalloc and the extension are built with
it, or the job fails (section 1, Windows). The Linux builds run in a manylinux container, which
sees the runner's file system under `/host`; the workflow sets `COIN_ROOT` to the workspace's `.coin` under `/host`
(passed into the container by `environment-pass`), so that the cache step finds the build. The
job then installs each wheel into a clean
environment and runs `build/wheel_smoke_test.py`: `import matplotlib.pyplot` before `fast_sddp`
(the order that once crashed, section 5), then a tiny SDDP solve with two threads. On macOS it
also requires that no malloc zone named `mimalloc` is registered in the process. On Windows the
solve runs in a child process started with `MIMALLOC_VERBOSE=1`, which must print the start-up
banner of the pinned mimalloc (`FSDDP_EXPECT_MIMALLOC=3.4.5` in the Windows `test-environment`;
keep it in step with the tag in `build/build_mimalloc_windows.ps1`). After the smoke test the
job runs `tests/python/test_random_streams.py` against the wheel: the first draws of fixed seeds
must equal the values pinned in the test, which are the same on every platform,
and the samplers are checked statistically. Locally, with Docker for Linux: `pipx run cibuildwheel --platform linux`.
`build/manylinux_prereqs.sh` (a static libstdc++ for the container) is needed only for a Linux
wheel with the mimalloc opt-in.

The Linux and Windows parts of this configuration (manylinux build, mimalloc with the
module-local override on Windows, clang-cl and lld-link through setuptools) were written without
access to such machines; the workflow runs are their test.

The wheels never use `-march=native`. Users who want machine-tuned code build from source:
`FSDDP_NATIVE=1 pip install --no-binary fast_sddp fast_sddp` (the sdist carries the Coin-OR pin and
scripts, so this builds a native Coin-OR as well), or `make NATIVE=1` for the C++ binaries.

## 4. GitHub Actions

Three workflows in `.github/workflows/`:

* `ci.yml` — Linux: runs the C++ tests through the Makefile (which builds the pinned Coin-OR,
  portable, `NATIVE=0`), builds the extension in place with the wheel configuration (LTO, system
  allocator; `setup.py` finds the same Coin-OR prefix), checks that it exports
  only `PyInit__fast_sddp`, runs the Python tests (including the import-order test,
  `tests/python/test_import_order.py`) and the smoke test. Runs on every push to `main`, on pull
  requests and on demand.
* `wheels.yml` — the wheel matrix above and the sdist; the results are attached to the workflow run
  as artifacts (`wheels-<platform>`, `sdist`). Runs on demand and when a tag `v*` is pushed. It does
  not run on ordinary pushes: the 25 wheels are needed for releases only, and macOS runner minutes are billed at a high multiple on
  private repositories (ten times the Linux rate, Windows twice; public repositories are free).
  A manual run builds the platforms of its input `platforms` (default `all`; names or prefixes
  of `linux-x86_64`, `linux-aarch64`, `macos-arm64`, `macos-x86_64`, `windows-amd64` and `sdist`,
  separated by commas or spaces): `gh workflow run wheels.yml --ref <branch> -f platforms=windows`
  tests a Windows fix without starting the other runners. A first job (`plan`) turns the input
  into the matrix, so unselected platforms cost nothing. The sdist job checks the metadata with
  `twine check --strict`, the check PyPI makes before it accepts a file. A tag pushed to
  `davidwozabal/fast_sddp` also uploads the wheels and the sdist to PyPI (job `publish`, below).
* `docs.yml` — builds the Sphinx documentation and publishes it to GitHub Pages
  (<https://davidwozabal.github.io/fast_sddp/>). Runs on every push to `main` and on demand (see
  `docs/dev/DOCUMENTATION.md`).

`ci.yml` and `wheels.yml` call the same entry points as a developer build (the Makefile and
`setup.py`, which run the Coin-OR scripts); no version numbers or flags are repeated in the
workflows. Both cache the directory `.coin` (and on Windows `C:\coin\mimalloc`) under a key that
names the compiler: `ci.yml` and the macOS and Windows wheel jobs use the name of the prefix the
host builds (`build_coin_unix.sh --print-name`, `build_coin_windows.ps1 -PrintPrefix`: a hash of
versions, compiler, flags and build recipe), the Linux wheel jobs the cibuildwheel version (which
pins the manylinux image and its compiler); `wheels.yml` adds the hash of the pin, the build
scripts and the overlays. A runner or image update therefore gives a new key, and the new build
is saved under it (`actions/cache` does not save again after an exact key hit, so a key without
the compiler would keep restoring the old prefix and rebuild Coin-OR in every run). Inside
`.coin` each prefix is named by the hash of its stamp, so even a restored cache with other
contents is never used for a different build.

Starting a workflow from the GitHub web interface: open the repository, select the **Actions** tab,
choose **wheels** (or **ci**) in the list on the left, click **Run workflow** (top right of the run
list), pick the branch and confirm with the green **Run workflow** button. When the run has finished,
open it; the artifacts are listed at the bottom of the summary page and download as zip files.

Linux aarch64 uses the native `ubuntu-24.04-arm` runner. If that runner is not available to the
repository, replace it with `ubuntu-latest` and emulation: add a step
`uses: docker/setup-qemu-action@v4` with `platforms: arm64` before cibuildwheel and set
`CIBW_ARCHS_LINUX: aarch64` (several times slower).

The actions are on their current major versions, all of which run on Node 24: checkout v7,
setup-python v7, cache v6, upload-artifact v7, download-artifact v8, upload-pages-artifact v5 and
deploy-pages v5. GitHub marks actions on older Node versions as deprecated in the run
annotations, which is the signal to move to the next major version
(`gh api repos/actions/<name>/releases/latest`). `pypa/gh-action-pypi-publish` is used at its
branch `release/v1`, as its documentation recommends.

### Publishing on PyPI

The job `publish` of `wheels.yml` uploads the wheels and the sdist of a pushed tag `v<version>` to
PyPI by trusted publishing. PyPI accepts the files because the job's OIDC token says that they come
from the workflow `wheels.yml` of `davidwozabal/fast_sddp` in the environment `pypi`. No password or
token is stored on GitHub. Before the upload, the workflow checks three things:

1. The run is in `davidwozabal/fast_sddp`. A tag in another copy of the repository builds the
   wheels without publishing them.
2. The tag equals `__version__` of `python/fast_sddp/__init__.py`, so `v0.1.0` for `0.1.0`.
   Otherwise the plan job stops the run before any build.
3. Every wheel job and the sdist job succeeded, and all 25 wheels and the sdist are there.
   Otherwise nothing is uploaded.

The action `pypa/gh-action-pypi-publish` checks the metadata once more (`twine check`) and uploads
the files. PyPI takes a file name only once, even after a deletion, so a version can be uploaded
only once. There is no dry run on TestPyPI, which needs an account of its own. The full wheel run
before the tag (release step 2) and the `twine check` of every sdist job take its place.

One-time setup on PyPI, by the owner of the account:

1. Log in at <https://pypi.org/manage/account/publishing/> (two-factor authentication on, email
   address verified).
2. Add a pending publisher of type GitHub: PyPI project name `fast_sddp`, owner and repository
   those of `davidwozabal/fast_sddp`, workflow `wheels.yml`, environment `pypi`. The first upload
   creates the project and turns the pending publisher into its publisher.
3. Optional: a required reviewer for the environment `pypi` (GitHub: Settings -> Environments ->
   `pypi`), so that the job `publish` waits for an approval in the run. Without it GitHub creates
   the environment at the first run.

A release:

1. Set the version in `python/fast_sddp/__init__.py`. The README is also the project description
   on PyPI, so a change of it reaches PyPI only with a release. Its links into the repository are
   relative, and `setup.py` (`pypi_readme`) makes them absolute for PyPI.
2. Commit and push. Then run all wheels once by hand at that commit:
   `gh workflow run wheels.yml --repo davidwozabal/fast_sddp --ref main`.
3. When that run is green, tag the commit in the public clone and push the tag: `git tag v0.1.0`,
   `git push origin v0.1.0`. The run of the tag builds everything again and then uploads it.
4. Check the release with `python3 -m pip install fast_sddp` in a new environment, then make the
   GitHub release of the tag (`gh release create v0.1.0`), which Zenodo archives when the
   repository is switched on in Zenodo. Zenodo takes the title, the author, the license and the
   keywords from `CITATION.cff`, and the version and the date from the release.

## 5. Performance-relevant build choices

Clp takes 85-90 % of a training run, so the choices that matter most are those that reach Clp:
its compiler and flags and the allocator behind its work arrays. The measurements below were made
on an Apple M1; Linux and Windows could not be measured when this was written. The list holds for developer builds and wheels
unless a line says otherwise.

### Coin-OR

| Choice | Why |
|---|---|
| Built by <samp>fast_sddp</samp>'s build from one pin (`build/coin_versions.txt`), for every route | Local builds, CI and wheels link the same Clp with the same flags; the compiler and tuning of a Coin-OR build follow those of the build that needs it (section 1). |
| Static archives, linked into the extension | No run-time dependency; the symbols can be hidden inside the module (below). |
| `-O3 -fPIC -DNDEBUG` (macOS, Linux), checked in the generated makefiles and in every compile command of the build log | The Coin-OR autotools build once fell back to unoptimized objects with LTO flags; the script stops if `-O3` is missing anywhere. |
| Link-time optimization across Coin-OR and <samp>fast_sddp</samp> by default with clang and with clang-cl plus lld-link (`COIN_LTO`); ordinary archives with GCC and MSVC | Bitcode archives need an LTO link by the same LLVM, which every route of this repository provides with clang (on Windows `setup.py`, which links with lld-link). LTO flags are never given to the configure step; the make step gets `-flto=thin` and the script checks the bitcode for unoptimized functions (section 1). On Windows the archives are made by `llvm-lib`. Part of the fastest build (section 1; 1.6 % on its own with clang on Linux, B3x). |
| `-fno-semantic-interposition` with GCC (Linux) | With `-fPIC`, GCC otherwise refuses to inline or specialize calls between Coin-OR's global functions because they might be replaced at load time; inside the extension they are hidden, so nothing can replace them. Clang behaves like this by default. Not measured (no Linux machine). |
| Windows: clang-cl (Visual Studio toolset `ClangCL`); MSVC only as fallback of developer builds, never for the wheels | The lesson of the earlier Windows work with Clp: MSVC's code for Clp was clearly slower. The wheel configuration requests `ClangCL` explicitly, so a runner without it fails instead of shipping MSVC code (section 1, Windows). |
| Windows flags `/MD /O2 /Ob3 /Oi /Ot /Oy /GS- /EHsc /DNDEBUG` in `CMAKE_CXX_FLAGS_RELEASE` | CMake appends `CMAKE_CXX_FLAGS_RELEASE` after `CMAKE_CXX_FLAGS` and cl-style options follow "last flag wins". clang-cl maps `/O2` to its `-O3`. `/O3` is not used: clang-cl ignores it with "argument unused" (checked with `clang --driver-mode=cl -###`), and without another `/O` flag the code would be built at `-O0`. `/GS-` drops the stack-buffer checks. `/MD`: the C runtime of every Python extension. |
| Native tuning only on request (`NATIVE=1`, `-Native`) | See "Target CPU" below. |

### The extension (<samp>fast_sddp</samp>'s code, the binding)

| Choice | Why |
|---|---|
| `-O3`; clang-cl `/O2 /Ob3 /Oi /Ot /Oy /GS-` | Same reasons as for Coin-OR. `-O2` and `-O3` measured the same on the M1; `-O3` stays (no loss, the conventional release level). |
| LTO of <samp>fast_sddp</samp>'s sources on (`FSDDP_LTO=1`): `-flto=thin` (clang), `-flto=auto` (GCC), `-flto=thin` with `lld-link` (clang-cl), `/GL` + `/LTCG` (MSVC) | No measurable gain on the M1 (our code is under 10 % of the time), no loss, and safe; it lets the compiler inline across our translation units. setuptools adds `/GL` and `/LTCG` on Windows; they are removed for clang-cl, whose LTO objects only `lld-link` can link. Without `lld-link` next to clang-cl a developer build continues without LTO (the wheels stop). The C++ Makefile keeps LTO off by default (`LTO=1` switches it on). |
| `-fvisibility=hidden -fvisibility-inlines-hidden` | Only `PyInit__fast_sddp` needs to be visible; hidden functions can be inlined and called directly. |
| Linux: version script exporting only `PyInit__fast_sddp`, `-Wl,--exclude-libs,ALL` | Every other symbol of the module (<samp>fast_sddp</samp>, Coin-OR, and with the mimalloc opt-in mimalloc and the static C++ runtime) is local: calls bind inside the module, nothing in the module can be interposed by Python or another extension (for example one that bundles another Clp), and nothing of ours leaks out. This is stronger than `-Bsymbolic-functions`, which binds internal calls locally but still exports every symbol. CI checks the export list. |
| A pybind11 registry of the module's own, on every platform: `PYBIND11_BUILD_ABI="_fast_sddp"` (setup.py and CMakeLists.txt for every translation unit, a fallback `#define` in `python/src/_fast_sddp.cpp`) | pybind11 modules whose internals key matches share one registry of C++ containers in the interpreter, and each module allocates and frees its nodes with its own `operator new`/`delete`. If those differ (another allocator, another C++ runtime), one module frees memory of another. pybind11 builds the key from the internals version, compiler, standard library and `PYBIND11_BUILD_ABI`; overriding the last makes the key unique: `__pybind11_internals_v12_system_fast_sddp__` on macOS with pybind11 3.1 (checked in the built module with `strings`), where matplotlib 3.11's extensions use `__pybind11_internals_v12_system_libcpp_abi1__`. <samp>fast_sddp</samp> passes no C++ objects to other pybind11 modules, so nothing is lost. |
| Windows: clang-cl through setuptools (`FSDDP_WIN_COMPILER`) | The compiler object of setuptools is pointed at clang-cl (and `lld-link` for LTO); Visual Studio's own clang is preferred because its version matches the Microsoft C++ library headers. Developer builds fall back to MSVC with a warning; the wheels set `FSDDP_WIN_COMPILER=clang-cl`, with which a missing clang-cl (or `lld-link`) stops the build. |

### mimalloc

**Default: the system allocator on macOS and Linux (developer builds and wheels); mimalloc,
module-local, on Windows only.** On macOS and Linux mimalloc remains an explicit opt-in for
experiments (`FSDDP_MIMALLOC=<prefix or file>`, with a warning on macOS); the Makefile's C++ test
executables still link it when present (no Python process involved).

Clp allocates and frees work arrays in every solve (factorization areas of at least 20 000
elements, rim arrays); with the macOS system allocator that was 13 % of the run time, and
mimalloc made training about 25 % faster. Since the per-thread persistent factorization removed
most large allocations, the gain is 1.2 % (for about 15 MB more peak memory); a new interleaved
run gave 2.3 % with ranges that overlap under background load. Release `v3.4.5` is pinned (`build/build_mimalloc_*`).

**The crash that decided it (2026-10).** A macOS build with Homebrew's `mimalloc.o` (then the
default) crashed the interpreter (segmentation fault, exit status 139) on
`import matplotlib.pyplot; import fast_sddp` with matplotlib 3.11.2; the other order and older
matplotlib (3.10, pybind11 internals v11) worked. The crash report showed `mi_free` called from
`pybind11::detail::generic_type::initialize` during the module's initialization: matplotlib 3.11's
extensions and <samp>fast_sddp</samp> used the same pybind11 internals key
(`v12_system_libcpp_abi1`), hence one shared registry; matplotlib had allocated its containers with
the system allocator, <samp>fast_sddp</samp>'s `operator delete` (mimalloc's, defined privately in
the module by `mimalloc.o`) freed one of them with `mi_free`, which does not check that a pointer is
its own. Two changes follow:

* The module now always has its own pybind11 registry (section "The extension" above). With it,
  the opt-in macOS mimalloc build passes the import-order test (`tests/python/test_import_order.py`).
* mimalloc is off by default on macOS and Linux: correctness first, the gain is about 1 %, and on
  macOS the object still replaces the malloc zone of the whole process (below), which no
  extension should do to its host interpreter.

The difficulty is to replace the allocator of the extension's C++ code without touching the rest
of the Python process. The C++ runtime is shared on macOS (libc++) and Linux (libstdc++), and its
exported template instances (string growth, `to_string`, streams) allocate with the runtime's own
`operator new`. If only the module's `operator new`/`delete` pointed to mimalloc, memory could be
allocated on one side and freed on the other. The three platforms therefore differ:

| Platform | How | Consequence |
|---|---|---|
| Windows (wheels; developer builds when `<COIN_PREFIX>\mimalloc` exists): **default** | Static `mimalloc.lib` (`MI_OVERRIDE=OFF`, clang-cl, `/MD`), `src/mimalloc_override.cpp`, system libraries `psapi shell32 user32 advapi32 bcrypt`. `setup.py` and `CMakeLists.txt` accept only a prefix whose stamp file (`share\fsddp-mimalloc-stamp`, written by `build_mimalloc_windows.ps1`) says `kind=static-no-override`; a file path is refused. | `operator new`/`delete` defined in a DLL apply to that DLL only, and the Microsoft C++ library allocates container memory in header code, i.e. inside the module. The library defines only `mi_*` functions, never `malloc` or `free`, and nothing patches the C runtime (mimalloc's process-wide override on Windows needs `MI_OVERRIDE=ON` and `mimalloc-redirect.dll`, neither of which is built or linked). Python, NumPy and other extensions keep their allocators. The Windows heap was the slow part in the earlier Windows work with Clp, which is why mimalloc stays here. |
| macOS (opt-in: Homebrew's `mimalloc.o` or `lib/mimalloc.o` of `build_mimalloc_unix.sh`) | Object file built with `MI_OVERRIDE=ON`, linked into the extension. It defines `operator new`/`delete` (and `malloc`) privately for the module and, when the module is loaded, registers a malloc zone `mimalloc` in front of the default zone of the process. | libc++'s `operator new` calls `malloc`, so both sides agree inside the module. But the zone registration changes the whole process: after `import fast_sddp` the zone list is `mimalloc, DefaultMallocZone, DefaultPurgeableMallocZone`. Memory allocated before the import is still freed correctly (`free` finds the owning zone), yet anything that frees through the module's `operator delete` must have been allocated by mimalloc, which the shared pybind11 registry violated. The wheel smoke test fails a macOS wheel in which a `mimalloc` zone appears. |
| Linux (opt-in: a prefix of `build_mimalloc_unix.sh`) | Static `libmimalloc.a` with `MI_OVERRIDE=OFF` (it defines no `malloc`), `src/mimalloc_override.cpp` for `operator new`/`delete`, `-static-libstdc++`, the version script above. | A dlopen'ed module cannot replace `malloc` for the process (Python loads extensions with `RTLD_LOCAL`). With libstdc++ linked statically and all symbols local, every C++ allocation of the module's code goes through mimalloc and nothing outside the module is touched; this variant is safe in principle but unmeasured, and glibc's allocator handles Clp's pattern better than macOS's (large blocks are recycled after the first `free`), so the expected gain is below the 1 % of macOS. Not worth a static C++ runtime and a second allocator in every wheel. The manylinux images may lack `libstdc++.a`; `build/manylinux_prereqs.sh` installs it, and `setup.py` stops if it is missing while `FSDDP_MIMALLOC` names a prefix. Thread-local storage uses the local-dynamic model (safe in a dlopen'ed library); mimalloc's `-march=armv8.1-a` default on arm64 is switched off (ARMv8.0 machines). |

The Windows variant and its gain are unmeasured (no Windows machine when this was written).

### Target CPU of the wheels

| Wheel | Baseline | Why |
|---|---|---|
| Linux x86_64, Windows x86_64 | x86-64 (the compilers' default; no `-march`, no `/arch`) | Clp is sparse linear algebra: index-driven loads, short loops, branches; it barely vectorizes. `-mcpu=native` against the portable build showed no difference on the M1 (section 6), and the gain of AVX2 (x86-64-v3) for Clp is estimated at a few percent at most. The cost of a higher level is a crash with "illegal instruction" on machines without it: CPUs before 2013 (v3) or before 2009 (v2), low-power Pentium/Celeron/Atom parts without AVX (still sold in the 2020s), and virtual machines or emulators that expose a reduced CPU model (QEMU's default `qemu64` lacks even the v2 instructions). Users who want the last percent build from source with `FSDDP_NATIVE=1`. |
| Linux aarch64 | ARMv8.0-A (GCC's default) | Runs on every 64-bit ARM server and board (Graviton 1, Raspberry Pi 4); mimalloc's ARMv8.1 default is switched off for the same reason. |
| macOS arm64 | apple-m1 (clang's default for `arm64-apple-macos11`, checked with `-###`) | Every Apple Silicon Mac; nothing to add. |
| macOS x86_64 | clang's default for macOS 11 (penryn) | Macs supported by macOS 11 include the 2013 Mac Pro without AVX2, and Rosetta 2 before macOS 15 executes no AVX at all. |

A uniform baseline also keeps the numbers reproducible across machines: with FMA instructions
(x86-64-v3, every arm64), compilers contract `a * b + c` into one rounding, which changes results
in the last bits between builds. Results never depend on the thread count, whatever the build.

### Profile-guided optimization

The default of local builds and of the macOS and Linux wheels (section 1): the profile covers
Coin-OR, where the time is spent, together with the extension. It costs an instrumented build and
a few minutes of workload once per source tree and compiler (in CI once per job), and the
optimized code favors the paths of the workload (training with and without replay, nested CVaR,
lattice construction, simulation); other uses run as fast as without a profile or faster. With
LTO across Clp it gave 5.3 % on Linux x86-64 at four threads and 1.9 % on the M1.
Run time counts, build time does not.
