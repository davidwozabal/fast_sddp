"""Smoke test of an installed fast-sddp wheel: imports the package and solves a tiny SDDP model.

cibuildwheel runs this file against each freshly built wheel (pyproject.toml, test-command). The
model is a four-stage inventory problem (buy b, sell s <= demand, carry inventory I) with a
lognormal demand; the run exercises the lattice construction, the Clp stage LPs, the backward
and forward passes and the policy evaluation, all with two threads. Exit status 0 means success.

matplotlib.pyplot (a dependency of the package, hence installed with the wheel) is imported
before fast_sddp: its pybind11 extensions are then loaded first, the order in which a macOS build
with a process-wide mimalloc crashed (docs/dev/BUILDING.md, section 5).

On macOS the test also requires that no malloc zone named mimalloc is registered in the process
after the import, i.e. that the wheel leaves the process allocator alone.

With FSDDP_EXPECT_MIMALLOC=<version> (for example 3.4.5, set for the Windows wheels) the solve
runs in a child process with MIMALLOC_VERBOSE=1, and the test also requires the start-up banner of
that mimalloc version ("v3.4.5, release") on the child's standard error, i.e. the wheel's extension
really contains and initializes the pinned mimalloc. The version is matched exactly because
CPython 3.13+ bundles a mimalloc of its own that prints a banner as well.
"""
import ctypes
import os
import platform
import subprocess
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot  # noqa: E402,F401  (imported first on purpose, see above)

import fast_sddp  # noqa: E402
from fast_sddp import DecisionProblem, DynamicOptimizer, IndependentProcess, LognormalDist, rand  # noqa: E402


def malloc_zone_names():
    """macOS: the names of the registered malloc zones of this process, the default zone first
    (normally "DefaultMallocZone"; a mimalloc object linked with its zone override registers a
    zone "mimalloc" in front of it); None on other systems."""
    if platform.system() != "Darwin":
        return None
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libc.malloc_get_zone_name.restype = ctypes.c_char_p
    libc.malloc_get_zone_name.argtypes = [ctypes.c_void_p]
    count = ctypes.c_uint.in_dll(libc, "malloc_num_zones").value
    zones = ctypes.POINTER(ctypes.c_void_p).in_dll(libc, "malloc_zones")
    names = []
    for i in range(count):
        name = libc.malloc_get_zone_name(zones[i])
        names.append(name.decode(errors="replace") if name else "")
    return names


def solve():
    T, p, c, h = 4, 1.1, 0.9, 0.1
    demand = rand("D")
    model = DecisionProblem()
    inv = [model.add_variable(0, "I", lb=0)]
    buy, sell = [None], [None]
    for t in range(1, T):
        inv.append(model.add_variable(t, "I", lb=0))
        buy.append(model.add_variable(t, "b", lb=0))
        sell.append(model.add_variable(t, "s", lb=0))
    model.obj = -c * inv[0] + sum(p * sell[t] - c * buy[t] - h * (inv[t - 1] - sell[t]) for t in range(1, T))
    for t in range(1, T):
        inv[t] == inv[t - 1] + buy[t] - sell[t]
        sell[t] <= inv[t - 1]
        sell[t] <= demand

    process = IndependentProcess("D", distribution=LognormalDist(log_mean=3.0, log_std=0.2))
    opt = DynamicOptimizer(model, process, seed=1, max_iterations=30, num_threads=2)
    status = opt.solve()
    bound = opt.optimistic_bound()
    first = opt.policy.get_first_stage_solution().decisions["I"]
    print(f"fast_sddp {fast_sddp.__version__}: status {status}, optimistic bound {bound:.4f}, "
          f"first-stage inventory {first:.4f}")
    if not (bound == bound and abs(bound) < 1e6 and first >= -1e-9):
        print("smoke test failed: implausible solution", file=sys.stderr)
        return 1
    return 0


def solve_with_mimalloc_check(version):
    env = dict(os.environ, MIMALLOC_VERBOSE="1", FSDDP_SMOKE_CHILD="1")
    child = subprocess.run([sys.executable, os.path.abspath(__file__)], env=env,
                           capture_output=True, text=True)
    sys.stdout.write(child.stdout)
    if child.returncode != 0:
        sys.stderr.write(child.stderr)
        print(f"smoke test failed: the solve exited with status {child.returncode}", file=sys.stderr)
        return 1
    banner = f"v{version}, release"
    if not any(line.strip().startswith(banner) for line in child.stderr.splitlines()):
        sys.stderr.write(child.stderr[-4000:])
        print(f"smoke test failed: no '{banner}' banner, mimalloc {version} is not active",
              file=sys.stderr)
        return 1
    print(f"mimalloc {version} active in the extension")
    return 0


def main():
    zones = malloc_zone_names()
    if zones is not None:
        print(f"malloc zones: {zones}")
        if any("mimalloc" in z.lower() for z in zones):
            print("smoke test failed: the extension registered a mimalloc malloc zone in the "
                  "process", file=sys.stderr)
            return 1
    version = os.environ.get("FSDDP_EXPECT_MIMALLOC", "").strip()
    if version and not os.environ.get("FSDDP_SMOKE_CHILD"):
        return solve_with_mimalloc_check(version)
    return solve()


if __name__ == "__main__":
    sys.exit(main())
