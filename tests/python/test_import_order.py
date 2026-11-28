"""fast_sddp next to other compiled extensions in one interpreter, in several import orders.

Each case runs in a fresh child process of the current interpreter, so that a crash (for example a
segmentation fault while the extension initializes) fails the case instead of the test run. The
child imports the modules in the given order, solves a tiny SDDP model with two threads, renders
a matplotlib figure when matplotlib was imported (its pybind11 extensions then run after
fast_sddp's), and exits normally; the case passes when the child exits with status 0 and reports
success.

Background: a macOS build that linked mimalloc as an object replaced the malloc zone of the
process and used pybind11's shared registry; it crashed on "import matplotlib.pyplot; import
fast_sddp" with matplotlib 3.11 (docs/dev/BUILDING.md, section 5). The extension now keeps a
pybind11 registry of its own, and mimalloc is no longer linked on macOS and Linux by default.
"""
import importlib.util
import os
import subprocess
import sys
import textwrap
import unittest

import fast_sddp

# The package directory's parent, so that the child imports the same fast_sddp as this process.
_PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(fast_sddp.__file__)))

_CHILD = textwrap.dedent('''
    import importlib
    import sys

    for name in sys.argv[1:]:
        importlib.import_module(name)

    from fast_sddp import DecisionProblem, DynamicOptimizer, IndependentProcess, LognormalDist, rand

    T, p, c, h = 4, 1.1, 0.9, 0.1
    demand = rand("D")
    model = DecisionProblem()
    inv = [model.add_variable(0, "I", lb=0)]
    buy, sell = [None], [None]
    for t in range(1, T):
        inv.append(model.add_variable(t, "I", lb=0))
        buy.append(model.add_variable(t, "b", lb=0))
        sell.append(model.add_variable(t, "s", lb=0))
    model.obj = -c * inv[0] + sum(p * sell[t] - c * buy[t] - h * (inv[t - 1] - sell[t])
                                  for t in range(1, T))
    for t in range(1, T):
        inv[t] == inv[t - 1] + buy[t] - sell[t]
        sell[t] <= inv[t - 1]
        sell[t] <= demand
    process = IndependentProcess("D", distribution=LognormalDist(log_mean=3.0, log_std=0.2))
    opt = DynamicOptimizer(model, process, seed=1, max_iterations=20, num_threads=2)
    opt.solve()
    bound = opt.optimistic_bound()
    assert bound == bound and abs(bound) < 1e6, bound
    sim = opt.policy.simulate(20, seed=1, num_threads=2)
    assert len(sim.stage_objective) == 20

    if "matplotlib.pyplot" in sys.modules:
        import io
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot(range(10))
        ax.set_title("import order")          # text rendering goes through ft2font (pybind11)
        fig.savefig(io.BytesIO(), format="png")
        plt.close(fig)

    print("IMPORT-ORDER-OK", bound)
''')


def _missing(modules):
    """Modules of the list (top-level packages) that are not installed."""
    return sorted({m.split(".")[0] for m in modules
                   if m != "fast_sddp" and importlib.util.find_spec(m.split(".")[0]) is None})


def _run_child(modules):
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONFAULTHANDLER"] = "1"           # a Python traceback on a crash, for the failure text
    env["PYTHONPATH"] = os.pathsep.join([_PACKAGE_ROOT] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    return subprocess.run([sys.executable, "-c", _CHILD, *modules], env=env, capture_output=True,
                          text=True, timeout=600)


class ImportOrder(unittest.TestCase):
    CASES = {
        "matplotlib first": ["matplotlib.pyplot", "fast_sddp"],
        "fast_sddp first": ["fast_sddp", "matplotlib.pyplot"],
        "numpy, pandas, scipy first": ["numpy", "pandas", "scipy", "scipy.sparse", "scipy.optimize",
                                       "fast_sddp"],
        "everything before fast_sddp": ["numpy", "pandas", "scipy.optimize", "matplotlib.pyplot",
                                       "polars", "fast_sddp"],
    }

    def test_import_orders(self):
        for label, modules in self.CASES.items():
            with self.subTest(case=label):
                missing = _missing(modules)
                if missing:
                    self.skipTest(f"not installed: {', '.join(missing)}")
                child = _run_child(modules)
                detail = (f"imports {modules} with {sys.executable}: exit status {child.returncode}\n"
                          f"stdout:\n{child.stdout[-2000:]}\nstderr:\n{child.stderr[-4000:]}")
                self.assertEqual(child.returncode, 0, detail)
                self.assertIn("IMPORT-ORDER-OK", child.stdout, detail)


if __name__ == "__main__":
    unittest.main()
