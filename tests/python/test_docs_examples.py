"""The example scripts of the documentation (docs/source/examples) run and give sensible results;
the constructor table of the uncertainty guide shows the constructor of every distribution class
with its parameters."""
import contextlib
import inspect
import io
import os
import re
import runpy
import unittest

import fast_sddp

DOCS = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "source")
EXAMPLES = os.path.join(DOCS, "examples")


class QuickStart(unittest.TestCase):
    def test_quickstart(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ns = runpy.run_path(os.path.join(EXAMPLES, "quickstart.py"), run_name="__main__")
        self.assertEqual(ns["status"], "BOUNDS_CONVERGED")
        bound = ns["opt"].optimistic_bound()
        profit = ns["sim"].total_objective.mean()
        # the out-of-sample value on the process is close to the lattice bound
        self.assertAlmostEqual(profit / bound, 1.0, delta=0.05)
        self.assertIn("initial purchase", out.getvalue())

    def test_quickstart_plot(self):
        import sys
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "quickstart.png")
            argv, sys.argv = sys.argv, ["quickstart_plot.py", path]
            try:
                ns = runpy.run_path(os.path.join(EXAMPLES, "quickstart_plot.py"), run_name="__main__")
            finally:
                sys.argv = argv
            self.assertGreater(os.path.getsize(path), 10000)
        ax1, ax2 = ns["fig"].axes
        self.assertEqual(ax1.get_legend().get_texts()[0].get_text(), "Upper bound")
        # the bound, the window estimate, and the fresh estimates with the caps of their intervals
        self.assertEqual(len(ax1.lines), 5)
        self.assertEqual(len(ax1.containers), 1)
        self.assertEqual(ax2.get_ylabel(), "cumulative profit")
        ns["plt"].close("all")


class ConstructorTable(unittest.TestCase):
    """The distribution table of the uncertainty guide shows one constructor per class: every call
    ``name(arg, ...)`` in a row names the row's class or a function of the package (``zero``,
    ``UniformDist.standard``, ``ProbabilityDist.combine``) whose parameters include the listed
    arguments, the call of the class itself lists every parameter of its constructor, and every
    distribution class of the package has a row."""

    def rows(self):
        """[(class, [(call name, [argument names])])] of the table."""
        with open(os.path.join(DOCS, "user_guide", "uncertainty.rst"), encoding="utf-8") as f:
            text = f.read()
        header = text.index("* - Class")
        table = text[text.rindex(".. list-table::", 0, header):text.index("\n\n", header)]
        out = []
        for row in re.split(r"\n   \* - ", table)[2:]:          # the directive and the header row come first
            cls = getattr(fast_sddp, re.match(r":class:`~?(?:fast_sddp\.)?(\w+)`", row).group(1))
            calls = [(name, [a.split("=")[0].strip() for a in args.split(",") if a.strip()])
                     for name, args in re.findall(r"``([\w.]+)\(([^)]*)\)``", row)]
            out.append((cls, calls))
        return out

    def test_arguments_exist(self):
        rows = self.rows()
        self.assertGreater(len(rows), 5)
        checked = 0
        for cls, calls in rows:
            for name, args in calls:
                if "." in name:
                    owner, attr = name.split(".")
                    target = getattr(getattr(fast_sddp, owner), attr, None)
                else:
                    target = cls if name == cls.__name__ else getattr(cls, name, None)
                with self.subTest(call=name):
                    self.assertIsNotNone(target, "%s is not part of the package" % name)
                if target is None:
                    continue
                params = inspect.signature(target).parameters
                varargs = any(p.kind == p.VAR_POSITIONAL for p in params.values())
                for arg in args:
                    if arg == "..." or (varargs and arg not in params):
                        continue
                    with self.subTest(call=name, argument=arg):
                        self.assertIn(arg, params)
                    checked += 1
        self.assertGreater(checked, 20)

    def test_one_constructor_per_class(self):
        rows = self.rows()
        listed = {cls for cls, _ in rows}
        for name in fast_sddp.distribution.__all__:
            cls = getattr(fast_sddp, name)
            if cls is not fast_sddp.ProbabilityDist:
                with self.subTest(cls=name):
                    self.assertIn(cls, listed)
        for cls, calls in rows:
            for name, args in calls:
                if name == cls.__name__:
                    params = set(inspect.signature(cls).parameters)
                    with self.subTest(call=name):
                        self.assertEqual(set(args), params)


if __name__ == "__main__":
    unittest.main()
