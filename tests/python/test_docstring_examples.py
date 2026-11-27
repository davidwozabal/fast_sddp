"""The examples in the docstrings of the package run and give the documented results.

Every docstring example is a doctest; each runs with empty globals, so an example must import
what it uses. Examples that need an optional package (polars, scipy) are skipped when it is not
installed; examples marked ``# doctest: +SKIP`` or written as literal blocks are not run.
"""
import doctest
import importlib
import unittest

FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


def _available(name):
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False


# optional package -> text whose presence in an example's source means the example needs it
OPTIONAL = {"polars": ("polars", "to_polars"), "scipy": ("scipy",)}
MISSING = [markers for pkg, markers in OPTIONAL.items() if not _available(pkg)]


def _needs_missing(test):
    source = "".join(ex.source for ex in test.examples)
    return any(m in source for markers in MISSING for m in markers)


class DocstringExamples(unittest.TestCase):
    def _run_module(self, name):
        module = importlib.import_module(name)
        finder = doctest.DocTestFinder()
        runner = doctest.DocTestRunner(optionflags=FLAGS)
        tests = [t for t in finder.find(module, name, globs={}) if t.examples]
        for test in sorted(tests, key=lambda t: t.name):
            if _needs_missing(test):
                continue
            with self.subTest(test=test.name):
                result = runner.run(test, out=lambda text: None)
                if result.failed:
                    # run again to report the failing example in the message
                    report = []
                    doctest.DocTestRunner(optionflags=FLAGS).run(test, out=report.append)
                    self.fail("".join(report))

    def test_fast_sddp(self):
        self._run_module("fast_sddp")

    def test_examples_restore_the_logging_configuration(self):
        """The examples leave the logging module and the core's log level as they found them
        (the set_log_level example configures both)."""
        import logging
        import fast_sddp
        root = logging.getLogger()
        before = root.level, list(root.handlers), fast_sddp._fast_sddp.get_log_level()
        self._run_module("fast_sddp")
        self.assertEqual((root.level, list(root.handlers), fast_sddp._fast_sddp.get_log_level()), before)

    def test_distribution(self):
        self._run_module("fast_sddp.distribution")

    def test_process(self):
        self._run_module("fast_sddp.process")

    def test_lattice(self):
        self._run_module("fast_sddp.lattice")

    def test_model(self):
        self._run_module("fast_sddp.model")

    def test_optimizer(self):
        self._run_module("fast_sddp.optimizer")

    def test_plotting(self):
        self._run_module("fast_sddp.plotting")


if __name__ == "__main__":
    unittest.main()
