"""The RECALCULATE.json markers of benchmarks/results (benchmarks/README.md, "Results"): the report
scripts skip a marked case folder with one notice line per case on stderr, show it, marked
[needs recalculation], only with --include-stale, and `time_to_target.py --target` exits with status
1 for a marked case (stopt/sweep_nsim.sh relies on this), and that the target comes from the comparison
runs only (tags time*, tuned*): the check runs below have better bounds and must not count. The scripts
run as subprocesses on a temporary results folder with two cases: brazil50 (marked, a minimisation) and gas
(not marked, a maximisation). No library is imported."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH = os.path.join(REPO, "benchmarks")
HARNESS = os.path.join(BENCH, "harness")
REASON = "test reason"
NOTICE = "brazil50: 3 result files need recalculation (RECALCULATE.json): " + REASON
# check runs of fast-sddp and of a second library ("other", read by no comparison script), with better
# bounds than the timing run (they must not set the target)
BOUNDS = {("brazil50", "fast"): 100.5, ("brazil50", "other"): 100.6,
          ("gas", "fast"): 49.5, ("gas", "other"): 49.4}
TIME_BOUNDS = {"brazil50": 100.2, "gas": 49.9}     # one fast-sddp timing run per case (tag time1)


def _result(lib, case, b, tag="check"):
    return {"lib": lib, "case": case, "variant": "neutral", "threads": 1, "tag": tag, "iterations": 10,
            "bound": b, "t_solve": 1.0, "t_total": 2.0, "sim_mean": b, "sim_se": 1.0,
            "summary": {"iteration": [1, 10], "bound": [b / 2, b], "seconds": [0.1, 1.0]}}


class StaleMarkers(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.res = os.path.join(cls.tmp.name, "res")
        cls.data = os.path.join(cls.tmp.name, "data")      # empty: maximize() uses its MAXIMIZE table
        os.makedirs(cls.data)
        for (case, lib), b in BOUNDS.items():
            folder = os.path.join(cls.res, case, "neutral")
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "%s_t1_check.json" % lib), "w") as f:
                json.dump(_result(lib, case, b), f)
        for case, b in TIME_BOUNDS.items():
            with open(os.path.join(cls.res, case, "neutral", "fast_t1_time1.json"), "w") as f:
                json.dump(_result("fast", case, b, "time1"), f)
        with open(os.path.join(cls.res, "brazil50", "RECALCULATE.json"), "w") as f:
            json.dump({"status": "needs recalculation", "reason": REASON}, f)
        cls.env = dict(os.environ, BENCH_RESULTS=cls.res, BENCH_DATA=cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_script(self, script, *args):
        return subprocess.run([sys.executable, os.path.join(BENCH, script)] + list(args), env=self.env,
                              capture_output=True, text=True, timeout=120)

    def floats(self, out):
        parts = out.split()
        self.assertEqual(len(parts), 2, out)
        return float(parts[0]), float(parts[1])

    def test_stale_cases(self):
        # common.py puts benchmarks/ and harness/ in front of sys.path; keep them out of this process's path
        saved = list(sys.path)
        try:
            spec = importlib.util.spec_from_file_location("bench_harness_common", os.path.join(HARNESS, "common.py"))
            common = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(common)
        finally:
            sys.path[:] = saved
        marked = common.stale_cases(results=self.res)
        self.assertEqual(set(marked), {"brazil50"})
        self.assertEqual(marked["brazil50"]["n_files"], 3)
        self.assertEqual(marked["brazil50"]["reason"], REASON)

    def test_target_of_marked_case(self):
        p = self.run_script("harness/time_to_target.py", "--target", "brazil50")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(p.stdout, "")
        self.assertEqual(p.stderr.splitlines(), [NOTICE])

    def test_target_of_marked_case_include_stale(self):
        p = self.run_script("harness/time_to_target.py", "--target", "brazil50", "--include-stale")
        self.assertEqual(p.returncode, 0, p.stderr)
        best, tol = self.floats(p.stdout)
        # a minimisation: the largest lower bound of the comparison runs (not of the check runs)
        self.assertAlmostEqual(best, TIME_BOUNDS["brazil50"])
        self.assertAlmostEqual(tol, 1e-3)

    def test_target_of_unmarked_case(self):
        p = self.run_script("harness/time_to_target.py", "--target", "gas")
        self.assertEqual(p.returncode, 0, p.stderr)
        best, tol = self.floats(p.stdout)
        # a maximisation: the smallest upper bound of the comparison runs (not of the check runs)
        self.assertAlmostEqual(best, TIME_BOUNDS["gas"])
        self.assertAlmostEqual(tol, 1e-4)
        self.assertEqual(p.stderr, "")

    def test_other_scripts_skip_marked_case(self):
        for script in ("harness/report3.py", "msppy/compare.py", "stopt/compare.py"):
            with self.subTest(script=script):
                p = self.run_script(script)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertNotIn("brazil50", p.stdout)
                self.assertEqual(p.stderr.splitlines(), [NOTICE])


if __name__ == "__main__":
    unittest.main()
