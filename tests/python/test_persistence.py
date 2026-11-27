"""Value-function and lattice files: exact round trips under every cut selection rule, loading
across rules, kept cuts, errors."""
import json
import os
import tempfile
import unittest

import numpy as np

from fast_sddp import Lattice

from _models import RULES, optimizer, reservoir_lattice, reservoir_model

T = 5


def pool_state(opt, archived=False):
    """Per stage: the cuts of all nodes (counts, anchors, slopes, intercepts, anchor ids) and the
    point lists (counts, ids)."""
    out = []
    for t in range(T - 1):
        out.append(tuple(opt._sddp.stage_cuts(t, archived)) + tuple(opt._sddp.stage_stored_points(t)))
    return out


class ValueFunctionFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lattice = reservoir_lattice(T, 4, 41)
        cls.dir = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def path(self, name):
        return os.path.join(self.dir.name, name)

    def test_binary_round_trip_every_rule(self):
        # single-path and all-nodes passes (nodes with different point lists), with and without an
        # archive (cap -1, 0 and 2)
        for rule in RULES:
            for all_nodes in (False, True):
                for cap in ((-1, 0, 2) if rule in ("level1", "activity") else (0,)):
                    with self.subTest(rule=rule, all_nodes=all_nodes, cap=cap):
                        kw = dict(cut_selection=rule, max_archived_cuts=cap, activity_window=3)
                        if all_nodes:
                            kw.update(forward_pass="all_nodes")
                        a = optimizer(reservoir_model(T), self.lattice, seed=13, threads=3, **kw)
                        a.iterate(40)
                        path = a.save_value_function(self.path("vf_%s_%d_%d.bin" % (rule, all_nodes, cap)),
                                                     include_archive=True)
                        b = optimizer(reservoir_model(T), self.lattice, seed=14, threads=2, **kw)
                        info = b.load_value_function(path)
                        self.assertEqual(info["cut_selection"], rule)
                        # with include_archive the file holds the active and the archived cuts
                        last = a.summary.iloc[-1]
                        self.assertEqual(info["num_cuts"], last["num_cuts"] + info["num_archived"])
                        self.assertEqual(info["num_archived"], last["num_archived"] if cap != 0 else 0)
                        for x, y in zip(pool_state(a, archived=True), pool_state(b, archived=True)):
                            for u, v in zip(x, y):
                                np.testing.assert_array_equal(u, v)
                        self.assertEqual(b.optimistic_bound(), a.optimistic_bound())
                        # training continues on the loaded value functions
                        self.assertTrue(np.isfinite(b.iterate(5)["optimistic_bound"]))

    def test_json_round_trip_every_rule(self):
        for rule in RULES:
            with self.subTest(rule=rule):
                a = optimizer(reservoir_model(T), self.lattice, seed=13, threads=3, cut_selection=rule)
                a.iterate(30)
                b = optimizer(reservoir_model(T), self.lattice, seed=14, threads=2, cut_selection=rule)
                b.import_value_function(a.export_value_function())
                bound = a.optimistic_bound()
                self.assertLessEqual(abs(b.optimistic_bound() - bound), 1e-12 * max(1.0, abs(bound)))
                for x, y in zip(pool_state(a), pool_state(b)):
                    np.testing.assert_array_equal(x[0], y[0])                    # cut counts
                    np.testing.assert_array_equal(x[2], y[2])                    # slopes exactly
                    np.testing.assert_allclose(y[3], x[3], rtol=1e-13, atol=1e-12)
                self.assertEqual(json.loads(b.export_value_function())["trial_points"],
                                 json.loads(a.export_value_function())["trial_points"])

    def test_loading_across_rules(self):
        for source in RULES:
            a = optimizer(reservoir_model(T), self.lattice, seed=13, threads=3, cut_selection=source)
            a.iterate(30)
            path = a.save_value_function(self.path("vf_from_%s.bin" % source))
            for target in RULES:
                with self.subTest(source=source, target=target):
                    b = optimizer(reservoir_model(T), self.lattice, seed=14, threads=2, cut_selection=target)
                    b.load_value_function(path)
                    bound = a.optimistic_bound()
                    self.assertLessEqual(abs(b.optimistic_bound() - bound), 1e-9 * max(1.0, abs(bound)))
                    b.iterate(3)

    def test_kept_cuts_stay_kept(self):
        # cuts imported without trial points stay active; the binary file preserves that
        a = optimizer(reservoir_model(T), self.lattice, seed=13, threads=3)
        a.iterate(20)
        data = json.loads(a.export_value_function())
        del data["trial_points"]
        b = optimizer(reservoir_model(T), self.lattice, seed=14, threads=2)
        b.import_value_function(json.dumps(data))
        nodes = [(t, i) for t in range(T - 1) for i in range(self.lattice.nodes_per_stage[t])]
        imported = {n: b._sddp.num_cuts(*n) for n in nodes}
        c = optimizer(reservoir_model(T), self.lattice, seed=15, threads=2)
        c.load_value_function(b.save_value_function(self.path("kept.bin")))
        c.iterate(10)
        for n in nodes:
            self.assertGreaterEqual(c._sddp.num_cuts(*n), imported[n])

    def test_errors_leave_the_optimizer_unchanged(self):
        a = optimizer(reservoir_model(T), self.lattice, seed=13, threads=3)
        a.iterate(20)
        path = a.save_value_function(self.path("errors.bin"))
        b = optimizer(reservoir_model(T), self.lattice, seed=14, threads=2)
        b.iterate(3)
        bound = b.optimistic_bound()
        other_lattice = reservoir_lattice(T, 4, 42)
        with self.assertRaisesRegex(RuntimeError, "different lattice"):
            optimizer(reservoir_model(T), other_lattice).load_value_function(path)
        with self.assertRaisesRegex(RuntimeError, "stages"):
            optimizer(reservoir_model(T - 1), self.lattice).load_value_function(path)
        with open(path, "rb") as f:
            raw = f.read()
        for cut in (7, len(raw) // 3, len(raw) - 1):
            with open(self.path("truncated.bin"), "wb") as f:
                f.write(raw[:cut])
            with self.assertRaises(RuntimeError):
                b.load_value_function(self.path("truncated.bin"))
            self.assertEqual(b.optimistic_bound(), bound)
        with self.assertRaises(RuntimeError):
            b.load_value_function(self.lattice.save(self.path("not_a_vf.bin")))
        self.assertEqual(b.optimistic_bound(), bound)


class LatticeFiles(unittest.TestCase):
    def test_binary_bit_for_bit(self):
        lattice = reservoir_lattice(T, 6, 7)
        with tempfile.TemporaryDirectory() as d:
            back = Lattice.load(lattice.save(os.path.join(d, "lattice.bin")))
            self.assertEqual(back.nodes_per_stage, lattice.nodes_per_stage)
            self.assertEqual(back.names, lattice.names)
            for t in range(T):
                np.testing.assert_array_equal(back._inner.values(t), lattice._inner.values(t))
                np.testing.assert_array_equal(back._inner.prob(t), lattice._inner.prob(t))
                for x, y in zip(back._inner.transitions(t) + back._inner.posteriors(t),
                                lattice._inner.transitions(t) + lattice._inner.posteriors(t)):
                    np.testing.assert_array_equal(x, y)
            self.assertEqual(back._inner.fingerprint, lattice._inner.fingerprint)
            # a value function saved on the lattice loads on the reloaded lattice
            a = optimizer(reservoir_model(T), lattice, seed=3, threads=2)
            a.iterate(10)
            b = optimizer(reservoir_model(T), back, seed=4, threads=2)
            b.load_value_function(a.save_value_function(os.path.join(d, "vf.bin")))
            self.assertEqual(b.optimistic_bound(), a.optimistic_bound())
            with open(os.path.join(d, "lattice.bin"), "rb") as f:
                raw = f.read()
            with open(os.path.join(d, "short.bin"), "wb") as f:
                f.write(raw[:len(raw) // 2])
            with self.assertRaises(RuntimeError):
                Lattice.load(os.path.join(d, "short.bin"))


if __name__ == "__main__":
    unittest.main()
