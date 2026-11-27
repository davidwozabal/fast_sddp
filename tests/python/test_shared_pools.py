"""One cut pool per stagewise independent stage (share_cuts), and the bound_test switch.

With equal transition rows all nodes of a stage have the same expected cost-to-go, so they share
one pool. Under the single-path forward pass every node merges the same children's cuts at the
same trial point, so the shared pool holds exactly the cuts of each separate pool: training,
bound and policy are bit-identical, with the cuts stored once. The tests also cover the pools of
Markov lattices (never shared), the all-nodes pass (a valid bound that reaches the deterministic
equivalent), the binary and JSON files across both settings, and bound_test=False.
"""
import json
import os
import tempfile
import unittest

import numpy as np

from fast_sddp import DynamicOptimizer, Lattice

from _models import inventory_de, inventory_model, random_demand_lattice
from test_optimizer import demand_process, inflow_process, newsvendor

T = 6


def independent():
    return Lattice.from_process(demand_process(), num_stages=T, nodes_per_stage=8, placement_sample_size=3000,
                                transition_sample_size=3000, seed=2)


def train(lattice, share, iterations=25, **kw):
    opt = DynamicOptimizer(newsvendor(T=T), lattice, seed=5, num_threads=2, min_iterations=iterations,
                           max_iterations=iterations, share_cuts=share, **kw)
    opt.solve()
    return opt


class SharedPools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lattice = independent()
        cls.shared = train(cls.lattice, True)
        cls.separate = train(cls.lattice, False)

    def test_which_stages_share(self):
        core = self.shared._sddp
        self.assertFalse(core.shared_pool(0))                     # one root node
        for t in range(1, T - 1):
            self.assertTrue(core.shared_pool(t))
        self.assertFalse(core.shared_pool(T - 1))                 # leaves have no value function
        self.assertFalse(any(self.separate._sddp.shared_pool(t) for t in range(T)))
        self.assertTrue(self.shared.options["share_cuts"])
        self.assertFalse(self.separate.options["share_cuts"])
        # a Markov process: rows differ, nothing is shared
        markov = Lattice.from_process(inflow_process(), num_stages=5, nodes_per_stage=4, placement_sample_size=2000,
                                      transition_sample_size=2000, seed=1)
        from test_optimizer import hydro
        opt = DynamicOptimizer(hydro(T=5), markov, seed=1, num_threads=1, max_iterations=2)
        self.assertFalse(any(opt._sddp.shared_pool(t) for t in range(5)))

    def test_single_path_bit_identical(self):
        a, b = self.shared, self.separate
        self.assertEqual(a.optimistic_bound(), b.optimistic_bound())
        np.testing.assert_array_equal(a.forward_objective, b.forward_objective)
        np.testing.assert_array_equal(a.summary["optimistic_bound"], b.summary["optimistic_bound"])
        np.testing.assert_array_equal(a.summary["num_solves"], b.summary["num_solves"])
        sa, sb = a.policy.simulate(300, seed=4, num_threads=2), b.policy.simulate(300, seed=4, num_threads=2)
        np.testing.assert_array_equal(sa.df.to_numpy(), sb.df.to_numpy())
        pa = a.policy.simulate(200, process=demand_process(), seed=6, num_threads=2)
        pb = b.policy.simulate(200, process=demand_process(), seed=6, num_threads=2)
        np.testing.assert_array_equal(pa.total_objective, pb.total_objective)
        # every node of a shared stage sees the cuts of each separate pool, stored once
        for t in range(1, T - 1):
            K = self.lattice.nodes_per_stage[t]
            _, g, c = a._sddp.cuts(t, 0)
            for i in range(K):
                _, g2, c2 = b._sddp.cuts(t, i)
                np.testing.assert_array_equal(g2, g)
                np.testing.assert_array_equal(c2, c)
                self.assertEqual(a._sddp.num_cuts(t, i), len(c))
        per_stage = [len(a._sddp.cuts(t, 0)[2]) for t in range(T - 1)]
        separate = sum(len(b._sddp.cuts(t, i)[2]) for t in range(T - 1) for i in range(self.lattice.nodes_per_stage[t]))
        self.assertEqual(a.summary["num_cuts"].iloc[-1], sum(per_stage))
        self.assertEqual(b.summary["num_cuts"].iloc[-1], separate)
        self.assertLess(sum(per_stage), separate)

    def test_files_across_settings(self):
        """Binary files: a shared stage is one pool record; it fills separate pools, and separate
        pools fill a shared one (from node 0); JSON round trips keep the bound."""
        with tempfile.TemporaryDirectory() as d:
            vf_shared = self.shared.save_value_function(os.path.join(d, "shared.vf"))
            vf_separate = self.separate.save_value_function(os.path.join(d, "separate.vf"))
            self.assertLess(os.path.getsize(vf_shared), os.path.getsize(vf_separate))
            for path in (vf_shared, vf_separate):
                for share in (True, False):
                    fresh = DynamicOptimizer(newsvendor(T=T), self.lattice, seed=9, num_threads=2, share_cuts=share)
                    info = fresh.load_value_function(path)
                    self.assertEqual(fresh.optimistic_bound(), self.shared.optimistic_bound(), (path, share))
                    self.assertGreater(info["num_cuts"], 0)
        for src in (self.shared, self.separate):
            text = src.export_value_function()
            for share in (True, False):
                fresh = DynamicOptimizer(newsvendor(T=T), self.lattice, seed=9, num_threads=2, share_cuts=share)
                fresh.import_value_function(text)
                self.assertAlmostEqual(fresh.optimistic_bound(), src.optimistic_bound(), places=9)
                # without trial points (other tools): node 0's cuts fill a shared stage
                data = json.loads(text)
                del data["trial_points"]
                pinned = DynamicOptimizer(newsvendor(T=T), self.lattice, seed=9, num_threads=2, share_cuts=share)
                pinned.import_value_function(json.dumps(data))
                self.assertAlmostEqual(pinned.optimistic_bound(), src.optimistic_bound(), places=6)

    def test_all_nodes_reaches_the_optimum(self):
        """The all-nodes pass on the 3-node demand lattice: with shared pools every node gets the
        cuts at all trial points of its stage; the bound still converges to the deterministic
        equivalent."""
        lattice = random_demand_lattice()
        de, _ = inventory_de(lattice, 3)
        opt = DynamicOptimizer(inventory_model(3), lattice, seed=3, num_threads=2, forward_pass="all_nodes",
                               min_iterations=40, max_iterations=40)
        self.assertTrue(opt._sddp.shared_pool(1))
        opt.solve()
        self.assertAlmostEqual(opt.optimistic_bound(), de, delta=1e-6 * max(1.0, abs(de)))


class BoundTest(unittest.TestCase):
    def test_bound_test_off(self):
        """bound_test=False: no BOUNDS_CONVERGED and no fresh roll-outs; the run goes to
        max_iterations. The convergence checks do not change the training: up to the iteration at
        which the run with checks stops, both runs have the same forward objectives and bounds."""
        lattice = independent()
        kw = dict(min_iterations=0, max_iterations=60)
        on = DynamicOptimizer(newsvendor(T=T), lattice, seed=5, num_threads=2, **kw)
        self.assertEqual(on.solve(), "BOUNDS_CONVERGED")
        off = DynamicOptimizer(newsvendor(T=T), lattice, seed=5, num_threads=2, bound_test=False, **kw)
        self.assertEqual(off.solve(), "ITERATION_LIMIT")
        self.assertEqual(len(off.forward_objective), 60)
        self.assertFalse(off.options["bound_test"])
        k = len(on.forward_objective)
        np.testing.assert_array_equal(off.forward_objective[:k], on.forward_objective)
        np.testing.assert_array_equal(off.summary["optimistic_bound"].iloc[:k], on.summary["optimistic_bound"])
        # without the test the training solves only its own forward and backward passes
        rows = off.summary
        self.assertTrue((rows["sample_size"] <= off.options["window_size"]).all())
        again = DynamicOptimizer(newsvendor(T=T), lattice, **off.options)
        self.assertFalse(again.options["bound_test"])


if __name__ == "__main__":
    unittest.main()
