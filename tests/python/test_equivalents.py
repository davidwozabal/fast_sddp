"""SDDP bounds against deterministic equivalents (solved with scipy's HiGHS) under every cut
selection rule, forward-pass variant and risk measure; nested CVaR monotonicity."""
import importlib.util
import math
import unittest

import numpy as np

from fast_sddp import DynamicOptimizer, Lattice

from _models import (ORDER_COST, RULES, TreeLP, capacity_de, capacity_model, converge, independent_lattice, inventory_de,
                     inventory_model, markov_lattice, optimizer, random_coef_de, random_coef_model,
                     random_demand_lattice, random_demand_process, rel_close, reservoir_de, reservoir_lattice,
                     reservoir_model, reservoir_process)


# The deterministic equivalents are solved with scipy's HiGHS; without scipy these tests are skipped.
needs_scipy = unittest.skipUnless(importlib.util.find_spec("scipy") is not None,
                                  "scipy is needed for the deterministic equivalents")


@needs_scipy
class DeterministicInventory(unittest.TestCase):
    """One node per stage: the bound equals the deterministic optimum after a few passes."""

    def test_every_rule(self):
        d = [0.0, 6.0, 4.0, 7.0]
        lattice = independent_lattice([[0.0], [6.0], [4.0], [7.0]], [[1.0]] * 4)
        opt_value, first = inventory_de(lattice, 4, d)
        for rule in RULES:
            with self.subTest(rule=rule):
                opt = optimizer(inventory_model(4, d), lattice, cut_selection=rule)
                row = opt.iterate(10)
                self.assertAlmostEqual(row["optimistic_bound"], opt_value, delta=1e-6)
                self.assertEqual(row["iteration"], 10)
                self.assertEqual(len(opt.forward_objective), 10)
                # deterministic: the simulated cost equals the bound
                self.assertAlmostEqual(opt.forward_objective[-1], opt_value, delta=1e-6)
                self.assertAlmostEqual(opt.optimistic_bound(), opt_value, delta=1e-6)
                sol = opt.policy.get_first_stage_solution()
                np.testing.assert_allclose(list(sol.decisions.values()), first, atol=1e-6)
                self.assertAlmostEqual(sol.objective, opt_value, delta=1e-6)
                self.assertGreater(row["num_solves"], 0)
                self.assertGreater(row["num_cuts"], 0)
                if rule in ("off", "dominance"):
                    self.assertEqual(row["num_archived"], 0)


@needs_scipy
class RandomDemand(unittest.TestCase):
    """Three demand levels at stages 1 and 2 (9 scenarios)."""

    @classmethod
    def setUpClass(cls):
        cls.lattice = random_demand_lattice()
        cls.opt_value, cls.first = inventory_de(cls.lattice, 3)
        cls.model = inventory_model(3)

    def check(self, process=None, **kwargs):
        opt = optimizer(self.model, self.lattice if process is None else process, **kwargs)
        rel_close(self, converge(opt), self.opt_value, 1e-6)
        return opt

    def test_single_pass(self):
        opt = self.check()
        sol = opt.policy.get_first_stage_solution()
        rel_close(self, sol.objective, self.opt_value, 1e-6)
        self.assertTrue(math.isfinite(sol.shadow_prices["I"]))

    def test_forward_on_process(self):
        # forward paths are sampled from the process the lattice describes (the same values and
        # probabilities), the cuts are computed on the lattice
        self.check(random_demand_process(), lattice=self.lattice, forward_on_process=True)

    def test_without_node_bases(self):
        self.check(per_node_basis=False)

    def test_other_rules(self):
        for rule in ("off", "dominance", "activity"):
            with self.subTest(rule=rule):
                self.check(cut_selection=rule, activity_window=3)

    def test_maximisation(self):
        opt = optimizer(inventory_model(3, sense=-1.0), self.lattice, seed=7, threads=1)
        rel_close(self, converge(opt), -self.opt_value, 1e-6)
        self.assertLess(opt.forward_objective[-1], 0.0)


@needs_scipy
class NestedCVaR(unittest.TestCase):
    def test_monotone_in_the_risk_measure(self):
        lattice = random_demand_lattice()
        model = inventory_model(3)
        neutral, _ = inventory_de(lattice, 3)
        averse = converge(optimizer(model, lattice, risk_measure="nested_cvar", cvar_alpha=0.3, cvar_lambda=0.5))
        self.assertGreaterEqual(averse, neutral - 1e-9)
        self.assertGreater(averse, neutral + 1e-3)     # the tail matters in this problem
        zero = converge(optimizer(model, lattice, risk_measure="nested_cvar", cvar_alpha=0.3, cvar_lambda=0.0))
        rel_close(self, zero, neutral, 1e-6)
        worst = converge(optimizer(model, lattice, risk_measure="worst_case"))
        self.assertGreaterEqual(worst, averse - 1e-9)
        # the minimax value is at least the cost of the most expensive single scenario path
        worst_path = independent_lattice([[0.0], [8.0], [8.0]], [[1.0]] * 3)
        self.assertGreaterEqual(worst, inventory_de(worst_path, 3)[0] - 1e-9)

    def test_cvar_weights_on_two_children(self):
        # One random stage with two equally likely demands: CVaR_0.5 is the cost of the worse
        # child, so the bound is min over stage-0 decisions of c0 + (1 - lambda) E + lambda max,
        # an LP with an epigraph variable for the max.
        lattice = independent_lattice([[0.0], [2.0, 8.0]], [[1.0], [0.5, 0.5]])
        model = inventory_model(2)
        for lam in (0.0, 0.4, 1.0):
            with self.subTest(lam=lam):
                bound = converge(optimizer(model, lattice, risk_measure="nested_cvar", cvar_alpha=0.5, cvar_lambda=lam))
                lp = TreeLP()
                q0, i0, u0 = lp.col(0, 15, ORDER_COST[0]), lp.col(0, 30, 0.5), lp.col(0, math.inf, 10.0)
                r = lp.row(5.0, 5.0)
                for j, v in ((i0, 1.0), (q0, -1.0), (u0, -1.0)):
                    lp.add(r, j, v)
                worst = lp.col(-math.inf, math.inf, lam)
                for d in (2.0, 8.0):
                    q1, i1, u1 = lp.col(0, 15, 0.5 * (1 - lam) * ORDER_COST[1]), lp.col(0, 30, 0.5 * (1 - lam) * 0.5), \
                        lp.col(0, math.inf, 0.5 * (1 - lam) * 10.0)
                    r = lp.row(-d, -d)
                    for j, v in ((i1, 1.0), (q1, -1.0), (u1, -1.0), (i0, -1.0)):
                        lp.add(r, j, v)
                    # worst >= stage-1 cost of this child
                    r = lp.row(-math.inf, 0.0)
                    for j, v in ((q1, ORDER_COST[1]), (i1, 0.5), (u1, 10.0), (worst, -1.0)):
                        lp.add(r, j, v)
                rel_close(self, bound, lp.solve()[0], 1e-6)


@needs_scipy
class TwoReservoirs(unittest.TestCase):
    """Two state variables with random inflows (the all-nodes pass on this lattice:
    test_all_nodes.py)."""

    def test_every_rule(self):
        T = 4
        lattice = reservoir_lattice(T, 4, 11)
        self.assertEqual(lattice.nodes_per_stage[0], 1)
        opt_value = reservoir_de(lattice, T)
        for rule in RULES:
            with self.subTest(rule=rule):
                opt = optimizer(reservoir_model(T), lattice, seed=5, threads=3, cut_selection=rule)
                rel_close(self, converge(opt, 600), opt_value, 1e-5)
                sol = opt.policy.get_first_stage_solution()
                self.assertEqual(len(sol.shadow_prices), 2)
                self.assertTrue(all(v <= 1e-9 for v in sol.shadow_prices.values()))   # water is worth something

    def test_activity_windows(self):
        # Cuts leave the LP after 2 to 50 passes without a binding solve; with an archive they can
        # come back, without one they are deleted. Both converge to the optimum.
        T = 4
        lattice = reservoir_lattice(T, 4, 11)
        opt_value = reservoir_de(lattice, T)
        for window, cap in ((2, -1), (5, -1), (2, 0), (50, 0)):
            for mode in ("single", "all_nodes", "process"):
                with self.subTest(window=window, cap=cap, mode=mode):
                    process, kw = lattice, {}
                    if mode == "all_nodes":
                        kw = dict(forward_pass="all_nodes")
                    elif mode == "process":
                        process, kw = reservoir_process(), dict(lattice=lattice, forward_on_process=True)
                    opt = optimizer(reservoir_model(T), process, seed=5, threads=3, cut_selection="activity",
                                    activity_window=window, max_archived_cuts=cap, **kw)
                    archived = 0
                    for _ in range(60):
                        archived = max(archived, opt.iterate(10)["num_archived"])
                    rel_close(self, opt.optimistic_bound(), opt_value, 1e-5)
                    if cap < 0:
                        self.assertGreater(archived, 0)
                    else:
                        self.assertEqual(archived, 0)
        with self.assertRaises(ValueError):
            optimizer(reservoir_model(T), lattice, cut_selection="activity", activity_window=0)


@needs_scipy
class StateSkippingAStage(unittest.TestCase):
    def test_capacity(self):
        lattice = random_demand_lattice()
        opt_value, cap = capacity_de(lattice)
        self.assertGreater(cap, 1e-6)              # the skipping state is used
        for rule in RULES:
            for mode in ("single", "all_nodes", "process"):
                with self.subTest(rule=rule, mode=mode):
                    process, kw = lattice, {}
                    if mode == "all_nodes":
                        kw = dict(forward_pass="all_nodes")
                    elif mode == "process":
                        process, kw = random_demand_process(), dict(lattice=lattice, forward_on_process=True)
                    opt = optimizer(capacity_model(), process, seed=13, threads=3, cut_selection=rule, **kw)
                    # cap is a resource of stages 0 and 1, next to the inventory
                    self.assertEqual(sorted(opt.resource_names(0)), ["I", "cap"])
                    self.assertEqual(sorted(opt.resource_names(1)), ["I", "cap"])
                    self.assertEqual(opt.resource_names(2), [])
                    rel_close(self, converge(opt), opt_value, 1e-6)
                    sol = opt.policy.get_first_stage_solution()
                    self.assertAlmostEqual(sol.decisions["cap"], cap, delta=1e-6)


@needs_scipy
class RandomCoefficients(unittest.TestCase):
    """Random objective coefficient and random coefficient on the incoming state."""

    def test_every_rule(self):
        lattice = markov_lattice()
        opt_value, first = random_coef_de(lattice)
        for rule in RULES:
            for mode in ("single", "all_nodes", "max"):
                with self.subTest(rule=rule, mode=mode):
                    sense = -1.0 if mode == "max" else 1.0
                    kw = dict(forward_pass="all_nodes") if mode == "all_nodes" else {}
                    opt = optimizer(random_coef_model(sense), lattice, seed=17, threads=2, cut_selection=rule, **kw)
                    rel_close(self, converge(opt), sense * opt_value, 1e-6)
                    sol = opt.policy.get_first_stage_solution()
                    np.testing.assert_allclose([sol.decisions[k] for k in ("q", "I", "u")], first, atol=1e-6)
                    # the exact policy's simulated mean equals the optimum (cost per scenario)
                    sim = opt.policy.simulate(4000, seed=5, num_threads=2)
                    c = sim.total_objective
                    self.assertLessEqual(abs(c.mean() - sense * opt_value), 4.0 * c.std(ddof=1) / math.sqrt(len(c)) + 1e-9)


@needs_scipy
class PolicySimulation(unittest.TestCase):
    """Simulation layout, re-evaluation of simulated paths, off-lattice states."""

    def test_simulation(self):
        lattice = random_demand_lattice()
        opt_value, _ = inventory_de(lattice, 3)
        opt = optimizer(inventory_model(3), lattice, seed=7, threads=4)
        converge(opt)
        policy = opt.policy
        N = 500
        sim = policy.simulate(N, seed=99, num_threads=4)
        self.assertEqual((sim.sample_size, sim.num_stages), (N, 3))
        self.assertEqual(list(sim.decisions), ["q", "I", "u"])
        self.assertEqual(list(sim.duals), ["init", "bal"])
        self.assertEqual(list(sim.shadow_prices), ["I"])
        self.assertEqual(list(sim.state), ["d"])
        duals, shadow = sim.duals, sim.shadow_prices["I"]
        self.assertTrue(np.isfinite(duals["init"][:, 0]).all() and np.isnan(duals["init"][:, 1:]).all())
        self.assertTrue(np.isnan(duals["bal"][:, 0]).all() and np.isfinite(duals["bal"][:, 1:]).all())
        self.assertTrue(np.isfinite(shadow[:, :2]).all() and np.isnan(shadow[:, 2]).all())   # no future at the end
        self.assertTrue(np.isfinite(sim.decisions["q"]).all())
        self.assertTrue((sim.state["d"][:, 0] == 0.0).all())
        c = sim.total_objective
        self.assertLessEqual(abs(c.mean() - opt_value), 4.0 * c.std(ddof=1) / math.sqrt(N))
        # re-evaluating the simulated paths reproduces the rewards
        again = policy.simulate_paths(sim.paths)
        np.testing.assert_allclose(again.stage_objective, sim.stage_objective, rtol=0, atol=1e-9)
        # the root solution agrees with the simulation's first stage
        sol = policy.get_first_stage_solution()
        self.assertAlmostEqual(sol.decisions["q"], sim.decisions["q"][0, 0], delta=1e-9)
        self.assertLess(sol.shadow_prices["I"], 0.0)   # more inventory lowers the future cost
        self.assertEqual(list(sol.duals), ["init"])
        rel_close(self, sol.objective, opt_value, 1e-6)
        self.assertAlmostEqual(sol.stage_objective, sim.stage_objective[0, 0], delta=1e-9)
        # an off-lattice state at stage 1 uses the nearest node's value function with the
        # coefficients evaluated at the state
        off = policy.get_solution(1, {"d": 5.2}, resources={"I": 3.0})
        self.assertEqual(off.state["d"], 5.2)
        self.assertAlmostEqual(off.resources["I"], 3.0 + off.decisions["q"] + off.decisions["u"] - 5.2, delta=1e-9)
        with self.assertRaises(ValueError):
            policy.get_solution(1, {"d": 5.2})


class Errors(unittest.TestCase):
    def test_infeasible_stage_and_unknown_state(self):
        import glob
        import os
        lattice = random_demand_lattice()
        # no order or unmet-demand variables: demands 5 and 8 exceed the initial inventory 3
        from fast_sddp import DecisionProblem, rand
        m = DecisionProblem("bad")
        m.maximize = False
        i0 = m.add_variable(0, "I", lb=0)
        m.add_constraint(i0 == 3.0, "init")
        i1 = m.add_variable(1, "I", lb=0)
        m.add_constraint(i1 - i0 == -rand("d"), "bal")
        import tempfile
        with tempfile.TemporaryDirectory() as d:   # the MPS dumps of the failing LPs go there
            # all nodes: stage-1 nodes 1 and 2 fail in different chunks of the parallel node loop,
            # so at least one failing solve runs on a worker thread
            opt = optimizer(m, lattice, seed=3, threads=4, forward_pass="all_nodes", error_dir=d)
            with self.assertRaises(RuntimeError):
                opt.iterate(3)
            dumps = glob.glob(os.path.join(d, "fast_sddp_error_INFEASIBLE_stage1_node*.mps"))
            self.assertEqual(sorted(os.path.basename(f)[-9:] for f in dumps), ["node1.mps", "node2.mps"])
        # a state the lattice does not know
        m2 = inventory_model(3)
        m2.variables[0].obj = "price"
        with self.assertRaises(RuntimeError):
            DynamicOptimizer(m2, lattice)
        with self.assertRaises(ValueError):
            DynamicOptimizer(inventory_model(3), lattice, forward_on_process=True)


if __name__ == "__main__":
    unittest.main()
