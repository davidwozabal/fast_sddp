"""All-nodes forward pass (forward_pass="all_nodes"): valid and converging bounds against
deterministic equivalents, the forward objective as the probability-weighted sum of the node
stage objectives, predecessor draws by posterior probability, results independent of the thread
count, experience replay and nested CVaR, options and errors."""
import importlib.util
import json
import math
import unittest

import numpy as np

from fast_sddp import DynamicOptimizer, Lattice

from _models import (RULES, converge, independent_lattice, inventory_de, inventory_model, markov_lattice, optimizer,
                     random_coef_de, random_coef_model, random_demand_lattice, random_demand_process, rel_close,
                     reservoir_de, reservoir_lattice, reservoir_model, reservoir_process)

needs_scipy = unittest.skipUnless(importlib.util.find_spec("scipy") is not None,
                                  "scipy is needed for the deterministic equivalents")


def converge_below(test, opt, bound, max_passes=400, sense=1.0):
    """converge() that also checks every summary row: the bound of a minimisation (sense 1) never
    exceeds `bound`, that of a maximisation (sense -1) never falls below it."""
    value = converge(opt, max_passes)
    for b in opt.summary["optimistic_bound"]:
        test.assertLessEqual(sense * (b - bound), 1e-9 * max(1.0, abs(bound)), "bound %r beyond %r" % (b, bound))
    return value


def forward_objective(opt, lattice, iteration, discount):
    """The forward objective of training iteration `iteration` (0-based) recomputed from the
    current policy: every node solved at the resources leaving its drawn predecessor, stage
    objectives weighted by the node probabilities and discounted by stage."""
    policy = opt.policy
    value, previous = 0.0, None
    for t in range(policy.num_stages):
        nodes = lattice.get_nodes(t)
        solutions = []
        for node in nodes:
            incoming = previous[opt._sddp.all_nodes_predecessor(iteration, t, node.local_index)] if t > 0 else None
            solutions.append(policy.get_solution(t, node.values, resources=incoming))
        value += discount ** t * sum(node.unconditional_probability * s.stage_objective
                                     for node, s in zip(nodes, solutions))
        previous = solutions
    return value


@needs_scipy
class Convergence(unittest.TestCase):
    """The bound never passes the deterministic equivalent and converges to it."""

    def test_random_demand_every_rule(self):
        lattice = random_demand_lattice()
        de, _ = inventory_de(lattice, 3)
        for rule in RULES:
            with self.subTest(rule=rule):
                opt = optimizer(inventory_model(3), lattice, forward_pass="all_nodes", cut_selection=rule,
                                activity_window=3)
                rel_close(self, converge_below(self, opt, de), de, 1e-6)

    def test_two_reservoirs_every_rule(self):
        T = 4
        lattice = reservoir_lattice(T, 4, 11)
        de = reservoir_de(lattice, T)
        for rule in RULES:
            with self.subTest(rule=rule):
                opt = optimizer(reservoir_model(T), lattice, seed=5, threads=3, forward_pass="all_nodes",
                                cut_selection=rule)
                rel_close(self, converge_below(self, opt, de, 600), de, 1e-5)

    def test_random_coefficients_and_maximisation(self):
        # markov_lattice has stage-dependent transitions, so the posteriors are not the
        # unconditional probabilities of the previous stage.
        lattice = markov_lattice()
        de, first = random_coef_de(lattice)
        for sense in (1.0, -1.0):
            with self.subTest(sense=sense):
                opt = optimizer(random_coef_model(sense), lattice, seed=17, forward_pass="all_nodes")
                rel_close(self, converge_below(self, opt, sense * de, sense=sense), sense * de, 1e-6)
                sol = opt.policy.get_first_stage_solution()
                np.testing.assert_allclose([sol.decisions[k] for k in ("q", "I", "u")], first, atol=1e-6)

    def test_experience_replay(self):
        lattice = random_demand_lattice()
        de, _ = inventory_de(lattice, 3)
        for selection in ("cyclic", "best"):
            with self.subTest(selection=selection):
                opt = optimizer(inventory_model(3), lattice, forward_pass="all_nodes", replay_interval=2,
                                replay_batch_size=2, replay_selection=selection)
                rel_close(self, converge_below(self, opt, de), de, 1e-6)
                self.assertGreater(opt.num_replay_solves, 0)

    def test_nested_cvar_reaches_the_single_path_value(self):
        # The nested-CVaR value of the lattice does not depend on how trial points are chosen.
        lattice = random_demand_lattice()
        neutral, _ = inventory_de(lattice, 3)
        kw = dict(risk_measure="nested_cvar", cvar_alpha=0.3, cvar_lambda=0.5)
        averse = converge(optimizer(inventory_model(3), lattice, forward_pass="all_nodes", **kw))
        single = converge(optimizer(inventory_model(3), lattice, **kw))
        rel_close(self, averse, single, 1e-6)
        self.assertGreater(averse, neutral + 1e-3)


class ForwardObjective(unittest.TestCase):
    """The forward objective of an all-nodes iteration is sum_t gamma^t sum_i p(t, i) r(t, i)."""

    def test_probability_weighted_node_objectives(self):
        lattice = markov_lattice()
        for rule in ("level1", "activity"):
            with self.subTest(rule=rule):
                opt = optimizer(random_coef_model(1.0), lattice, seed=3, threads=2, forward_pass="all_nodes",
                                discount_factor=0.9, cut_selection=rule, activity_window=2)
                for k in range(10):
                    expected = forward_objective(opt, lattice, k, 0.9)   # value functions before iteration k
                    opt.iterate(1)
                    rel_close(self, opt.forward_objective[k], expected, 1e-9)

    @needs_scipy
    def test_single_node_stages_equal_the_single_path(self):
        # One node per stage: the only path is solved, so the training is the single-path
        # training bit for bit; the forward objective is the cost of the policy, optimal once the
        # bound has converged.
        d = [0.0, 6.0, 4.0, 7.0]
        chain = independent_lattice([[v] for v in d], [[1.0]] * 4)
        de, _ = inventory_de(chain, 4, d)
        opt = optimizer(inventory_model(4, d), chain, forward_pass="all_nodes")
        single = optimizer(inventory_model(4, d), chain)
        for _ in range(10):
            row = opt.iterate(1)
            self.assertEqual(row["optimistic_bound"], single.iterate(1)["optimistic_bound"])
        np.testing.assert_array_equal(opt.forward_objective, single.forward_objective)
        self.assertEqual(row["num_solves"], single.summary["num_solves"].iloc[-1])
        self.assertAlmostEqual(row["optimistic_bound"], de, delta=1e-6)
        self.assertAlmostEqual(opt.forward_objective[-1], de, delta=1e-6)


@needs_scipy
class CutsAtOwnTrialPoints(unittest.TestCase):
    """On a scenario tree (one predecessor per node, so no randomness in the draws) every node is
    solved backward at its own incoming state, the resources leaving its parent: after each iteration
    the value function of a non-leaf node reaches, at its trial point, the expected optimal value
    of its children's stage problems there, and the bound reaches the deterministic equivalent
    within a few iterations."""

    def test_binary_tree(self):
        T = 4
        values = [[[0.0]]] + [[[(7.5 if i % 2 else 2.0) + 0.37 * i + 0.1 * t] for i in range(2 ** t)]
                              for t in range(1, T)]
        trans = [np.kron(np.eye(2 ** t), [0.4, 0.6]) for t in range(T - 1)]
        tree = Lattice.from_arrays("d", values=values, transitions=trans)
        de, _ = inventory_de(tree, T)
        for rule in RULES:
            with self.subTest(rule=rule):
                opt = optimizer(inventory_model(T), tree, seed=5, forward_pass="all_nodes", cut_selection=rule)
                for _ in range(20):
                    before, x_out = opt.policy, []
                    for t in range(T):
                        x_out.append([before.get_solution(t, node.values, resources=x_out[t - 1][node.local_index // 2]
                                                          if t > 0 else None) for node in tree.get_nodes(t)])
                    self.assertLessEqual(opt.iterate(1)["optimistic_bound"], de + 1e-9 * max(1.0, abs(de)))
                    after = opt.policy
                    for t in range(T - 1):
                        for node in tree.get_nodes(t):
                            x = x_out[t][node.local_index].resources["I"]
                            children = sum(node.get_transition_probability(c) *
                                           after.get_solution(t + 1, c.values, resources={"I": x}).objective
                                           for c in node.successors)
                            own = opt.get_value_function(t, node.values).get_value([x])
                            self.assertGreaterEqual(own, children - 1e-5 - 1e-7 * max(1.0, abs(children)))
                # nested Benders decomposition on the tree: converged within the 20 iterations
                rel_close(self, opt.optimistic_bound(), de, 1e-6)


class PredecessorDraws(unittest.TestCase):
    """Node (t, i) draws its predecessor m with the posterior P(m | i) = p(m) P(m -> i) / p(i)."""

    def test_frequencies_follow_the_posteriors(self):
        T, draws = 4, 3000
        lattice = reservoir_lattice(T, 6, 17)
        opt = optimizer(reservoir_model(T), lattice, seed=3, threads=1, forward_pass="all_nodes")
        same = optimizer(reservoir_model(T), lattice, seed=3, threads=4, forward_pass="all_nodes")
        draw = opt._sddp.all_nodes_predecessor
        for t in range(1, T):
            previous = lattice.get_nodes(t - 1)
            for node in lattice.get_nodes(t):
                post = np.array([node.get_posterior_probability(m) for m in previous])
                bayes = np.array([m.unconditional_probability * m.get_transition_probability(node) for m in previous])
                np.testing.assert_allclose(post, bayes / node.unconditional_probability, rtol=0, atol=1e-12)
                drawn = np.array([draw(k, t, node.local_index) for k in range(draws)])
                self.assertTrue((post[drawn] > 0).all())
                freq = np.bincount(drawn, minlength=len(previous)) / draws
                np.testing.assert_array_less(np.abs(freq - post), 4 * np.sqrt(post * (1 - post) / draws) + 1e-12)
                self.assertEqual([same._sddp.all_nodes_predecessor(k, t, node.local_index) for k in range(50)],
                                 drawn[:50].tolist())
        with self.assertRaises(IndexError):
            draw(0, 0, 0)


class ThreadCountIndependence(unittest.TestCase):
    """Bounds, forward objectives, counts and simulations are bit-identical for 1, 2 and 4
    threads."""

    def test_bit_identical(self):
        T, K, iterations = 6, 24, 15
        lattice = reservoir_lattice(T, K, 31)
        variants = [dict(cut_selection=rule, activity_window=4) for rule in RULES]
        variants += [dict(replay_interval=3, replay_batch_size=4),
                     dict(risk_measure="nested_cvar", cvar_alpha=0.2, cvar_lambda=0.5)]
        for kw in variants:
            with self.subTest(**kw):
                runs = []
                for threads in (1, 2, 4):
                    opt = optimizer(reservoir_model(T), lattice, seed=23, threads=threads, forward_pass="all_nodes",
                                    **kw)
                    bounds = [opt.iterate(1)["optimistic_bound"] for _ in range(iterations)]
                    counts = opt.summary[["num_cuts", "num_archived", "num_solves", "num_replay_solves"]].to_numpy()
                    sims = [opt.policy.simulate(40, seed=3, num_threads=threads).stage_objective,
                            opt.policy.simulate(40, seed=3, num_threads=threads,
                                                process=reservoir_process()).stage_objective]
                    runs.append((np.array(bounds), opt.forward_objective, counts, sims))
                for bounds, objectives, counts, sims in runs[1:]:
                    np.testing.assert_array_equal(bounds, runs[0][0])
                    np.testing.assert_array_equal(objectives, runs[0][1])
                    np.testing.assert_array_equal(counts, runs[0][2])
                    for a, b in zip(sims, runs[0][3]):
                        np.testing.assert_array_equal(a, b)


class Options(unittest.TestCase):
    def test_name_and_options(self):
        lattice = random_demand_lattice()
        opt = optimizer(inventory_model(3), lattice, forward_pass="All_Nodes")
        self.assertEqual(opt.options["forward_pass"], "all_nodes")
        again = DynamicOptimizer(inventory_model(3), lattice, **json.loads(json.dumps(opt.options)))
        self.assertEqual(again.options, opt.options)
        for _ in range(4):
            self.assertEqual(opt.iterate(3)["optimistic_bound"], again.iterate(3)["optimistic_bound"])
        np.testing.assert_array_equal(opt.forward_objective, again.forward_objective)

    def test_solves_per_iteration(self):
        # forward: every node (1 + 3 + 3); backward: every node after stage 0 (3 + 3); plus the
        # root solve for the bound after every iteration (no convergence check before
        # window_size iterations)
        opt = optimizer(inventory_model(3), random_demand_lattice(), forward_pass="all_nodes")
        self.assertEqual(opt.iterate(5)["num_solves"], 5 * (13 + 1))

    def test_errors(self):
        lattice, process = random_demand_lattice(), random_demand_process()
        with self.assertRaises(ValueError):
            optimizer(inventory_model(3), process, lattice=lattice, forward_pass="all_nodes", forward_on_process=True)
        for value in ("EVERYNODE", "ALLNODES"):
            with self.assertRaises(ValueError):
                optimizer(inventory_model(3), lattice, forward_pass=value)
        # an attached process is used by simulations only
        opt = optimizer(inventory_model(3), process, lattice=lattice, forward_pass="all_nodes")
        self.assertIs(opt.process, process)
        opt.iterate(3)
        self.assertEqual(opt.policy.simulate(10, seed=1).sample_size, 10)
        self.assertEqual(opt.policy.simulate(10, seed=1, process=process).sample_size, 10)
        self.assertTrue(math.isfinite(opt.optimistic_bound()))


if __name__ == "__main__":
    unittest.main()
