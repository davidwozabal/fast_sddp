"""Benchmarks: the clairvoyant solutions (Clairvoyant), the expected-value problem and the lookahead
policy (Averager).

The deterministic LPs are checked against the same problems built independently in ``_models``
and solved with HiGHS (scipy): every clairvoyant path, the expected-value problem at the expected
states and single lookahead decisions with updated and with fixed forecasts. On small lattices,
whose paths can be enumerated with their probabilities, the exact clairvoyant mean, the
deterministic equivalent and the exact expected cost of the lookahead policy are ordered as the
theory says (and the other way round for a maximization). Further: identical results for 1, 2
and 4 threads, given paths, discounting and undiscounted duals, the paths shared with
Policy.simulate, errors and Ctrl-C.
"""
import math
import os
import signal
import tempfile
import threading
import time
import unittest

import numpy as np

from fast_sddp import (AutoregressiveModel, Averager, Clairvoyant, DecisionProblem, DynamicOptimizer,
                      IndependentProcess, Lattice, LookaheadPolicy, MarkovProcess, NormalDist, Simulation,
                      StateSpaceModel, TimeSeriesSample, avg, rand)
from _models import (chain, independent_lattice, inventory_de, inventory_model, inventory_tree_lp, lattice_paths,
                     markov_lattice, random_coef_model, random_coef_tree_lp, random_demand_lattice, reservoir_model,
                     reservoir_process, reservoir_tree_lp)

TOL = 1e-7


def discounted(sim, gamma):
    """Discounted total objective of every path of a simulation."""
    return (sim.stage_objective * gamma ** np.arange(sim.num_stages)).sum(axis=1)


def close(test, a, b, tol=TOL):
    test.assertLessEqual(abs(a - b), tol * max(1.0, abs(b)), "%r vs %r" % (a, b))


def ar_demand(start=4.0):
    """d' = 1 + 0.5 d + N(0, 1), from start."""
    return AutoregressiveModel("d", initial_state=start, lag_coefficients=0.5, error=NormalDist(mean=1.0, std=1.0))


def ar_forecast(x, n):
    """E[d_{t+k} | d_t = x] for k = 1 .. n of ar_demand."""
    out = []
    for _ in range(n):
        x = 1.0 + 0.5 * x
        out.append(x)
    return out


class ClairvoyantAgainstHighs(unittest.TestCase):
    """Every clairvoyant path equals the deterministic LP of the path (HiGHS)."""

    def check_paths(self, problem, lattice, tree_lp, sense=1.0, gamma=1.0):
        paths, _ = lattice_paths(lattice, problem.num_stages)
        sim = Clairvoyant(problem, lattice, discount_factor=gamma, num_threads=2).simulate_paths(paths)
        self.assertIsInstance(sim, Simulation)
        self.assertEqual((sim.sample_size, sim.num_stages), (len(paths), problem.num_stages))
        self.assertTrue(np.array_equal(np.stack([sim.state[n] for n in lattice.names], axis=2), paths))
        totals = discounted(sim, gamma)
        for k, path in enumerate(paths):
            value, _ = tree_lp(chain(path), discount=gamma)
            close(self, sense * totals[k], value)

    def test_inventory(self):
        self.check_paths(inventory_model(3), random_demand_lattice(), inventory_tree_lp)

    def test_random_coefficients(self):
        # random objective coefficient (price) and random matrix coefficient (retention)
        self.check_paths(random_coef_model(1.0), markov_lattice(), random_coef_tree_lp)

    def test_maximisation(self):
        self.check_paths(random_coef_model(-1.0), markov_lattice(), random_coef_tree_lp, sense=-1.0)

    def test_discounting(self):
        self.check_paths(inventory_model(3), random_demand_lattice(), inventory_tree_lp, gamma=0.8)
        self.check_paths(random_coef_model(1.0), markov_lattice(), random_coef_tree_lp, gamma=0.5)

    def test_process_paths(self):
        """Sampled process paths: the stored states are the paths the LPs were solved for."""
        problem, proc = reservoir_model(4), reservoir_process()
        sim = Clairvoyant(problem, proc, num_threads=2).simulate(20, seed=3)
        for k in range(sim.sample_size):
            path = np.stack([sim.state["a"][k], sim.state["b"][k]], axis=1)
            close(self, sim.total_objective[k], reservoir_tree_lp(chain(path)))


class BoundsOnLattices(unittest.TestCase):
    """Exact expectations over all lattice paths: EV <= clairvoyant <= DE <= lookahead (minimization)."""

    def exact(self, problem, lattice, update):
        paths, probs = lattice_paths(lattice, problem.num_stages)
        averager = Averager(problem, lattice, update_expectations=update, num_threads=3)
        ws = probs @ Clairvoyant(problem, lattice, num_threads=3).simulate_paths(paths).total_objective
        la = probs @ averager.policy.simulate_paths(paths).total_objective
        ev = averager.solve().total_objective[0]
        return ev, ws, la

    def test_minimisation(self):
        lattice = random_demand_lattice()
        de, _ = inventory_de(lattice, 3)
        for update in (False, True):
            ev, ws, la = self.exact(inventory_model(3), lattice, update)
            # randomness in the right-hand sides only: Jensen's inequality for the EV problem
            self.assertLessEqual(ev, ws + 1e-9)
            self.assertLessEqual(ws, de + 1e-9)
            self.assertLessEqual(de, la + 1e-9)
            self.assertLess(ws, la - 1e-3)

    def test_maximisation(self):
        lattice = random_demand_lattice()
        de, _ = inventory_de(lattice, 3)
        ev, ws, la = self.exact(inventory_model(3, sense=-1.0), lattice, True)
        self.assertGreaterEqual(ev, ws - 1e-9)
        self.assertGreaterEqual(ws, -de - 1e-9)
        self.assertGreaterEqual(-de, la - 1e-9)

    def test_random_coefficients(self):
        """Random prices and retention factors on a Markov lattice: no EV relation, but the bounds hold."""
        lattice = markov_lattice()
        de = random_coef_tree_lp_de(lattice)
        for update in (False, True):
            _, ws, la = self.exact(random_coef_model(1.0), lattice, update)
            self.assertLessEqual(ws, de + 1e-9)
            self.assertLessEqual(de, la + 1e-9)
            _, ws_max, la_max = self.exact(random_coef_model(-1.0), lattice, update)
            close(self, ws_max, -ws)
            close(self, la_max, -la)

    def test_sampled_clairvoyant_mean(self):
        """The sampled mean converges to the exact clairvoyant mean (lattice paths, same probabilities)."""
        lattice = random_demand_lattice()
        _, ws, _ = self.exact(inventory_model(3), lattice, False)
        sim = Clairvoyant(inventory_model(3), lattice).simulate(20000, seed=5)
        se = sim.total_objective.std(ddof=1) / math.sqrt(sim.sample_size)
        self.assertLess(abs(sim.total_objective.mean() - ws), 4 * se)


def random_coef_tree_lp_de(lattice):
    """Deterministic equivalent of random_coef_model on the lattice (minimization)."""
    from _models import scenario_tree
    return random_coef_tree_lp(scenario_tree(lattice, 4))[0]


class ExpectedValue(unittest.TestCase):
    """The EV problem equals the deterministic LP at the expected states."""

    def test_lattice(self):
        lattice = markov_lattice()
        sim = Averager(random_coef_model(1.0), lattice).solve()
        expected = np.array([sum(n.unconditional_probability * np.asarray(n.values) for n in lattice.get_nodes(t))
                             for t in range(4)])
        state = np.stack([sim.state[n] for n in lattice.names], axis=2)[0]
        self.assertTrue(np.allclose(state, expected, atol=1e-12))
        value, _ = random_coef_tree_lp(chain(expected))
        self.assertEqual(sim.sample_size, 1)
        close(self, sim.total_objective[0], value)

    def test_process(self):
        """Linear AR process: the expected path is the chain a + A x from the initial state; the
        coefficients (max(a, 0), a nonlinear function) are evaluated at the expected states."""
        T = 5
        sim = Averager(reservoir_model(T), reservoir_process()).solve()
        path = [np.array([3.0, 2.0])]
        for _ in range(T - 1):
            path.append(np.array([1.5, 1.0]) + 0.5 * path[-1])
        self.assertTrue(np.allclose(np.stack([sim.state["a"][0], sim.state["b"][0]], axis=1), path, atol=1e-12))
        close(self, sim.total_objective[0], reservoir_tree_lp(chain(path)))

    def test_random_initial_state(self):
        """A random initial state: the expected path starts at its mean."""
        proc = IndependentProcess("d", distribution=NormalDist(mean=6.0, std=1.0))
        sim = Averager(inventory_model(3), proc).solve()
        self.assertEqual(sim.state["d"][0].tolist(), [6.0, 6.0, 6.0])

    def test_combined_and_state_space(self):
        """Expected initial states and chained expectations of a combined process and of a
        state-space model whose hidden state is part of the state."""
        price = IndependentProcess("p", distribution=NormalDist(mean=1.0, std=0.1))
        sim = Averager(inventory_model(3), MarkovProcess.combine(ar_demand(), price)).solve()
        self.assertEqual(sim.state["d"][0].tolist(), [4.0, 3.0, 2.5])
        self.assertEqual(sim.state["p"][0].tolist(), [1.0, 1.0, 1.0])
        hidden = AutoregressiveModel("h", initial_state=2.0, lag_coefficients=0.5, error=NormalDist(mean=1.0, std=1.0))
        ssm = StateSpaceModel("d", hidden=hidden, initial_output=3.0, output_matrix=[[2.0]],
                              error=NormalDist(mean=0.5, std=0.1), expose_hidden=True)
        sim = Averager(inventory_model(3), ssm).solve()
        self.assertEqual(sim.state["h"][0].tolist(), [2.0, 2.0, 2.0])
        self.assertEqual(sim.state["d"][0].tolist(), [3.0, 4.5, 4.5])
        hidden_only = StateSpaceModel("d", hidden=hidden, initial_output=3.0, output_matrix=[[2.0]])
        with self.assertRaisesRegex(ValueError, "conditional expectations"):
            Averager(inventory_model(3), hidden_only)

    def test_discounting_and_duals(self):
        """Two stages: buy x <= 5 at 1, sell min(x, d) at 3 in stage 1 (d = 10). The shadow price of x
        (marginal value of a unit carried into stage 1) and the dual of the sales limit are 3 in
        stage-1 units for every discount factor; the objective is -5 + gamma * 15."""
        m = DecisionProblem("trade")
        x = m.add_variable(0, "x", lb=0, ub=5.0, obj=-1.0)
        s = m.add_variable(1, "s", lb=0, obj=3.0, ub=rand("d"))
        m.add_constraint(s - x <= 0.0, "limit")
        proc = IndependentProcess("d", distribution=NormalDist(mean=10.0, std=0.0), initial_state=10.0)
        for gamma in (1.0, 0.9, 0.5):
            averager = Averager(m, proc, discount_factor=gamma)
            sim = averager.solve()
            close(self, discounted(sim, gamma)[0], -5.0 + gamma * 15.0)
            self.assertAlmostEqual(sim.shadow_prices["x"][0, 0], 3.0, places=9)
            self.assertTrue(math.isnan(sim.shadow_prices["x"][0, 1]))
            self.assertAlmostEqual(sim.duals["limit"][0, 1], 3.0, places=9)
            self.assertEqual(sim.stage_objective[0].tolist(), [-5.0, 15.0])
            first = averager.policy.get_first_stage_solution()
            self.assertAlmostEqual(first.shadow_prices["x"], 3.0, places=9)
            self.assertAlmostEqual(first.objective, -5.0 + gamma * 15.0, places=9)
            self.assertEqual(first.stage_objective, -5.0)


class Lookahead(unittest.TestCase):
    """Single lookahead decisions against HiGHS: the stage's data observed, the future at its forecast."""

    def test_process_forecasts(self):
        """AR demand: with update_expectations the future stages use E[d_s | d_1 = 7]; without, the
        expected path from the initial state 4 (E[d_s])."""
        problem, proc = inventory_model(4), ar_demand()
        for update in (True, False):
            policy = Averager(problem, proc, update_expectations=update).policy
            self.assertIsInstance(policy, LookaheadPolicy)
            sol = policy.get_solution(1, {"d": 7.0}, resources={"I": 3.0})
            future = ar_forecast(7.0, 2) if update else ar_forecast(4.0, 3)[1:]
            value, cols = inventory_tree_lp(chain([[7.0]] + [[v] for v in future], t0=1), inv_in=3.0)
            close(self, sol.objective, value)
            self.assertEqual(sol.stage, 1)
            self.assertAlmostEqual(sol.stage_objective, 1.8 * cols[0][0] + 0.5 * cols[0][1] + 10 * cols[0][2], places=9)
            self.assertEqual(sorted(sol.decisions), ["I", "q", "u"])
            self.assertEqual(list(sol.resources), ["I"])

    def test_lattice_forecasts(self):
        """Markov lattice: with update_expectations the future stages use the exact conditional
        expectations E[x_s | node]."""
        lattice = markov_lattice()
        node = lattice.get_nodes(1)[1]
        policy = Averager(random_coef_model(1.0), lattice).policy
        sol = policy.get_solution(1, node, resources={"I": 2.0})
        states = [np.asarray(node.values)]
        prob = {node: 1.0}
        for t in (2, 3):
            nxt = {}
            for n, p in prob.items():
                for c in n.successors:
                    nxt[c] = nxt.get(c, 0.0) + p * n.get_transition_probability(c)
            states.append(sum(p * np.asarray(c.values) for c, p in nxt.items()))
            prob = nxt
        value, _ = random_coef_tree_lp(chain(states, t0=1), inv_in=2.0)
        close(self, sol.objective, value)

    def test_rolled_solutions_equal_simulation(self):
        """get_solution rolled along a path gives the decisions of simulate_paths."""
        problem, proc = inventory_model(4), ar_demand()
        policy = Averager(problem, proc, num_threads=2).policy
        paths = proc.simulate(5, num_stages=4, seed=2)
        sim = policy.simulate_paths(paths)
        for k in range(5):
            sol = policy.get_first_stage_solution(paths.values[k, 0])
            for t in range(4):
                if t > 0:
                    sol = policy.get_solution(t, paths.values[k, t], resources=sol)
                for name, v in sol.decisions.items():
                    self.assertEqual(v, sim.decisions[name][k, t])
                self.assertEqual(sol.stage_objective, sim.stage_objective[k, t])

    def test_policy_on_its_lattice_paths(self):
        """A simulation on the lattice uses the sampled nodes: the same as simulate_paths on their values."""
        lattice = markov_lattice()
        policy = Averager(random_coef_model(1.0), lattice).policy
        sim = policy.simulate(300, seed=1)
        again = policy.simulate_paths(sim.paths)
        self.assertTrue(np.array_equal(sim.stage_objective, again.stage_objective))


class Reproducibility(unittest.TestCase):
    """Identical results for 1, 2 and 4 threads; the paths of Policy.simulate."""

    def assert_same(self, sims):
        for sim in sims[1:]:
            self.assertTrue(np.array_equal(sims[0]._block, sim._block, equal_nan=True))

    def test_threads_process(self):
        problem, proc = reservoir_model(6), reservoir_process()
        for update in (False, True):
            runs = [Averager(problem, proc, num_threads=n, update_expectations=update) for n in (1, 2, 4)]
            self.assert_same([Clairvoyant(problem, proc, num_threads=n).simulate(64, seed=11) for n in (1, 2, 4)])
            self.assert_same([Clairvoyant(problem, proc).simulate(64, seed=11, num_threads=n) for n in (1, 3)])
            self.assert_same([r.policy.simulate(32, seed=11) for r in runs])
            self.assert_same([r.policy.simulate(32, seed=11, num_threads=3) for r in runs])
            self.assert_same([r.solve() for r in runs])

    def test_threads_lattice(self):
        lattice = markov_lattice()
        runs = [Averager(random_coef_model(1.0), lattice, num_threads=n) for n in (1, 2, 4)]
        self.assert_same([Clairvoyant(random_coef_model(1.0), lattice, num_threads=n).simulate(200, seed=4)
                          for n in (1, 2, 4)])
        self.assert_same([r.policy.simulate(100, seed=4) for r in runs])
        paths, _ = lattice_paths(lattice, 4)
        self.assert_same([r.policy.simulate_paths(paths) for r in runs])

    def test_threads_scaling_random_matrix(self):
        # With Clp's scaling every solve scales its own matrix (random elements: max(a - 3, 0) y,
        # max(b - 2, 0) x_{t-1} and the retention factor of random_coef_model), not the matrix that
        # an LP of the thread solved first.
        problem = DecisionProblem("scaled")
        problem.maximize = False
        prev = None
        for t in range(6):
            x = problem.add_variable(t, "x", lb=0, ub=10.0, obj=1.0 + 0.1 * t)
            y = problem.add_variable(t, "y", lb=0, ub=8.0, obj=rand("b"))
            u = problem.add_variable(t, "u", lb=0, obj=20.0)
            need = x + rand.max(rand("a") - 3.0, 0.0) * y + u
            if prev is not None:
                need = need + rand.max(rand("b") - 2.0, 0.0) * prev
            problem.add_constraint(need >= 4.0 + rand("a"), "need")
            problem.add_constraint(x + y <= 9.0 + rand("b"), "cap")
            prev = x
        proc = AutoregressiveModel(["a", "b"], initial_state=[3.0, 2.0], lag_coefficients=[[0.5, 0.1], [0.0, 0.5]],
                                   intercept=[1.5, 1.0],
                                   error=NormalDist(mean=[0.2, -0.1], cov=[[1.0, 0.0], [0.0, 0.64]]))
        for args in ({"scaling": True}, {"scaling": True, "steepest_edge": True}):
            with self.subTest(**args):
                runs = [Clairvoyant(problem, proc, num_threads=n, lp_options=args) for n in (1, 4)]
                self.assert_same([r.simulate(1000, seed=3) for r in runs])
                runs = [Averager(problem, proc, num_threads=n, lp_options=args) for n in (1, 4)]
                self.assert_same([r.policy.simulate(100, seed=3) for r in runs])
        lattice = markov_lattice()
        runs = [Clairvoyant(random_coef_model(1.0), lattice, num_threads=n, lp_options={"scaling": True})
                for n in (1, 4)]
        self.assert_same([r.simulate(400, seed=4) for r in runs])

    def test_same_paths_as_policy_simulate(self):
        """The same seed gives the paths of an SDDP policy simulation (process and lattice)."""
        proc = ar_demand()
        lattice = Lattice.from_process(proc, num_stages=4, nodes_per_stage=5,
                                       placement_sample_size=2000, transition_sample_size=2000, seed=1)
        opt = DynamicOptimizer(inventory_model(4), lattice, seed=1, max_iterations=5)
        opt.solve()
        on_process = opt.policy.simulate(50, process=proc, seed=9)
        on_lattice = opt.policy.simulate(50, seed=9)
        self.assertTrue(np.array_equal(Clairvoyant(inventory_model(4), proc).simulate(50, seed=9).state["d"],
                                       on_process.state["d"]))
        clairvoyant = Clairvoyant(inventory_model(4), lattice)
        averager = Averager(inventory_model(4), lattice)
        self.assertTrue(np.array_equal(clairvoyant.simulate(50, seed=9).state["d"], on_lattice.state["d"]))
        self.assertTrue(np.array_equal(averager.policy.simulate(50, seed=9).state["d"], on_lattice.state["d"]))
        self.assertTrue(np.array_equal(averager.policy.simulate(50, seed=9, process=proc).state["d"],
                                       on_process.state["d"]))
        # perfect foresight never loses against a policy on the same path
        ws = clairvoyant.simulate(50, seed=9).total_objective
        self.assertTrue((ws <= opt.policy.simulate(50, seed=9).total_objective + 1e-9).all())

    def test_same_paths_with_fewer_stages(self):
        """Also for fewer stages than the problem, with a process whose paths depend on the number
        of stages it is built for (a state-space model draws the hidden path before the outputs)."""
        T = 4
        hidden = AutoregressiveModel("h", initial_state=2.0, lag_coefficients=0.5, error=NormalDist(mean=1.0, std=1.0))
        ssm = StateSpaceModel("d", hidden=hidden, initial_output=3.0, output_matrix=[[2.0]],
                              error=NormalDist(mean=0.5, std=0.5), expose_hidden=True)
        m = DecisionProblem("storage")
        m.maximize = False
        prev = None
        for t in range(T):
            s = m.add_variable(t, "s", lb=0, ub=10.0, obj=rand("d"))
            if prev is not None:
                m.add_constraint(s <= prev + 1.0, "ramp")
            prev = s
        lattice = Lattice.from_process(ssm, num_stages=T, nodes_per_stage=4,
                                       placement_sample_size=500, transition_sample_size=500, seed=1)
        opt = DynamicOptimizer(m, lattice, seed=1, max_iterations=3)
        opt.solve()
        averager = Averager(m, ssm)
        self.assertTrue(np.array_equal(Clairvoyant(m, ssm).simulate(20, seed=9).state["d"],
                                       opt.policy.simulate(20, process=ssm, seed=9).state["d"]))
        for k in (T, 3, 2, 1):
            with self.subTest(num_stages=k):
                expected = opt.policy.simulate(20, num_stages=k, process=ssm, seed=9).state
                for sim in (averager.policy.simulate(20, num_stages=k, seed=9),
                            averager.policy.simulate(20, num_stages=k, seed=9, process=ssm)):
                    for name in ("h", "d"):
                        self.assertTrue(np.array_equal(sim.state[name], expected[name]))


class GivenPaths(unittest.TestCase):
    def test_time_series_sample_by_name(self):
        lattice = markov_lattice()
        paths, _ = lattice_paths(lattice, 4)
        order = [2, 0, 1]
        sample = TimeSeriesSample(paths[:, :, order], [lattice.names[k] for k in order])
        clairvoyant = Clairvoyant(random_coef_model(1.0), lattice)
        a = clairvoyant.simulate_paths(sample)
        b = clairvoyant.simulate_paths(paths)
        self.assertTrue(np.array_equal(a._block, b._block, equal_nan=True))
        policy = Averager(random_coef_model(1.0), lattice).policy
        self.assertTrue(np.array_equal(policy.simulate_paths(sample).stage_objective,
                                       policy.simulate_paths(paths).stage_objective))

    def test_shapes(self):
        problem, proc = inventory_model(4), ar_demand()
        clairvoyant, policy = Clairvoyant(problem, proc), Averager(problem, proc).policy
        two_d = [[4.0, 3.0, 5.0, 2.0, 9.0], [4.0, 6.0, 1.0, 2.0, 3.0]]   # (n, T) with one state, longer than T
        sim = clairvoyant.simulate_paths(two_d)
        self.assertEqual((sim.sample_size, sim.num_stages), (2, 4))
        self.assertEqual(sim.state["d"].tolist(), [row[:4] for row in two_d])
        la = policy.simulate_paths(two_d, num_stages=2)
        self.assertEqual((la.sample_size, la.num_stages), (2, 2))
        with self.assertRaises(ValueError):
            clairvoyant.simulate_paths([[4.0, 3.0]])                 # shorter than the problem
        with self.assertRaises(RuntimeError):
            policy.simulate_paths([[4.0, 3.0]], num_stages=3)        # shorter than requested
        with self.assertRaises(ValueError):
            clairvoyant.simulate_paths(TimeSeriesSample(np.zeros((1, 4, 1)), ["x"]))
        self.assertEqual(policy.simulate(10, num_stages=2, seed=1).num_stages, 2)
        with self.assertRaises(TypeError):                           # keyword-only arguments
            policy.simulate(10, 2)
        with self.assertRaises(TypeError):
            clairvoyant.simulate(10, 1)


class Errors(unittest.TestCase):
    def test_arguments(self):
        problem, proc = inventory_model(3), ar_demand()
        for cls in (Averager, Clairvoyant):
            with self.subTest(cls=cls.__name__):
                with self.assertRaises(TypeError):     # Clp is the only LP solver
                    cls(problem, proc, solver="CLP")
                with self.assertRaises(TypeError):     # the options are keyword-only
                    cls(problem, proc, 1.0)
                for gamma in (1.5, 0.0, -0.1):
                    with self.assertRaisesRegex(ValueError, "discount_factor"):
                        cls(problem, proc, discount_factor=gamma)
                with self.assertRaises(TypeError):
                    cls(problem, [1, 2, 3])
                with self.assertWarns(UserWarning):
                    cls(problem, proc, lp_options={"initial_cut_rows": 8, "scaling": True})
                benchmark = cls(problem, proc, discount_factor=0.9)
                self.assertEqual((benchmark.num_stages, benchmark.discount_factor), (3, 0.9))
                self.assertIs(benchmark.process, proc)
                self.assertIs(benchmark.problem, problem)
                # core errors name the benchmarks, not the internal solver class
                with self.assertRaisesRegex(RuntimeError, "^benchmark: state variables missing from the process"):
                    cls(problem, IndependentProcess("x", distribution=NormalDist(mean=0.0, std=1.0)))
                with self.assertRaisesRegex(RuntimeError, "^benchmark: the model has 4 stages but the lattice only 3"):
                    cls(inventory_model(4), random_demand_lattice())
        with self.assertRaises(TypeError):
            Averager(problem, proc, update_expectations=1)
        self.assertTrue(Averager(problem, proc).update_expectations)          # re-forecasting by default
        self.assertTrue(Averager(problem, proc).policy.update_expectations)
        self.assertFalse(Averager(problem, proc, update_expectations=False).policy.update_expectations)

    def test_no_expectations(self):
        """A TimeSeriesSample has no conditional expectations: Clairvoyant only (Averager raises at
        construction)."""
        data = np.array([[[0.0], [2.0], [8.0]], [[0.0], [5.0], [5.0]]])
        sample = TimeSeriesSample(data, ["d"])
        clairvoyant = Clairvoyant(inventory_model(3), sample)
        self.assertEqual(clairvoyant.simulate_paths(sample).sample_size, 2)
        self.assertEqual(clairvoyant.simulate(4, seed=1).sample_size, 4)
        with self.assertRaisesRegex(ValueError, "conditional expectations"):
            Averager(inventory_model(3), sample)
        # avg() coefficients need the expectations in every benchmark, the clairvoyant one included
        m = DecisionProblem("avg")
        m.maximize = False
        prev = None
        for t in range(3):
            x = m.add_variable(t, "x", lb=0, ub=10.0, obj=1.0 + avg("d", stages_ahead=1))
            if prev is not None:
                m.add_constraint(x + prev >= rand("d"), "need")
            prev = x
        clairvoyant = Clairvoyant(m, sample)
        for call in (lambda: clairvoyant.simulate_paths(sample), lambda: clairvoyant.simulate(4, seed=1)):
            with self.assertRaisesRegex(RuntimeError, r"avg\(name, k\) coefficients need conditional expectations"):
                call()

    def test_infeasible_path_is_reported(self):
        m = DecisionProblem("infeasible")
        m.maximize = False
        x = m.add_variable(0, "x", lb=0, ub=1.0, obj=1.0)
        y = m.add_variable(1, "y", lb=0, ub=1.0, obj=1.0)
        m.add_constraint(x + y >= rand("d"), "need")
        proc = IndependentProcess("d", distribution=NormalDist(mean=1.0, std=0.0), initial_state=1.0)
        with tempfile.TemporaryDirectory() as d:
            clairvoyant = Clairvoyant(m, proc, error_dir=d)
            self.assertEqual(clairvoyant.simulate_paths([[1.0, 1.5]]).total_objective.tolist(), [1.5])
            with self.assertRaisesRegex(RuntimeError, "clairvoyant solution of path 1.*INFEASIBLE"):
                clairvoyant.simulate_paths([[1.0, 1.0], [1.0, 5.0]])
            self.assertTrue(os.path.exists(os.path.join(d, "fast_sddp_error_INFEASIBLE_clairvoyant_path1.mps")))
            # stage 0 plans with the expected demand 1; the observed 5 at stage 1 cannot be met
            policy = Averager(m, proc, error_dir=d).policy
            with self.assertRaisesRegex(RuntimeError, "lookahead policy, stage 1 of path 0"):
                policy.simulate_paths([[1.0, 5.0]])
            self.assertEqual(policy.simulate_paths([[1.0, 1.0]]).sample_size, 1)


@unittest.skipIf(os.name == "nt", "SIGINT is delivered differently on Windows")
class Interrupt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clairvoyant = Clairvoyant(reservoir_model(12), reservoir_process(), num_threads=2)
        cls.policy = Averager(reservoir_model(12), reservoir_process(), num_threads=2).policy
        start = time.perf_counter()
        cls.clairvoyant.simulate(400, seed=1)
        per_path = (time.perf_counter() - start) / 400
        cls.n = int(min(2e5, 4.0 / max(per_path, 1e-7)))   # about 4 s of work

    def _interrupted(self, run):
        timer = threading.Timer(0.2, lambda: os.kill(os.getpid(), signal.SIGINT))
        start = time.perf_counter()
        timer.start()
        try:
            with self.assertRaises(KeyboardInterrupt):
                run()
        finally:
            timer.cancel()
        return time.perf_counter() - start

    def test_clairvoyant(self):
        self.assertLess(self._interrupted(lambda: self.clairvoyant.simulate(self.n, seed=2)), 2.0)
        self.assertEqual(self.clairvoyant.simulate(10, seed=3).sample_size, 10)

    def test_lookahead(self):
        n = max(10, self.n // 6)
        self.assertLess(self._interrupted(lambda: self.policy.simulate(n, seed=2)), 2.0)
        a = self.policy.simulate(8, seed=3).stage_objective
        self.assertTrue(np.array_equal(a, self.policy.simulate(8, seed=3).stage_objective))


if __name__ == "__main__":
    unittest.main()
