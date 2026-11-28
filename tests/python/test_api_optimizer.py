"""The optimizer, model and lattice signatures: the process and lattice given to an optimizer and
the attached process, explicit keyword-only options, the renamed problem and bound-test options,
the rules of add_variables, and keyword-only arguments of representative methods."""
import inspect
import os
import tempfile
import unittest

import numpy as np

from fast_sddp import (AutoregressiveModel, Averager, Clairvoyant, DecisionProblem, DynamicOptimizer,
                       IndependentProcess, Lattice, NormalDist, avg, rand)

T = 4


def newsvendor(num_stages=T):
    """Inventory problem: buy b at 0.9, sell s at 1.1 up to the demand, carry the inventory I."""
    m = DecisionProblem("inventory")
    I_prev = m.add_variable(0, "I", lb=0, ub=100, obj=-0.9)
    for t in range(1, num_stages):
        I = m.add_variable(t, "I", lb=0, ub=100)
        b = m.add_variable(t, "b", lb=0, obj=-0.9)
        s = m.add_variable(t, "s", lb=0, obj=1.1, ub=rand("demand"))
        m.add_constraint(I == I_prev + b - s, "balance")
        s <= I_prev
        I_prev = I
    return m


def forecast_problem():
    """At stage 1 the variable x is worth 1 per unit up to the expected demand of stage 2,
    avg("demand"), so the stage-1 decision shows the expectation the solve used; a resource r
    links the stages."""
    m = DecisionProblem("forecast")
    r0 = m.add_variable(0, "r", lb=0, ub=1.0)
    m.add_variable(1, "x", lb=0, ub=avg("demand"), obj=1.0)
    r1 = m.add_variable(1, "r", lb=0, ub=1.0)
    r1 == r0
    z = m.add_variable(2, "z", lb=0, obj=1.0)
    z - r1 <= rand("demand")
    return m


def iid_demand():
    return IndependentProcess("demand", distribution=NormalDist(mean=20.0, std=4.0), initial_state=20.0)


def ar_demand():
    # D' = 10 + 0.5 D + e, so E[D' | D] = 10 + 0.5 D
    return AutoregressiveModel("demand", initial_state=20.0, lag_coefficients=0.5, intercept=10.0,
                               error=NormalDist(std=2.0))


def small_lattice(process, num_stages=T, seed=1):
    return Lattice.from_process(process, num_stages=num_stages, nodes_per_stage=8, placement_sample_size=2000,
                                transition_sample_size=2000, seed=seed)


def lattice_arrays(lattice):
    """Node values and probabilities of every stage, and the transition rows (for exact comparisons)."""
    nodes = lattice.get_nodes
    out = []
    for t in range(lattice.num_stages):
        out.append(np.array([n.values for n in nodes(t)]))
        out.append(np.array([n.unconditional_probability for n in nodes(t)]))
        if t + 1 < lattice.num_stages:
            out.append(np.array([[n.get_transition_probability(m) for m in nodes(t + 1)] for n in nodes(t)]))
    return out


class ProcessAndLattice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = newsvendor()
        cls.demand = iid_demand()
        cls.lattice = small_lattice(cls.demand)

    def test_a_lattice_is_trained_on_without_a_process(self):
        opt = DynamicOptimizer(self.model, self.lattice, seed=1)
        self.assertIs(opt.lattice, self.lattice)
        self.assertIsNone(opt.process)
        self.assertFalse(opt.options["forward_on_process"])

    def test_a_process_is_attached_and_a_lattice_built_from_it(self):
        opt = DynamicOptimizer(self.model, self.demand, nodes_per_stage=6, seed=5, num_threads=2)
        self.assertIs(opt.process, self.demand)
        self.assertEqual(opt.lattice.nodes_per_stage, [1, 6, 6, 6])
        same = Lattice.from_process(self.demand, num_stages=T, nodes_per_stage=6, seed=5, num_threads=2)
        for a, b in zip(lattice_arrays(opt.lattice), lattice_arrays(same)):
            np.testing.assert_array_equal(a, b)

    def test_a_process_with_a_given_lattice(self):
        opt = DynamicOptimizer(self.model, self.demand, lattice=self.lattice, seed=1)
        self.assertIs(opt.lattice, self.lattice)
        self.assertIs(opt.process, self.demand)

    def test_the_attached_process_does_not_change_the_training(self):
        # the process is used only for forward_on_process and for avg() away from the nodes
        a = DynamicOptimizer(self.model, self.lattice, seed=3, min_iterations=15, max_iterations=15)
        b = DynamicOptimizer(self.model, self.demand, lattice=self.lattice, seed=3, min_iterations=15,
                             max_iterations=15)
        a.solve()
        b.solve()
        np.testing.assert_array_equal(a.forward_objective, b.forward_objective)
        self.assertEqual(a.optimistic_bound(), b.optimistic_bound())

    def test_contradictory_arguments(self):
        with self.assertRaisesRegex(ValueError, "process is a Lattice and lattice= is given"):
            DynamicOptimizer(self.model, self.lattice, lattice=self.lattice)
        with self.assertRaisesRegex(ValueError, "nodes_per_stage.*lattice= is given"):
            DynamicOptimizer(self.model, self.demand, lattice=self.lattice, nodes_per_stage=5)
        with self.assertRaisesRegex(ValueError, "nodes_per_stage.*process is a Lattice"):
            DynamicOptimizer(self.model, self.lattice, nodes_per_stage=5)
        with self.assertRaisesRegex(ValueError, "forward_on_process=True needs a process"):
            DynamicOptimizer(self.model, self.lattice, forward_on_process=True)
        with self.assertRaisesRegex(ValueError, "all_nodes"):
            DynamicOptimizer(self.model, self.demand, lattice=self.lattice, forward_on_process=True,
                             forward_pass="all_nodes")

    def test_forward_on_process_with_an_attached_process(self):
        opt = DynamicOptimizer(self.model, self.demand, lattice=self.lattice, forward_on_process=True, seed=1,
                               min_iterations=5, max_iterations=5)
        self.assertEqual(opt.solve(), "ITERATION_LIMIT")
        self.assertTrue(opt.options["forward_on_process"])

    def test_names_must_match(self):
        other = IndependentProcess("price", distribution=NormalDist(mean=20.0, std=4.0), initial_state=20.0)
        model = DecisionProblem()
        model.add_variable(0, "x", lb=0, ub=rand("price"), obj=1.0)
        with self.assertRaisesRegex(ValueError, "differ from the lattice names"):
            DynamicOptimizer(model, other, lattice=small_lattice(self.demand, num_stages=1))

    def test_wrong_types(self):
        with self.assertRaisesRegex(TypeError, "problem must be a DecisionProblem"):
            DynamicOptimizer("model", self.lattice)
        with self.assertRaisesRegex(TypeError, "process must be a MarkovProcess or a Lattice"):
            DynamicOptimizer(self.model, NormalDist(mean=20.0, std=4.0))
        with self.assertRaisesRegex(TypeError, "lattice must be a Lattice"):
            DynamicOptimizer(self.model, self.demand, lattice=self.demand)

    def test_the_old_process_option_is_gone(self):
        with self.assertRaises(TypeError):
            DynamicOptimizer(self.model, self.lattice, process=self.demand)
        with self.assertRaises(TypeError):
            DynamicOptimizer(decision_problem=self.model, process=self.lattice)


class AttachedProcessOffTheLattice(unittest.TestCase):
    """Regression test: DynamicOptimizer(problem, process) used to leave the process unattached, so
    avg() coefficients at states away from the lattice nodes raised during simulations on the
    process."""

    @classmethod
    def setUpClass(cls):
        cls.model = forecast_problem()
        cls.demand = ar_demand()
        cls.opt = DynamicOptimizer(cls.model, cls.demand, nodes_per_stage=10, seed=2, min_iterations=5,
                                   max_iterations=5)
        cls.opt.solve()

    def test_simulation_on_the_process(self):
        sim = self.opt.policy.simulate(200, process=self.demand, seed=4)
        d = sim.state["demand"]
        # x = E[D_2 | D_1] = 10 + 0.5 D_1 at the sampled (off-lattice) demand
        np.testing.assert_allclose(sim.decisions["x"][:, 1], 10.0 + 0.5 * d[:, 1], rtol=1e-9)

    def test_solution_at_an_arbitrary_state(self):
        first = self.opt.policy.get_first_stage_solution()
        sol = self.opt.policy.get_solution(1, {"demand": 23.3}, resources=first)
        self.assertAlmostEqual(sol.decisions["x"], 10.0 + 0.5 * 23.3, places=9)

    def test_paths_off_the_lattice(self):
        paths = self.demand.simulate(50, num_stages=3, seed=8)
        sim = self.opt.policy.simulate_paths(paths)
        np.testing.assert_allclose(sim.decisions["x"][:, 1], 10.0 + 0.5 * paths.values[:, 1, 0], rtol=1e-9)

    def test_a_lattice_alone_has_no_expectations_off_the_nodes(self):
        on_lattice = DynamicOptimizer(self.model, self.opt.lattice, seed=2, min_iterations=5, max_iterations=5)
        on_lattice.solve()
        on_lattice.policy.simulate(20, seed=1)                      # on the lattice: fine
        with self.assertRaisesRegex(RuntimeError, r"not a lattice node needs the process.*lattice=lattice\)"):
            on_lattice.policy.simulate(20, process=self.demand, seed=1)


class Options(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = newsvendor()
        cls.lattice = small_lattice(iid_demand())

    def test_unknown_option(self):
        with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'max_iteration'"):
            DynamicOptimizer(self.model, self.lattice, max_iteration=10)
        for old in ("min_sample_size", "max_sample_size", "decision_problem"):
            with self.subTest(option=old), self.assertRaises(TypeError):
                DynamicOptimizer(self.model, self.lattice, **{old: 100})

    def test_the_signature_lists_the_options(self):
        params = inspect.signature(DynamicOptimizer).parameters
        self.assertEqual([p for p in params][:2], ["problem", "process"])
        for name in ("problem", "process"):
            self.assertEqual(params[name].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        options = [p for p in params.values() if p.kind == inspect.Parameter.KEYWORD_ONLY]
        self.assertEqual(len(options), len(params) - 2)              # no **kwargs
        names = {p.name for p in options}
        opt = DynamicOptimizer(self.model, self.lattice)
        # every reported option is a keyword, and every keyword is reported except the objects,
        # nodes_per_stage and error_dir
        self.assertEqual(set(opt.options), names - {"lattice", "nodes_per_stage", "error_dir"})
        self.assertEqual(params["bound_test_initial_sample_size"].default, 1000)
        self.assertEqual(params["bound_test_precision"].default, 0.25)
        self.assertEqual(params["bound_test_fail_level"].default, 0.999)
        self.assertEqual(params["bound_test_max_sample_size"].default, 100000)

    def test_defaults_are_the_core_defaults(self):
        params = inspect.signature(DynamicOptimizer).parameters
        options = DynamicOptimizer(self.model, self.lattice).options
        for name, value in options.items():
            default = params[name].default
            if default is None or name in ("num_threads", "lp_options"):
                continue                     # None: unlimited, chosen by the core, or set by another option
            with self.subTest(option=name):
                self.assertEqual(value, default)

    def test_round_trip(self):
        opt = DynamicOptimizer(self.model, self.lattice, cut_selection="DOMINANCE", bound_test_initial_sample_size=37,
                               bound_test_max_sample_size=500, replay_batch_size=None, seed=4)
        o = opt.options
        self.assertEqual((o["bound_test_initial_sample_size"], o["bound_test_max_sample_size"]), (37, 500))
        self.assertEqual(DynamicOptimizer(self.model, self.lattice, **o).options, o)

    def test_bound_test_sample_sizes(self):
        # one batch of 37 test paths, at most 37: the test columns of the converged row report exactly 37 paths
        model = newsvendor(6)
        opt = DynamicOptimizer(model, iid_demand(), nodes_per_stage=10, seed=3, gap_tolerance=0.2,
                               max_iterations=200, bound_test_initial_sample_size=37, bound_test_max_sample_size=37)
        self.assertEqual(opt.solve(), "BOUNDS_CONVERGED")
        self.assertEqual(opt.summary["test_sample_size"].iloc[-1], 37)

    def test_bound_test_options_are_checked(self):
        with self.assertRaises(TypeError):
            DynamicOptimizer(self.model, self.lattice, bound_test_initial_sample_size=1.5)
        with self.assertRaises(ValueError):
            DynamicOptimizer(self.model, self.lattice, bound_test_max_sample_size=-1)


class ProblemAttribute(unittest.TestCase):
    def test_problem(self):
        model = newsvendor()
        lattice = small_lattice(iid_demand())
        for obj in (DynamicOptimizer(model, lattice), Averager(model, lattice), Clairvoyant(model, lattice),
                    DynamicOptimizer(problem=model, process=lattice), Averager(problem=model, process=lattice)):
            with self.subTest(type=type(obj).__name__):
                self.assertIs(obj.problem, model)
                self.assertFalse(hasattr(obj, "decision_problem"))
        self.assertIn("problem='inventory'", repr(Averager(model, lattice)))
        for cls in (Averager, Clairvoyant):
            with self.subTest(cls=cls.__name__), self.assertRaisesRegex(TypeError, "problem must be a DecisionProblem"):
                cls("model", lattice)


class AddVariables(unittest.TestCase):
    def setUp(self):
        self.m = DecisionProblem()

    def test_names(self):
        v = self.m.add_variables(0, ["north", "south"], lb=0, ub=[5.0, "cap"])
        self.assertEqual([x.name for x in v], ["north", "south"])
        self.assertEqual([str(b) for b in v.ub], ["5.0", "rand(cap)"])
        self.assertIsNone(v.name)
        self.assertTrue(all(x.report for x in v))
        self.assertEqual(len(self.m.add_variables(0, ("a", "b", "c"), lb=0, size=3)), 3)   # a matching size is fine
        self.assertEqual(len(self.m.add_variables(0, [], lb=0)), 0)

    def test_prefix_and_size(self):
        v = self.m.add_variables(1, prefix="gen", size=3, lb=0, obj=-1.0)
        self.assertEqual([x.name for x in v], ["gen_0", "gen_1", "gen_2"])
        self.assertEqual(v.name, "gen")
        self.assertEqual(v.stage, 1)
        self.assertTrue(all(x.report for x in v))

    def test_size_alone(self):
        v = self.m.add_variables(0, size=2)
        self.assertEqual(len(v), 2)
        self.assertEqual([x.name for x in v], ["x_0", "x_1"])
        self.assertFalse(any(x.report for x in v))
        self.assertTrue(all(str(x.lb) == "-inf" for x in v))

    def test_a_string_is_not_a_list_of_names(self):
        with self.assertRaisesRegex(TypeError, "names must be a list of names.*prefix="):
            self.m.add_variables(0, "gen", lb=0, size=3)
        with self.assertRaisesRegex(TypeError, "names must be a list of names.*size="):
            self.m.add_variables(0, 3, lb=0)          # the old positional size
        with self.assertRaisesRegex(TypeError, "prefix must be a string"):
            self.m.add_variables(0, prefix=["a"], lb=0, size=1)

    def test_contradictory_combinations(self):
        with self.assertRaisesRegex(ValueError, "either names or prefix"):
            self.m.add_variables(0, ["a", "b"], prefix="x", lb=0, size=2)
        with self.assertRaisesRegex(ValueError, "2 names but size=3"):
            self.m.add_variables(0, ["a", "b"], lb=0, size=3)
        with self.assertRaisesRegex(ValueError, "needs names, or size="):
            self.m.add_variables(0, lb=0, prefix="x")
        with self.assertRaisesRegex(ValueError, "needs names, or size="):
            self.m.add_variables(0, lb=0)
        with self.assertRaisesRegex(ValueError, "expected 2 values, got 3"):
            self.m.add_variables(0, ["a", "b"], lb=0, ub=[1.0, 2.0, 3.0])
        with self.assertRaises(TypeError):
            self.m.add_variables(0, ["a", "b"], lb=0, obj=[1.0, None])
        self.assertEqual(self.m.variables, [])                       # failed calls add nothing
        self.m.add_variables(0, ["a"], lb=0)
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.m.add_variables(0, ["a"], lb=0)

    def test_options_are_keyword_only(self):
        with self.assertRaises(TypeError):
            self.m.add_variables(0, ["a"], 1, lb=0)
        with self.assertRaises(TypeError):
            self.m.add_variable(0, "x", 0.0, 1.0, lb=0)


class KeywordOnly(unittest.TestCase):
    """Numbers, flags and options are keyword-only; the keyword forms work."""

    @classmethod
    def setUpClass(cls):
        cls.model = newsvendor()
        cls.demand = iid_demand()
        cls.opt = DynamicOptimizer(cls.model, cls.demand, nodes_per_stage=5, seed=1, min_iterations=5,
                                   max_iterations=5)
        cls.opt.solve()
        cls.sim = cls.opt.policy.simulate(20, seed=1)

    def test_optimizer_and_policy(self):
        policy = self.opt.policy
        first = policy.get_first_stage_solution()
        with self.assertRaises(TypeError):
            policy.get_solution(1, {"demand": 20.0}, first)
        self.assertEqual(policy.get_solution(1, {"demand": 20.0}, resources=first).stage, 1)
        lookahead = Averager(self.model, self.demand).policy
        first = lookahead.get_first_stage_solution()
        with self.assertRaises(TypeError):
            lookahead.get_solution(1, {"demand": 20.0}, first)
        self.assertEqual(lookahead.get_solution(1, {"demand": 20.0}, resources=first).stage, 1)
        with self.assertRaises(TypeError):
            self.opt.solve(False)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "vf")
            with self.assertRaises(TypeError):
                self.opt.save_value_function(path, True)
            self.assertEqual(self.opt.save_value_function(path, include_archive=True), path)

    def test_simulation(self):
        with self.assertRaises(TypeError):
            self.sim.to_polars(True)
        with self.assertRaises(TypeError):
            self.sim.set_date_range("2025-01-01", "MS")
        self.sim.set_date_range("2025-01-01", freq="MS")
        self.assertEqual(str(self.sim.index[1].date()), "2025-02-01")
        self.sim.index = range(self.sim.num_stages)
        for method in (self.sim.plot_decision, self.sim.plot_state):
            with self.subTest(method=method.__name__), self.assertRaises(TypeError):
                method("I" if method == self.sim.plot_decision else "demand", "spaghetti")
        params = inspect.signature(self.sim.plot_decision).parameters
        self.assertEqual(params["kind"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(params["kind"].default, "fanchart")

    def test_lattice(self):
        with self.assertRaises(TypeError):
            Lattice.from_process(self.demand, 3)
        with self.assertRaises(TypeError):
            Lattice.from_arrays("x", [[0.0]], [])
        lattice = Lattice.from_arrays("x", values=[[1.0], [0.0, 2.0]], transitions=[[[0.25, 0.75]]])
        node = lattice.root_nodes[0]
        with self.assertRaises(TypeError):
            node.expected_state(1)
        self.assertEqual(node.expected_state(stages_ahead=1)["x"], 1.5)
        with tempfile.TemporaryDirectory() as d:
            path = lattice.to_json(os.path.join(d, "x"))
            with self.assertRaises(TypeError):
                Lattice.from_json(path, 1)
            self.assertEqual(Lattice.from_json(path, num_stages=1).num_stages, 1)
        with self.assertRaises(TypeError):
            lattice.plot("x", None)

    def test_model(self):
        with self.assertRaises(TypeError):
            avg("x", 2)
        self.assertEqual(str(avg("x", stages_ahead=2)), "avg(x,+2)")
        with self.assertRaises(TypeError):
            rand("x").ind(3.0)
        self.assertEqual(rand("x").ind(threshold=3.0).get_value({"x": 3.0}), 1.0)
        self.assertEqual(rand.ind("x", threshold=3.0).get_value({"x": 2.0}), 0.0)
        m = DecisionProblem()
        x = m.add_variables(0, prefix="x", lb=0, size=2)
        with self.assertRaises(TypeError):
            m.add_constraints(x, np.eye(2), "<=", 1.0, ["a", "b"])
        rows = m.add_constraints(x, np.eye(2), "<=", 1.0, names=["a", "b"])
        self.assertEqual([c.name for c in rows], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
