"""Lattices of stagewise independent processes: every node of a stage has the same transition
probabilities (the unconditional probabilities of the next stage's nodes), and a policy trained on
such a lattice makes the same decision at every node of a stage. Processes with memory keep the
transitions counted per node."""
import os
import tempfile
import unittest

import numpy as np

from fast_sddp import (AutoregressiveModel, ConstantDist, DecisionProblem, DynamicOptimizer, IndependentProcess,
                       Lattice, LognormalDist, MarkovProcess, NormalDist, Seasonal, StateSpaceModel, UniformDist, rand)


def transition_matrices(lattice):
    """Dense transition matrices (K_t x K_{t+1}) and the unconditional probabilities per stage."""
    P, q = [], []
    for t in range(lattice.num_stages):
        nodes = lattice.get_nodes(t)
        q.append(np.array([n.unconditional_probability for n in nodes]))
        if t + 1 < lattice.num_stages:
            succ = lattice.get_nodes(t + 1)
            P.append(np.array([[n.get_transition_probability(m) for m in succ] for n in nodes]))
    return P, q


def lattice_bytes(lattice):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "l.lat")
        lattice.save(path)
        with open(path, "rb") as f:
            return f.read()


class Detection(unittest.TestCase):
    def test_property(self):
        ind = IndependentProcess("d", distribution=NormalDist(mean=20.0, std=4.0), initial_state=[20.0])
        ind2 = IndependentProcess("u", distribution=Seasonal([UniformDist(low=[0], high=[1]), ConstantDist([2.0])]))
        ar = AutoregressiveModel("x", initial_state=1.0, lag_coefficients=0.0,      # zero coefficient
                                 error=NormalDist(mean=0.0, std=1.0))
        ssm = StateSpaceModel("y", hidden=ind, initial_output=[1.0], output_matrix=[[1.0]],
                              error=NormalDist(mean=0.0, std=0.1))
        cases = [(ind, True), (ind2, True), (MarkovProcess.combine(ind, ind2), True), (ar, False),
                 (MarkovProcess.combine(ind, ar), False), (ssm, False), (ind.simulate(5, num_stages=3, seed=1), False)]
        for process, expected in cases:
            with self.subTest(process=process):
                self.assertIs(process.is_stagewise_independent, expected)
                self.assertIs(process._build(3).is_stagewise_independent, expected)      # the core agrees
        lat = Lattice.from_process(ind, num_stages=3, nodes_per_stage=3, placement_sample_size=100,
                                   transition_sample_size=100, seed=1)
        self.assertFalse(lat.is_stagewise_independent)


class IdenticalRows(unittest.TestCase):
    def check_rows(self, lattice):
        P, q = transition_matrices(lattice)
        for t, rows in enumerate(P):
            for row in rows:
                np.testing.assert_array_equal(row, rows[0])                  # bit for bit
            np.testing.assert_allclose(rows[0], q[t + 1], rtol=0, atol=1e-12)
            self.assertAlmostEqual(rows[0].sum(), 1.0, places=12)
            self.assertTrue((rows[0] > 0).all())

    def test_rows_are_the_node_probabilities(self):
        demand = IndependentProcess("demand", distribution=LognormalDist(log_mean=4.5, log_std=0.35),
                                    initial_state=[100.0])
        n = 6000
        lat = Lattice.from_process(demand, num_stages=5, nodes_per_stage=12, placement_sample_size=n,
                                   transition_sample_size=n, seed=3, num_threads=2)
        self.assertEqual(lat.nodes_per_stage, [1, 12, 12, 12, 12])
        self.check_rows(lat)
        # the probabilities are shares of the n transition-phase paths
        _, q = transition_matrices(lat)
        for t in range(1, 5):
            np.testing.assert_allclose(q[t] * n, np.round(q[t] * n), atol=1e-6)

    def test_random_initial_state_and_combination(self):
        a = IndependentProcess("a", distribution=NormalDist(mean=0.0, std=1.0),
                               initial_state=NormalDist(mean=0.0, std=1.0))
        b = IndependentProcess("b", distribution=UniformDist(low=[0.0], high=[2.0]),
                               initial_state=UniformDist(low=[0.0], high=[2.0]))
        both = MarkovProcess.combine(a, b)
        lat = Lattice.from_process(both, num_stages=4, nodes_per_stage=[4, 8, 8, 8], placement_sample_size=4000,
                                   transition_sample_size=4000, seed=5, num_threads=2)
        self.assertEqual(lat.nodes_per_stage[0], 4)
        self.check_rows(lat)

    def test_deterministic_and_thread_independent(self):
        demand = IndependentProcess("demand", distribution=NormalDist(mean=20.0, std=4.0), initial_state=[20.0])

        def build(threads, seed=9):
            return lattice_bytes(Lattice.from_process(demand, num_stages=6, nodes_per_stage=10,
                                                      placement_sample_size=5000, transition_sample_size=5000,
                                                      seed=seed, num_threads=threads))
        one = build(1)
        self.assertEqual(one, build(1))
        self.assertEqual(one, build(4))
        self.assertNotEqual(one, build(4, seed=10))

    def test_optimizer_builds_identical_rows(self):
        demand = IndependentProcess("demand", distribution=NormalDist(mean=20.0, std=4.0), initial_state=[20.0])
        model = inventory_model(4)
        opt = DynamicOptimizer(model, demand, nodes_per_stage=6, seed=2, num_threads=2)
        self.assertEqual(opt.lattice.nodes_per_stage, [1, 6, 6, 6])
        self.check_rows(opt.lattice)


class MarkovRows(unittest.TestCase):
    def test_rows_counted_per_node(self):
        """A process with memory: row i holds the arc counts of node i divided by its visits."""
        ar = AutoregressiveModel("x", initial_state=10.0, lag_coefficients=0.8, error=NormalDist(mean=2.0, std=1.0))
        n = 5000
        lat = Lattice.from_process(ar, num_stages=4, nodes_per_stage=6, placement_sample_size=n,
                                   transition_sample_size=n, seed=11, num_threads=2)
        P, q = transition_matrices(lat)
        for t, rows in enumerate(P):
            visits = q[t] * n
            np.testing.assert_allclose(visits, np.round(visits), atol=1e-6)
            arcs = rows * np.round(visits)[:, None]
            np.testing.assert_allclose(arcs, np.round(arcs), atol=1e-6)
            if t > 0:
                self.assertGreater(np.abs(rows - rows[0]).max(), 0.1)        # the rows differ


# The inventory model of docs/source/tutorials/inventory_risk.ipynb: order up to the stock for the
# next month, sell min(stock, demand), carry the leftover at a holding cost, sell the final stock back.
PRICE, COST, HOLD = 10.0, 6.5, 1.0


def inventory_model(num_stages):
    model = DecisionProblem("inventory")
    last = num_stages - 1
    stock_prev = None
    for t in range(num_stages):
        if t >= 1:
            sales = model.add_variable(t, "sales", lb=0, ub=rand("demand"), obj=PRICE)
            leftover = model.add_variable(t, "leftover", lb=0, obj=-HOLD + (COST if t == last else 0.0))
            model.add_constraint(sales + leftover == stock_prev, "balance")
        if t < last:
            order = model.add_variable(t, "order", lb=0, obj=-COST)
            stock = model.add_variable(t, "stock", lb=0, ub=400.0)
            model.add_constraint(stock == order + (leftover if t >= 1 else 0.0), "restock")
            stock_prev = stock
    return model


class InventoryPolicy(unittest.TestCase):
    def test_same_order_at_every_node_of_a_stage(self):
        """Every node of a stage orders up to the same level: the critical-fractile node of the
        next stage's node distribution (the newsvendor's closed form, stage by stage)."""
        T, K = 6, 12
        mean, sigma = 100.0, 0.35
        demand = IndependentProcess("demand", distribution=LognormalDist(log_mean=np.log(mean) - sigma ** 2 / 2,
                                                                         log_std=sigma), initial_state=[mean])
        lattice = Lattice.from_process(demand, num_stages=T, nodes_per_stage=K, placement_sample_size=20000,
                                       transition_sample_size=20000, seed=1, num_threads=2)
        opt = DynamicOptimizer(inventory_model(T), lattice, min_iterations=60, max_iterations=60, num_threads=2,
                               seed=1)
        opt.solve()
        kappa = (PRICE - COST) / (PRICE - COST + HOLD)
        policy = opt.policy
        for t in range(T - 1):
            levels = [policy.get_solution(t, n, resources={"stock": 0.0}).decisions["stock"]
                      for n in lattice.get_nodes(t)]
            self.assertLess(max(levels) - min(levels), 1e-9, "stage %d: %s" % (t, levels))
            succ = sorted(lattice.get_nodes(t + 1), key=lambda n: n["demand"])
            cdf = np.cumsum([n.unconditional_probability for n in succ])
            closed_form = succ[int(np.argmax(cdf >= kappa - 1e-12))]["demand"]
            self.assertAlmostEqual(levels[0], closed_form, places=5)


if __name__ == "__main__":
    unittest.main()
