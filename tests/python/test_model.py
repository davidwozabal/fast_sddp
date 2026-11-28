"""Model layer: expression algebra and printing, bounds vs constraints, vectors, persistence."""
import json
import math
import os
import tempfile
import unittest

import numpy as np

from fast_sddp import (Constraint, DecisionProblem, DecisionVariable, DecisionVector, Expression, ExpectedValue,
                      RandomVariable, avg, exp, rand)


class ExpressionStrings(unittest.TestCase):
    def setUp(self):
        self.model = DecisionProblem()
        self.x = self.model.add_variable(0, "x", lb=0)
        self.D = rand("D")

    def test_overloads(self):
        x, D = self.x, self.D
        cases = [
            (2 * x, "2.0 x(t=0)"),
            (-2 * x, "- 2.0 x(t=0)"),
            (x - 3, "-3.0 + x(t=0)"),
            (3 - x, "3.0 - x(t=0)"),
            (2 * D * x, "2.0*rand(D) x(t=0)"),
            (2 * x * D, "2.0*rand(D) x(t=0)"),
            (2 * D, "2.0*rand(D)"),
            (-2 * D, "(-2.0*rand(D))"),
            (D + 1, "(rand(D)+1.0)"),
            (3 - D, "(-rand(D)+3.0)"),
            (D - 3, "(rand(D)-3.0)"),
            (D * D, "rand(D)*rand(D)"),
            (exp(D), "exp(rand(D))"),
            (avg("D", stages_ahead=2), "avg(D,+2)"),
            (avg("D", stages_ahead=3) * x, "avg(D,+3) x(t=0)"),
            (rand.max(D * rand("Y") * 5, 0), "max(5.0*rand(D)*rand(Y),0.0)"),
            (D ** 2, "rand(D)^2.0"),
            (D.ind(threshold=3), "ind(rand(D)>=3.0)"),
            (D.ind(), "ind(rand(D)>=0.0)"),
            ("price" * x, "rand(price) x(t=0)"),
            (x + x, "2.0 x(t=0)"),
            (2 * x + 4 * x, "6.0 x(t=0)"),
            (x - x + 1, "1.0"),
        ]
        for expr, expected in cases:
            self.assertEqual(str(expr), expected)

    def test_random_variable_algebra(self):
        D = self.D
        self.assertEqual(str(D / 2), "0.5*rand(D)")
        self.assertAlmostEqual((D / rand("E")).get_value({"D": 3.0, "E": 2.0}), 1.5)
        self.assertAlmostEqual((6 / D).get_value({"D": 3.0}), 2.0)
        self.assertAlmostEqual(rand.min(D, 2).get_value({"D": 3.0}), 2.0)
        self.assertAlmostEqual(rand.exp(D).get_value({"D": 0.0}), 1.0)
        self.assertAlmostEqual(D.ind(threshold=rand("E")).get_value({"D": 1.0, "E": 2.0}), 0.0)
        self.assertEqual(D.get_value(), 0.0)
        self.assertTrue(isinstance(avg("D", stages_ahead=1), RandomVariable) and isinstance(avg("D"), ExpectedValue))
        with self.assertRaises(ValueError):
            avg("D", stages_ahead=0)
        with self.assertRaises(TypeError):
            avg("D", stage=2)
        with self.assertRaises(TypeError):     # the number of stages and the threshold are keyword-only
            avg("D", 2)
        with self.assertRaises(TypeError):
            D.ind(3)
        self.assertTrue(rand(3).is_constant())

    def test_expression_division_and_mul(self):
        x = self.x
        self.assertEqual(str((4 * x) / 2), "2.0 x(t=0)")
        self.assertEqual(str(x / self.D), "rand(D)^-1.0 x(t=0)")
        with self.assertRaises(TypeError):
            (x + 1) * (x + 2)
        self.assertEqual(str((x + 1) * (Expression() + 2)), "2.0 + 2.0 x(t=0)")

    def test_iadd_and_sum(self):
        x = self.x
        y = self.model.add_variable(1, "y", lb=0)
        e = Expression()
        e += x
        e += "price"
        e -= 2 * y
        self.assertEqual(str(e), "rand(price) + x(t=0) - 2.0 y(t=1)")
        self.assertEqual(str(sum(v for v in [x, y])), "x(t=0) + y(t=1)")

    def test_hashable(self):
        x, y = self.x, self.model.add_variable(0, "y", lb=0)
        d = {x: 1, y: 2}
        self.assertEqual(d[x], 1)
        e = x + y
        self.assertIn(e, {e})
        v = self.model.add_variables(1, size=2, lb=0, prefix="v")
        self.assertIn(v, {v})


class BoundsAndConstraints(unittest.TestCase):
    def setUp(self):
        self.model = DecisionProblem()

    def test_bound_dispatch(self):
        m = self.model
        x = m.add_variable(0, "x", lb=0)
        r = x <= 5
        self.assertIs(r, x)
        self.assertEqual(str(x.ub), "5.0")
        self.assertIs(x >= -1, x)
        self.assertEqual(str(x.lb), "-1.0")
        x == 3
        self.assertEqual((str(x.lb), str(x.ub)), ("3.0", "3.0"))
        s = m.add_variable(1, "s", lb=0)
        s <= "D"
        self.assertEqual(str(s.ub), "rand(D)")
        -rand("demand") <= s
        self.assertEqual(str(s.lb), "-rand(demand)")
        self.assertEqual(len(m.constraints), 0)

    def test_chained_bounds(self):
        m = self.model
        c = m.add_variable(0, "content", lb=0)
        0 <= c <= 5
        self.assertEqual((str(c.lb), str(c.ub)), ("0.0", "5.0"))
        "neg_demand" <= c <= "pos_demand"
        self.assertEqual((str(c.lb), str(c.ub)), ("rand(neg_demand)", "rand(pos_demand)"))
        self.assertEqual(len(m.constraints), 0)

    def test_constraints(self):
        m = self.model
        x = m.add_variable(0, "x", lb=0)
        y = m.add_variable(1, "y", lb=0)
        c = y == x + 2 * rand("D")
        self.assertIsInstance(c, Constraint)
        self.assertEqual(str(c), "y(t=1) - x(t=0) = 2.0*rand(D)")
        self.assertEqual(c.stage, 1)
        self.assertEqual(c.sense, "==")
        self.assertEqual(c.name, "")
        self.assertFalse(c.report)
        c2 = y + 0 <= rand("demand")
        self.assertEqual(c2.sense, "<=")
        self.assertEqual(str(c2), "y(t=1) <= rand(demand)")
        c3 = m.add_constraint(x - 3 >= y, "cap")
        self.assertEqual(c3.name, "cap")
        self.assertTrue(c3.report)
        self.assertEqual(str(c3), "x(t=0) - y(t=1) >= 3.0")
        self.assertEqual(len(m.constraints), 3)
        self.assertIs(m.add_constraint(x <= 4), x)   # a bound, not a constraint
        self.assertEqual(len(m.constraints), 3)
        with self.assertRaises(ValueError):
            x - x <= 1
        # constants move to the right-hand side as a flat sum (the negation is distributed)
        c4 = x + 1 == "D"
        self.assertEqual(str(c4), "x(t=0) = (rand(D)-1.0)")
        self.assertEqual(c4.rhs.get_value({"D": 5.0}), 4.0)
        c5 = 2 * x + 3 <= 5 + y - rand("E")
        self.assertEqual(str(c5), "2.0 x(t=0) - y(t=1) <= (-rand(E)+2.0)")
        self.assertEqual(c5.rhs.get_value({"E": 1.5}), 0.5)
        self.assertEqual((-(rand("D") - 1)).get_value({"D": 3.0}), -2.0)

    def test_sense_and_report(self):
        m = self.model
        x, y = m.add_variable(0, "x", lb=0), m.add_variable(0, "y", lb=0)
        c = x + y <= 4
        self.assertEqual(c.sense, "<=")
        for spelling, sense in (("GEQ", ">="), ("eq", "=="), ("=", "=="), ("<=", "<="), (">=", ">="), ("leq", "<=")):
            c.sense = spelling
            self.assertEqual(c.sense, sense)
        self.assertEqual(str(c), "x(t=0) + y(t=0) <= 4.0")
        c.sense = "=="
        self.assertEqual(str(c), "x(t=0) + y(t=0) = 4.0")       # the LP text writes "="
        with self.assertRaises(ValueError):
            c.sense = "<"
        self.assertFalse(c.report)
        c.report = True                                           # unnamed: reported as c_<k>
        self.assertTrue(c.report)
        with self.assertRaises(TypeError):
            c.report = 1
        self.assertTrue(x.report)
        x.report = False
        self.assertFalse(x.report)
        self.assertTrue(m.add_variable(1, lb=0, report=True).report)
        self.assertFalse(m.add_variable(1, "named", lb=0, report=False).report)
        self.assertEqual([v.report for v in m.add_variables(1, size=2, lb=0, report=True)], [True, True])
        for old in ("ctr_type", "store_dual"):
            self.assertFalse(hasattr(c, old))
        self.assertFalse(hasattr(x, "store_solution"))
        with self.assertRaises(TypeError):
            m.add_variable(1, "z", lb=0, store_solution=True)

    def test_add_variable_options(self):
        m = self.model
        a = m.add_variable(0, lb=0)
        self.assertEqual(a.name, "x_0")
        self.assertFalse(a.report)
        f = m.add_variable(0, "f")
        self.assertEqual((str(f.lb), str(f.ub)), ("-inf", "inf"))
        q = m.add_variable(0, "q", lb=0, obj="price")
        self.assertEqual(str(q.obj), "rand(price)")
        for kw in (dict(binary=True), dict(integer=True), dict(quad=0.5)):
            with self.assertRaises(TypeError):     # continuous variables and a linear objective only
                m.add_variable(0, "z", **kw)
            with self.assertRaises(TypeError):
                m.add_variables(0, size=2, prefix="z", **kw)
        with self.assertRaises(ValueError):
            m.add_variable(0, "f", lb=0)
        self.assertEqual(m.num_stages, 1)
        self.assertTrue(m.maximize)

    def test_decision_vector(self):
        m = self.model
        v = m.add_variables(1, size=3, prefix="v", lb=[1, 2, 3], ub=10, obj="price")
        self.assertIsInstance(v, DecisionVector)
        self.assertEqual(len(v), 3)
        self.assertEqual([x.name for x in v], ["v_0", "v_1", "v_2"])
        self.assertEqual([str(x) for x in v.lb], ["1.0", "2.0", "3.0"])
        self.assertEqual(str(v[2].ub), "10.0")
        self.assertEqual(str(v[1].obj), "rand(price)")
        self.assertIs(v <= 7, v)
        self.assertEqual(str(v[0].ub), "7.0")
        v.obj = [1, 2, 3]
        self.assertEqual([str(x) for x in v.obj], ["1.0", "2.0", "3.0"])
        v.ub = "cap"
        self.assertEqual([str(x) for x in v.ub], ["rand(cap)"] * 3)
        v[1:].lb = [5, 6]
        self.assertEqual([str(x) for x in v.lb], ["1.0", "5.0", "6.0"])
        with self.assertRaises(ValueError):
            v.lb = [1, 2]
        with self.assertRaises(TypeError):
            v.ub = [1, None, 3]
        e = ["demand", "price", "supply"] * v
        self.assertEqual(str(e), "rand(demand) v_0(t=1) + rand(price) v_1(t=1) + rand(supply) v_2(t=1)")
        self.assertEqual(str(v.sum()), "v_0(t=1) + v_1(t=1) + v_2(t=1)")
        c = v[0] + v[1] <= 4
        self.assertIsInstance(c, Constraint)

    def test_objective(self):
        m = self.model
        x = m.add_variable(0, "x", lb=0, obj=2)
        y = m.add_variable(1, "y", lb=0)
        m.obj += "price" * y
        self.assertEqual(str(m.obj), "2.0 x(t=0) + rand(price) y(t=1)")
        m.obj = 3 * y
        self.assertEqual(str(m.obj), "3.0 y(t=1)")
        self.assertEqual(str(x.obj), "0.0")

    def test_lp_text(self):
        T, p, c, h = 3, 1.1, 0.9, 0.1
        model = DecisionProblem()
        I_0 = model.add_variable(0, lb=0)
        I_0 == 5
        for t in range(1, T):
            I = model.add_variable(t, "I", lb=0)
            b = model.add_variable(t, "b", lb=0)
            s = model.add_variable(t, "s", lb=0)
            model.obj += p * s - c * b - h * (I_0 - s)
            model.add_constraint(I == I_0 + b - s)
            model.add_constraint(s <= "D")
            model.add_constraint(s <= I_0)
            I_0 = I
        expected = (
            "Maximize\n"
            "obj: - 0.1 x_0(t=0) - 0.1 I(t=1) - 0.9 b(t=1) + 1.2000000000000002 s(t=1) - 0.9 b(t=2) "
            "+ 1.2000000000000002 s(t=2)\n"
            "Subject To\n"
            "I(t=1) - x_0(t=0) - b(t=1) + s(t=1) = 0.0\n"
            "s(t=1) - x_0(t=0) <= 0.0\n"
            "I(t=2) - I(t=1) - b(t=2) + s(t=2) = 0.0\n"
            "s(t=2) - I(t=1) <= 0.0\n"
            "Bounds\n"
            "5.0 <= x_0(t=0) <= 5.0\n"
            "0.0 <= s(t=1) <= rand(D)\n"
            "0.0 <= s(t=2) <= rand(D)\n"
            "End\n")
        self.assertEqual(str(model), expected)
        self.assertEqual(model.num_stages, 3)

    def test_resources(self):
        m = self.model
        x0 = m.add_variable(0, "x", lb=0)
        x1 = m.add_variable(1, "x", lb=0)
        x2 = m.add_variable(2, "x", lb=0)
        x1 == x0 + 1
        x2 <= x0 + x1
        final, initial = m._inner.resources()
        self.assertEqual(final, [[x0._id], [x0._id, x1._id], []])
        self.assertEqual(initial, [[], [x0._id], [x0._id, x1._id]])

    def test_rand_before_model(self):
        D = rand("D")   # created before any model exists
        m1, m2 = DecisionProblem(), DecisionProblem()
        a = m1.add_variable(0, "a", lb=0, ub=rand("E"))
        b = m2.add_variable(0, "b", lb=0, ub=D)
        self.assertEqual(m1._inner.state_names, ["E"])
        self.assertEqual(m2._inner.state_names, ["D"])
        self.assertEqual(str(b.ub), "rand(D)")


class Persistence(unittest.TestCase):
    def test_json_round_trip(self):
        m = DecisionProblem("roundtrip")
        m.maximize = False
        x = m.add_variable(0, "x", lb=0, ub=rand.max(rand("D") * 2, 1), obj=3)
        u = m.add_variable(0, lb=0)
        y = m.add_variable(1, "y", lb=-math.inf, obj=exp(rand("P")) + avg("P", stages_ahead=1))
        y == x + u - rand("D") ** 2
        m.add_constraint(y + 2 * x <= 7 * rand("P"), "cap")
        u.report = True
        with tempfile.TemporaryDirectory() as d:
            path = m.save(os.path.join(d, "model"))
            self.assertTrue(path.endswith(".problem.json"))
            m2 = DecisionProblem.load(os.path.join(d, "model"))
        self.assertEqual(str(m2), str(m))
        self.assertEqual(m2.to_dict(), m.to_dict())
        self.assertEqual(m2.name, "roundtrip")
        self.assertFalse(m2.maximize)
        self.assertEqual(m2.constraints[1].name, "cap")
        self.assertTrue(m2.variables[1].report)
        self.assertEqual(m2._inner.to_lp(), m._inner.to_lp())
        data = m.to_dict()
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual([c["sense"] for c in data["constraints"]], ["==", "<="])
        self.assertEqual([v["report"] for v in data["variables"]], [True, True, True])
        self.assertEqual([c["report"] for c in data["constraints"]], [False, True])
        self.assertEqual(data["variables"][2]["obj"]["args"][1], {"op": "avg", "name": "P", "k": 1})

    def test_format_version(self):
        """Only data of the current format version are read."""
        m = DecisionProblem("v")
        x = m.add_variable(0, "x", lb=0, ub="D", obj=1.0)
        x <= 5
        data = m.to_dict()
        self.assertEqual(data["version"], "2.0")
        self.assertEqual(DecisionProblem.from_dict(data).to_dict(), data)
        for version in ("1.0", "3.0", None):
            with self.subTest(version=version):
                old = dict(data, version=version) if version else {k: v for k, v in data.items() if k != "version"}
                with self.assertRaisesRegex(ValueError, "format version"):
                    DecisionProblem.from_dict(old)

    def test_lp_with_process(self):
        from fast_sddp import IndependentProcess, NormalDist
        m = DecisionProblem("lp")
        s = m.add_variable(0, "s", lb=0)
        s <= "D"
        self.assertEqual(m.to_lp(), str(m))
        process = IndependentProcess("D", distribution=NormalDist(mean=10, std=1), initial_state=10.0)
        text = m.to_lp(process=process, seed=1)
        self.assertIn("0.0 <= s(t=0) <= 10.0", text)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "lp.lp")
            self.assertEqual(m.to_lp(path, process=process, seed=1), text)
            with open(path) as f:
                self.assertEqual(f.read(), text)
        with self.assertRaises(TypeError):                   # process and seed are keyword-only
            m.to_lp(None, process, 1)

    def test_lp_with_process_row_stage(self):
        """A random coefficient of an earlier stage's variable is printed with the value of the
        row's stage, the value the solver uses (it was printed with the variable's stage)."""
        from fast_sddp import Clairvoyant, Lattice
        m = DecisionProblem("rows")
        m.maximize = True
        x0 = m.add_variable(0, "x0", lb=0, ub=1.0)
        y1 = m.add_variable(1, "y1", lb=0, obj=1.0)
        m.add_constraint(y1 <= rand("D") * x0, "cap")
        lattice = Lattice.from_arrays(["D"], values=[[[2.0]], [[6.0]]], transitions=[[[1.0]]])
        text = m.to_lp(process=lattice, seed=1)
        self.assertIn("cap: y1(t=1) - 6.0 x0(t=0) <= 0.0", text)
        sim = Clairvoyant(m, lattice, num_threads=1).simulate_paths(np.array([[[2.0], [6.0]]]))
        self.assertEqual(sim.total_objective[0], 6.0)


if __name__ == "__main__":
    unittest.main()
