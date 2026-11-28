"""Experience replay (batch learning): valid and converging bounds against deterministic
equivalents, results independent of the thread count, the batch selections, the keywords,
interrupts during a replay pass and persistence."""
import bisect
import importlib.util
import math
import os
import tempfile
import threading
import unittest

import numpy as np

from fast_sddp import DynamicOptimizer

from _models import (RULES, TreeLP, ORDER_COST, capacity_de, capacity_model, converge, independent_lattice,
                     inventory_de, inventory_model, markov_lattice, optimizer, random_coef_de, random_coef_model,
                     random_demand_lattice, random_demand_process, rel_close, reservoir_de, reservoir_lattice,
                     reservoir_model, reservoir_process)

needs_scipy = unittest.skipUnless(importlib.util.find_spec("scipy") is not None,
                                  "scipy is needed for the deterministic equivalents")

# The selection rules; "full" stands for the full batch (replay_batch_size=None, in cyclic order).
SELECTIONS = ("cyclic", "random", "recent", "full", "best", "worst")


def replay(selection, batch_size):
    """Replay keywords of an entry of SELECTIONS with the given batch size."""
    if selection == "full":
        return dict(replay_selection="cyclic", replay_batch_size=None)
    return dict(replay_selection=selection, replay_batch_size=batch_size)


def converge_below(test, opt, bound, max_passes=400, sense=1.0):
    """converge() that also checks every summary row: the bound of a minimization (sense 1) never
    exceeds `bound`, that of a maximization (sense -1) never falls below it."""
    value = converge(opt, max_passes)
    for b in opt.summary["optimistic_bound"]:
        test.assertLessEqual(sense * (b - bound), 1e-7 * max(1.0, abs(bound)), "bound %r beyond %r" % (b, bound))
    return value


def same_point(a, b):
    """The pools' notion of equal trial points (1e-12 relative per component)."""
    return all(abs(x - y) <= 1e-12 * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


def candidates(table, current):
    """Replay candidates of a stage: point ids of the first occurrences of distinct points of the
    table (rows), without those equal to a trial point of the current pass."""
    seen, out = set(), []
    for i, row in enumerate(table):
        key = tuple(float(v) + 0.0 for v in row)
        if key in seen:
            continue
        seen.add(key)
        if not any(same_point(row, c) for c in current):
            out.append(i)
    return out


def tables(opt, T):
    """Copies of the point tables of the stages 0 .. T-2."""
    return [np.array(opt._sddp.points(t)) for t in range(T - 1)]


class ReplayOff(unittest.TestCase):
    """Without a replay pass the training is exactly the ordinary one."""

    def test_inert_without_replay_passes(self):
        T = 6
        lattice = reservoir_lattice(T, 24, 31)

        def run(**kw):
            opt = optimizer(reservoir_model(T), lattice, seed=23, threads=3, **kw)
            rows = [opt.iterate(1) for _ in range(25)]
            self.assertEqual(opt.num_replay_solves, 0)
            self.assertTrue(all(r["num_replay_solves"] == 0 for r in rows))
            return ([r["optimistic_bound"] for r in rows], [(r["num_cuts"], r["num_solves"]) for r in rows],
                    opt.forward_objective, opt.policy.simulate(50, seed=3, num_threads=2).stage_objective)

        ref = run()
        for kw in ({"replay_interval": 0}, {"replay_interval": 100, "replay_selection": "best"},
                   {"replay_interval": 26, "replay_selection": "random", "replay_batch_size": 3}):
            with self.subTest(**kw):
                got = run(**kw)
                self.assertEqual(got[0], ref[0])
                self.assertEqual(got[1], ref[1])
                np.testing.assert_array_equal(got[2], ref[2])
                np.testing.assert_array_equal(got[3], ref[3])


@needs_scipy
class Bounds(unittest.TestCase):
    """With replay the bound stays below the optimum of the deterministic equivalent (all models
    here minimize costs unless stated) at every summary row and converges to it."""

    def test_random_demand_every_selection_and_pass(self):
        lattice = random_demand_lattice()
        value, _ = inventory_de(lattice, 3)
        for sel in SELECTIONS:
            for mode in ("single", "all_nodes", "process"):
                with self.subTest(selection=sel, mode=mode):
                    kw = dict(replay_interval=2, **replay(sel, 2))
                    process = lattice                       # train on the lattice
                    if mode == "all_nodes":
                        kw.update(forward_pass="all_nodes")
                    elif mode == "process":                 # forward passes on the lattice's process
                        process = random_demand_process()
                        kw.update(lattice=lattice, forward_on_process=True)
                    opt = optimizer(inventory_model(3), process, **kw)
                    rel_close(self, converge_below(self, opt, value), value, 1e-6)
                    self.assertGreater(opt.num_replay_solves, 0)

    def test_two_reservoirs_every_rule(self):
        T = 4
        lattice = reservoir_lattice(T, 4, 11)
        value = reservoir_de(lattice, T)
        for rule in RULES:
            for sel in SELECTIONS:
                if sel in ("best", "worst") and rule != "level1":
                    continue
                for fp in ("single_path", "all_nodes"):
                    with self.subTest(rule=rule, selection=sel, forward_pass=fp):
                        kw = dict(forward_pass=fp)
                        opt = optimizer(reservoir_model(T), lattice, seed=5, threads=3, cut_selection=rule,
                                        activity_window=3, replay_interval=3, **replay(sel, 3), **kw)
                        rel_close(self, converge_below(self, opt, value, 600), value, 1e-5)

    def test_state_skipping_a_stage(self):
        # cap leaves stage 0 and enters stage 2: the replay anchors of stages 0 and 1 carry it
        lattice = random_demand_lattice()
        value, _ = capacity_de(lattice)
        for sel in ("cyclic", "full", "best"):
            with self.subTest(selection=sel):
                opt = optimizer(capacity_model(), lattice, seed=13, threads=3, replay_interval=1, **replay(sel, 2))
                rel_close(self, converge_below(self, opt, value), value, 1e-6)

    def test_random_coefficients_and_maximisation(self):
        lattice = markov_lattice()
        value, first = random_coef_de(lattice)
        for sense in (1.0, -1.0):
            for sel in ("cyclic", "worst"):
                with self.subTest(sense=sense, selection=sel):
                    opt = optimizer(random_coef_model(sense), lattice, seed=17, threads=2, replay_interval=2,
                                    replay_batch_size=4, replay_selection=sel)
                    rel_close(self, converge_below(self, opt, sense * value, sense=sense), sense * value, 1e-6)
                    sol = opt.policy.get_first_stage_solution()
                    np.testing.assert_allclose([sol.decisions[k] for k in ("q", "I", "u")], first, atol=1e-6)

    def test_nested_cvar_on_two_children(self):
        # the LP reference of test_equivalents: c0 + (1 - lambda) E + lambda max over two children
        lattice = independent_lattice([[0.0], [2.0, 8.0]], [[1.0], [0.5, 0.5]])
        for lam in (0.4, 1.0):
            lp = TreeLP()
            q0, i0, u0 = lp.col(0, 15, ORDER_COST[0]), lp.col(0, 30, 0.5), lp.col(0, math.inf, 10.0)
            r = lp.row(5.0, 5.0)
            for j, v in ((i0, 1.0), (q0, -1.0), (u0, -1.0)):
                lp.add(r, j, v)
            worst = lp.col(-math.inf, math.inf, lam)
            for d in (2.0, 8.0):
                q1, i1, u1 = (lp.col(0, 15, 0.5 * (1 - lam) * ORDER_COST[1]), lp.col(0, 30, 0.5 * (1 - lam) * 0.5),
                              lp.col(0, math.inf, 0.5 * (1 - lam) * 10.0))
                r = lp.row(-d, -d)
                for j, v in ((i1, 1.0), (q1, -1.0), (u1, -1.0), (i0, -1.0)):
                    lp.add(r, j, v)
                r = lp.row(-math.inf, 0.0)
                for j, v in ((q1, ORDER_COST[1]), (i1, 0.5), (u1, 10.0), (worst, -1.0)):
                    lp.add(r, j, v)
            value = lp.solve()[0]
            for sel in ("cyclic", "best"):
                with self.subTest(lam=lam, selection=sel):
                    opt = optimizer(inventory_model(2), lattice, risk_measure="nested_cvar", cvar_alpha=0.5,
                                    cvar_lambda=lam, replay_interval=1, replay_batch_size=1, replay_selection=sel)
                    rel_close(self, converge_below(self, opt, value), value, 1e-6)

    def test_risk_measures_converge_to_the_same_bound(self):
        # Nested CVaR and worst case on the 9-scenario problem: replay converges to the bound of the
        # ordinary training (the optimum of the risk-adjusted problem) and never exceeds it.
        lattice = random_demand_lattice()
        for kw in (dict(risk_measure="nested_cvar", cvar_alpha=0.3, cvar_lambda=0.5), dict(risk_measure="worst_case")):
            reference = converge(optimizer(inventory_model(3), lattice, **kw))
            for sel in ("cyclic", "random", "worst"):
                with self.subTest(risk=kw["risk_measure"], selection=sel):
                    opt = optimizer(inventory_model(3), lattice, replay_interval=2, replay_batch_size=2,
                                    replay_selection=sel, **kw)
                    rel_close(self, converge_below(self, opt, reference), reference, 1e-6)


def risk_merged(costs, probs, risk):
    """The risk-adjusted value of children's costs: expectation, or (1 - lambda) E + lambda CVaR_alpha
    (risk = (alpha, lambda), the mean of the costliest alpha tail)."""
    costs, probs = np.asarray(costs, dtype=float), np.asarray(probs, dtype=float)
    mean = float(probs @ costs)
    if risk is None:
        return mean
    alpha, lam = risk
    tail = mass = 0.0
    for j in np.argsort(-costs, kind="stable"):
        take = min(probs[j], alpha - mass)
        if take <= 0.0:
            break
        tail += take * costs[j]
        mass += take
    return (1.0 - lam) * mean + lam * tail / alpha


class ReplayMerges(unittest.TestCase):
    """The defining property of a replay pass: afterwards the value function of every node of a
    stage t < T-1 at every anchor x_b of the stage's batch is at least the risk-adjusted value of
    its children's stage LPs solved at x_in = x_b, up to the (relative) rejection threshold (the children's
    pools do not change after their solves in the pass, so solving them again gives the values
    the replay merged). Checked in the first replay passes, while the anchors' old cuts are still
    far below; nested CVaR checks the merge weights."""

    T, K = 6, 8

    @classmethod
    def setUpClass(cls):
        cls.lattice = reservoir_lattice(cls.T, cls.K, 31)
        cls.process = reservoir_process()

    def check_pass(self, opt, risk):
        """Asserts the property after a replay pass; returns the number of (anchor, node) pairs
        checked and whether some stage holds a new cut anchored at a batch point."""
        lattice, T = self.lattice, self.T
        tol = opt._options.cut_rejection_threshold
        handle = opt._sddp.policy()
        checked = 0
        for t in range(T - 1):
            batch = opt._sddp.replay_batch(t)
            points = np.array(opt._sddp.points(t))
            for b in batch:
                x = points[b]
                child = {}
                for node in lattice.get_nodes(t):
                    costs, probs = [], []
                    for s in node.successors:
                        if s.local_index not in child:
                            child[s.local_index] = handle.solve(t + 1, np.asarray(s.values, dtype=float), x)[5]
                        costs.append(child[s.local_index])
                        probs.append(node.get_transition_probability(s))
                    merged = risk_merged(costs, probs, risk)
                    value = opt._sddp.cut_value(t, node.local_index, x)[0]
                    # rejection threshold: relative to the size of the cut's terms (here below
                    # 1000 times the value)
                    self.assertGreaterEqual(value, merged - (1e-7 + 1e3 * tol) * max(1.0, abs(merged)),
                                            "stage %d, node %d, anchor %d" % (t, node.local_index, b))
                    checked += 1
        return checked

    def new_cuts_at_batches(self, opt, before):
        """Whether a cut anchored at a batch point of its stage was added by the last pass."""
        for t in range(self.T - 1):
            counts, _, slopes, intercepts, anchors = opt._sddp.stage_cuts(t, True)
            nodes = np.repeat(np.arange(len(counts)), counts)
            batch = set(opt._sddp.replay_batch(t))
            for i, g, c, a in zip(nodes, slopes, intercepts, anchors):
                if a in batch and (t, i, int(a), float(c), tuple(g)) not in before:
                    return True
        return False

    def cut_set(self, opt):
        out = set()
        for t in range(self.T - 1):
            counts, _, slopes, intercepts, anchors = opt._sddp.stage_cuts(t, True)
            nodes = np.repeat(np.arange(len(counts)), counts)
            out.update((t, i, int(a), float(c), tuple(g)) for i, g, c, a in zip(nodes, slopes, intercepts, anchors))
        return out

    def test_value_functions_reach_the_merged_children(self):
        # (name, risk, the process argument of the optimizer, options): the lattice to train on, or
        # the process with the lattice as lattice=...
        on_process = dict(lattice=self.lattice, forward_on_process=True)
        configs = (
            ("expectation, forward passes on the process", None, self.process,
             dict(replay_interval=4, replay_batch_size=6, **on_process)),
            ("nested CVaR", (0.25, 0.8), self.lattice,
             dict(replay_interval=3, replay_batch_size=5, risk_measure="nested_cvar", cvar_alpha=0.25,
                  cvar_lambda=0.8)),
            ("nested CVaR, forward passes on the process, every stored point", (0.25, 0.8), self.process,
             dict(replay_interval=4, replay_batch_size=None, risk_measure="nested_cvar", cvar_alpha=0.25,
                  cvar_lambda=0.8, **on_process)),
        )
        for name, risk, process, kw in configs:
            with self.subTest(name):
                opt = optimizer(reservoir_model(self.T), process, seed=23, threads=2, **kw)
                f = kw["replay_interval"]
                for p in range(1, 4 * f + 1):
                    before = self.cut_set(opt) if p % f == 0 else None
                    opt.iterate(1)
                    if p % f:
                        continue
                    self.assertGreater(self.check_pass(opt, risk), 0)
                    self.assertTrue(self.new_cuts_at_batches(opt, before), "pass %d added no replay cut" % p)


class ThreadCountIndependence(unittest.TestCase):
    """Replay solves start from their node's saved basis and pool updates happen in a fixed order,
    so bounds, cut and solve counts, batches and simulations are bit-identical for 1, 2 and 4
    threads."""

    def run_config(self, threads, passes, on_process=False, **kw):
        if on_process:          # train on the lattice, forward passes on the process
            opt = optimizer(reservoir_model(6), self.process, lattice=self.lattice, forward_on_process=True, seed=23,
                            threads=threads, **kw)
        else:
            opt = optimizer(reservoir_model(6), self.lattice, seed=23, threads=threads, **kw)
        rows, batches = [], []
        for _ in range(passes):
            rows.append(opt.iterate(1))
            batches.append([opt._sddp.replay_batch(t) for t in range(6)])
        sims = [opt.policy.simulate(50, seed=3, num_threads=threads),
                opt.policy.simulate(50, seed=3, num_threads=threads, process=self.process)]
        return ([r["optimistic_bound"] for r in rows],
                [(r["num_cuts"], r["num_archived"], r["num_solves"], r["num_replay_solves"]) for r in rows],
                batches, opt.forward_objective, [s.stage_objective for s in sims])

    def check(self, passes=24, **kw):
        runs = [self.run_config(threads, passes, **kw) for threads in (1, 2, 4)]
        self.assertGreater(runs[0][1][-1][3], 0)          # replay solves happened
        for other in runs[1:]:
            self.assertEqual(other[0], runs[0][0])
            self.assertEqual(other[1], runs[0][1])
            self.assertEqual(other[2], runs[0][2])
            np.testing.assert_array_equal(other[3], runs[0][3])
            for a, b in zip(other[4], runs[0][4]):
                np.testing.assert_array_equal(a, b)
        return runs[0]

    @classmethod
    def setUpClass(cls):
        cls.lattice = reservoir_lattice(6, 24, 31)
        cls.process = reservoir_process()

    def test_every_selection_and_pass(self):
        for sel in SELECTIONS:
            for mode in ("single", "process", "all_nodes"):
                with self.subTest(selection=sel, mode=mode):
                    kw = dict(replay_interval=3, on_process=mode == "process", **replay(sel, 5))
                    if mode == "all_nodes":
                        kw.update(forward_pass="all_nodes")
                    if mode == "all_nodes" and sel == "full":
                        # up to 24 new points per stage and iteration: 6 passes (2 replay iterations)
                        # take about as many solves as the other full-batch runs; the batches hold
                        # more anchors than there were iterations
                        batches = self.check(6, **kw)[2]
                        self.assertGreater(max(len(b) for b in batches[-1]), 6)
                    else:
                        self.check(**kw)

    def test_every_rule(self):
        for rule in RULES:
            with self.subTest(rule=rule):
                self.check(cut_selection=rule, activity_window=4, replay_interval=2, replay_batch_size=6,
                           lp_options={"initial_cut_rows": 3})        # slot growth inside replay stages too


class Selections(unittest.TestCase):
    """The batches of the selection rules, rebuilt from the point tables (Python cannot see the
    merged values behind "best" and "worst"; tests/cpp/test_sddp.cpp checks their ranking).
    Forward passes on the process give distinct trial points at stages 1 .. 4; the single root
    makes the same decision in every pass, so stage 0 has one distinct point."""

    T = 6

    @classmethod
    def setUpClass(cls):
        cls.lattice = reservoir_lattice(cls.T, 24, 31)
        cls.process = reservoir_process()

    def follow(self, selection, batch, passes, expected_batch):
        """Runs single-path passes with a replay in every pass; before each pass the expected
        batch of every stage is computed by expected_batch(stage, candidates) and compared with
        the batch the optimizer used. Returns the replayed point ids and the candidates of every
        pass, per stage."""
        T = self.T
        opt = optimizer(reservoir_model(T), self.process, lattice=self.lattice, forward_on_process=True, seed=23,
                        threads=2, replay_interval=1, replay_batch_size=batch, replay_selection=selection)
        replayed = [set() for _ in range(T - 1)]
        history = [[] for _ in range(T - 1)]
        last = 0
        for _ in range(passes):
            before = tables(opt, T)
            row = opt.iterate(1)
            after = tables(opt, T)
            solves = 0
            for t in range(T - 1):
                new = after[t][len(before[t]):]          # the trial point(s) of this pass
                cand = candidates(before[t], new)
                got = opt._sddp.replay_batch(t)
                self.assertEqual(got, sorted(expected_batch(t, cand)), "stage %d" % t)
                replayed[t].update(got)
                history[t].append(cand)
                solves += len(got) * self.lattice.nodes_per_stage[t + 1]
            # the replay solves of the pass: every node of stage t + 1 at every anchor of stage t
            self.assertEqual(row["num_replay_solves"] - last, solves)
            last = row["num_replay_solves"]
        return replayed, history

    def test_cyclic_round_robin_covers_every_point(self):
        K = 3
        cursor = [0] * (self.T - 1)

        def cyclic(t, cand):
            m = len(cand)
            if m == 0:
                return []
            start = bisect.bisect_left(cand, cursor[t])
            start = 0 if start == m else start
            take = min(K, m)
            cursor[t] = cand[(start + take - 1) % m] + 1
            return [cand[(start + j) % m] for j in range(take)]

        replayed, history = self.follow("cyclic", K, 30, cyclic)
        # The table grows by one point per pass and a replay takes three: the round robin catches
        # up and replays every point that is a candidate in each of the last 20 replays.
        for t in range(1, self.T - 1):
            steady = set.intersection(*[set(c) for c in history[t][10:]])
            self.assertGreaterEqual(len(steady), 8, "stage %d" % t)
            self.assertTrue(steady <= replayed[t], "stage %d misses %s" % (t, sorted(steady - replayed[t])))
        # The root's only point equals the trial point of every pass, which the ordinary part of
        # the pass handles: it is never replayed.
        self.assertEqual(replayed[0], set())

    def test_recent_and_full_batch(self):
        self.follow("recent", 4, 12, lambda t, cand: cand[-4:])
        self.follow("cyclic", None, 8, lambda t, cand: cand)      # None: every stored point
        self.follow("random", None, 8, lambda t, cand: cand)

    def test_random_is_reproducible(self):
        def batches(seed):
            opt = optimizer(reservoir_model(self.T), self.process, lattice=self.lattice, forward_on_process=True,
                            seed=seed, threads=2, replay_interval=1, replay_batch_size=4, replay_selection="random")
            out = []
            for _ in range(15):
                before = tables(opt, self.T)
                opt.iterate(1)
                after = tables(opt, self.T)
                for t in range(self.T - 1):
                    got = opt._sddp.replay_batch(t)
                    cand = candidates(before[t], after[t][len(before[t]):])
                    self.assertEqual(len(got), min(4, len(cand)))
                    self.assertEqual(len(set(got)), len(got))
                    self.assertTrue(set(got) <= set(cand))
                    out.append(got)
            return out

        a = batches(23)
        self.assertEqual(batches(23), a)
        self.assertNotEqual(batches(24), a)

    def test_best_and_worst_take_unknown_points_last_and_first(self):
        # Points no node has merged at rank as +inf: after loading a value function every point
        # is unknown, so both rules take the oldest candidates (ties by age).
        T = self.T
        src = optimizer(reservoir_model(T), self.lattice, seed=23, threads=2)
        src.iterate(12)
        with tempfile.TemporaryDirectory() as d:
            path = src.save_value_function(os.path.join(d, "vf"))
            for sel in ("best", "worst"):
                with self.subTest(selection=sel):
                    opt = optimizer(reservoir_model(T), self.lattice, seed=5, threads=2, replay_interval=1,
                                    replay_batch_size=3, replay_selection=sel)
                    opt.load_value_function(path)
                    before = tables(opt, T)
                    opt.iterate(1)
                    after = tables(opt, T)
                    for t in range(T - 1):
                        cand = candidates(before[t], after[t][len(before[t]):])
                        self.assertEqual(opt._sddp.replay_batch(t), cand[:3])


class Keywords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lattice = random_demand_lattice()
        cls.model = inventory_model(3)

    def replay_options(self, **kw):
        o = optimizer(self.model, self.lattice, **kw).options
        return o["replay_interval"], o["replay_batch_size"], o["replay_selection"]

    def test_defaults_and_options(self):
        self.assertEqual(self.replay_options(), (0, 20, "cyclic"))
        self.assertEqual(self.replay_options(replay_interval=4, replay_batch_size=7, replay_selection="Recent"),
                         (4, 7, "recent"))
        self.assertEqual(self.replay_options(replay_interval=4, replay_batch_size=None), (4, None, "cyclic"))
        for kw in (dict(replay_interval=3, replay_selection="worst"), dict(replay_interval=2, replay_batch_size=None)):
            opt = optimizer(self.model, self.lattice, **kw)
            again = DynamicOptimizer(self.model, self.lattice, **opt.options)
            self.assertEqual(again.options, opt.options)

    def test_errors(self):
        bad = [dict(replay_interval=-1), dict(replay_batch_size=-2), dict(replay_batch_size=0),
               dict(replay_selection="oldest"), dict(replay_selection="full")]
        for rule in ("dominance", "activity", "off"):
            for sel in ("best", "worst"):
                bad.append(dict(cut_selection=rule, replay_interval=1, replay_selection=sel))
        for kw in bad:
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    optimizer(self.model, self.lattice, **kw)
        # keywords that are not options of this library, and a value of the wrong type
        for kw in (dict(replay_frequency=2), dict(update_frequency=2), dict(updates_per_node=3),
                   dict(replay_interval="often")):
            with self.subTest(**kw):
                with self.assertRaises(TypeError):
                    optimizer(self.model, self.lattice, **kw)
        # best and worst without level1 are accepted while replay is off
        optimizer(self.model, self.lattice, cut_selection="off", replay_selection="best")


class Interrupts(unittest.TestCase):
    def test_stop_during_a_replay_pass(self):
        # A long replay pass (every stored point of 29 stages, 50 nodes each: about 70 000 solves,
        # a second on one thread) interrupted after 0.15 s: the remaining stages run without
        # replay, and the pass ends as an ordinary one.
        T, K, passes = 30, 50, 50
        lattice = reservoir_lattice(T, K, 3)
        opt = optimizer(reservoir_model(T), lattice, seed=3, threads=1, replay_interval=passes,
                        replay_batch_size=None)
        opt.iterate(passes - 1)
        self.assertEqual(opt.num_replay_solves, 0)
        timer = threading.Timer(0.15, opt.stop)
        timer.start()
        row = opt.iterate(1)
        timer.join()
        self.assertEqual(row["status"], "INTERRUPTED")
        self.assertEqual(row["iteration"], passes)
        batches = [opt._sddp.replay_batch(t) for t in range(T)]
        self.assertTrue(batches[T - 2])                     # the replay started at the last stages
        self.assertEqual(batches[0], [])                    # and stopped before the first ones
        stopped = min(t for t in range(T - 1) if batches[t])
        self.assertTrue(all(batches[t] for t in range(stopped, T - 1)))
        self.assertEqual(row["num_replay_solves"], sum(len(batches[t]) * K for t in range(T - 1)))
        # the pass was completed: every stage got this pass's trial point and the training goes on
        self.assertTrue(all(len(opt._sddp.points(t)) == passes for t in range(T - 1)))
        self.assertEqual(opt.iterate(1)["status"], "UNFINISHED")


class Persistence(unittest.TestCase):
    def test_round_trip_with_replay(self):
        # A policy trained with replay and restored from a file simulates bit for bit like the
        # original; the replay state is not saved, so the loaded optimizer's first replay takes the
        # oldest stored points again.
        T = 6
        lattice = reservoir_lattice(T, 24, 31)
        for sel in ("cyclic", "best", "random"):
            with self.subTest(selection=sel):
                kw = dict(replay_interval=3, replay_batch_size=4, replay_selection=sel)
                opt = optimizer(reservoir_model(T), lattice, seed=23, threads=2, **kw)
                opt.iterate(20)
                self.assertGreater(opt.num_replay_solves, 0)
                with tempfile.TemporaryDirectory() as d:
                    path = opt.save_value_function(os.path.join(d, "vf"))
                    loaded = optimizer(reservoir_model(T), lattice, seed=23, threads=2, **kw)
                    info = loaded.load_value_function(path)
                self.assertEqual(loaded.optimistic_bound(), opt.optimistic_bound())
                for t in range(T - 1):
                    np.testing.assert_array_equal(loaded._sddp.points(t), opt._sddp.points(t))
                a = opt.policy.simulate(100, seed=4, num_threads=2)
                b = loaded.policy.simulate(100, seed=4, num_threads=2)
                np.testing.assert_array_equal(a.stage_objective, b.stage_objective)
                for name, values in a.decisions.items():
                    np.testing.assert_array_equal(b.decisions[name], values)
                # the loaded optimizer trains on (with its own replay passes 3, 6, ...)
                rows = [loaded.iterate(1) for _ in range(6)]
                self.assertGreater(rows[-1]["num_replay_solves"], 0)
                self.assertEqual(rows[1]["num_replay_solves"], 0)
        # cyclic: the first replay after the load starts at the oldest point
        with tempfile.TemporaryDirectory() as d:
            path = opt.save_value_function(os.path.join(d, "vf"))
            loaded = optimizer(reservoir_model(T), lattice, seed=23, threads=2, replay_interval=1,
                               replay_batch_size=2)
            loaded.load_value_function(path)
        before = tables(loaded, T)
        loaded.iterate(1)
        after = tables(loaded, T)
        for t in range(T - 1):
            self.assertEqual(loaded._sddp.replay_batch(t), candidates(before[t], after[t][len(before[t]):])[:2])


if __name__ == "__main__":
    unittest.main()
