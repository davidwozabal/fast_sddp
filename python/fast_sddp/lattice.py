"""Scenario lattices: discrete Markov chains with K_t nodes per stage.

A lattice discretises a Markov process: stage ``t`` has ``K_t`` nodes, each with a value of every
state variable, and consecutive stages are connected by transition probabilities. SDDP keeps one
value function per node, or one per stage when all nodes of the stage have the same transition
probabilities (a stagewise independent process). :meth:`~fast_sddp.Lattice.from_process` places
the nodes by stochastic approximation on sample paths of a process and estimates the transition
probabilities by counting transitions of further sample paths.

Node indices: ``Node.index`` is the running index over stages (sum of the node counts of earlier
stages plus the position within the stage); ``Node.local_index`` is the position within the stage.
JSON and CSV files use the running index.

Memory: the node values, probabilities and transition matrices live in the compiled core; the
Python objects read them through read-only numpy views without copying them. Files: the binary
format of :meth:`~fast_sddp.Lattice.save` / :meth:`~fast_sddp.Lattice.load` is exact and fast and is
the one to keep next to a saved value function; JSON and CSV are for exchange and inspection.

Examples
--------
>>> from fast_sddp import IndependentProcess, Lattice, NormalDist
>>> process = IndependentProcess("demand",
...                              distribution=NormalDist(mean=20.0, std=4.0),
...                              initial_state=20.0)
>>> lattice = Lattice.from_process(process, num_stages=6, nodes_per_stage=10,
...                                placement_sample_size=5000,
...                                transition_sample_size=5000, seed=1)
>>> lattice.nodes_per_stage
[1, 10, 10, 10, 10, 10]
>>> root = lattice.root_nodes[0]
>>> round(sum(n.unconditional_probability for n in lattice.get_nodes(3)), 12)
1.0
"""
import json
import os
import warnings

import numpy as np

from . import _fast_sddp
from ._util import (check_choice, check_int, check_string_array, float_array, json_number, json_path, num_threads_value,
                    seed_value)
from .process import MarkovProcess, State, TimeSeriesSample, state_vector

__all__ = ["Lattice", "Node", "State"]



def _span(csr, i):
    """Entry range (begin, end) of row i of a CSR matrix (ptr, idx, val, shared_rows) of the core;
    a shared matrix (shared_rows >= 0, the transitions of a stagewise independent stage) stores
    one row that is the row of every node."""
    ptr, shared = csr[0], csr[3]
    return (int(ptr[0]), int(ptr[1])) if shared >= 0 else (int(ptr[i]), int(ptr[i + 1]))


# Lattice.combine warns when a stage of the product has more nodes than this.
_COMBINE_WARN_NODES = 10000


def _csr_rows(csr, rows):
    """(ptr, idx, val) of a CSR matrix of the core with every row stored (a shared row repeated), int64 indices."""
    ptr, idx, val, shared = csr
    idx, val = np.asarray(idx, dtype=np.int64), np.asarray(val, dtype=np.float64)
    if shared >= 0:
        return np.arange(rows + 1, dtype=np.int64) * len(idx), np.tile(idx, rows), np.tile(val, rows)
    return np.asarray(ptr, dtype=np.int64), idx, val


def _kron_csr(a, b, cols_b):
    """(ptr, idx, val) of the Kronecker product of the CSR matrices a and b (b with cols_b columns): row
    i * rows(b) + j holds the products of row i of a and row j of b, column p * cols_b + q the entry
    a[i, p] * b[j, q], in the order of a's entries, then b's."""
    (pa, ia, va), (pb, ib, vb) = a, b
    la, lb = np.diff(pa), np.diff(pb)
    lens = np.outer(la, lb).ravel()
    ptr = np.concatenate(([0], np.cumsum(lens))).astype(np.int64)
    row = np.repeat(np.arange(len(lens)), lens)                    # the product row of every entry
    k = np.arange(ptr[-1]) - ptr[:-1][row]                         # its position within the row
    i, j = row // len(lb), row % len(lb)
    e, f = pa[i] + k // lb[j], pb[j] + k % lb[j]                   # the entries of a and b it multiplies
    return ptr, ia[e] * cols_b + ib[f], va[e] * vb[f]


class Node(State):
    """One lattice node: a state with a stage, an index and transition probabilities.

    Nodes are created by the lattice (:meth:`Lattice.get_nodes`, :meth:`Lattice.nearest_node`,
    :attr:`Lattice.root_nodes`, ...); two nodes are equal when they are the same node of the same
    lattice. A node can be passed wherever a state is expected, for example to
    :meth:`Policy.get_solution <fast_sddp.Policy.get_solution>`.

    A node is a :class:`~fast_sddp.State` (its values, names and stage) with the lattice structure
    around it. Node objects are light-weight and created on demand; properties such as
    :attr:`successors` build new lists on every access, so cache them in tight loops (or use
    :meth:`Lattice.to_polars` for bulk access to all nodes and arcs).

    Parameters
    ----------
    lattice : Lattice
        The lattice.
    stage : int
        The stage.
    local_index : int
        Position of the node within its stage.

    See Also
    --------
    Lattice, State

    Examples
    --------
    >>> from fast_sddp import Lattice
    >>> lattice = Lattice.from_arrays(
    ...     "demand", values=[[20.0], [15.0, 25.0], [10.0, 20.0, 30.0]],
    ...     transitions=[[[0.5, 0.5]], [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]])
    >>> node = lattice.get_nodes(1)[1]
    >>> node.index, node.local_index, node["demand"]
    (2, 1, 25.0)
    >>> [n["demand"] for n in node.successors]
    [20.0, 30.0]
    >>> (node.get_transition_probability(lattice.get_nodes(2)[2]),
    ...  node.unconditional_probability)
    (0.5, 0.5)
    >>> node.expected_state(stages_ahead=1).to_dict()
    {'demand': 25.0}
    >>> node.is_root, node.is_leaf
    (False, False)
    """

    def __init__(self, lattice, stage, local_index):
        self._lattice = lattice
        self._local = int(local_index)
        super().__init__(lattice._values(stage)[local_index], lattice.names, stage=stage)

    @property
    def index(self):
        """Running index over all stages (the node key of JSON and CSV files), an ``int``."""
        return self._lattice._inner.global_index(self.stage, self._local)

    @property
    def local_index(self):
        """Position of the node within its stage, an ``int``."""
        return self._local

    @property
    def is_root(self):
        """Whether the node belongs to stage 0 (``bool``)."""
        return self.stage == 0

    @property
    def is_leaf(self):
        """Whether the node belongs to the last stage (``bool``)."""
        return self.stage == self._lattice.num_stages - 1

    @property
    def unconditional_probability(self):
        """Probability of reaching the node, a ``float`` (the probabilities of a stage sum to 1)."""
        return float(self._lattice._probs(self.stage)[self._local])

    def _row(self, csr):
        """Column indices and values of this node's row of a CSR matrix (ptr, idx, val, shared)."""
        b, e = _span(csr, self._local)
        return csr[1][b:e], csr[2][b:e]

    @property
    def successors(self):
        """Nodes of the next stage reachable with positive probability (list of :class:`Node`)."""
        if self.is_leaf:
            return []
        idx, _ = self._row(self._lattice._fwd(self.stage))
        return [Node(self._lattice, self.stage + 1, j) for j in idx]

    @property
    def predecessors(self):
        """Nodes of the previous stage that lead here with positive probability (list of :class:`Node`)."""
        if self.stage == 0:
            return []
        idx, _ = self._row(self._lattice._bwd(self.stage))
        return [Node(self._lattice, self.stage - 1, j) for j in idx]

    def get_transition_probability(self, node):
        """P(next node = node | this node).

        A linear search in the node's successor row (fast; rows have few entries).

        Parameters
        ----------
        node : Node
            A node of the next stage.

        Returns
        -------
        float
            The transition probability; ``0.0`` if `node` is not a successor.
        """
        if node.stage != self.stage + 1 or self.is_leaf:
            return 0.0
        idx, val = self._row(self._lattice._fwd(self.stage))
        hit = np.nonzero(idx == node.local_index)[0]
        return float(val[hit[0]]) if len(hit) else 0.0

    def get_posterior_probability(self, node):
        """P(previous node = node | this node).

        Parameters
        ----------
        node : Node
            A node of the previous stage.

        Returns
        -------
        float
            The posterior probability; ``0.0`` if `node` is not a predecessor.
        """
        if node.stage != self.stage - 1 or self.stage == 0:
            return 0.0
        idx, val = self._row(self._lattice._bwd(self.stage))
        hit = np.nonzero(idx == node.local_index)[0]
        return float(val[hit[0]]) if len(hit) else 0.0

    def expected_state(self, *, stages_ahead=1):
        """E[state k stages ahead | this node] from the lattice's transition probabilities.

        The expectation that ``avg(name, stages_ahead=k)`` coefficients take at this node.

        Parameters
        ----------
        stages_ahead : int, default 1
            Number of stages ``k`` ahead (``0`` returns the node's own state).

        Returns
        -------
        State
            The expected state, with ``stage = self.stage + k``.

        See Also
        --------
        fast_sddp.ExpectedValue
        """
        k = check_int(stages_ahead, "stages_ahead", 0)
        if k == 0:
            return State(self._values, self._names, stage=self.stage)
        return State(self._lattice._inner.expected(self.stage, self._local, k), self._names, stage=self.stage + k)

    def __eq__(self, other):
        return isinstance(other, Node) and other._lattice is self._lattice and other.stage == self.stage \
            and other._local == self._local

    def __hash__(self):
        return hash((id(self._lattice), self.stage, self._local))

    def __repr__(self):
        return "Node(stage=%d, index=%d, %s)" % (self.stage, self.index, State.__repr__(self)[6:-1])


def _nodes_per_stage(nodes_per_stage, num_stages):
    """Node count per stage from nodes_per_stage: a number (stages 1 .. T-1; stage 0 gets one node)
    or a list with one count per stage."""
    T = num_stages
    if isinstance(nodes_per_stage, (list, tuple, np.ndarray)):
        K = [check_int(int(k), "nodes_per_stage", 1) for k in nodes_per_stage]
        if len(K) != T:
            raise ValueError("nodes_per_stage has %d entries, expected num_stages = %d (stage 0 included)"
                             % (len(K), T))
        return K
    n = check_int(100 if nodes_per_stage is None else nodes_per_stage, "nodes_per_stage", 1)
    return [1] + [n] * (T - 1)


class Lattice(MarkovProcess):
    """A scenario lattice (wraps the core lattice).

    Create lattices with :meth:`from_process`, :meth:`from_arrays`, :meth:`combine`, :meth:`load`,
    :meth:`from_json` or :meth:`from_csv`. A lattice is itself a :class:`~fast_sddp.MarkovProcess`
    whose paths are node values, so it can be simulated and passed where a process is expected.

    The lattice is the discretisation the optimizer trains on: one value function per node (one
    per stage when all nodes of the stage have the same transition probabilities, as for a
    stagewise independent process), and expectations over the successors of a node with the
    transition probabilities. More nodes give a finer approximation of the process at the cost of
    more LP solves per backward pass (the backward pass solves every node of every stage). A common
    workflow is to build the lattice once with a seed, :meth:`save` it, and reuse it for several
    optimizers: ``DynamicOptimizer(problem, lattice)`` trains on the lattice alone, and
    ``DynamicOptimizer(problem, process, lattice=lattice)`` trains on it with the process it was
    built from attached (for training on the process and for ``avg()`` coefficients away from the
    nodes). The lattice is immutable after construction.

    Parameters
    ----------
    inner : object
        The core lattice.

    See Also
    --------
    Node : one node.
    DynamicOptimizer : trains on a lattice.
    MarkovProcess : the processes lattices are built from.

    Examples
    --------
    >>> from fast_sddp import IndependentProcess, Lattice, NormalDist
    >>> process = IndependentProcess("demand",
    ...                              distribution=NormalDist(mean=20.0, std=4.0),
    ...                              initial_state=20.0)
    >>> lattice = Lattice.from_process(process, num_stages=4, nodes_per_stage=5,
    ...                                placement_sample_size=2000,
    ...                                transition_sample_size=2000, seed=1)
    >>> lattice.nodes_per_stage, lattice.names
    ([1, 5, 5, 5], ['demand'])
    >>> lattice.simulate(3, seed=2).values.shape          # paths of node values
    (3, 4, 1)
    """

    def __init__(self, inner):
        self._inner = inner
        MarkovProcess.__init__(self, list(inner.names), num_stages=inner.T)
        self._cache_fwd, self._cache_bwd, self._cache_vals, self._cache_prob = {}, {}, {}, {}

    # ------------------------------------------------------------------ cached arrays
    # The core returns read-only views of the lattice's own arrays (no copies); the caches only
    # save the creation of the view objects.
    def _values(self, t):
        if t not in self._cache_vals:
            self._cache_vals[t] = self._inner.values(t)
        return self._cache_vals[t]

    def _probs(self, t):
        if t not in self._cache_prob:
            self._cache_prob[t] = self._inner.prob(t)
        return self._cache_prob[t]

    def _fwd(self, t):
        if t not in self._cache_fwd:
            self._cache_fwd[t] = self._inner.transitions(t)
        return self._cache_fwd[t]

    def _bwd(self, t):
        if t not in self._cache_bwd:
            self._cache_bwd[t] = self._inner.posteriors(t)
        return self._cache_bwd[t]

    def _create(self, num_stages):
        if num_stages > self.num_stages:
            raise ValueError("the lattice has %d stages, %d requested" % (self.num_stages, num_stages))
        return _fast_sddp.LatticeProcess(self._inner)

    # ------------------------------------------------------------------ construction
    @staticmethod
    def from_process(process, *, num_stages, nodes_per_stage=100, placement_sample_size=100000,
                     transition_sample_size=100000, distance_measure="squared", distance_weights=None,
                     num_threads=None, seed=None):
        """Builds a lattice from a process by stochastic approximation of node locations.

        The construction has three phases:

        1. Initial node values: the values of ``max_t K_t`` sample paths.
        2. Placement: for every stage of each of `placement_sample_size` paths, the nearest node moves
           towards the sampled value (streaming k-means: by ``1 / (n + 1)`` of the difference
           after ``n`` earlier updates for the squared distance; a Newton-type step for the fourth
           power).
        3. Transitions: `transition_sample_size` fresh paths are mapped to their nearest nodes
           and the transitions between consecutive nodes are counted.

        Nodes that cannot be reached or have no successor are then dropped and the counts are
        normalised to probabilities. The result depends on the seed but not on the number of
        threads.

        For a stagewise independent process (:attr:`~fast_sddp.MarkovProcess.is_stagewise_independent`:
        an :class:`~fast_sddp.IndependentProcess` or a combination of such processes), every node
        of a stage gets the same transition probabilities: the unconditional probabilities of the
        next stage's nodes, that is the shares of the transition-phase draws nearest to each of
        them. Rows counted per node would differ by sampling noise although the future does not
        depend on the current node; with identical rows all nodes of a stage have the same
        expected future value function, the optimizer keeps one cut pool for the stage
        (``share_cuts``), and the policy does not react to that noise. Independence is a property
        of the process class, not of its parameters: an :class:`~fast_sddp.AutoregressiveModel`
        with zero coefficients draws independent values but gets rows counted per node; write
        such a process as an :class:`~fast_sddp.IndependentProcess`.

        The construction runs multi-threaded in the compiled core with the GIL released; its
        cost grows with ``placement_sample_size * num_stages * nodes_per_stage`` (nearest-node
        searches), so the defaults (100000 paths per phase) can take seconds to minutes for
        several hundred nodes per stage. Smaller sample sizes give faster but noisier lattices.
        Every path of the transition phase visits one node per stage, so a node's row of
        transition probabilities is estimated from about ``transition_sample_size /
        nodes_per_stage`` visits (1000 with the defaults; for a stagewise independent process
        the shared row of a stage from all ``transition_sample_size`` paths); increase the
        sample sizes together with `nodes_per_stage`. Any process works,
        including a :class:`~fast_sddp.TimeSeriesSample` of historical scenarios (its paths are
        replayed).

        Parameters
        ----------
        process : MarkovProcess
            The process to discretise (its state variable names become the lattice names).
        num_stages : int
            Number of stages (stage 0 included).
        nodes_per_stage : int or sequence of int, default 100
            Nodes per stage for stages ``1 .. T-1``, or one count per stage including stage 0. An
            integer gives stage 0 one node (at the mean of the sampled stage-0 states with the
            default squared distance). Give a list
            when a random initial state matters: when stage-0 data use it, or when the next state
            depends on it (an autoregressive model). The random stage-0 state of a stagewise
            independent process whose stage-0 value the problem does not use is harmless.
        placement_sample_size : int, default 100000
            Number of sample paths of the placement phase.
        transition_sample_size : int, default 100000
            Number of sample paths of the transition phase.
        distance_measure : {"squared", "fourth"}, default "squared"
            How a node moves towards the sample values assigned to it in the placement
            (case-insensitive): to their running mean ("squared"), or by Newton steps towards
            the point that minimises the sum of the fourth powers of the coordinate differences
            ("fourth"). A value is always assigned to the nearest node by the weighted squared
            distance.
        distance_weights : array_like, optional
            One weight per state variable for the distance (default: all 1). Use them to balance
            variables of different scale.
        num_threads : int, optional
            Threads (default: all cores).
        seed : int, optional
            Non-negative seed; ``None`` draws one from the operating system.

        Returns
        -------
        Lattice

        Raises
        ------
        TypeError
            If `process` is not a :class:`~fast_sddp.MarkovProcess`.
        ValueError
            If `nodes_per_stage` is a list of the wrong length, an argument is out of range, or
            the distance measure is unknown.

        See Also
        --------
        save : store the lattice for later runs.
        DynamicOptimizer : builds the lattice itself when given a process.

        Examples
        --------
        >>> import math
        >>> from fast_sddp import AutoregressiveModel, Lattice, NormalDist
        >>> inflow = AutoregressiveModel("inflow", initial_state=600.0,
        ...                              lag_coefficients=0.5,
        ...                              intercept=0.5 * math.log(600.0),
        ...                              error=NormalDist(std=0.3),
        ...                              kind="log")          # ln x' = a + 0.5 ln x + e
        >>> lattice = Lattice.from_process(inflow, num_stages=12, nodes_per_stage=20,
        ...                                placement_sample_size=20000,
        ...                                transition_sample_size=20000, seed=4)
        >>> lattice.num_nodes                  # 1 + 11 * 20 nodes in all
        221
        """
        if not isinstance(process, MarkovProcess):
            raise TypeError("from_process needs a MarkovProcess, got %r" % (process,))
        distance = check_choice(distance_measure, "distance_measure", ("squared", "fourth"))
        T = check_int(num_stages, "num_stages", 1)
        K = _nodes_per_stage(nodes_per_stage, T)
        weights = None
        if distance_weights is not None:
            weights = [float(w) for w in float_array(distance_weights, 1, "distance_weights")]
        inner = _fast_sddp.build_lattice(
            process._build(T), T, nodes_per_stage=K,
            placement_sample_size=check_int(placement_sample_size, "placement_sample_size", 0),
            transition_sample_size=check_int(transition_sample_size, "transition_sample_size", 1),
            distance_measure=distance, distance_weights=weights,
            num_threads=num_threads_value(num_threads), seed=seed_value(seed))
        return Lattice(inner)

    @staticmethod
    def from_arrays(names, *, values, transitions, root_probabilities=None, distance_weights=None):
        """Builds a lattice from given node values and transition weights.

        For example a lattice estimated elsewhere, or a small scenario lattice written by hand. The
        number of stages ``T`` is ``len(values)``, and ``values[t]`` holds one row per node of stage
        ``t``.

        Parameters
        ----------
        names : str or sequence of str
            State variable names.
        values : sequence of array_like
            Node values per stage, each of shape ``(K_t, dim)`` (or ``(K_t,)`` for one variable).
        transitions : sequence of array_like
            ``T - 1`` matrices of non-negative weights, ``transitions[t]`` of shape ``(K_t,
            K_{t+1})``; its row ``i`` gives the weights of the arcs from node ``i`` of stage ``t``.
            Rows are normalised to sum to 1.
        root_probabilities : array_like, optional
            Weights of the stage-0 nodes (normalised; default: uniform).
        distance_weights : array_like, optional
            Distance weights per state variable (default: all 1), used by :meth:`nearest_node`.

        Returns
        -------
        Lattice

        Raises
        ------
        ValueError
            If a transition matrix has the wrong shape, or values have the wrong dimension.

        See Also
        --------
        from_process : a lattice from a process.
        to_polars : the arrays of a lattice as tables.

        Examples
        --------
        >>> from fast_sddp import Lattice
        >>> lattice = Lattice.from_arrays("demand", values=[[20.0], [15.0, 25.0]],
        ...                               transitions=[[[0.5, 0.5]]])
        >>> [n["demand"] for n in lattice.get_nodes(1)]
        [15.0, 25.0]
        """
        names = check_string_array(names)
        T = len(values)
        vals = [np.atleast_2d(float_array(v, 2 if np.ndim(v) == 2 else 1, "values")) for v in values]
        vals = [v.reshape(-1, len(names)) for v in vals]
        K = [v.shape[0] for v in vals]
        fwd = []
        for t in range(T - 1):
            P = float_array(transitions[t], 2, "transitions")
            if P.shape != (K[t], K[t + 1]):
                raise ValueError("transitions[%d] must have shape (%d, %d)" % (t, K[t], K[t + 1]))
            ptr, idx, val = [0], [], []
            for i in range(K[t]):
                nz = np.nonzero(P[i])[0]
                idx.extend(nz.tolist())
                val.extend(P[i, nz].tolist())
                ptr.append(len(idx))
            fwd.append((np.array(ptr), np.array(idx, dtype=np.int64), np.array(val)))
        root = np.ones(K[0]) if root_probabilities is None else float_array(root_probabilities, 1, "root_probabilities")
        w = np.zeros(0) if distance_weights is None else float_array(distance_weights, 1, "distance_weights")
        return Lattice(_fast_sddp.Lattice.from_arrays(T, len(names), names, K, vals, root, fwd, w))

    @staticmethod
    def combine(*lattices):
        """The product of independent lattices: per stage every combination of the component nodes.

        A node of the product is one node of every component. Its values are the concatenated
        values of these nodes, its probability is the product of their probabilities, and its
        transition probabilities are the products of theirs: per stage the transition matrix is
        the Kronecker product (``numpy.kron``) of the component matrices, the root probabilities
        that of the component root probabilities. The order of the components is kept, and the
        last one varies fastest: with two lattices of ``K_t`` and ``L_t`` nodes at stage ``t``,
        node ``i * L_t + j`` of the product is the pair of node ``i`` of the first and node ``j``
        of the second. The distance weights are those of the components, concatenated (1 for a
        component without weights); the squared distance then splits by component, so the node
        nearest to a state is the combination of the components' nearest nodes.

        Use it for processes that are independent of each other and discretised separately, for
        example a lattice of a few market factors from :meth:`from_process` and a lattice of
        drawn idiosyncratic noise from :meth:`from_arrays`. The product is stagewise independent
        (at every stage all nodes have the same transition probabilities, and the optimizer keeps
        one cut pool per stage) if and only if every component is.

        The node count of a stage is the product of the components' counts, and the backward pass
        solves an LP at every node; above 10,000 nodes per stage a warning says so.
        :meth:`MarkovProcess.combine <fast_sddp.MarkovProcess.combine>` of lattices, in contrast,
        gives a process that samples the lattices independently, not a lattice.

        Parameters
        ----------
        *lattices : Lattice
            The lattices, or a single sequence of lattices. One lattice is returned as it is.

        Returns
        -------
        Lattice
            The product lattice (a new lattice), or the single lattice itself.

        Raises
        ------
        TypeError
            If an argument is not a :class:`Lattice`.
        ValueError
            If no lattice is given, the lattices have different numbers of stages, or two of them
            share a state variable name.

        See Also
        --------
        from_process : a lattice of one process.
        fast_sddp.MarkovProcess.combine : independent processes side by side.

        Examples
        --------
        >>> from fast_sddp import Lattice
        >>> demand = Lattice.from_arrays("demand", values=[[20.0], [15.0, 25.0]],
        ...                              transitions=[[[0.5, 0.5]]])
        >>> price = Lattice.from_arrays("price", values=[[3.0], [2.0, 4.0]],
        ...                             transitions=[[[0.2, 0.8]]])
        >>> both = Lattice.combine(demand, price)
        >>> both.names, both.nodes_per_stage
        (['demand', 'price'], [1, 4])
        >>> [(n["demand"], n["price"], round(n.unconditional_probability, 12))
        ...  for n in both.get_nodes(1)]
        [(15.0, 2.0, 0.1), (15.0, 4.0, 0.4), (25.0, 2.0, 0.1), (25.0, 4.0, 0.4)]
        >>> # (25, 2)
        >>> both.nearest_node(1, {"demand": 24.0, "price": 2.5}).local_index
        2
        """
        if len(lattices) == 1 and not isinstance(lattices[0], MarkovProcess):
            lattices = tuple(lattices[0])
        if not lattices:
            raise ValueError("Lattice.combine needs at least one lattice")
        for x in lattices:
            if not isinstance(x, Lattice):
                raise TypeError("Lattice.combine needs lattices, got %r (MarkovProcess.combine combines processes)"
                                % (x,))
        if len(lattices) == 1:
            return lattices[0]
        T = lattices[0].num_stages
        if any(x.num_stages != T for x in lattices):
            raise ValueError("Lattice.combine: the lattices have %s stages, they need the same number"
                             % ", ".join(str(x.num_stages) for x in lattices))
        names = []
        for x in lattices:
            for name in x.names:
                if name in names:
                    raise ValueError("Lattice.combine: the state variable %s occurs in two lattices" % name)
                names.append(name)
        K = [int(np.prod([x._inner.K[t] for x in lattices])) for t in range(T)]
        if max(K) > _COMBINE_WARN_NODES:
            t = int(np.argmax(K))
            warnings.warn("Lattice.combine: %d nodes at stage %d (the product of %s); the backward pass solves an "
                          "LP at every node" % (K[t], t, " x ".join(str(x._inner.K[t]) for x in lattices)))
        first, rest = lattices[0], lattices[1:]
        values, fwd = [], []
        for t in range(T):
            v = np.asarray(first._values(t))
            for x in rest:
                w = np.asarray(x._values(t))
                v = np.hstack([np.repeat(v, len(w), axis=0), np.tile(w, (len(v), 1))])
            values.append(v)
        for t in range(T - 1):
            m = _csr_rows(first._fwd(t), first._inner.K[t])
            for x in rest:
                m = _kron_csr(m, _csr_rows(x._fwd(t), x._inner.K[t]), x._inner.K[t + 1])
            fwd.append(m)
        root = np.asarray(first._probs(0))
        for x in rest:
            root = np.kron(root, x._probs(0))
        weights = np.zeros(0)
        if any(len(x._inner.distance_weights) for x in lattices):
            weights = np.concatenate([x._inner.distance_weights if len(x._inner.distance_weights) else np.ones(x.dim)
                                      for x in lattices])
        return Lattice(_fast_sddp.Lattice.from_arrays(T, len(names), names, K, values, root, fwd, weights))

    # ------------------------------------------------------------------ queries
    @property
    def num_stages(self):
        """Number of stages ``T`` (stage 0 included), an ``int``."""
        return self._inner.T

    @property
    def num_nodes(self):
        """Total number of nodes over all stages, an ``int``."""
        return self._inner.num_nodes

    @property
    def nodes_per_stage(self):
        """Node count ``K_t`` of every stage (list of int)."""
        return list(self._inner.K)

    def get_nodes(self, stage):
        """All nodes of a stage.

        Parameters
        ----------
        stage : int
            The stage, ``0 <= stage < num_stages``.

        Returns
        -------
        list of Node
            The nodes in local index order.

        Examples
        --------
        >>> from fast_sddp import Lattice
        >>> lattice = Lattice.from_arrays("demand", values=[[20.0], [15.0, 25.0]],
        ...                               transitions=[[[0.5, 0.5]]])
        >>> [(n.index, n["demand"]) for n in lattice.get_nodes(1)]
        [(1, 15.0), (2, 25.0)]
        >>> lattice.get_node_by_index(2) == lattice.get_nodes(1)[1]
        True
        """
        stage = check_int(stage, "stage", 0, self.num_stages - 1)
        return [Node(self, stage, i) for i in range(self._inner.K[stage])]

    def nearest_node(self, stage, state):
        """The node of the stage nearest to state (values, dict or State).

        Distances are weighted squared Euclidean distances (weights: the lattice's distance
        weights). This is how the policy picks the value function at a state that is not a node.

        Parameters
        ----------
        stage : int
            The stage.
        state : State, dict or array_like
            The state, matched by name or taken in the order of :attr:`names`.

        Returns
        -------
        Node

        Raises
        ------
        ValueError
            If the stage is out of range or the state has the wrong length.
        KeyError
            If a dict or state lacks a state variable.

        Examples
        --------
        >>> from fast_sddp import Lattice
        >>> lattice = Lattice.from_arrays(
        ...     "demand", values=[[20.0], [15.0, 25.0], [10.0, 20.0, 30.0]],
        ...     transitions=[[[0.5, 0.5]], [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]])
        >>> lattice.nearest_node(2, {"demand": 26.0})["demand"]
        30.0
        """
        stage = check_int(stage, "stage", 0, self.num_stages - 1)
        return Node(self, stage, self._inner.nearest(stage, state_vector(state, self._names)))

    def get_node_by_index(self, index):
        """Node with the given running index.

        Parameters
        ----------
        index : int
            Running index over all stages (:attr:`Node.index`).

        Returns
        -------
        Node

        Raises
        ------
        IndexError
            If the index is out of range.
        """
        index = int(index)
        for t, k in enumerate(self._inner.K):
            if index < k:
                return Node(self, t, index)
            index -= k
        raise IndexError("node index out of range")

    @property
    def root_nodes(self):
        """The nodes of stage 0 (list of :class:`Node`)."""
        return self.get_nodes(0)

    @property
    def leaf_nodes(self):
        """The nodes of the last stage (list of :class:`Node`)."""
        return self.get_nodes(self.num_stages - 1)

    def simulate(self, sample_size=100, *, num_stages=None, seed=None):
        """Samples paths through the lattice; returns a TimeSeriesSample of node values.

        A path starts at a root node drawn by probability and follows the transition
        probabilities.

        Sampling runs in the compiled core with the GIL released; the paths are written directly
        into the array of the returned sample (no copy).

        Parameters
        ----------
        sample_size : int, default 100
            Number of paths.
        num_stages : int, optional
            Path length (default: all stages of the lattice).
        seed : int, optional
            Non-negative seed; ``None`` draws one from the operating system.

        Returns
        -------
        TimeSeriesSample
            Node values of shape ``(sample_size, num_stages, dim)``.

        Raises
        ------
        ValueError
            If more stages are requested than the lattice has.

        Examples
        --------
        >>> from fast_sddp import Lattice
        >>> lattice = Lattice.from_arrays(
        ...     "demand", values=[[20.0], [15.0, 25.0], [10.0, 20.0, 30.0]],
        ...     transitions=[[[0.5, 0.5]], [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]])
        >>> paths = lattice.simulate(1000, seed=1)
        >>> paths.values.shape
        (1000, 3, 1)
        >>> sorted(set(paths.values[:, 2, 0].tolist()))
        [10.0, 20.0, 30.0]
        """
        T = self.num_stages if num_stages is None else check_int(num_stages, "num_stages", 1)
        if T > self.num_stages:
            raise ValueError("the lattice has %d stages, %d requested" % (self.num_stages, T))
        data = self._inner.sample_values(check_int(sample_size, "sample_size", 1), T, seed_value(seed))
        return TimeSeriesSample._adopt(data, self._names)

    # ------------------------------------------------------------------ persistence
    def to_json(self, path):
        """Writes <path>.lattice.json: {"<index>": {"stage", "state", "successors"}}.

        One entry per node, keyed by the running index: ``"stage"``, ``"state"`` (``{name:
        value}``) and ``"successors"`` (``{running index: transition probability}``). Root nodes
        also get ``"probability"`` when there are several roots with unequal probabilities (files
        without the key are read with equally likely roots).

        The JSON file is meant for exchange and inspection; probabilities written as decimal text
        can differ in the last bits after reading. Use :meth:`save` and :meth:`load` to store a
        lattice for later use with a saved value function.

        Parameters
        ----------
        path : str or os.PathLike
            File name; ``.lattice.json`` is appended unless it ends in ``.json``.

        Returns
        -------
        str
            The path written.

        Examples
        --------
        >>> import os, tempfile
        >>> from fast_sddp import Lattice
        >>> lattice = Lattice.from_arrays("demand", values=[[20.0], [15.0, 25.0]],
        ...                               transitions=[[[0.5, 0.5]]])
        >>> with tempfile.TemporaryDirectory() as d:
        ...     path = lattice.to_json(os.path.join(d, "demand"))
        ...     back = Lattice.from_json(path)
        >>> os.path.basename(path), back.nodes_per_stage
        ('demand.lattice.json', [1, 2])
        """
        out = {}
        root_prob = self._probs(0)
        # Root probabilities are written only when they matter (several roots, not all equal).
        write_roots = len(root_prob) > 1 and float(np.ptp(root_prob)) > 1e-12 * float(np.max(root_prob))
        for t in range(self.num_stages):
            vals, prob = self._values(t), self._probs(t)
            csr = self._fwd(t)
            _, idx, val, _ = csr
            off = self._inner.global_index(t + 1, 0) if t + 1 < self.num_stages else 0
            for i in range(self._inner.K[t]):
                succ = {}
                if t + 1 < self.num_stages:
                    for e in range(*_span(csr, i)):
                        succ[str(off + int(idx[e]))] = float(val[e])
                node = {
                    "stage": t,
                    "state": {n: json_number(v) for n, v in zip(self._names, vals[i])},
                    "successors": succ,
                }
                if t == 0 and write_roots:
                    node["probability"] = float(prob[i])
                out[str(self._inner.global_index(t, i))] = node
        path = json_path(path, ".lattice.json")
        with open(path, "w") as f:
            json.dump(out, f)
        return path

    @staticmethod
    def from_json(path, *, num_stages=None):
        """Reads a lattice JSON file written by :meth:`to_json`.

        Parameters
        ----------
        path : str or os.PathLike
            File name; if it does not exist, ``.lattice.json`` is appended (unless the name ends in
            ``.json``).
        num_stages : int, optional
            Keep only the first `num_stages` stages (the nodes of later stages are dropped).

        Returns
        -------
        Lattice

        Raises
        ------
        ValueError
            If the file has no nodes, a stage without nodes or an arc that skips a stage.

        See Also
        --------
        to_json : with an example.
        load : the exact binary format.
        """
        path = os.fspath(path)
        if not os.path.exists(path):
            path = json_path(path, ".lattice.json")
        with open(path) as f:
            data = json.load(f)
        nodes = sorted(((int(k), v) for k, v in data.items()), key=lambda kv: kv[0])
        if num_stages is not None:
            nodes = [kv for kv in nodes if kv[1]["stage"] < num_stages]
        if not nodes:
            raise ValueError("lattice file %s has no nodes" % path)
        names = list(nodes[0][1]["state"].keys())
        T = max(v["stage"] for _, v in nodes) + 1
        local, values, roots = {}, [[] for _ in range(T)], []
        for g, v in nodes:
            t = v["stage"]
            local[g] = (t, len(values[t]))
            values[t].append([float(v["state"][n]) for n in names])
            if t == 0:
                roots.append(float(v.get("probability", 0.0)))
        if any(len(v) == 0 for v in values):
            raise ValueError("lattice file %s has a stage without nodes" % path)
        K = [len(v) for v in values]
        mats = [np.zeros((K[t], K[t + 1])) for t in range(T - 1)]
        for g, v in nodes:
            t, i = local[g]
            if t + 1 >= T:
                continue
            for s, p in v.get("successors", {}).items():
                ts, j = local[int(s)]
                if ts != t + 1:
                    raise ValueError("node %d has a successor %s outside the next stage" % (g, s))
                mats[t][i, j] += float(p)
        root = np.array(roots) if sum(roots) > 0 else None
        return Lattice.from_arrays(names, values=[np.array(v) for v in values], transitions=mats,
                                   root_probabilities=root)

    def save(self, path):
        """Writes the lattice to a binary file (format "FSDDPLT1") and returns the path: names,
        node counts, distance weights, node values, root probabilities and transition probabilities
        as raw arrays. Lattice.load reproduces the lattice bit for bit, which value-function files
        (DynamicOptimizer.save_value_function) require; JSON and CSV round trips can change the last
        bits of the probabilities. The GIL is released while the file is written. The file carries an
        XXH64 checksum of its content, so Lattice.load rejects any damaged or truncated file (and
        files of another format version). A stage whose transition rows are
        all equal (a stagewise independent process) stores its row once, in memory and in the file.

        The file is written to ``<path>.part`` first and renamed when complete.

        Parameters
        ----------
        path : str or os.PathLike
            File name (used as given; no extension is added).

        Returns
        -------
        str
            The path written.

        Raises
        ------
        RuntimeError
            If the file cannot be written.

        See Also
        --------
        load : the inverse.
        DynamicOptimizer.save_value_function : the value function that belongs to the lattice.

        Examples
        --------
        >>> import os, tempfile
        >>> from fast_sddp import Lattice
        >>> lattice = Lattice.from_arrays("demand", values=[[20.0], [15.0, 25.0]],
        ...                               transitions=[[[0.3, 0.7]]])
        >>> with tempfile.TemporaryDirectory() as d:
        ...     same = Lattice.load(lattice.save(os.path.join(d, "demand.lattice")))
        >>> same.get_nodes(0)[0].get_transition_probability(same.get_nodes(1)[1])
        0.7
        """
        path = os.fspath(path)
        self._inner.save(path)
        return path

    @staticmethod
    def load(path):
        """Reads a lattice written by Lattice.save. Raises RuntimeError for a file of another format
        version or a truncated or corrupt file. The GIL is released while the file is read.

        Parameters
        ----------
        path : str or os.PathLike
            File name.

        Returns
        -------
        Lattice
            The lattice, identical bit for bit to the saved one.

        Raises
        ------
        RuntimeError
            If the file is not a lattice file (for example a value-function file), has another
            format version, or is truncated or corrupt.

        See Also
        --------
        save : the inverse (with an example).
        """
        return Lattice(_fast_sddp.Lattice.load(os.fspath(path)))

    def to_csv(self, prefix):
        """Writes <prefix>_stages.csv, <prefix>_nodes.csv and <prefix>_transitions.csv.

        * ``_stages.csv``: columns ``Stage, StateVarName, Weight`` (distance weights);
        * ``_nodes.csv``: ``Stage, NodeId, UnconProb, <names>`` (``NodeId`` is the running index);
        * ``_transitions.csv``: ``FromNodeId, ToNodeId, Prob``.

        Parameters
        ----------
        prefix : str or os.PathLike
            Common prefix of the three file names.

        Returns
        -------
        str
            The prefix.

        See Also
        --------
        from_csv : the inverse.
        to_polars : the same tables in memory.

        Notes
        -----
        Numbers are written with Python's ``repr`` (shortest round-trip representation), so a
        CSV round trip keeps the node values; :meth:`from_csv` re-normalises the transition
        rows, which can change the last bits of the probabilities.
        """
        prefix = os.fspath(prefix)
        w = self._inner.distance_weights
        w = w if len(w) else np.ones(self.dim)
        with open(prefix + "_stages.csv", "w") as f:
            f.write("Stage,StateVarName,Weight\n")
            for t in range(self.num_stages):
                for n, wi in zip(self._names, w):
                    f.write("%d,%s,%r\n" % (t, n, float(wi)))
        with open(prefix + "_nodes.csv", "w") as f:
            f.write("Stage,NodeId,UnconProb," + ",".join(self._names) + "\n")
            for t in range(self.num_stages):
                vals, prob = self._values(t), self._probs(t)
                for i in range(self._inner.K[t]):
                    f.write("%d,%d,%r,%s\n" % (t, self._inner.global_index(t, i), float(prob[i]),
                                                ",".join(repr(float(x)) for x in vals[i])))
        with open(prefix + "_transitions.csv", "w") as f:
            f.write("FromNodeId,ToNodeId,Prob\n")
            for t in range(self.num_stages - 1):
                csr = self._fwd(t)
                _, idx, val, _ = csr
                off = self._inner.global_index(t + 1, 0)
                for i in range(self._inner.K[t]):
                    g = self._inner.global_index(t, i)
                    for e in range(*_span(csr, i)):
                        f.write("%d,%d,%r\n" % (g, off + int(idx[e]), float(val[e])))
        return prefix

    @staticmethod
    def from_csv(prefix):
        """Reads a lattice written by :meth:`to_csv`.

        Parameters
        ----------
        prefix : str or os.PathLike
            Common prefix of the three file names.

        Returns
        -------
        Lattice

        Raises
        ------
        ValueError
            If a transition does not connect consecutive stages.

        See Also
        --------
        to_csv : the file layout.

        Examples
        --------
        >>> import os, tempfile
        >>> from fast_sddp import Lattice
        >>> lattice = Lattice.from_arrays("demand", values=[[20.0], [15.0, 25.0]],
        ...                               transitions=[[[0.3, 0.7]]])
        >>> with tempfile.TemporaryDirectory() as d:
        ...     back = Lattice.from_csv(lattice.to_csv(os.path.join(d, "demand")))
        >>> back.nodes_per_stage, [n.unconditional_probability
        ...                        for n in back.get_nodes(1)]
        ([1, 2], [0.3, 0.7])
        """
        import pandas as pd
        prefix = os.fspath(prefix)
        stages = pd.read_csv(prefix + "_stages.csv")
        nodes = pd.read_csv(prefix + "_nodes.csv")
        trans = pd.read_csv(prefix + "_transitions.csv")
        names = [str(c) for c in nodes.columns[3:]]
        st0 = stages[stages["Stage"] == stages["Stage"].min()]
        weights = st0.set_index("StateVarName").loc[names, "Weight"].to_numpy(dtype=float) if len(st0) else None
        nodes = nodes.sort_values("NodeId")
        T = int(nodes["Stage"].max()) + 1
        local, values, roots = {}, [[] for _ in range(T)], []
        for row in nodes.itertuples(index=False):
            t, g = int(row[0]), int(row[1])
            local[g] = (t, len(values[t]))
            values[t].append([float(x) for x in row[3:]])
            if t == 0:
                roots.append(float(row[2]))
        K = [len(v) for v in values]
        mats = [np.zeros((K[t], K[t + 1])) for t in range(T - 1)]
        for row in trans.itertuples(index=False):
            (t, i), (ts, j) = local[int(row[0])], local[int(row[1])]
            if ts != t + 1:
                raise ValueError("transition %d -> %d does not connect consecutive stages" % (row[0], row[1]))
            mats[t][i, j] += float(row[2])
        root = np.array(roots) if sum(roots) > 0 else None
        if weights is not None and np.allclose(weights, 1.0):
            weights = None
        return Lattice.from_arrays(names, values=[np.array(v) for v in values], transitions=mats,
                                   root_probabilities=root, distance_weights=weights)

    def to_polars(self, table="nodes"):
        """The lattice as a ``polars.DataFrame`` (requires the optional package polars).

        Parameters
        ----------
        table : {"nodes", "transitions"}, default "nodes"
            ``"nodes"``: one row per node with ``stage``, ``node`` (index within the stage),
            ``index`` (running index, :attr:`Node.index`), ``probability`` (unconditional) and one
            column per state variable. ``"transitions"``: one row per arc with ``stage`` (of the
            origin), ``from_node``, ``to_node`` (indices within their stages), ``from_index``,
            ``to_index`` (running indices) and ``probability`` (conditional on the origin).

        Returns
        -------
        polars.DataFrame
            A new frame (the values are copied from the lattice): stage and node columns are
            Int32, running indices Int64, probabilities and state values Float64.

        Raises
        ------
        ImportError
            If polars is not installed.
        ValueError
            For another `table`.

        Examples
        --------
        >>> from fast_sddp import Lattice
        >>> lattice = Lattice.from_arrays(
        ...     "demand", values=[[20.0], [15.0, 25.0], [10.0, 20.0, 30.0]],
        ...     transitions=[[[0.5, 0.5]], [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]])
        >>> nodes = lattice.to_polars()
        >>> nodes.columns, nodes.height
        (['stage', 'node', 'index', 'probability', 'demand'], 6)
        >>> arcs = lattice.to_polars("transitions")
        >>> arcs.columns
        ['stage', 'from_node', 'to_node', 'from_index', 'to_index', 'probability']
        >>> arcs.filter(arcs["stage"] == 1)["probability"].to_list()
        [0.5, 0.5, 0.5, 0.5]
        """
        import polars as pl
        T = self.num_stages
        K = np.asarray(self._inner.K, dtype=np.int64)
        offset = np.concatenate(([0], np.cumsum(K)))
        if table == "nodes":
            stage = np.repeat(np.arange(T, dtype=np.int32), K)
            node = np.concatenate([np.arange(k, dtype=np.int32) for k in K])
            values = np.concatenate([self._values(t) for t in range(T)])
            prob = np.concatenate([self._probs(t) for t in range(T)])
            return pl.DataFrame([pl.Series("stage", stage), pl.Series("node", node),
                                 pl.Series("index", np.arange(len(node), dtype=np.int64)),
                                 pl.Series("probability", prob)]
                                + [pl.Series(n, np.ascontiguousarray(values[:, d])) for d, n in enumerate(self._names)])
        if table == "transitions":
            parts = []
            for t in range(T - 1):
                ptr, idx, val, shared = self._fwd(t)
                if shared >= 0:                                    # one row, the row of every node
                    origin = np.repeat(np.arange(K[t], dtype=np.int32), len(idx))
                    idx, val = np.tile(idx, K[t]), np.tile(val, K[t])
                else:
                    origin = np.repeat(np.arange(K[t], dtype=np.int32), np.diff(ptr))
                parts.append((np.full(len(idx), t, dtype=np.int32), origin, idx, val,
                              origin + offset[t], idx + offset[t + 1]))
            names = ("stage", "from_node", "to_node", "probability", "from_index", "to_index")
            if parts:
                cols = [np.concatenate(c) for c in zip(*parts)]
            else:                                                  # a single-stage lattice has no arcs
                cols = [np.zeros(0, dtype=np.int32)] * 3 + [np.zeros(0)] + [np.zeros(0, dtype=np.int64)] * 2
            df = pl.DataFrame([pl.Series(n, c) for n, c in zip(names, cols)])
            return df.select("stage", "from_node", "to_node", "from_index", "to_index", "probability")
        raise ValueError("table must be 'nodes' or 'transitions'")

    # ------------------------------------------------------------------ plotting
    def plot(self, name=0, *, ax=None, figsize=None, color=None, **kwargs):
        """Node values of one state variable (name or dimension) per stage; marker area ~ probability.

        Requires matplotlib.

        Parameters
        ----------
        name : str or int, default 0
            State variable name, or its position.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on (default: a new figure).
        figsize : tuple, optional
            Figure size of a new figure.
        color : str, optional
            A colour name of :func:`fast_sddp.plotting.get_color` or any matplotlib colour
            (default: the blue :data:`fast_sddp.plotting.BLUE`).
        **kwargs
            Further arguments of :meth:`matplotlib.axes.Axes.scatter`.

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on.

        Examples
        --------
        Not executed here (needs matplotlib)::

            ax = lattice.plot("demand", color="green")
            ax.figure.savefig("lattice.png")
        """
        import matplotlib.pyplot as plt
        from .plotting import BLUE, get_color, style_axes
        d = self._names.index(name) if isinstance(name, str) else int(name)
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        style_axes(ax)
        if not {"linewidths", "linewidth", "lw"} & set(kwargs):
            kwargs["linewidths"] = 0
        for t in range(self.num_stages):
            v, p = self._values(t)[:, d], self._probs(t)
            ax.scatter(np.full(len(v), t), v, s=10 + 200 * p, color=get_color(BLUE if color is None else color),
                       alpha=0.6, **kwargs)
        if not ax.get_xlabel():
            ax.set_xlabel("stage")
        if not ax.get_ylabel():
            ax.set_ylabel(self._names[d])
        return ax

    def __repr__(self):
        return "Lattice(stages=%d, nodes=%d, names=%s)" % (self.num_stages, self.num_nodes, self._names)
