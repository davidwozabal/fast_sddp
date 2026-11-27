"""Decision problems: stage-indexed variables, linear expressions with random coefficients and
constraints.

Modelling idioms:

* ``x = model.add_variable(t, "x", ub=5)``; ``0 <= x <= 5`` and ``x <= "D"`` set (random) bounds.
* Any other comparison (``I[t] == I[t-1] + b - s``) creates a constraint and registers it in the
  model as a side effect; ``model.add_constraint(c, name)`` only names it.
* Coefficients may be numbers, strings (random variables by name), ``rand("D")``,
  ``avg("D", stages_ahead=k)`` and expressions built from them (``rand.max``, ``exp``, ``**``,
  ...).
* ``model.obj = expr`` / ``model.obj += expr`` or ``obj=`` per variable; maximisation by default.

A ``RandomVariable`` is a symbolic expression tree over named state variables; it is compiled into
a core coefficient against a model when it is used in that model (names are interned per model).

Stages and state: every variable belongs to one stage ``t = 0 .. T-1``. A constraint belongs to
the latest stage of its variables; when it also contains variables of earlier stages, those
variables carry information from one stage to the next (they are the *resources* or *state
variables* of the decision problem, for example an inventory or a reservoir level), and the value
functions computed by the optimizer are functions of them.

Random data: a coefficient ``rand("D")`` takes, at stage ``t``, the stage-``t`` value of the state
variable ``D`` of the stochastic process (or lattice node) the problem is solved on.

Building large models: :meth:`~fast_sddp.DecisionProblem.add_variables` creates many variables of a
stage with one call into the compiled core, and :meth:`~fast_sddp.DecisionProblem.add_constraints`
adds the rows of a dense or scipy sparse matrix with one call; both avoid the per-term cost of
Python expression objects (a model with tens of thousands of rows is built in a fraction of a
second).

Examples
--------
A three-stage inventory problem: buy ``b``, sell ``s`` at most the random demand ``D``, carry the
inventory ``I`` to the next stage.

>>> from fast_sddp import DecisionProblem, rand
>>> model = DecisionProblem("inventory")                 # maximises by default
>>> I_prev = model.add_variable(0, "I", ub=100, obj=-0.9)
>>> for t in range(1, 3):
...     I = model.add_variable(t, "I", ub=100)
...     b = model.add_variable(t, "b", obj=-0.9)        # purchase cost
...     # sales up to the demand
...     s = model.add_variable(t, "s", obj=1.1, ub=rand("D"))
...     # a constraint (registered at once)
...     balance = I == I_prev + b - s
...     # named: its dual is reported
...     sold = model.add_constraint(s <= I_prev, "sold")
...     I_prev = I
>>> model.num_stages
3
"""
import functools
import json
import math
import os

import numpy as np

from . import _fast_sddp
from ._util import check_bool, check_int, format_number, is_numeric, json_number, json_path

__all__ = ["DecisionProblem", "DecisionVariable", "DecisionVector", "Expression", "RandomVariable", "rand",
           "ExpectedValue", "avg", "Constraint", "exp"]


# ======================================================================================= random

class _hybridmethod:
    """Callable on the class (``rand.max(a, b)``) and on an instance (``a.max(b)``).

    On the class the function receives all arguments as given; on an instance the instance is
    bound as the first argument.
    """

    def __init__(self, func):
        self.func = func
        functools.update_wrapper(self, func)

    def __get__(self, obj, cls):
        if obj is None:
            return self.func
        return functools.partial(self.func, obj)


class RandomVariable:
    """A random coefficient: an expression over named state variables, e.g. ``rand("D")``,
    ``2*rand("D") + 1``, ``rand.max(rand("X") * rand("Y"), 0)``. Evaluated at a state by
    ``get_value(state)``; a bare string in a model expression means ``rand(string)``.

    ``rand`` is an alias of this class. Random variables support ``+``, ``-``, ``*``, ``/`` with
    numbers, strings and other random variables, powers with a numeric exponent (``**``),
    :meth:`exp`, :meth:`max`, :meth:`min` and :meth:`ind`; constant subexpressions are folded.
    They may be used as objective coefficients, constraint coefficients, right-hand sides and
    variable bounds. A random variable is not bound to a model and can be created before any
    model exists.

    When the optimizer solves stage ``t`` at a state (a lattice node, a sampled value of a
    process or a given path), every ``rand(name)`` takes the stage-``t`` value of the state
    variable `name`, and the expression is evaluated with these values. The names must be state
    variable names of the lattice the problem is solved on; otherwise the optimizer raises an
    error at construction. Random variables are immutable; arithmetic returns new objects.

    Parameters
    ----------
    name : str or float, optional
        Name of a state variable of the process (``rand("D")``), or a number for a constant
        coefficient. ``None`` gives the constant 0.

    See Also
    --------
    ExpectedValue : conditional expectations (``avg``).
    exp : the exponential of a random variable.
    MarkovProcess.names : the state variable names a process provides.

    Notes
    -----
    Constant coefficients are passed to the compiled core as plain numbers; only expressions that
    depend on state variables are compiled into coefficient trees, which are evaluated once per
    stage solve (cheap compared with the LP).

    Examples
    --------
    >>> from fast_sddp import rand, exp
    >>> D = rand("D")
    >>> str(2 * D + 1)
    '(2.0*rand(D)+1.0)'
    >>> (D / rand("E")).get_value({"D": 3.0, "E": 2.0})
    1.5
    >>> rand.max(D - 10, 0).get_value({"D": 12.0})
    2.0
    >>> str(exp(D))
    'exp(rand(D))'
    """

    __array_ufunc__ = None
    __slots__ = ("_op", "_args", "_c", "_name", "_k")

    def __init__(self, name=None):
        if name is None:
            self._set("const", c=0.0)
        elif is_numeric(name):
            self._set("const", c=float(name))
        else:
            self._set("rand", name=str(name))

    def _set(self, op, args=(), c=None, name=None, k=None):
        self._op, self._args, self._c, self._name, self._k = op, tuple(args), c, name, k

    @classmethod
    def _node(cls, op, args=(), c=None, name=None, k=None):
        """A new expression node (bypasses __init__)."""
        r = object.__new__(RandomVariable)
        r._set(op, args, c, name, k)
        return r

    @classmethod
    def _const(cls, v):
        """A constant node; ``+ 0.0`` turns -0.0 into 0.0."""
        return cls._node("const", c=float(v) + 0.0)

    # ------------------------------------------------------------------ structure
    def is_constant(self):
        """Whether the expression depends on no state variable.

        Constant subexpressions are folded when they are built, so ``rand("D") * 0`` is constant.

        Returns
        -------
        bool

        Examples
        --------
        >>> from fast_sddp import rand
        >>> (rand("D") * 0 + 2).is_constant(), rand("D").is_constant()
        (True, False)
        """
        return self._op == "const"

    def constant_value(self):
        """The value of a constant expression.

        Returns
        -------
        float

        Raises
        ------
        ValueError
            If the expression is not constant.
        """
        if self._op != "const":
            raise ValueError("random variable %s is not constant" % self)
        return self._c

    def _is(self, v):
        """Whether the expression is the constant v."""
        return self._op == "const" and self._c == v

    @property
    def names(self):
        """Names of the state variables this random variable depends on (list of str, in order of
        first appearance; ``avg`` terms included)."""
        out = []
        self._collect(out)
        return out

    def _collect(self, out):
        """Appends the state variable names of the tree to out (first appearance order)."""
        if self._op in ("rand", "avg") and self._name not in out:
            out.append(self._name)
        for a in self._args:
            a._collect(out)

    # ------------------------------------------------------------------ algebra (constant folding)
    @staticmethod
    def _add(a, b):
        """a + b with constant folding; a constant summand is kept on the right."""
        if a._op == "const" and b._op == "const":
            return RandomVariable._const(a._c + b._c)
        if a._is(0.0):
            return b
        if b._is(0.0):
            return a
        if a._op == "const":
            a, b = b, a
        if b._op == "const" and a._op == "add" and a._args[1]._op == "const":
            return RandomVariable._add(a._args[0], RandomVariable._const(a._args[1]._c + b._c))
        return RandomVariable._node("add", (a, b))

    @staticmethod
    def _mul(a, b):
        """a * b with constant folding; a constant factor is kept on the left."""
        if a._op == "const" and b._op == "const":
            return RandomVariable._const(a._c * b._c)
        if a._is(0.0) or b._is(0.0):
            return RandomVariable._const(0.0)
        if a._is(1.0):
            return b
        if b._is(1.0):
            return a
        if b._op == "const":
            a, b = b, a
        if a._op == "const" and b._op == "mul" and b._args[0]._op == "const":
            return RandomVariable._mul(RandomVariable._const(a._c * b._args[0]._c), b._args[1])
        if a._op == "const" and b._op == "add":
            # distribute a constant factor over a sum so that negated right-hand sides stay flat
            return RandomVariable._add(RandomVariable._mul(a, b._args[0]), RandomVariable._mul(a, b._args[1]))
        return RandomVariable._node("mul", (a, b))

    def _pow(self, e):
        e = float(e)
        if e == 1.0:
            return self
        if self._op == "const":
            return RandomVariable._const(self._c ** e)
        return RandomVariable._node("pow", (self,), c=e)

    def _unary(self, op, f):
        if self._op == "const":
            return RandomVariable._const(f(self._c))
        return RandomVariable._node(op, (self,))

    @staticmethod
    def _binary(op, a, b, f):
        a, b = _as_rv(a), _as_rv(b)
        if a is None or b is None:
            raise TypeError("%s needs numbers, strings or random variables" % op)
        if a._op == "const" and b._op == "const":
            return RandomVariable._const(f(a._c, b._c))
        return RandomVariable._node(op, (a, b))

    def __add__(self, o):
        r = _as_rv(o)
        return NotImplemented if r is None else RandomVariable._add(self, r)

    def __radd__(self, o):
        r = _as_rv(o)
        return NotImplemented if r is None else RandomVariable._add(r, self)

    def __sub__(self, o):
        r = _as_rv(o)
        return NotImplemented if r is None else RandomVariable._add(self, -r)

    def __rsub__(self, o):
        r = _as_rv(o)
        return NotImplemented if r is None else RandomVariable._add(-self, r)

    def __mul__(self, o):
        r = _as_rv(o)
        return NotImplemented if r is None else RandomVariable._mul(self, r)

    def __rmul__(self, o):
        r = _as_rv(o)
        return NotImplemented if r is None else RandomVariable._mul(r, self)

    def __truediv__(self, o):
        r = _as_rv(o)
        if r is None:
            return NotImplemented
        if r._op == "const":
            if r._c == 0.0:
                raise ZeroDivisionError("division of a random variable by zero")
            return RandomVariable._mul(RandomVariable._const(1.0 / r._c), self)
        return RandomVariable._mul(self, r._pow(-1.0))

    def __rtruediv__(self, o):
        r = _as_rv(o)
        return NotImplemented if r is None else RandomVariable._mul(r, self._pow(-1.0))

    def __pow__(self, p):
        if not is_numeric(p):
            return NotImplemented
        return self._pow(p)

    def __neg__(self):
        return RandomVariable._mul(RandomVariable._const(-1.0), self)

    def __pos__(self):
        return self

    @_hybridmethod
    def exp(a):
        """exp(a); ``rand.exp(r)`` or ``r.exp()``.

        Parameters
        ----------
        a : RandomVariable, str or float
            The argument (the instance when called as ``r.exp()``).

        Returns
        -------
        RandomVariable
        """
        a = _as_rv(a)
        return a._unary("exp", math.exp)

    @_hybridmethod
    def max(a, b):
        """Componentwise maximum; ``rand.max(a, b)`` or ``a.max(b)``.

        Parameters
        ----------
        a, b : RandomVariable, str or float
            The operands.

        Returns
        -------
        RandomVariable

        Raises
        ------
        TypeError
            If an operand is not a number, a string or a random variable.
        """
        return RandomVariable._binary("max", a, b, max)

    @_hybridmethod
    def min(a, b):
        """Minimum; ``rand.min(a, b)`` or ``a.min(b)``.

        Parameters
        ----------
        a, b : RandomVariable, str or float
            The operands.

        Returns
        -------
        RandomVariable

        Raises
        ------
        TypeError
            If an operand is not a number, a string or a random variable.
        """
        return RandomVariable._binary("min", a, b, min)

    @_hybridmethod
    def ind(a, *, threshold=0.0):
        """Indicator 1 if a >= threshold else 0 (the threshold may be random).

        ``rand.ind(a, threshold=h)`` or ``a.ind(threshold=h)``.

        Parameters
        ----------
        a : RandomVariable, str or float
            The argument (the instance when called as ``r.ind(threshold=h)``).
        threshold : RandomVariable, str or float, default 0.0
            The threshold; a random threshold ``h`` is handled as ``ind(a - h >= 0)``.

        Returns
        -------
        RandomVariable

        Examples
        --------
        >>> from fast_sddp import rand
        >>> rand("price").ind(threshold=30).get_value({"price": 35.0})
        1.0
        """
        a, b = _as_rv(a), _as_rv(threshold)
        if b._op != "const":
            a, b = a - b, RandomVariable._const(0.0)
        if a._op == "const":
            return RandomVariable._const(1.0 if a._c >= b._c else 0.0)
        return RandomVariable._node("ind", (a,), c=b._c)

    # ------------------------------------------------------------------ evaluation
    def get_value(self, state=None):
        """Realisation at a state (State, Node, dict name -> value); without a state every state
        variable counts as 0.

        Evaluates the expression in Python, for checks and reporting; the optimizer evaluates the
        compiled coefficient in the core with the same result.

        Parameters
        ----------
        state : State, Node or dict, optional
            The state. ``avg()`` terms need a lattice :class:`~fast_sddp.Node` (or another object
            providing expected values).

        Returns
        -------
        float

        Raises
        ------
        KeyError
            If the state lacks a variable the expression uses.
        ValueError
            If the expression contains ``avg()`` and the state provides no expectations.

        Examples
        --------
        >>> from fast_sddp import Lattice, avg, rand
        >>> rand.max(rand("price") - 30.0, 0.0).get_value({"price": 42.0})
        12.0
        >>> lattice = Lattice.from_arrays("price", values=[[40.0], [30.0, 50.0]],
        ...                               transitions=[[[0.25, 0.75]]])
        >>> avg("price").get_value(lattice.root_nodes[0])     # 0.25 * 30 + 0.75 * 50
        45.0
        """
        return _eval(self, state)

    def _core_value(self, model):
        """The coefficient as the core takes it: a float for a constant (no core object is
        created), otherwise the compiled core coefficient."""
        return self._c if self._op == "const" else self._compile(model)

    def _compile(self, model):
        """Core coefficient for a core Model (state names interned in that model)."""
        op = self._op
        C = _fast_sddp.Coef
        if op == "const":
            return C.constant(self._c)
        if op == "rand":
            return C.var(model.state_id(self._name))
        if op == "avg":
            return C.avg(model.state_id(self._name), self._k)
        a = [x._compile(model) for x in self._args]
        if op == "add":
            return a[0].add(a[1])
        if op == "mul":
            return a[0].mul(a[1])
        if op == "pow":
            return a[0].pow(self._c)
        if op == "exp":
            return a[0].exp()
        if op == "max":
            return a[0].max(a[1])
        if op == "min":
            return a[0].min(a[1])
        if op == "ind":
            return a[0].ind(self._c)
        raise ValueError("unknown operation %s" % op)

    # ------------------------------------------------------------------ JSON data
    def _to_data(self):
        """JSON-compatible form (the coefficients of DecisionProblem.to_dict): a number for a
        constant (infinities as the strings "inf" / "-inf"), otherwise a dict {"op": ..., ...}.
        Operations: "rand" (name), "avg" (name, k), "add", "mul", "max", "min" (args), "pow",
        "ind" (args and the constant c), "exp" (args)."""
        op = self._op
        if op == "const":
            return json_number(self._c)
        if op == "rand":
            return {"op": "rand", "name": self._name}
        if op == "avg":
            return {"op": "avg", "name": self._name, "k": self._k}
        d = {"op": op, "args": [a._to_data() for a in self._args]}
        if op in ("pow", "ind"):
            d["c"] = json_number(self._c)
        return d

    @staticmethod
    def _from_data(d):
        """Inverse of _to_data."""
        if isinstance(d, (int, float, str)):
            return RandomVariable._const(float(d))
        op = d["op"]
        if op == "rand":
            return RandomVariable(d["name"])
        if op == "avg":
            return ExpectedValue(d["name"], stages_ahead=d["k"])
        args = tuple(RandomVariable._from_data(a) for a in d["args"])
        return RandomVariable._node(op, args, c=None if "c" not in d else float(d["c"]))

    # ------------------------------------------------------------------ printing
    def __str__(self):
        op = self._op
        if op == "const":
            return format_number(self._c)
        if op == "rand":
            return "rand(%s)" % self._name
        if op == "avg":
            return "avg(%s,+%d)" % (self._name, self._k)
        if op == "add":
            a, b = self._args
            if b._op == "const" and b._c < 0:
                return "(%s-%s)" % (a, format_number(-b._c))
            if b._op == "mul" and b._args[0]._op == "const" and b._args[0]._c < 0:
                c = -b._args[0]._c
                rest = str(b._args[1]) if c == 1.0 else "%s*%s" % (format_number(c), b._args[1])
                return "(%s-%s)" % (a, rest)
            return "(%s+%s)" % (a, b)
        if op == "mul":
            a, b = self._args
            if a._op == "const":
                if a._c == -1.0:
                    return "-%s" % b
                if a._c < 0:
                    return "(%s*%s)" % (a, b)
            return "%s*%s" % (a, b)
        if op == "pow":
            return "%s^%s" % (self._args[0], format_number(self._c))
        if op == "exp":
            return "exp(%s)" % self._args[0]
        if op in ("max", "min"):
            return "%s(%s,%s)" % (op, self._args[0], self._args[1])
        if op == "ind":
            return "ind(%s>=%s)" % (self._args[0], format_number(self._c))
        return "?"

    def __repr__(self):
        return "RandomVariable(%s)" % self


rand = RandomVariable


class ExpectedValue(RandomVariable):
    """``avg(name, stages_ahead=k)``: conditional expectation of the state variable `name` k stages
    ahead of the current stage (k >= 1), taken from the lattice (or the process off the lattice);
    printed ``avg(name,+k)``.

    ``avg`` is an alias of this class. A typical use is a forward price: the expected spot price
    ``k`` stages ahead given the current lattice node.

    An :class:`ExpectedValue` is a :class:`RandomVariable` and combines with numbers, strings and
    other random variables in the same way (``2 * avg("price") - rand("price")``).

    Parameters
    ----------
    name : str
        State variable name.
    stages_ahead : int, default 1
        Number of stages ``k >= 1`` ahead of the stage the coefficient is evaluated at.

    Raises
    ------
    ValueError
        If ``stages_ahead < 1``.
    TypeError
        If `stages_ahead` is not an integer.

    See Also
    --------
    RandomVariable, Node.expected_state, MarkovProcess.expected_next

    Notes
    -----
    At a state that equals the values of a lattice node (training on the lattice,
    :meth:`Policy.simulate` without a process, :meth:`Policy.get_solution` at a
    :class:`~fast_sddp.Node`) the expectation is taken from the lattice's transition
    probabilities, for any ``k``. At any other state (forward passes on the process, simulations
    of a process or of given paths, :meth:`Policy.get_solution` at arbitrary values) only
    ``k = 1`` is available and it comes from the process attached to the
    :class:`~fast_sddp.DynamicOptimizer` (:meth:`MarkovProcess.expected_next`), the process it was
    given; an optimizer given only a :class:`~fast_sddp.Lattice` has no process, and the solve
    raises :class:`RuntimeError`.

    Examples
    --------
    >>> from fast_sddp import avg
    >>> str(avg("price", stages_ahead=2))
    'avg(price,+2)'
    """

    __slots__ = ()

    def __init__(self, name, *, stages_ahead=1):
        k = check_int(stages_ahead, "stages_ahead", 1)
        self._set("avg", name=str(name), k=k)


avg = ExpectedValue

_ZERO = RandomVariable._const(0.0)
_ONE = RandomVariable._const(1.0)


def _as_rv(o):
    """RandomVariable for numbers, strings and random variables; None otherwise."""
    if isinstance(o, RandomVariable):
        return o
    if is_numeric(o):
        return RandomVariable._const(o)
    if isinstance(o, str):
        return RandomVariable(o)
    return None


def _eval(rv, state):
    """Value of the expression tree rv at state (see RandomVariable.get_value)."""
    op = rv._op
    if op == "const":
        return rv._c
    if op == "rand":
        if state is None:
            return 0.0
        return float(state[rv._name])
    if op == "avg":
        if state is None:
            return 0.0
        if hasattr(state, "expected_state"):
            return float(state.expected_state(stages_ahead=rv._k)[rv._name])
        if hasattr(state, "_expected"):
            return float(state._expected(rv._name, rv._k))
        raise ValueError("avg(%s,+%d) needs a lattice node or a process state" % (rv._name, rv._k))
    a = [_eval(x, state) for x in rv._args]
    if op == "add":
        return a[0] + a[1]
    if op == "mul":
        return a[0] * a[1]
    if op == "pow":
        return a[0] ** rv._c
    if op == "exp":
        return math.exp(a[0])
    if op == "max":
        return max(a)
    if op == "min":
        return min(a)
    if op == "ind":
        return 1.0 if a[0] >= rv._c else 0.0
    raise ValueError("unknown operation %s" % op)


def exp(r):
    """exp of a random variable (or of a number).

    Parameters
    ----------
    r : RandomVariable, str or float
        The argument; a string is a state variable name.

    Returns
    -------
    RandomVariable or float
        ``math.exp(r)`` for a number, otherwise a random variable.

    Raises
    ------
    TypeError
        For any other argument.

    See Also
    --------
    RandomVariable.exp : the same as a method (``rand("x").exp()``).

    Examples
    --------
    A price that is lognormal in a state variable ``log_price``:

    >>> from fast_sddp import exp, rand
    >>> exp(rand("log_price")).get_value({"log_price": 0.0})
    1.0
    """
    if is_numeric(r):
        return math.exp(r)
    rv = _as_rv(r)
    if rv is None:
        raise TypeError("exp() needs a number or a random variable, got %r" % (r,))
    return rv.exp()


# ======================================================================================= expressions

def _is_bound_value(o):
    """Whether a comparison of a variable with o sets a bound (number, string, random variable)."""
    return isinstance(o, (RandomVariable, str)) or is_numeric(o)


class Expression:
    """Linear form sum_i c_i x_i + c_0 whose coefficients are random variables. Like terms are
    merged. Comparisons (<=, >=, ==) create constraints and register them in the model.

    Expressions arise from arithmetic with decision variables (``2 * x + y - 3``); they can be
    added, subtracted, multiplied and divided by numbers, strings (random coefficients by name)
    and random variables. Products of two expressions with variables are not linear and raise
    :class:`TypeError`.

    Expressions are usually not created directly. Building a constraint from expressions costs
    one Python object per term; for large models prefer
    :meth:`DecisionProblem.add_constraints`. ``sum(...)`` works with expressions; start
    it from ``Expression()`` (or ``0``) to accumulate in a loop.

    Parameters
    ----------
    terms : dict, optional
        Mapping :class:`DecisionVariable` -> :class:`RandomVariable` coefficient.
    constant : RandomVariable, str or float, optional
        Constant term (default 0).

    Raises
    ------
    TypeError
        On products or quotients of two expressions with variables (not linear).
    ValueError
        When a comparison mixes variables of different problems or has no variable left.

    See Also
    --------
    Constraint : the result of a comparison.
    DecisionProblem.obj : the objective as an expression.

    Examples
    --------
    >>> from fast_sddp import DecisionProblem, Expression, rand
    >>> m = DecisionProblem()
    >>> x = m.add_variable(0, "x")
    >>> str(2 * rand("D") * x - 3)
    '-3.0 + 2.0*rand(D) x(t=0)'
    >>> c = 2 * x + 1 <= 5            # registers the constraint 2 x <= 4
    >>> str(c)
    '2.0 x(t=0) <= 4.0'
    >>> total = Expression()                 # no terms, the neutral element of +=
    >>> for k in range(3):
    ...     total += (k + 1) * x
    >>> str(total)
    '6.0 x(t=0)'
    """

    __array_ufunc__ = None

    def __init__(self, terms=None, constant=None):
        self._terms = dict(terms) if terms else {}
        self._const = _ZERO if constant is None else _as_rv(constant)

    @property
    def terms(self):
        """Ordered mapping DecisionVariable -> coefficient (RandomVariable); a new ``dict`` (like terms
        merged, zero coefficients removed)."""
        return dict(self._terms)

    @property
    def constant(self):
        """The constant term, a :class:`RandomVariable`."""
        return self._const

    def _model(self):
        """The DecisionProblem of the first term's variable (None without terms)."""
        for v in self._terms:
            return v._model
        return None

    # ------------------------------------------------------------------ algebra
    def _merged(self, other, sign=1.0):
        """self + sign * other; terms whose coefficient becomes 0 are removed."""
        terms = dict(self._terms)
        for v, c in other._terms.items():
            c = c if sign == 1.0 else -c
            if v in terms:
                s = RandomVariable._add(terms[v], c)
                if s._is(0.0):
                    del terms[v]
                else:
                    terms[v] = s
            else:
                terms[v] = c
        oc = other._const if sign == 1.0 else -other._const
        return Expression(terms, RandomVariable._add(self._const, oc))

    def _scaled(self, c, left=True):
        """Every coefficient multiplied by the random variable c (from the left or the right)."""
        if c._is(0.0):
            return Expression()
        f = (lambda x: RandomVariable._mul(c, x)) if left else (lambda x: RandomVariable._mul(x, c))
        terms = {v: f(x) for v, x in self._terms.items()}
        return Expression(terms, f(self._const))

    def __add__(self, o):
        e = _as_expr(o)
        return NotImplemented if e is None else self._merged(e)

    def __radd__(self, o):
        e = _as_expr(o)
        return NotImplemented if e is None else e._merged(self)

    def __sub__(self, o):
        e = _as_expr(o)
        return NotImplemented if e is None else self._merged(e, -1.0)

    def __rsub__(self, o):
        e = _as_expr(o)
        return NotImplemented if e is None else e._merged(self, -1.0)

    __iadd__ = __add__
    __isub__ = __sub__

    def _factor(self, o):
        """o as a scalar factor: a random variable, or the constant of a term-free expression."""
        c = _as_rv(o)
        if c is None and isinstance(o, Expression) and not o._terms:
            c = o._const
        return c

    def __mul__(self, o):
        c = self._factor(o)
        if c is None:
            other = _as_expr(o)
            if other is not None and not self._terms:
                return other._scaled(self._const, left=False)
            if other is not None:
                raise TypeError("Expressions are linear: they cannot be multiplied by decision variables")
            return NotImplemented
        return self._scaled(c, left=False)

    def __rmul__(self, o):
        c = self._factor(o)
        return NotImplemented if c is None else self._scaled(c, left=True)

    def __truediv__(self, o):
        c = self._factor(o)
        if c is None:
            if isinstance(o, (Expression, DecisionVariable)):
                raise TypeError("Expressions cannot be divided by anything but a number or a random variable")
            return NotImplemented
        if c._op == "const":
            if c._c == 0.0:
                raise ZeroDivisionError("division of an expression by zero")
            return self._scaled(RandomVariable._const(1.0 / c._c))
        return self._scaled(c._pow(-1.0), left=False)

    def __neg__(self):
        return self._scaled(RandomVariable._const(-1.0))

    def __pos__(self):
        return self

    # ------------------------------------------------------------------ constraints
    def __le__(self, o):
        return Constraint._create(self, o, "<=")

    def __ge__(self, o):
        return Constraint._create(self, o, ">=")

    def __eq__(self, o):
        return Constraint._create(self, o, "==")

    __hash__ = object.__hash__

    # ------------------------------------------------------------------ printing
    def _terms_string(self, parts=None):
        """The terms as text: '2.0 x(t=0) - y(t=1) + 2.0*rand(D) z(t=1)'."""
        parts = [] if parts is None else parts
        for v, c in self._terms.items():
            name = str(v)
            if c._op == "const":
                x = c._c
                if x == 1.0:
                    parts.append(("+", name))
                elif x == -1.0:
                    parts.append(("-", name))
                elif x < 0:
                    parts.append(("-", "%s %s" % (format_number(-x), name)))
                else:
                    parts.append(("+", "%s %s" % (format_number(x), name)))
            else:
                parts.append(("+", "%s %s" % (c, name)))
        out = ""
        for k, (sign, text) in enumerate(parts):
            if k == 0:
                out = text if sign == "+" else "- " + text
            else:
                out += (" + " if sign == "+" else " - ") + text
        return out

    def __str__(self):
        if self._const._is(0.0):
            s = self._terms_string()
            return s if s else "0.0"
        c = str(self._const)
        s = self._terms_string()
        if not s:
            return c
        first_sign = s.startswith("- ")
        return c + (" - " + s[2:] if first_sign else " + " + s)

    def __repr__(self):
        return "Expression(%s)" % self


def _as_expr(o):
    """Expression for expressions, variables, numbers, strings and random variables; None otherwise."""
    if isinstance(o, Expression):
        return o
    if isinstance(o, DecisionVariable):
        return Expression({o: _ONE})
    r = _as_rv(o)
    if r is not None:
        return Expression(None, r)
    return None


# ======================================================================================= variables

class DecisionVariable:
    """A decision variable of one stage. Created by ``DecisionProblem.add_variable``.

    Arithmetic with a variable gives an :class:`Expression`. Comparing a variable with a number, a
    string or a :class:`RandomVariable` sets a bound and returns the variable itself:
    ``x <= 5`` sets the upper bound, ``x >= "D"`` the lower bound ``rand("D")``, ``x == 3`` both,
    and ``0 <= x <= 5`` works as a chain. Any other comparison (with a variable or an expression)
    creates a :class:`Constraint` and registers it in the model.

    Variables are hashable by identity; two variables are never equal in the Python sense because
    ``==`` builds a bound or a constraint.

    A variable that appears in a constraint of a later stage is a *resource* (state variable of the
    decision problem): its value is carried into the later stage, and the optimizer's value
    functions are functions of the resources. The attributes :attr:`lb`, :attr:`ub` and
    :attr:`obj` may be random (:class:`RandomVariable`); they are evaluated at the stage's state
    when the stage is solved. Setting an attribute is one call into the compiled core.

    Parameters
    ----------
    model : DecisionProblem
        The owning problem.
    vid : int
        Index of the variable in the problem.

    See Also
    --------
    DecisionProblem.add_variable, DecisionProblem.add_variables, Expression

    Examples
    --------
    >>> from fast_sddp import DecisionProblem, rand
    >>> m = DecisionProblem()
    >>> x = m.add_variable(1, "release")
    >>> 0 <= x <= rand("inflow")             # bounds, chained; returns the variable
    DecisionVariable(release(t=1))
    >>> str(x.ub), x.stage, x.name
    ('rand(inflow)', 1, 'release')
    >>> x.obj = 2.5                          # reward per unit (maximisation)
    """

    __array_ufunc__ = None

    def __init__(self, model, vid):
        self._model = model
        self._id = vid
        self._lb = _ZERO
        self._ub = RandomVariable._const(math.inf)
        self._obj = _ZERO

    def _core(self):
        """The core variable record."""
        return self._model._inner.var(self._id)

    @property
    def name(self):
        """Name of the variable (``x_<k>`` for unnamed variables, ``k`` the creation index), a ``str``;
        read-only."""
        return self._core().name

    @property
    def stage(self):
        """Stage of the variable, an ``int`` (``>= 0``); read-only."""
        return self._core().stage

    @staticmethod
    def _coef(value, what):
        """value as a RandomVariable; TypeError for anything else."""
        r = _as_rv(value)
        if r is None:
            raise TypeError("%s must be a number, a string or a RandomVariable, got %r" % (what, value))
        return r

    def _set_attr(self, attr, rv):
        """Sets the attribute attr ("lb", "ub" or "obj") to the RandomVariable rv here and in the core
        (one call)."""
        setattr(self, "_" + attr, rv)
        inner = self._model._inner
        inner.set_var_attr([self._id], attr, [rv._core_value(inner)])

    @property
    def lb(self):
        """Lower bound, a :class:`RandomVariable` (default 0). Assign a number, a string or a
        random variable; ``-math.inf`` removes the bound.

        ``x >= value`` sets the same attribute. Assigning anything else raises
        :class:`TypeError`.
        """
        return self._lb

    @lb.setter
    def lb(self, value):
        self._set_attr("lb", self._coef(value, "lb"))

    @property
    def ub(self):
        """Upper bound, a :class:`RandomVariable` (default ``inf``). Assign a number, a string or a
        random variable.

        ``x <= value`` sets the same attribute. A bound on a resource that is never reached keeps
        the stage LPs bounded in the first iterations, which helps the training.
        """
        return self._ub

    @ub.setter
    def ub(self, value):
        self._set_attr("ub", self._coef(value, "ub"))

    @property
    def obj(self):
        """Objective coefficient, a :class:`RandomVariable` (default 0).

        The coefficient counts towards the stage objective of the variable's stage; it is a reward
        for a maximisation problem and a cost for a minimisation problem.
        """
        return self._obj

    @obj.setter
    def obj(self, value):
        self._set_attr("obj", self._coef(value, "obj"))

    @property
    def report(self):
        """Whether solutions and simulations report the variable's value (``bool``).

        Default: ``True`` for named variables, ``False`` for unnamed ones.
        """
        return self._core().report

    @report.setter
    def report(self, value):
        self._model._inner.var(self._id).report = check_bool(value, "report")

    # ------------------------------------------------------------------ algebra -> Expression
    def _expr(self):
        """The variable as an expression with coefficient 1."""
        return Expression({self: _ONE})

    def __add__(self, o):
        return self._expr().__add__(o)

    def __radd__(self, o):
        return self._expr().__radd__(o)

    def __sub__(self, o):
        return self._expr().__sub__(o)

    def __rsub__(self, o):
        return self._expr().__rsub__(o)

    def __mul__(self, o):
        return self._expr().__mul__(o)

    def __rmul__(self, o):
        return self._expr().__rmul__(o)

    def __truediv__(self, o):
        return self._expr().__truediv__(o)

    def __neg__(self):
        return -self._expr()

    def __pos__(self):
        return self._expr()

    # ------------------------------------------------------------------ bounds or constraints
    def __le__(self, o):
        if _is_bound_value(o):
            self.ub = o
            return self
        return self._expr().__le__(o)

    def __ge__(self, o):
        if _is_bound_value(o):
            self.lb = o
            return self
        return self._expr().__ge__(o)

    def __eq__(self, o):
        if _is_bound_value(o):
            self.lb = o
            self.ub = o
            return self
        return self._expr().__eq__(o)

    __hash__ = object.__hash__

    def __str__(self):
        return "%s(t=%d)" % (self.name, self.stage)

    def __repr__(self):
        return "DecisionVariable(%s)" % self


class DecisionVector:
    """Variables of one stage created together by :meth:`DecisionProblem.add_variables`.

    The properties :attr:`lb`, :attr:`ub` and :attr:`obj` return the attribute of every element
    (a list); assigning a scalar, string or random variable sets it for every element, and a
    sequence sets it element-wise (``vec.ub = [10, 20, 30]``).

    A vector supports ``len``, indexing (a slice gives a vector), iteration, :meth:`sum` and the
    product with a sequence of coefficients (``vec * [1, 2, 3]`` is the expression
    ``x_0 + 2 x_1 + 3 x_2``). Comparisons with a value or a sequence set bounds element-wise and
    return the vector.

    Setting an attribute of all elements is one call into the compiled core. A vector is the
    natural column argument of :meth:`DecisionProblem.add_constraints`.

    Parameters
    ----------
    variables : sequence of DecisionVariable
        The elements.
    stage : int
        Their stage.
    name : str, optional
        Common name prefix (the `prefix` of :meth:`DecisionProblem.add_variables`).

    Raises
    ------
    ValueError
        When a sequence assigned to an attribute has the wrong length.
    TypeError
        When an assigned value is not a number, string or random variable.

    Examples
    --------
    >>> from fast_sddp import DecisionProblem
    >>> m = DecisionProblem()
    >>> gen = m.add_variables(0, prefix="gen", size=3, ub=[10, 20, 30],
    ...                       obj=[-1.0, -2.0, -3.0])
    >>> [v.name for v in gen]
    ['gen_0', 'gen_1', 'gen_2']
    >>> demand = gen.sum() == 25           # a constraint over the vector
    >>> [str(b) for b in gen.ub]
    ['10.0', '20.0', '30.0']
    >>> gen.lb = [1.0, 2.0, 3.0]           # element-wise
    >>> cost = gen * [1.0, 2.0, 3.0]        # weighted sum, an Expression
    >>> gen[1:].size, gen <= 15             # a slice; bounds for all elements
    (2, DecisionVector([gen_0(t=0), gen_1(t=0), gen_2(t=0)]))

    See Also
    --------
    DecisionProblem.add_variables, DecisionProblem.add_constraints
    """

    __array_ufunc__ = None

    def __init__(self, variables, stage, name=None):
        self._vars = list(variables)
        self._stage = stage
        self._name = name

    @property
    def stage(self):
        """Stage of the elements, an ``int``."""
        return self._stage

    @property
    def name(self):
        """Common name prefix (the `prefix` of :meth:`DecisionProblem.add_variables`; ``None``
        when the variables were given names or are unnamed)."""
        return self._name

    @property
    def size(self):
        """Number of elements, an ``int``."""
        return len(self._vars)

    def __len__(self):
        return len(self._vars)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return DecisionVector(self._vars[i], self._stage, self._name)
        return self._vars[i]

    def __iter__(self):
        return iter(self._vars)

    def _values(self, value):
        """value broadcast to one entry per element (a bound value) or checked for length."""
        if _is_bound_value(value):
            return [value] * len(self._vars)
        values = list(value)
        if len(values) != len(self._vars):
            raise ValueError("expected %d values, got %d" % (len(self._vars), len(values)))
        return values

    def _set_all(self, attr, value):
        """Sets attr ("lb", "ub" or "obj") of every element (value broadcast or one per element)
        with a single core call; returns the vector."""
        return self._set_coefs(attr, [DecisionVariable._coef(x, attr) for x in self._values(value)])

    def _set_coefs(self, attr, rvs):
        """Sets attr of every element to the random variables rvs (one per element); returns the
        vector."""
        if not self._vars:
            return self
        inner = self._vars[0]._model._inner
        inner.set_var_attr([v._id for v in self._vars], attr, [rv._core_value(inner) for rv in rvs])
        for v, rv in zip(self._vars, rvs):
            setattr(v, "_" + attr, rv)
        return self

    @property
    def lb(self):
        """Lower bounds of the elements (a new list of :class:`RandomVariable`); assign a value for
        every element or a sequence with one value per element."""
        return [v._lb for v in self._vars]

    @lb.setter
    def lb(self, value):
        self._set_all("lb", value)

    @property
    def ub(self):
        """Upper bounds of the elements (a new list of :class:`RandomVariable`); assignable as
        :attr:`lb`."""
        return [v._ub for v in self._vars]

    @ub.setter
    def ub(self, value):
        self._set_all("ub", value)

    @property
    def obj(self):
        """Objective coefficients of the elements (a new list of :class:`RandomVariable`);
        assignable as :attr:`lb`.

        Coefficients are rewards per unit for a maximisation problem and costs per unit for a
        minimisation problem.
        """
        return [v._obj for v in self._vars]

    @obj.setter
    def obj(self, value):
        self._set_all("obj", value)

    def sum(self):
        """Sum of the elements.

        Returns
        -------
        Expression
            ``x_0 + x_1 + ...`` (the empty expression for an empty vector).
        """
        return sum(self._vars, Expression())

    def __mul__(self, o):
        return sum((c * v for v, c in zip(self._vars, self._values(o))), Expression())

    __rmul__ = __mul__

    def __le__(self, o):
        return self._set_all("ub", o)

    def __ge__(self, o):
        return self._set_all("lb", o)

    def __eq__(self, o):
        self._set_all("lb", o)
        return self._set_all("ub", o)

    __hash__ = object.__hash__

    def __str__(self):
        return "[%s]" % ", ".join(str(v) for v in self._vars)

    def __repr__(self):
        return "DecisionVector(%s)" % self


# ======================================================================================= constraints

# Accepted spellings of a sense (upper-cased for the lookup) -> the sense; the LP text writes "=".
# Format version of the problem JSON (DecisionProblem.to_dict); data of another version are rejected.
_PROBLEM_FORMAT = "2.0"
_SENSES = {"==": "==", "=": "==", "EQ": "==", "<=": "<=", "LEQ": "<=", ">=": ">=", "GEQ": ">="}
_LP_SENSE = {"==": "=", "<=": "<=", ">=": ">="}


def _sense(value):
    """A sense in any accepted spelling as "==", "<=" or ">="; ValueError otherwise."""
    sense = _SENSES.get(str(value).upper())
    if sense is None:
        raise ValueError("unknown sense %r (<=, >=, ==, or LEQ, GEQ, EQ)" % (value,))
    return sense


class Constraint:
    """A registered row ``sum_i c_i x_i (= | <= | >=) rhs``. Created by comparisons.

    Comparing expressions (``a <= b``, ``a >= b``, ``a == b``) moves all variable terms to the left
    and all constant terms to the right and adds the row to the problem at once; keeping the
    returned object is optional. The row belongs to the latest stage of its variables.

    Variables of earlier stages in the row are resources: their values are fixed when the row's
    stage is solved (they come from the previous stage's solution). A named row (``name``, or
    :meth:`DecisionProblem.add_constraint` with a name) reports its dual value in
    :class:`~fast_sddp.Solution` and :class:`~fast_sddp.Simulation`; the dual is the derivative of
    the stage objective (user sense) with respect to the right-hand side as printed by
    ``str(constraint)``. Rows added by :meth:`DecisionProblem.add_constraints` read their
    terms back from the core on first access of :attr:`terms`.

    Parameters
    ----------
    model : DecisionProblem
        The owning problem.
    rid : int
        Row index in the problem.
    terms : dict
        Mapping :class:`DecisionVariable` -> :class:`RandomVariable` coefficient.
    rhs : RandomVariable
        Right-hand side.

    See Also
    --------
    DecisionProblem.add_constraint, DecisionProblem.add_constraints
    Solution.duals : the dual values of named rows.

    Examples
    --------
    >>> from fast_sddp import DecisionProblem, rand
    >>> m = DecisionProblem()
    >>> x0, x1 = m.add_variable(0, "x"), m.add_variable(1, "x")
    >>> flow = x1 - 0.9 * x0 <= rand("inflow")
    >>> str(flow), flow.stage, flow.sense
    ('x(t=1) - 0.9 x(t=0) <= rand(inflow)', 1, '<=')
    >>> flow.name = "storage"                  # report its dual
    >>> flow.report
    True
    """

    def __init__(self, model, rid, terms, rhs):
        self._model = model
        self._id = rid
        self._term_dict = terms     # dict DecisionVariable -> RandomVariable; None: built on first use
        self._rhs = rhs
        self._named = False

    @property
    def _terms(self):
        """Mapping DecisionVariable -> RandomVariable. Rows added in bulk
        (:meth:`DecisionProblem.add_constraints`) build it from the core row on first use."""
        if self._term_dict is None:
            ids, vals = self._model._inner.row_constant_terms(self._id)
            variables = self._model._vars
            self._term_dict = {variables[i]: RandomVariable._const(x) for i, x in zip(ids, vals)}
        return self._term_dict

    @staticmethod
    def _create(lhs, rhs, sense):
        """Registers lhs - rhs (sense) 0 as a row of the variables' problem; returns the Constraint."""
        r = _as_expr(rhs)
        if r is None:
            return NotImplemented
        e = lhs._merged(r, -1.0)
        if not e._terms:
            raise ValueError("a constraint needs at least one decision variable with a non-zero coefficient")
        model = e._model()
        for v in e._terms:
            if v._model is not model:
                raise ValueError("a constraint cannot mix variables of different decision problems")
        return model._register(e._terms, -e._const, sense)

    def _core(self):
        """The core row record."""
        return self._model._inner.row(self._id)

    @property
    def stage(self):
        """Stage of the row (the latest stage of its variables), an ``int``."""
        return self._core().stage

    @property
    def sense(self):
        """Sense of the row, ``"<="``, ``">="`` or ``"=="``.

        Assignable in any of these spellings and as ``"="``, ``"LEQ"``, ``"GEQ"`` or ``"EQ"`` (in
        any case); anything else raises :class:`ValueError`.
        """
        return self._core().sense

    @sense.setter
    def sense(self, value):
        self._model._inner.row(self._id).sense = _sense(value)

    @property
    def name(self):
        """Name of the constraint (``""`` when unnamed).

        Assigning a non-empty name also sets :attr:`report`, so that the dual value is reported
        under that name in solutions and simulations; assigning ``""`` or ``None`` removes the
        name.
        """
        return self._core().name if self._named else ""

    @name.setter
    def name(self, value):
        value = "" if value is None else str(value)
        row = self._model._inner.row(self._id)
        if value:
            row.name = value
            row.report = True
            self._named = True
        else:
            row.name = "c_%d" % self._id
            self._named = False

    @property
    def report(self):
        """Whether solutions and simulations report the dual value of the row (``bool``).

        ``True`` for named rows. An unnamed row with ``report = True`` is reported under its
        internal name ``c_<k>``.
        """
        return self._core().report

    @report.setter
    def report(self, value):
        self._model._inner.row(self._id).report = check_bool(value, "report")

    @property
    def terms(self):
        """Mapping :class:`DecisionVariable` -> coefficient (:class:`RandomVariable`), a new ``dict``
        (variable terms on the left-hand side, after moving)."""
        return dict(self._terms)

    @property
    def rhs(self):
        """Right-hand side, a :class:`RandomVariable` (the constant terms, moved to the right)."""
        return self._rhs

    def __bool__(self):
        # Chained comparisons (a <= b <= c) evaluate the first result as a bool.
        return True

    def __str__(self):
        lhs = Expression(self._terms)._terms_string()
        return "%s %s %s" % (lhs, _LP_SENSE[self.sense], self._rhs)

    def __repr__(self):
        return "Constraint(%s)" % self


# ======================================================================================= problem

class DecisionProblem:
    """A multistage decision problem.

    Decision variables are added with add_variable() or add_variables(); constraints are created by
    comparing expressions with <=, >= or ==; the objective is given per variable (obj=...) or as an
    expression assigned to (or added to) the attribute obj. Maximisation is the default.

    The objective is the sum over all stages of the stage objectives; the stage objective of
    stage ``t`` is the sum of the objective terms of the stage-``t`` variables. By default the
    objective is a reward to be maximised; with ``maximize = False`` it is a cost to be minimised,
    and all objectives, bounds, duals and shadow prices that the optimizer reports are costs.

    A problem is a recipe of stage LPs: stage ``t`` contains the variables of stage ``t`` and the
    constraints whose latest variable belongs to stage ``t``; variables of earlier stages in
    those constraints are resources carried from stage to stage. Coefficients, bounds and
    right-hand sides may be random (:class:`RandomVariable`), evaluated at the state of the
    stochastic process. The problem is compiled into stage LPs when a
    :class:`~fast_sddp.DynamicOptimizer` is constructed; later changes do not affect existing
    optimizers.

    Two ways to build a model:

    * expressions: ``add_variable`` and comparisons such as ``I1 == I0 + b - s`` (readable, one
      Python object per term);
    * bulk: :meth:`add_variables` and :meth:`add_constraints` with arrays or scipy sparse
      matrices (one core call per call, for models with many variables and rows).

    Both can be mixed. Variables are continuous and the objective is linear.

    Parameters
    ----------
    name : str, default "DecisionProblem"
        Name of the problem (used as the default file name of :meth:`save`).

    See Also
    --------
    DynamicOptimizer : solves the problem on a lattice.
    RandomVariable : random coefficients.

    Examples
    --------
    A two-stage problem: produce ``x`` at cost 1 today, sell up to the random demand ``D``
    tomorrow at price 3.

    >>> from fast_sddp import DecisionProblem, rand
    >>> m = DecisionProblem("production")
    >>> x = m.add_variable(0, "x", ub=100)
    >>> s = m.add_variable(1, "sales")
    >>> m.obj = -1.0 * x + 3.0 * s
    >>> # constraint of stage 1 (x is the state variable)
    >>> c1 = s <= x
    >>> s <= rand("D")               # random upper bound
    DecisionVariable(sales(t=1))
    >>> print(m)
    Maximize
    obj: - x(t=0) + 3.0 sales(t=1)
    Subject To
    sales(t=1) - x(t=0) <= 0.0
    Bounds
    0.0 <= x(t=0) <= 100.0
    0.0 <= sales(t=1) <= rand(D)
    End
    <BLANKLINE>

    The same model in bulk form:

    >>> import numpy as np
    >>> b = DecisionProblem("production")
    >>> x = b.add_variables(0, ["x"], ub=100, obj=-1.0)
    >>> s = b.add_variables(1, ["sales"], ub="D", obj=3.0)
    >>> rows = b.add_constraints([s[0], x[0]], np.array([[1.0, -1.0]]), "<=", 0.0)
    >>> str(b) == str(m)
    True
    """

    def __init__(self, name="DecisionProblem"):
        self._inner = _fast_sddp.Model(str(name))
        self._inner.maximize = True
        self._vars = []
        self._constraints = []
        self._obj_const = _ZERO

    # ------------------------------------------------------------------ properties
    @property
    def name(self):
        """Name of the problem, a ``str``."""
        return self._inner.name

    @name.setter
    def name(self, value):
        self._inner.name = str(value)

    @property
    def maximize(self):
        """Objective sense (``bool``): ``True`` (default) maximises rewards, ``False`` minimises
        costs."""
        return self._inner.maximize

    @maximize.setter
    def maximize(self, value):
        self._inner.maximize = check_bool(value, "maximize")

    @property
    def num_stages(self):
        """Number of stages (the latest stage of a variable plus one), an ``int``; 0 for an empty
        problem."""
        return self._inner.num_stages

    @property
    def variables(self):
        """All variables in creation order (a new list of :class:`DecisionVariable`)."""
        return list(self._vars)

    @property
    def constraints(self):
        """All constraints in creation order (a new list of :class:`Constraint`)."""
        return list(self._constraints)

    def get_variable(self, stage, name):
        """The variable with the given stage and name.

        Parameters
        ----------
        stage : int
            The stage.
        name : str
            The name.

        Returns
        -------
        DecisionVariable

        Raises
        ------
        KeyError
            If there is no such variable.

        Notes
        -----
        A hash lookup (constant time).
        """
        vid = self._inner.find_var(int(stage), str(name))
        if vid < 0:
            raise KeyError("no variable '%s' at stage %d" % (name, stage))
        return self._vars[vid]

    def get_variables(self, stage):
        """The variables of a stage.

        Parameters
        ----------
        stage : int
            The stage.

        Returns
        -------
        dict
            Mapping name -> :class:`DecisionVariable`, in creation order (empty for a stage
            without variables).

        Examples
        --------
        >>> from fast_sddp import DecisionProblem
        >>> m = DecisionProblem()
        >>> for t in range(3):
        ...     level = m.add_variable(t, "level", ub=10)
        >>> m.get_variable(1, "level")
        DecisionVariable(level(t=1))
        >>> list(m.get_variables(2))
        ['level']
        """
        return {v.name: v for v in self._vars if v.stage == stage}

    # ------------------------------------------------------------------ building
    def add_variable(self, stage, name=None, *, lb=None, ub=None, obj=None, free=False, report=None):
        """Adds a variable to the stage. Unnamed variables are called x_<k> and their solutions are
        not stored in simulations. Bounds default to [0, inf).

        Parameters
        ----------
        stage : int
            Stage of the variable, ``>= 0``. The number of stages of the problem is the latest
            stage of a variable plus one.
        name : str, optional
            Name, unique within the stage. Variables of different stages may share a name (the
            usual way to write a time-indexed quantity); solutions and simulations report values
            by name.
        lb : float, str or RandomVariable, optional
            Lower bound (default 0; ``-math.inf`` for none). A string is a random bound
            ``rand(name)``.
        ub : float, str or RandomVariable, optional
            Upper bound (default ``inf``).
        obj : float, str or RandomVariable, optional
            Objective coefficient (default 0): reward per unit for a maximisation problem, cost
            per unit for a minimisation problem.
        free : bool, default False
            Bounds ``(-inf, inf)`` (applied before `lb` and `ub`).
        report : bool, optional
            Report the value in solutions and simulations (default: ``True`` for named
            variables).

        Returns
        -------
        DecisionVariable

        Raises
        ------
        ValueError
            If a variable of that name exists at the stage, or the stage is negative.
        TypeError
            If the stage is not an integer, or a bound or coefficient is not a number, string or
            random variable.

        See Also
        --------
        add_variables : many variables with one call.

        Examples
        --------
        >>> from fast_sddp import DecisionProblem
        >>> m = DecisionProblem()
        >>> level = m.add_variable(0, "level", ub=5200)
        >>> slack = m.add_variable(0, free=True)
        >>> slack.name, slack.report
        ('x_1', False)
        """
        stage = check_int(stage, "stage", 0)
        name = "" if name is None else str(name)
        if name and self._inner.find_var(stage, name) >= 0:
            raise ValueError("DecisionProblem: A variable with name %s already exists at stage %d" % (name, stage))
        if report is not None:
            report = check_bool(report, "report")
        # The attributes are resolved here and handed to the core with the variable (one call).
        attrs = {}
        if free:
            attrs["lb"], attrs["ub"] = -math.inf, math.inf
        for key, value in (("lb", lb), ("ub", ub), ("obj", obj)):
            if value is not None:
                attrs[key] = value
        rvs = {k: DecisionVariable._coef(x, k) for k, x in attrs.items()}
        inner = self._inner
        vid = inner.add_var(stage, name, report=report,
                            **{k: rv._core_value(inner) for k, rv in rvs.items()})
        v = DecisionVariable(self, vid)
        for k, rv in rvs.items():
            setattr(v, "_" + k, rv)
        self._vars.append(v)
        return v

    def add_variables(self, stage, names=None, *, size=None, prefix=None, lb=None, ub=None, obj=None, free=False,
                      report=None):
        """Adds several variables to the stage; bounds and objective coefficients may be scalars or
        sequences.

        The variables are given by a list of names, or by their number `size`: with `prefix` they
        are called ``<prefix>_0``, ``<prefix>_1``, ..., without it they are unnamed. They are created
        with one call into the compiled core and every attribute with one more, so this is the fast
        way to add many variables of a stage. Prefer it to a loop over :meth:`add_variable` for more
        than a few dozen variables. A call that raises an error adds no variable.

        Parameters
        ----------
        stage : int
            Stage of the variables.
        names : sequence of str, optional
            One name per variable; the number of names is the number of variables. A single string
            is not accepted (use `prefix` with `size`).
        size : int, optional
            Number of variables, when no `names` are given (if both are given, they must agree).
        prefix : str, optional
            With `size`: the variables are called ``<prefix>_<i>`` for ``i = 0 .. size-1``.
        lb, ub, obj : float, str, RandomVariable or sequence, optional
            As in :meth:`add_variable`, either one value for all variables or one per variable.
        free : bool, default False
            As in :meth:`add_variable`.
        report : bool, optional
            As in :meth:`add_variable` (default: ``True`` for named variables).

        Returns
        -------
        DecisionVector
            The new variables, in order (indices ``0 .. size-1``).

        Raises
        ------
        TypeError
            If `names` is a string or a number, `prefix` is not a string, or an attribute value is
            not a number, string or random variable.
        ValueError
            If neither `names` nor `size` is given, `names` and `prefix` are both given, `size`
            differs from the number of names, a name exists at the stage, the number of attribute
            values differs from the number of variables, or the stage or size is negative.

        See Also
        --------
        add_constraints : rows over the new variables in one call.

        Examples
        --------
        >>> from fast_sddp import DecisionProblem
        >>> m = DecisionProblem()
        >>> flows = m.add_variables(2, ["north", "south", "east"], ub=[5.0, 7.0, "cap"])
        >>> [v.name for v in flows], str(flows[2].ub)
        (['north', 'south', 'east'], 'rand(cap)')
        >>> gen = m.add_variables(2, prefix="gen", size=2, obj=-1.0)
        >>> [v.name for v in gen]
        ['gen_0', 'gen_1']
        >>> unnamed = m.add_variables(2, size=2)            # names x_<k>, not reported
        >>> unnamed[0].report
        False
        """
        stage = check_int(stage, "stage", 0)
        if isinstance(names, str) or is_numeric(names):
            raise TypeError("add_variables: names must be a list of names, got %r; use prefix= with size= for the "
                            "names <prefix>_0, <prefix>_1, ..., or size= alone for unnamed variables" % (names,))
        if prefix is not None and not isinstance(prefix, str):
            raise TypeError("add_variables: prefix must be a string, got %r" % (prefix,))
        if names is not None:
            if prefix is not None:
                raise ValueError("add_variables: give either names or prefix= (with size=), not both")
            names = [str(n) for n in names]
            if size is not None and check_int(size, "size", 0) != len(names):
                raise ValueError("add_variables: %d names but size=%d" % (len(names), size))
            size = len(names)
        elif size is None:
            raise ValueError("add_variables needs names, or size= (with prefix= for named variables)")
        else:
            size = check_int(size, "size", 0)
            names = ["" if prefix is None else "%s_%d" % (prefix, i) for i in range(size)]
        for n in names:
            if n and self._inner.find_var(stage, n) >= 0:
                raise ValueError("DecisionProblem: A variable with name %s already exists at stage %d" % (n, stage))
        if report is not None:
            report = check_bool(report, "report")
        # The attribute values are checked before any variable is created, so that a failing call
        # leaves the problem unchanged.
        attrs = [("lb", -math.inf), ("ub", math.inf)] if free else []
        attrs += [(attr, value) for attr, value in (("lb", lb), ("ub", ub), ("obj", obj)) if value is not None]
        coefs = []
        for attr, value in attrs:
            values = [value] * size if _is_bound_value(value) else list(value)
            if len(values) != size:
                raise ValueError("expected %d values, got %d" % (size, len(values)))
            coefs.append((attr, [DecisionVariable._coef(x, attr) for x in values]))
        # One core call for the variables and one per attribute (instead of one per element).
        first = self._inner.add_vars(stage, names, report)
        variables = [DecisionVariable(self, first + i) for i in range(size)]
        self._vars.extend(variables)
        vec = DecisionVector(variables, stage, prefix)
        for attr, rvs in coefs:
            vec._set_coefs(attr, rvs)
        return vec

    def _register(self, terms, rhs, sense):
        """Adds the row terms (sense) rhs to the core model and records the Constraint. Constant
        coefficients are passed as numbers (one core call per row)."""
        m = self._inner
        rid = m.add_row(0, "", sense, [v._id for v in terms], [c._core_value(m) for c in terms.values()],
                        rhs._core_value(m))
        c = Constraint(self, rid, terms, rhs)
        self._constraints.append(c)
        return c

    def add_constraints(self, variables, A, sense, rhs, *, names=None):
        """Adds the rows ``A @ x (sense) rhs`` with one call into the core.

        The bulk counterpart of writing ``sum(A[r, j] * x[j]) <= rhs[r]`` row by row: the
        coefficient matrix is passed as arrays, so building large models does not pay the cost of
        Python expression objects per term. Coefficients are numbers; right-hand sides may be
        random. Zero coefficients are left out (as in expressions).

        Use it for large models (for example a network with thousands of arcs per stage): a dense
        or sparse matrix is passed to the core as three arrays, so the cost is linear in the
        number of non-zeros without Python objects per term. The constraint objects that are
        returned build their :attr:`Constraint.terms` from the core only when they are read.

        Parameters
        ----------
        variables : sequence of DecisionVariable
            The columns of `A` (a :class:`DecisionVector` or a list; variables of any stages of
            this problem). Every row belongs to the latest stage of its variables.
        A : array_like, scipy.sparse.sparray or scipy.sparse.spmatrix
            Coefficients, shape ``(m, len(variables))``; dense arrays and any scipy sparse format
            (arrays and matrices: CSR, CSC, COO, ...) are accepted; sparse input is converted to
            CSR (duplicates summed, explicit zeros dropped) but never densified.
        sense : str or sequence of str
            ``"<="``, ``">="``, ``"=="`` (or ``"LEQ"``, ``"GEQ"``, ``"EQ"``) for all rows or one
            per row.
        rhs : float, str, RandomVariable or sequence
            Right-hand side for all rows, or one per row.
        names : sequence of str, optional
            Row names (``None`` or ``""`` for an unnamed row); named rows report their duals in
            solutions and simulations.

        Returns
        -------
        list of Constraint
            The new constraints, in row order.

        Raises
        ------
        ValueError
            For inconsistent shapes, a variable of another problem, an unknown sense or a row
            without non-zero coefficients.
        TypeError
            If a right-hand side is not a number, string or random variable.

        See Also
        --------
        add_variables : the columns in bulk.
        add_constraint : one constraint from an expression.

        Examples
        --------
        >>> import numpy as np
        >>> from fast_sddp import DecisionProblem
        >>> m = DecisionProblem()
        >>> x = m.add_variables(0, prefix="x", size=3, ub=10)
        >>> rows = m.add_constraints(x, np.array([[1.0, 1.0, 0.0], [0.0, 2.0, -1.0]]),
        ...                          "<=", [5.0, "D"], names=["cap", None])
        >>> [str(c) for c in rows]
        ['x_0(t=0) + x_1(t=0) <= 5.0', '2.0 x_1(t=0) - x_2(t=0) <= rand(D)']

        A sparse matrix (scipy) with one sense per row:

        >>> from scipy import sparse
        >>> A = sparse.csr_array(([1.0, -1.0, 1.0], ([0, 0, 1], [0, 2, 1])),
        ...                      shape=(2, 3))
        >>> rows = m.add_constraints(x, A, ["==", ">="], [0.0, 1.0])
        >>> [str(c) for c in rows]
        ['x_0(t=0) - x_2(t=0) = 0.0', 'x_1(t=0) >= 1.0']
        """
        variables = list(variables)
        for v in variables:
            if not isinstance(v, DecisionVariable) or v._model is not self:
                raise ValueError("add_constraints: every column must be a variable of this problem")
        var_ids = np.array([v._id for v in variables], dtype=np.int32)
        if hasattr(A, "tocsr"):                                   # scipy.sparse
            csr = A.tocsr(copy=True)
            csr.sum_duplicates()
            csr.eliminate_zeros()
            shape, ptr, cols, vals = csr.shape, csr.indptr, csr.indices, csr.data
        else:
            dense = np.asarray(A, dtype=np.float64)
            if dense.ndim != 2:
                raise ValueError("add_constraints: A must be a 2-D array")
            shape = dense.shape
            rows, cols = np.nonzero(dense)
            vals = dense[rows, cols]
            ptr = np.concatenate(([0], np.cumsum(np.bincount(rows, minlength=shape[0]))))
        m, n = shape
        if n != len(variables):
            raise ValueError("add_constraints: A has %d columns for %d variables" % (n, len(variables)))
        counts = np.diff(ptr)
        if m and counts.min() == 0:
            raise ValueError("a constraint needs at least one decision variable with a non-zero coefficient "
                             "(row %d of A)" % int(np.argmin(counts)))
        senses = [sense] * m if isinstance(sense, str) else list(sense)
        rhs_values = [rhs] * m if _is_bound_value(rhs) else list(rhs)
        names = [None] * m if names is None else list(names)
        if not len(senses) == len(rhs_values) == len(names) == m:
            raise ValueError("add_constraints: sense, rhs and names need one entry per row of A (%d)" % m)
        senses = [_sense(x) for x in senses]
        rvs = [DecisionVariable._coef(x, "rhs") for x in rhs_values]
        names = ["" if x is None else str(x) for x in names]
        inner = self._inner
        first = inner.add_rows(senses, np.asarray(ptr, dtype=np.int32), var_ids[np.asarray(cols, dtype=np.int64)],
                               np.asarray(vals, dtype=np.float64), [rv._core_value(inner) for rv in rvs], names)
        out = []
        for r in range(m):
            c = Constraint(self, first + r, None, rvs[r])
            c._named = bool(names[r])
            out.append(c)
        self._constraints.extend(out)
        return out

    def add_constraint(self, constraint, name=None):
        """Names a constraint (constraints are registered when the comparison is evaluated, so calling
        this is optional). Bounds (comparisons of a variable with a number, string or random variable)
        are accepted and returned unchanged.

        Parameters
        ----------
        constraint : Constraint, DecisionVariable or DecisionVector
            The result of a comparison.
        name : str, optional
            Name of the constraint. A named constraint reports its dual value in solutions and
            simulations.

        Returns
        -------
        Constraint, DecisionVariable or DecisionVector
            The argument.

        Raises
        ------
        ValueError
            If the constraint belongs to another problem.
        TypeError
            For any other argument (for example the ``bool`` of a comparison that involved no
            decision variable).

        See Also
        --------
        Constraint.name : naming a constraint directly.

        Examples
        --------
        >>> from fast_sddp import DecisionProblem
        >>> m = DecisionProblem()
        >>> x, y = m.add_variable(0, "x"), m.add_variable(0, "y")
        >>> cap = m.add_constraint(x + y <= 10, "capacity")
        >>> cap.name, cap.report
        ('capacity', True)
        """
        if isinstance(constraint, Constraint):
            if constraint._model is not self:
                raise ValueError("the constraint belongs to another decision problem")
            if name is not None:
                constraint.name = name
            return constraint
        if isinstance(constraint, (DecisionVariable, DecisionVector)):
            return constraint
        raise TypeError("add_constraint expects a Constraint, got %r" % (constraint,))

    # ------------------------------------------------------------------ objective
    @property
    def obj(self):
        """The objective as an :class:`Expression`.

        Assigning an expression replaces every variable's objective coefficient (variables that
        do not appear get 0); ``model.obj += expr`` adds to it. A constant term is kept (and
        written to JSON) but is not part of the optimisation; the optimizer warns about a non-zero
        constant.

        Reading builds the expression from the variables' coefficients (one term per variable with
        a non-zero coefficient). Coefficients are rewards (maximisation) or costs (minimisation);
        the stage objective of stage ``t`` is the part of the objective with stage-``t``
        variables.

        Examples
        --------
        >>> from fast_sddp import DecisionProblem, rand
        >>> m = DecisionProblem()
        >>> x, y = m.add_variable(0, "x"), m.add_variable(1, "y")
        >>> m.obj = 2 * x
        >>> m.obj += rand("price") * y            # random objective coefficient
        >>> str(m.obj)
        '2.0 x(t=0) + rand(price) y(t=1)'
        """
        terms = {v: v._obj for v in self._vars if not v._obj._is(0.0)}
        return Expression(terms, self._obj_const)

    @obj.setter
    def obj(self, value):
        e = _as_expr(value)
        if e is None:
            raise TypeError("the objective must be an expression, got %r" % (value,))
        for v in e._terms:
            if v._model is not self:
                raise ValueError("the objective contains variables of another decision problem")
        for v in self._vars:
            c = e._terms.get(v, _ZERO)
            if c is not v._obj:
                v.obj = c
        self._obj_const = e._const

    # ------------------------------------------------------------------ text
    def _lp_text(self, value):
        """LP text; value(rv, stage) renders a coefficient."""
        lines = ["Maximize" if self.maximize else "Minimize"]

        def form(pairs, stage=None):
            # Coefficients of a row belong to the row's stage (a random coefficient of an earlier
            # stage's variable takes its value at the row's stage, as in the solver); objective
            # coefficients to the variable's stage.
            parts = []
            for v, c in pairs:
                txt = value(c, v.stage if stage is None else stage)
                parts.append((v, txt))
            out = ""
            for k, (v, txt) in enumerate(parts):
                try:
                    x = float(txt)
                except ValueError:
                    x = None
                if x is None:
                    item, sign = "%s %s" % (txt, v), "+"
                elif x == 1.0:
                    item, sign = str(v), "+"
                elif x == -1.0:
                    item, sign = str(v), "-"
                elif x < 0:
                    item, sign = "%s %s" % (format_number(-x), v), "-"
                else:
                    item, sign = "%s %s" % (format_number(x), v), "+"
                if k == 0:
                    out = item if sign == "+" else "- " + item
                else:
                    out += (" + " if sign == "+" else " - ") + item
            return out or "0.0"

        lines.append("obj: " + form([(v, v._obj) for v in self._vars if not v._obj._is(0.0)]))
        lines.append("Subject To")
        for c in self._constraints:
            prefix = c.name + ": " if c._named else ""
            lines.append("%s%s %s %s" % (prefix, form(list(c._terms.items()), c.stage), _LP_SENSE[c.sense],
                                         value(c._rhs, c.stage)))
        lines.append("Bounds")
        for v in self._vars:
            if v._lb._is(0.0) and v._ub._is(math.inf):
                continue
            lines.append("%s <= %s <= %s" % (value(v._lb, v.stage), v, value(v._ub, v.stage)))
        lines.append("End")
        return "\n".join(lines) + "\n"

    def __str__(self):
        return self._lp_text(lambda rv, t: str(rv))

    def to_lp(self, path=None, *, process=None, seed=None):
        """The problem as LP text, also written to a file when a path is given.

        With a process, random coefficients are replaced by the values of one sample path of the
        process; without it they are printed symbolically (as ``str(problem)``).

        Parameters
        ----------
        path : str or os.PathLike, optional
            File to write the text to (used as given).
        process : MarkovProcess, optional
            Process providing one sample path (``avg()`` terms use its conditional
            expectations).
        seed : int, optional
            Seed of the sample path; ``None`` draws one from the operating system.

        Returns
        -------
        str
            The problem in a CPLEX-LP-like text format (``Maximize``/``Minimize``, ``Subject To``,
            ``Bounds``, ``End``); variables are written ``name(t=stage)``.

        Raises
        ------
        ValueError
            If ``avg()`` is used and the process provides no conditional expectations.

        Notes
        -----
        The text is meant for reading; it is not read back by this library (use :meth:`save`
        and :meth:`load` to store a problem).

        Examples
        --------
        >>> from fast_sddp import (ConstantDist, DecisionProblem, IndependentProcess,
        ...                        rand)
        >>> m = DecisionProblem()
        >>> x = m.add_variable(1, "x", ub=rand("D"), obj=1.0)
        >>> print(m.to_lp(
        ...     process=IndependentProcess("D", distribution=ConstantDist(7.0)),
        ...     seed=1))
        Maximize
        obj: x(t=1)
        Subject To
        Bounds
        0.0 <= x(t=1) <= 7.0
        End
        <BLANKLINE>
        """
        text = str(self) if process is None else self._lp_sample(process, seed)
        if path is not None:
            with open(os.fspath(path), "w") as f:
                f.write(text)
        return text

    def _lp_sample(self, process, seed):
        """LP text with the random coefficients evaluated along one sample path of process."""
        from .process import State
        T = self.num_stages
        path = process.simulate(1, num_stages=T, seed=seed).values[0]
        names = process.names

        class _StageState(State):
            def _expected(self_, name, k):
                if k <= 0:
                    return float(self_._values[names.index(name)])
                path = process.expected_path(num_stages=self_.stage + k + 1, stage=self_.stage, state=self_._values)
                if path is None:
                    raise ValueError("the process provides no expectations for avg()")
                return float(path[k, names.index(name)])

        states = [_StageState(path[t], names, stage=t) for t in range(T)]
        return self._lp_text(lambda rv, t: format_number(_eval(rv, states[t])) if not rv.is_constant() else str(rv))

    # ------------------------------------------------------------------ persistence
    def to_dict(self):
        """The problem as a JSON-compatible dict (format version ``"2.0"``).

        Keys: ``version``, ``name``, ``maximize``, ``variables`` (stage, name, lb, ub, obj,
        report), ``constraints`` (name, sense, stage, terms, rhs, report) and
        ``objective_constant``. A coefficient is a number (infinities as the strings ``"inf"``
        and ``"-inf"``) or the expression tree of a random variable, ``{"op": ..., ...}``; a
        sense is ``"<="``, ``">="`` or ``"=="``.

        Returns
        -------
        dict
            Only JSON types (str, float, bool, list, dict); ``json.dumps`` writes it as it is.

        See Also
        --------
        from_dict, save

        Examples
        --------
        >>> from fast_sddp import DecisionProblem
        >>> m = DecisionProblem("tiny")
        >>> x = m.add_variable(0, "x", ub="D", obj=1.0)
        >>> data = m.to_dict()
        >>> data["variables"][0]["ub"], DecisionProblem.from_dict(data).num_stages
        ({'op': 'rand', 'name': 'D'}, 1)
        """
        variables = []
        for v in self._vars:
            variables.append({"stage": v.stage, "name": v.name, "lb": v._lb._to_data(), "ub": v._ub._to_data(),
                              "obj": v._obj._to_data(), "report": v.report})
        constraints = []
        for c in self._constraints:
            constraints.append({"name": c.name, "sense": c.sense, "stage": c.stage,
                                "terms": [{"stage": v.stage, "name": v.name, "coef": x._to_data()}
                                          for v, x in c._terms.items()],
                                "rhs": c._rhs._to_data(), "report": c.report})
        return {"version": _PROBLEM_FORMAT, "name": self.name, "maximize": self.maximize, "variables": variables,
                "constraints": constraints, "objective_constant": self._obj_const._to_data()}

    def save(self, path=None):
        """Writes the problem as JSON (to <path>.problem.json unless the name ends in .json).

        Parameters
        ----------
        path : str or os.PathLike, optional
            File name (default: the problem name).

        Returns
        -------
        str
            The path written.

        See Also
        --------
        load, to_dict

        Notes
        -----
        The file holds :meth:`to_dict` as plain JSON (one-space indentation) and can be versioned
        and diffed; for very large models building the model in code with the bulk methods is
        usually faster than loading it.

        Examples
        --------
        >>> import os, tempfile
        >>> from fast_sddp import DecisionProblem
        >>> m = DecisionProblem("tiny")
        >>> x = m.add_variable(0, "x", ub="D", obj=1.0)
        >>> with tempfile.TemporaryDirectory() as d:
        ...     path = m.save(os.path.join(d, "tiny"))
        ...     back = DecisionProblem.load(path)
        >>> os.path.basename(path), str(back.get_variable(0, "x").ub)
        ('tiny.problem.json', 'rand(D)')
        """
        path = json_path(path if path is not None else self.name, ".problem.json")
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)
        return path

    @staticmethod
    def from_dict(data):
        """Problem from the dict written by :meth:`to_dict`.

        Parameters
        ----------
        data : dict
            The JSON data.

        Returns
        -------
        DecisionProblem
            A new problem with the variables and constraints in the stored order.

        Raises
        ------
        KeyError
            If a required key is missing or a constraint refers to an unknown variable.
        ValueError
            For data of another format version or an unknown sense.

        See Also
        --------
        to_dict, load
        """
        version = str(data.get("version"))
        if version != _PROBLEM_FORMAT:
            raise ValueError("problem data of format version %s; this library reads version %s" % (version, _PROBLEM_FORMAT))
        p = DecisionProblem(data.get("name", "DecisionProblem"))
        p.maximize = bool(data.get("maximize", True))
        for d in data["variables"]:
            v = p.add_variable(int(d["stage"]), d["name"])
            for attr in ("lb", "ub", "obj"):
                if attr in d:
                    setattr(v, attr, RandomVariable._from_data(d[attr]))
            if "report" in d:
                v.report = bool(d["report"])
        for d in data["constraints"]:
            terms = {}
            for t in d["terms"]:
                v = p.get_variable(int(t["stage"]), t["name"])
                terms[v] = RandomVariable._from_data(t["coef"])
            c = p._register(terms, RandomVariable._from_data(d["rhs"]), _sense(d["sense"]))
            if d.get("name"):
                c.name = d["name"]
            if "report" in d:
                c.report = bool(d["report"])
        if "objective_constant" in data:
            p._obj_const = RandomVariable._from_data(data["objective_constant"])
        return p

    @staticmethod
    def load(path):
        """Read a problem written by :meth:`save`.

        Parameters
        ----------
        path : str or os.PathLike
            File name; ``.problem.json`` is appended when the name does not exist without it.

        Returns
        -------
        DecisionProblem

        Raises
        ------
        FileNotFoundError
            If neither name exists.
        ValueError
            If the file has an unsupported format version (see :meth:`from_dict`).

        See Also
        --------
        save : with an example.
        """
        path = os.fspath(path)
        if not os.path.exists(path) and os.path.exists(path + ".problem.json"):
            path += ".problem.json"
        with open(path) as f:
            return DecisionProblem.from_dict(json.load(f))

    def __repr__(self):
        return "DecisionProblem(%r, stages=%d, variables=%d, constraints=%d)" % (
            self.name, self.num_stages, len(self._vars), len(self._constraints))
