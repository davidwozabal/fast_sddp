"""Argument checks and small helpers shared by the Python modules."""
import json
import math
import os
import random

import numpy as np

VALID_NUMERICS = (int, float, np.integer, np.floating)


def is_numeric(v):
    """True for Python and numpy scalars (booleans excluded)."""
    return isinstance(v, VALID_NUMERICS) and not isinstance(v, (bool, np.bool_))


def check_float(value, name, lb=None, ub=None):
    """value as a float; TypeError for a non-number, ValueError outside [lb, ub] (None = no limit)."""
    if not is_numeric(value):
        raise TypeError("%s must be a number, got %r" % (name, value))
    value = float(value)
    if (lb is not None and value < lb) or (ub is not None and value > ub):
        raise ValueError("%s must lie in [%s, %s], got %s" % (name, lb, ub, value))
    return value


def check_int(value, name, lb=None, ub=None):
    """value as an int; TypeError for a non-integer (bools included), ValueError outside [lb, ub]."""
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise TypeError("%s must be an integer, got %r" % (name, value))
    value = int(value)
    if (lb is not None and value < lb) or (ub is not None and value > ub):
        raise ValueError("%s must lie in [%s, %s], got %s" % (name, lb, ub, value))
    return value


def check_bool(value, name):
    """value as a bool; TypeError unless it is a Python or numpy bool."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError("%s must be a bool, got %r" % (name, value))
    return bool(value)


def check_choice(value, name, allowed):
    """value as one of the lower-case strings allowed (input in any case); ValueError otherwise."""
    v = str(value).lower()
    if v not in allowed:
        raise ValueError("%s must be one of %s (got %r)" % (name, ", ".join(repr(a) for a in allowed), value))
    return v


def check_string_array(values):
    """A single string becomes a one-element list; any iterable is converted element-wise with str()."""
    if isinstance(values, str):
        return [values]
    return [str(v) for v in values]


def float_array(values, ndim=1, name="array"):
    """values as a float64 array with ndim dimensions (a scalar becomes a 1-element vector)."""
    a = np.array(values, dtype=np.float64)
    if a.ndim == 0 and ndim == 1:
        a = a.reshape(1)
    if a.ndim != ndim:
        raise ValueError("%s must have %d dimension(s), got shape %s" % (name, ndim, a.shape))
    return a


def seed_value(seed):
    """User seed -> core seed (0 means 'draw a random seed' in the core; None draws one here)."""
    if seed is None:
        return random.SystemRandom().randrange(1, 2 ** 63)
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    # The core treats 0 as "random"; map a user's explicit 0 to a fixed non-zero seed.
    return seed if seed != 0 else 0x5EED


def num_threads_value(n):
    """User thread count -> core thread count (None -> 0, which the core reads as all cores)."""
    if n is None:
        return 0
    return check_int(n, "num_threads", 1)


def json_number(v):
    """A float for JSON; infinities and NaN become the strings "inf", "-inf" and "nan"."""
    v = float(v)
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    if math.isnan(v):
        return "nan"
    return v


def from_json_number(v):
    """Inverse of json_number (float() parses "inf", "-inf" and "nan")."""
    if isinstance(v, str):
        return float(v)
    return float(v)


def json_path(filename, suffix):
    """Appends suffix (e.g. '.lattice.json') unless the name already ends in '.json'."""
    filename = os.fspath(filename)
    return filename if filename.endswith(".json") else filename + suffix


def dumps(obj):
    """JSON text with one-space indentation."""
    return json.dumps(obj, indent=1)


def format_number(v):
    """Numbers as the model printer shows them: '2.0', '1.2000000000000002', 'inf'."""
    v = float(v)
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return repr(v)
