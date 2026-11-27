"""Shared helpers of the scripts in benchmarks/tables/, which rebuild the tables of the paper from the result files.

The scripts only read result files: <results>/<case>/<variant>/<lib>_t<threads>_<tag>.json, where <results> is the
environment variable BENCH_RESULTS or, by default, benchmarks/results_m1 (found from the location of this file, so
the scripts run from any directory). Only make_tables.py writes, into benchmarks/tables/out/.

Contents:
1. Paths and JSON loading (with a record of the provenance of every file read, for --provenance).
2. Selection of runs by file name and tag, as in benchmarks/harness/time_to_target.py and report3.py.
3. Medians and the paper's rounding: half up (a median of an even count that ends in .5 rounds up).
4. LaTeX number formats, with {,} as the thousands separator where the paper uses one.
5. The two-sided paired t-test of tab:policy (Student's t, no SciPy needed).
6. Rows of a table (cells with their unrounded values, for the check of make_tables.py) and the command line.
"""
import sys

sys.dont_write_bytecode = True       # no __pycache__ next to the scripts

import glob
import json
import math
import os
import re
import statistics
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)                      # benchmarks/
RESULTS = os.path.abspath(os.environ.get("BENCH_RESULTS") or os.path.join(BENCH, "results_m1"))
DASH = "--"

CASE_LABEL = {
    "getting_started": "Inventory",
    "gas": "Gas storage",
    "battery": "Battery",
    "aggregate": "Aggregate planning",
    "brazil_small": "Brazil 24",
    "brazil50": "Brazil 120",
    "brazil_sa100": "Brazil SA100",
    "brazil_k1000": r"Brazil 120, $K = 1{,}000$",
    "portfolio100_m20_i50": "Portfolio",
    "portfolio100": r"Portfolio, $100$ nodes",
}
RISK_LABEL = {"neutral": "neutral", "cvar": "CVaR"}
# optimisation sense of the cases (as in their exports, benchmarks/data/<case>.sddpjl.json)
MAXIMIZE = {
    "getting_started": True, "gas": True, "battery": True, "aggregate": True, "riskmeasure": True,
    "portfolio100": True, "portfolio100_m20_i50": True,
    "brazil_small": False, "brazil50": False, "brazil_sa100": False, "brazil_k1000": False,
}
SEEDED = re.compile(r"(^|_)s\d+$")               # tags of seeded runs, e.g. time_s1
SKIP_IN_NAME = ("smoke", "probe", "dev")           # as harness/time_to_target.py
SKIP_PREFIXES = ("sddpjl_clp_",)                   # SDDP.jl + Clp is not in the paper

# ---------------------------------------------------------------- paths, loading, provenance

_CACHE = {}
READ = {}          # path relative to RESULTS -> (commit, dirty, date) of every result file read


def path(*parts):
    return os.path.join(RESULTS, *parts)


def rel(p):
    return os.path.relpath(p, RESULTS)


def load(p):
    """The JSON of a result file (absolute path or relative to RESULTS), cached."""
    if not os.path.isabs(p):
        p = path(p)
    if p not in _CACHE:
        with open(p) as fh:
            d = json.load(fh)
        _CACHE[p] = d
        prov = d.get("provenance") or {}
        READ[rel(p)] = (str(prov.get("commit", "?"))[:7], prov.get("dirty"), prov.get("date"))
    return _CACHE[p]


def note_read(p, commit="-", dirty=None, date=None):
    """Records a file read that is not a result JSON (e.g. a log), for --provenance."""
    READ[rel(p)] = (commit, dirty, date)


def base_of(p):
    return os.path.basename(p)[:-5] if p.endswith(".json") else os.path.basename(p)


def tag_of(base):
    """The tag of <lib>_t<threads>_<tag> (lib may contain underscores)."""
    m = re.match(r".*?_t\d+_(.+)$", base)
    return m.group(1) if m else ""


def seed_of(tag):
    m = re.search(r"(?:^|_)s(\d+)$", tag)
    return int(m.group(1)) if m else None


def files(folder, prefix=None, tag=None):
    """Sorted paths of the result JSONs directly in RESULTS/<folder>: file name not marked smoke/probe/dev and not
    SDDP.jl + Clp, starting with `prefix` + "_" if given, with a tag accepted by `tag` (a callable) if given."""
    out = []
    for p in sorted(glob.glob(os.path.join(path(folder), "*.json"))):
        b = base_of(p)
        if any(s in b for s in SKIP_IN_NAME) or b.startswith(SKIP_PREFIXES):
            continue
        if prefix is not None and not b.startswith(prefix + "_"):
            continue
        if tag is not None and not tag(tag_of(b)):
            continue
        out.append(p)
    return out


def runs(folder, prefix=None, tag=None):
    """[(base, data)] of files(...) whose summary has at least one iteration (as time_to_target.runs)."""
    out = []
    for p in files(folder, prefix, tag):
        d = load(p)
        s = d.get("summary")
        if isinstance(s, dict) and s.get("iteration"):
            out.append((base_of(p), d))
    return out


def seeded_or_all(rs, key=lambda r: tag_of(r[0])):
    """The seeded runs (tag ending in _s<n>) of a configuration where it has any, else all its runs."""
    seeded = [r for r in rs if SEEDED.search(key(r))]
    return seeded if seeded else list(rs)


def memory_limited(d):
    return str(d.get("status", "")).upper() == "MEMORY_LIMIT"


# ---------------------------------------------------------------- medians and rounding

def median(xs):
    xs = list(xs)
    return statistics.median(xs) if xs else float("nan")


def round_half_up(x, nd=0):
    """x rounded to nd decimals, ties away from zero (the decimal value of the float's shortest repr)."""
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def thousands(s):
    """'17190' -> '17{,}190', '-1234.5' -> '-1{,}234.5'."""
    sign = "-" if s.startswith("-") else ""
    s = s.lstrip("-")
    whole, _, frac = s.partition(".")
    groups = []
    while len(whole) > 3:
        groups.insert(0, whole[-3:])
        whole = whole[:-3]
    groups.insert(0, whole)
    return sign + "{,}".join(groups) + ("." + frac if frac else "")


def fmt_fixed(x, nd, sep=False):
    s = format(round_half_up(x, nd), "f")
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return thousands(s) if sep else s


def fmt_int(x, sep=False):
    return fmt_fixed(x, 0, sep)


def fmt_3(x):
    """Three digits as harness/time_to_target.py prints times: 0 decimals from 100 on, 1 from 10, 2 from 1, 3 below 1."""
    for nd, low in ((0, 100), (1, 10), (2, 1)):
        if abs(x) >= low:
            return fmt_fixed(x, nd)
    return fmt_fixed(x, 3)


def fmt_2dec(x):
    """Two decimals, more below 0.1 so that at least two significant digits show (0.0652 -> 0.065, 0.339 -> 0.34)."""
    if x == 0:
        return "0.00"
    return fmt_fixed(x, max(2, 1 - math.floor(math.log10(abs(x)))))


def fmt_sci(x, nd=2):
    """4.49e-10, 1.89e-4: nd decimals of the mantissa, the exponent without sign padding."""
    if x == 0:
        return "0"
    d = Decimal(repr(float(x)))
    e = d.adjusted()
    m = d.scaleb(-e).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    if abs(m) >= 10:
        e += 1
        m = d.scaleb(-e).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    return "%se%d" % (format(m, "f"), e)


def fmt_signed(x, nd=2):
    """$-0.43$, $+3.79$."""
    r = round_half_up(x, nd)
    return "$%s%s$" % ("-" if r < 0 else "+", format(abs(r), "f"))


# ---------------------------------------------------------------- two-sided paired t-test (Student's t)

def _betacf(a, b, x):
    """Continued fraction of the regularised incomplete beta function (modified Lentz)."""
    tiny, eps = 1e-300, 1e-15
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betai(a, b, x):
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln) * _betacf(b, a, 1.0 - x) / b


def paired_t_test(x, y):
    """(mean of x - y, t, two-sided p) of the paired t-test with n - 1 degrees of freedom."""
    diff = [a - b for a, b in zip(x, y)]
    n = len(diff)
    mu = sum(diff) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in diff) / (n - 1))
    if sd == 0:
        return mu, (math.inf if mu else 0.0), (0.0 if mu else 1.0)
    t = mu / (sd / math.sqrt(n))
    df = n - 1
    return mu, t, betai(df / 2.0, 0.5, df / (df + t * t))


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# ---------------------------------------------------------------- rows of a table

class Cell:
    """The text of a cell as printed and its unrounded value (None for labels and --)."""

    def __init__(self, text, value=None):
        self.text, self.value = text, value


class Row:
    """A body row: `label` names it in reports, `columns` names its cells, the first `nkey` cells are labels."""

    def __init__(self, label, cells, columns, nkey=1):
        assert len(cells) == len(columns), (label, len(cells), len(columns))
        self.label, self.cells, self.columns, self.nkey = label, cells, columns, nkey

    def tex(self):
        return " & ".join(c.text for c in self.cells) + r" \\"


class Raw:
    """A line printed as it is (\\addlinespace, \\midrule, a \\multicolumn heading, an empty line between tabulars)."""

    def __init__(self, text):
        self.text = text

    def tex(self):
        return self.text


def text_cell(s):
    return Cell(s)


def dash():
    return Cell(DASH)


def render(lines):
    return "\n".join(l.tex() for l in lines)


def provenance_report(out=sys.stderr):
    """Every result file read, grouped by the commit and dirty flag recorded in its provenance."""
    groups = defaultdict(list)
    for p, (commit, dirty, date) in READ.items():
        groups[(commit, bool(dirty))].append((p, date))
    print("files read: %d, from %s" % (len(READ), RESULTS), file=out)
    for (commit, dirty), items in sorted(groups.items(), key=lambda kv: min(str(d) for _, d in kv[1])):
        dates = sorted(str(d)[:16] for _, d in items if d)
        kinds = sorted({re.sub(r"_s\d+$", "_s*", re.sub(r"nsim\d+", "nsim*", base_of(p))) for p, _ in items})
        print("  %s%s: %d files, %s, %s" % (commit, " (dirty)" if dirty else "", len(items),
                                            "%s to %s" % (dates[0], dates[-1]) if dates else "no date",
                                            ", ".join(kinds)), file=out)


def main(build, argv=None):
    """Prints the body rows of a table; --provenance also lists the files read (to stderr)."""
    argv = sys.argv[1:] if argv is None else argv
    if "-h" in argv or "--help" in argv:
        mod = sys.modules.get("__main__")
        print((mod.__doc__ or "").strip())
        return 0
    lines = build(argv)
    print(render(lines))
    if "--provenance" in argv:
        provenance_report()
    return 0
