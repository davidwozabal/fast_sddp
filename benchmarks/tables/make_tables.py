"""Rebuilds every table of the paper from the result files and compares them with main.tex.

Usage: python benchmarks/tables/make_tables.py [--check <main.tex>] [--target-2026-10-30] [--out <folder>]
1. Runs tab_ttt, tab_policy, tab_cv, tab_app_fixed, tab_app_scaling and tab_ablation and writes the body rows of each
   table to <folder>/<script>.tex (default benchmarks/tables/out/).
2. --check <main.tex>: extracts the body rows of every table from main.tex (between the \\midrule that ends the header
   and \\bottomrule of each tabular of the table with that label) and compares them with the computed rows, cell by
   cell. Every cell that differs is reported with the table, the row, the column, the value in the paper and the
   computed value (with its unrounded value). Exit status 0 if all cells and lines match, 1 otherwise.
3. --target-2026-10-30 is passed to tab_ablation.py (the common values of the day the table was made).
Reads BENCH_RESULTS like the table scripts (default benchmarks/results_m1).
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import difflib
import importlib
import re

import _tables as T

TABLES = ["tab_ttt", "tab_policy", "tab_cv", "tab_app_fixed", "tab_app_scaling", "tab_ablation"]


def strip_comments(tex):
    """Drops LaTeX comments: everything from an unescaped % to the end of its line."""
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def paper_lines(tex, label):
    """The body lines of the table with \\label{label}: of each of its tabulars, the lines between the first line that
    is exactly \\midrule and the line \\bottomrule, without empty lines."""
    tex = strip_comments(tex)
    for m in re.finditer(r"\\begin\{table\}(.*?)\\end\{table\}", tex, re.S):
        if "\\label{%s}" % label in m.group(1):
            block = m.group(1)
            break
    else:
        raise SystemExit("%s: no table with \\label{%s}" % (label, label))
    out = []
    for tab in re.finditer(r"\\begin\{tabular\}(.*?)\\end\{tabular\}", block, re.S):
        lines = [l.strip() for l in tab.group(1).splitlines()]
        start, end = lines.index(r"\midrule"), lines.index(r"\bottomrule")
        out += [l for l in lines[start + 1:end] if l]
    return out


def norm(s):
    return re.sub(r"\s+", " ", s.strip())


def split_row(line):
    """The cells of a row 'a & b & c \\\\' (the row end and anything after it dropped)."""
    line = re.split(r"\\\\", line, maxsplit=1)[0]
    return [norm(c) for c in re.split(r"(?<!\\)&", line)]


def computed_lines(lines):
    return [l for l in lines if not (isinstance(l, T.Raw) and (not l.text.strip() or l.text.lstrip().startswith("%")))]


def key(line, nkey):
    """What aligns the lines of the paper with the computed ones: a structure line itself, the label cells of a row."""
    return norm(line) if "&" not in line else tuple(split_row(line)[:nkey])


def compare(label, paper, computed):
    """[(row, column, paper value, computed value, unrounded)] of every difference, and the number of cells compared.
    The lines are aligned by their labels (difflib), so that a missing or extra row is reported as such."""
    nkey = max([c.nkey for c in computed if isinstance(c, T.Row)] or [1])
    pk = [key(p, nkey) for p in paper]
    ck = [key(c.tex(), c.nkey if isinstance(c, T.Row) else nkey) for c in computed]
    diffs, ncells = [], 0

    def pair(p, c):
        nonlocal ncells
        if isinstance(c, T.Raw):
            if norm(p) != norm(c.text):
                diffs.append(("structure line", "whole line", norm(p), norm(c.text), None))
            return
        cells = split_row(p)
        if len(cells) != len(c.cells):
            diffs.append((c.label, "number of cells", "%d: %s" % (len(cells), norm(p)), "%d: %s" % (len(c.cells), c.tex()),
                          None))
            return
        for j, (pc, cc) in enumerate(zip(cells, c.cells)):
            if j >= c.nkey:
                ncells += 1
            if pc != norm(cc.text):
                diffs.append((c.label, c.columns[j], pc, norm(cc.text), cc.value))

    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, pk, ck, autojunk=False).get_opcodes():
        n = min(i2 - i1, j2 - j1) if op in ("equal", "replace") else 0
        for k in range(n):
            pair(paper[i1 + k], computed[j1 + k])
        for p in paper[i1 + n:i2]:
            diffs.append(("line only in the paper", "whole line", norm(p), "(none)", None))
        for c in computed[j1 + n:j2]:
            diffs.append(("line only in the computed table", "whole line", "(none)", norm(c.tex()), None))
    return diffs, ncells


def main(argv):
    if "-h" in argv or "--help" in argv:
        print(__doc__.strip())
        return 0
    out_dir = argv[argv.index("--out") + 1] if "--out" in argv else os.path.join(HERE, "out")
    main_tex = argv[argv.index("--check") + 1] if "--check" in argv else None
    tex = open(main_tex).read() if main_tex else None
    os.makedirs(out_dir, exist_ok=True)
    status, total = 0, 0
    for name in TABLES:
        mod = importlib.import_module(name)
        args = [a for a in argv if a == "--target-2026-10-30"] if name == "tab_ablation" else []
        lines = mod.build(args)
        target = os.path.join(out_dir, name + ".tex")
        with open(target, "w") as fh:
            fh.write("%% %s: body rows written by benchmarks/tables/%s.py%s\n" % (mod.LABEL, name, " " + " ".join(args) if args else ""))
            fh.write(T.render(lines) + "\n")
        if tex is None:
            print("%s: %s" % (mod.LABEL, target))
            continue
        diffs, ncells = compare(mod.LABEL, paper_lines(tex, mod.LABEL), computed_lines(lines))
        if not diffs:
            print("%s: all %d cells match (%s)" % (mod.LABEL, ncells, target))
            continue
        status = 1
        total += len(diffs)
        print("%s: %d of %d cells differ (%s)" % (mod.LABEL, len(diffs), ncells, target))
        for row, col, p, c, v in diffs:
            print("  %s | %s | %s | paper %s | computed %s%s" % (mod.LABEL, row, col, p, c,
                                                                 "" if v is None else " (unrounded %.6g)" % v))
    if tex is not None:
        print("all tables match" if status == 0 else "%d differences" % total)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
