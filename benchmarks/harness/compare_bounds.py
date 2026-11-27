"""Whether result files have bit-identical bounds (the final bound and every summary row), for the
determinism checks of the thread counts. Prints one line: IDENTICAL or DIFFERENT with the largest
relative difference to the first file, and the files compared.
Usage: python3 harness/compare_bounds.py <result.json>...   (any Python 3)"""
import json
import os
import sys

files = [f for f in sys.argv[1:] if os.path.exists(f)]
missing = [f for f in sys.argv[1:] if not os.path.exists(f)]
runs = [json.load(open(f)) for f in files]
if len(runs) < 2:
    print("INCOMPLETE: %d result files (missing: %s)" % (len(runs), " ".join(missing)))
    sys.exit(0)
ref = runs[0]
worst = 0.0
same = True
for d in runs[1:]:
    a, b = ref["summary"]["bound"], d["summary"]["bound"]
    if a != b or ref["bound"] != d["bound"]:
        same = False
        n = min(len(a), len(b))
        worst = max([worst] + [abs(x - y) / max(abs(x), 1e-300) for x, y in zip(a[:n], b[:n])]
                    + [abs(ref["bound"] - d["bound"]) / max(abs(ref["bound"]), 1e-300)])
print("%s %s(threads %s; bound %.17g)%s" % (
    "IDENTICAL" if same else "DIFFERENT", "" if same else "max rel. difference %.3g " % worst,
    "/".join(str(d["threads"]) for d in runs), ref["bound"], " missing: " + " ".join(missing) if missing else ""))
