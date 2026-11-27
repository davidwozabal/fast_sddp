"""Builds a case's lattice with fast_sddp and writes it, plus the evaluation paths.

Usage: $FAST_PYTHON harness/prepare.py <case>
Writes to BENCH_DATA (default benchmarks/data): <case>.fsl (fast_sddp's binary lattice), <case>_paths.npy (EVAL_PATHS
lattice paths, the common evaluation sample) and <case>_meta.json."""
import json
import os
import sys
import time

import numpy as np

from common import DATA, EVAL_PATHS, EVAL_SEED, data_base, import_fast_sddp, load_case

fast_sddp = import_fast_sddp()

name = sys.argv[1]
case = load_case(name)
t = time.perf_counter()
lat = case.build_lattice(fast_sddp)
built = time.perf_counter() - t
os.makedirs(DATA, exist_ok=True)
base = data_base(name)
lat.save(base + ".fsl")
sample = lat.simulate(EVAL_PATHS, seed=EVAL_SEED)
np.save(base + "_paths.npy", np.asarray(sample.values, dtype=float))
meta = {"names": list(lat.names), "num_stages": lat.num_stages, "nodes": int(sum(lat.nodes_per_stage)),
        "build_seconds": round(built, 2), "eval_paths": EVAL_PATHS}
with open(base + "_meta.json", "w") as f:
    json.dump(meta, f, indent=1)
print(name, meta)
