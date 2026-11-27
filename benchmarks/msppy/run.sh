#!/usr/bin/env bash
# Timing/benchmark entry point: msppy/run.sh <case> <variant> <threads> <tag>
# FIT=1 by default (caps runs that would exceed the size-limited Gurobi license to the forward passes
# that fit; nothing is capped under a full licence).
# CVAR_FIX=1 selects the tie-safe CVaR cuts (result file msppy_cvarfix_t<threads>_<tag>.json); without
# it MSPPy runs unmodified.
# Env: MSPPY_PYTHON (the Python with msppy and gurobipy; default python3), BENCH_DATA, BENCH_RESULTS.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export FIT=${FIT:-1}
exec "${MSPPY_PYTHON:-python3}" "$HERE/run_msppy.py" "$@"
