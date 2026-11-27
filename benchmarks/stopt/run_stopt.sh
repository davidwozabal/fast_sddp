#!/usr/bin/env bash
# One StOpt run. StOpt's SDDP (tree version) as designed: every iteration simulates NSIM forward lattice
# paths (default 1; the timing runs use NSIM far above the number of nodes per stage, see README.md) and
# adds one cut at the node each forward state visited.
# Usage: [NSIM=n] [TMAX=s] [ITERS=n] [INTERVAL=n] [TARGET=v STOP_REL=r] stopt/run_stopt.sh <case> <variant> <threads> <tag>
#        -> $BENCH_RESULTS/<case>/<variant>/stopt_t<threads>_<tag>.json   (threads: OpenMP threads)
# Env: STOPT_BIN (default benchmarks/stopt/build/stopt_sddp, made by build.sh), BENCH_DATA (default
#      benchmarks/data), BENCH_RESULTS (default benchmarks/results), STOPT_WORK (StOpt's archives during a
#      run, default benchmarks/stopt/work); the other options are listed at the top of stopt_sddp.cpp.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCH=$(dirname "$HERE")
export BENCH_DATA=${BENCH_DATA:-$BENCH/data}
export BENCH_RESULTS=${BENCH_RESULTS:-$BENCH/results}
export STOPT_WORK=${STOPT_WORK:-$HERE/work}
BIN=${STOPT_BIN:-$HERE/build/stopt_sddp}
# commit and dirty flag for the result's "provenance" (the drivers export them, harness/lib.sh)
if [ -z "$BENCH_COMMIT" ]; then
    BENCH_COMMIT=$(git -C "$BENCH/.." rev-parse HEAD 2>/dev/null || echo unknown)
    [ -n "$(git -C "$BENCH/.." status --porcelain --untracked-files=no -- . ':(exclude)benchmarks/results' ':(exclude)benchmarks/results_m1' 2>/dev/null)" ] && BENCH_DIRTY=1 || BENCH_DIRTY=0
    export BENCH_COMMIT BENCH_DIRTY
fi
[ -x "$BIN" ] || { echo "no StOpt runner at $BIN: run stopt/build.sh first" >&2; exit 1; }
exec "$BIN" "$@"
