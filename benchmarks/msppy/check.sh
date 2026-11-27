#!/usr/bin/env bash
# Correctness pass of MSPPy: every case/variant at its full iteration count, TH processes (default 2),
# tag TAG (default check). Runs that exceed the size-limited Gurobi license are capped with FIT=1.
# CVaR variants: MSPPy as is with TIE_COUNT=1 (counts the cut computations the tie fix would change),
# then with CVAR_FIX=1 (tie-safe CVaR cut weights, see measure_fix.py) unless that count is 0 (then
# both runs are the same computation).
# Usage: msppy/check.sh   Env: MSPPY_PYTHON, TH, TAG, BENCH_DATA, BENCH_RESULTS. Logs: benchmarks/logs/msppy/.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCH=$(dirname "$HERE")
PY=${MSPPY_PYTHON:-python3}
RESULTS=${BENCH_RESULTS:-$BENCH/results}
LOG=$BENCH/logs/msppy; mkdir -p "$LOG"
TH=${TH:-2}; TAG=${TAG:-check}
run() {  # case variant [env...]
  local c=$1 v=$2; shift 2
  local lf=$LOG/${c}_${v}_$(echo "$*" | tr -c 'A-Za-z0-9' _)${TAG}.log
  echo "=== $(date +%T) $c $v $*"
  env "$@" "$PY" "$HERE/run_msppy.py" $c $v $TH $TAG > "$lf" 2>&1
  echo "rc=$? $(grep -h 'calls whose cut' "$lf") $(tail -1 "$lf")"
}
for spec in "riskmeasure neutral" "riskmeasure cvar" "getting_started neutral" "getting_started neutral_pernode" \
            "getting_started cvar" "aggregate neutral" "aggregate cvar" "gas neutral" "gas cvar" "battery neutral" \
            "battery cvar" "brazil_small neutral" "brazil_small cvar" "brazil50 neutral" "brazil50 cvar"; do
  set -- $spec
  c=$1; v=$2
  case $v in
    cvar*) f=$RESULTS/$c/$v/msppy_t${TH}_${TAG}.json; stamp=$(mktemp)
           run $c $v FIT=1 TIE_COUNT=1
           n=1    # the count only of a file this run wrote (an old one may be from another deck)
           [ "$f" -nt "$stamp" ] && n=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get('cvar_calls_changed_by_fix',1))" \
               "$f" 2>/dev/null || echo 1)
           rm -f "$stamp"
           if [ "$n" != "0" ]; then run $c $v FIT=1 CVAR_FIX=1; else echo "skip CVAR_FIX for $c $v: no cut changed"; fi;;
    *) run $c $v FIT=1;;
  esac
done
echo "=== done $(date +%T)"
