#!/usr/bin/env bash
# StOpt's own scheme with NSIM forward paths per iteration: one timing run per NSIM value, 4 OpenMP threads,
# a bound every iteration, stopping when the bound is within the finer tolerance of the case's best known
# bound (harness/time_to_target.py --target, computed from the results present when the sweep starts) or
# at the time cap.
# Time cap: TMAX seconds (default 2400); with ADAPT=f (e.g. 4) a run may take at most f times the fastest
# time to target of the runs before it in this call (list the NSIM values best-first, i.e. descending).
# Usage: [TMAX=s] [ADAPT=f] stopt/sweep_nsim.sh <case> <nsim>...
#        -> $BENCH_RESULTS/<case>/neutral/stopt_t4_time1_nsim<n>.json, log in benchmarks/logs/stopt/sweep_<case>_nsim<n>.log
# Env: as run_stopt.sh (STOPT_BIN, BENCH_DATA, BENCH_RESULTS, STOPT_WORK); INTERVAL (default 1), ITERS
#      (default 100000, i.e. no iteration limit).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCH=$(dirname "$HERE")
source "$BENCH/harness/lib.sh"   # loadavg, keep_awake, export_provenance
export BENCH_RESULTS=${BENCH_RESULTS:-$BENCH/results}
R=$BENCH_RESULTS
LOGS=$BENCH/logs/stopt
case=$1; shift
read best tol < <(python3 "$BENCH/harness/time_to_target.py" --target $case)
[ -n "$best" ] || { echo "no best bound for $case in $R" >&2; exit 1; }
mkdir -p "$LOGS"
cap=${TMAX:-2400}
for n in "$@"; do
  echo "=== $case nsim $n target $best rel $tol cap $cap $(date +%T) load $(loadavg)"
  NSIM=$n INTERVAL=${INTERVAL:-1} TMAX=$cap ITERS=${ITERS:-100000} TARGET=$best STOP_REL=$tol \
    "$HERE/run_stopt.sh" $case neutral 4 time1_nsim$n > "$LOGS/sweep_${case}_nsim$n.log" 2>&1
  echo "exit $? $(date +%T)"; grep -v '^iter' "$LOGS/sweep_${case}_nsim$n.log" | tail -2
  grep '^iter' "$LOGS/sweep_${case}_nsim$n.log" | tail -1
  if [ -n "$ADAPT" ]; then
    cap=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
c = float('$cap')
if d.get('stopped_at_target'):
    c = min(c, float('${TMAX:-2400}'), max(30., $ADAPT * d['t_solve']))
print('%.0f' % c)" "$R/$case/neutral/stopt_t4_time1_nsim$n.json")
  fi
done
