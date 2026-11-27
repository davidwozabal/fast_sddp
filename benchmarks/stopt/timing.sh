#!/usr/bin/env bash
# StOpt timing pass, sequential on an idle machine, 4 OpenMP threads, risk-neutral variants (StOpt's tree
# SDDP has no risk measure). It made the stopt_t4_time1_nsim<n>.json results, in four parts; later parts
# choose their runs from the results of the earlier ones, and a rerun of an NSIM value overwrites its file.
#  1) NSIM = 1 (one forward path per iteration) with each variant's iteration count and summary interval
#     (cap 900 s); then the NSIM sweep (sweep_nsim.sh) of the cases with K = 100 nodes per stage, best-first,
#     each run capped at 4 times the fastest time to target before it (ADAPT=4, at most 2400 s).
#  2) exploratory sweep of brazil_small (K = 20, every run capped at 240 s).
#  3) brazil_small NSIM = 80 again (its first run stopped at the target of the best bound known then, which a
#     later StOpt run, NSIM = 1280, exceeded); brazil50 (K = 50, 120 stages):
#     NSIM = 400 (8K) capped at 2400 s, then 800 and 200 capped at twice its time to the coarse tolerance
#     (1e-2 of the best bound reached) if it reached it, else at 1200 s, then K, K/2, K/4 and 2K at 600 s.
#  4) brazil50 NSIM = 1600 (32K) capped at 1200 s; the one of NSIM 800 and 1600 with the better bound at the
#     last summary row before 1200 s runs again with a 2400 s cap.
# (Until 2026-10-28 it also swept the single-reservoir case and the three-asset portfolio, both abandoned.)
# While results/<case>/RECALCULATE.json marks a Brazilian case (results that need recalculation,
# ../README.md, "Results"), parts 2-4 skip its sweeps (brazil_small in parts 2 and 3, brazil50 in parts 3
# and 4), with the notice of harness/common.py and a "skipped" line in
# the log: sweep_nsim.sh gets no target for a marked case, and parts 3 and 4 would otherwise choose runs
# from its old results. Part 1's NSIM = 1 runs need no target and run for every case.
# Usage: stopt/timing.sh [part...]   (default: 1 2 3 4)
# Env: as run_stopt.sh. Log: $BENCH_RESULTS/timing_stopt.log; per run benchmarks/logs/stopt/sweep_<case>_nsim<n>.log
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCH=$(dirname "$HERE")
source "$BENCH/harness/lib.sh"   # loadavg, keep_awake, export_provenance
export BENCH_RESULTS=${BENCH_RESULTS:-$BENCH/results}
R=$BENCH_RESULTS
LOGS=$BENCH/logs/stopt
L=$R/timing_stopt.log
mkdir -p "$LOGS" "$R"
SWEEP=$HERE/sweep_nsim.sh
keep_awake
export_provenance
echo "start $(run_header)" >> "$L"
TTT="import sys; sys.path.insert(0, '$BENCH/harness'); import time_to_target as t"

stale() {  # true, with one notice line in the log, if results/<case> carries RECALCULATE.json
  [ -f "$R/$1/RECALCULATE.json" ] || return 1
  python3 -c "$TTT; import common; common.stale_notice(cases=['$1'])" >> "$L" 2>&1
  echo "$1: skipped (results need recalculation; re-run order: benchmarks/README.md, \"Results\")" >> "$L"
}

part1() {
  for c in riskmeasure getting_started gas battery aggregate brazil_small brazil50; do
    echo "=== $c nsim 1 $(date +%T) load $(loadavg)" >> "$L"
    NSIM=1 TMAX=900 "$HERE/run_stopt.sh" $c neutral 4 time1_nsim1 > "$LOGS/sweep_${c}_nsim1.log" 2>&1
    tail -1 "$LOGS/sweep_${c}_nsim1.log" >> "$L"
  done
  for spec in "riskmeasure 400 200 100 50 25" \
              "getting_started 3200 1600 800 400 200 100 50 25" "gas 6400 3200 1600 800 400 200 100 50 25" \
              "battery 25600 12800 6400 3200 1600 800 400 200 100 50 25" "aggregate 6400 3200 1600 800 400 200 100 50 25"; do
    ADAPT=4 TMAX=2400 "$SWEEP" $spec >> "$L" 2>&1
  done
}

part2() {
  stale brazil_small || TMAX=240 "$SWEEP" brazil_small 2560 1280 640 320 160 80 40 20 10 5 >> "$L" 2>&1
}

part3() {
  stale brazil_small || TMAX=240 "$SWEEP" brazil_small 80 >> "$L" 2>&1
  if ! stale brazil50; then
    TMAX=2400 "$SWEEP" brazil50 400 >> "$L" 2>&1
    cap=$(python3 -c "$TTT
import json
(best, _), mx = t.best_bound('brazil50')
d = json.load(open('$R/brazil50/neutral/stopt_t4_time1_nsim400.json'))
sec, it, ok = t.reach(d, best, mx, t.tols('brazil50')[0])
print('%.0f' % (min(2400., 2 * sec) if ok else 1200.))")
    echo "brazil50 cap for NSIM 800/200: $cap" >> "$L"
    TMAX=$cap "$SWEEP" brazil50 800 200 >> "$L" 2>&1
    TMAX=600 "$SWEEP" brazil50 100 50 25 13 >> "$L" 2>&1
  fi
}

part4() {
  stale brazil50 && return
  TMAX=1200 "$SWEEP" brazil50 1600 >> "$L" 2>&1
  lead=$(python3 -c "
import json
def at(n, T=1200.):
    s = json.load(open('$R/brazil50/neutral/stopt_t4_time1_nsim%d.json' % n))['summary']
    return max(b for b, sec in zip(s['bound'], s['seconds']) if sec <= T)
print(max((at(n), n) for n in (800, 1600))[1])")
  echo "brazil50 long run: NSIM $lead" >> "$L"
  TMAX=2400 "$SWEEP" brazil50 $lead >> "$L" 2>&1
}

for p in ${@:-1 2 3 4}; do
  echo "start part $p $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$L"
  part$p
  echo "end part $p $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$L"
done
