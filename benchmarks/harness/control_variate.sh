#!/usr/bin/env bash
# The convergence check with and without the control variate: the risk-neutral variant of each case,
# 4 threads, the bound test on (gap 5 % and 1 %, confidence 0.95), control_variate False and True, both with
# the scheduled fresh-path tests (bound_test_schedule 50, the default since 2026-10-30), seeds 1-10, at most 5
# times the variant's iteration count. Each result records the iterations and LP solves until the stop (the
# solves of the checks included), the training seconds, the status (BOUNDS_CONVERGED or ITERATION_LIMIT),
# the sample size and variance ratio at the stop, every fresh-path test with its trigger (screen or
# schedule) and an estimate of all fresh paths of the checks (harness/run.py).
# Tags cv<0|1>_gap<5|1>_s<seed>.
# Usage: harness/control_variate.sh   Env: SEEDS (default 1-10), CASES (default "getting_started gas battery
#        aggregate brazil_small"), GAPS (default "0.05 0.01"), CV_ARMS (default "0 1": without and
#        with the control variate), CV_SIM=1 (the stopped policy is simulated on the 2000 common paths:
#        sim_mean, sim_se and sim_gap, the gap between the bound and sim_mean relative to the bound), ITERS
#        (replaces the variant's count, for smoke tests), FAST_PYTHON, BENCH_RESULTS, BENCH_ENV.
# One header line and one summary line per run in $BENCH_RESULTS/control_variate.log. Seeds are the outer loop.
set -o pipefail
BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$BENCH"
source harness/lib.sh
keep_awake
export_provenance
FAST=${FAST_PYTHON:-python3}
RESULTS=${BENCH_RESULTS:-$BENCH/results}
mkdir -p "$RESULTS"
LOG=$RESULTS/control_variate.log
CASES=${CASES:-getting_started gas battery aggregate brazil_small}
# the variants' iteration counts, as case=iterations (bash 3.2: no associative arrays)
ITS_LIST=$(cd harness && "$FAST" -c "from common import load_case
print(' '.join('%s=%d' % (c, load_case(c).variants()['neutral']['iterations']) for c in '$CASES'.split()))")
its() { local kv; for kv in $ITS_LIST; do [ "${kv%%=*}" = "$1" ] && echo "${kv#*=}"; done; }
echo "start $(run_header)" >> "$LOG"
for seed in ${SEEDS:-1 2 3 4 5 6 7 8 9 10}; do
  for case in $CASES; do
    for gap in ${GAPS:-0.05 0.01}; do
      pct=$(python3 -c "print('%g' % (100 * $gap))")
      for cv in ${CV_ARMS:-0 1}; do
        flag=$([ $cv = 1 ] && echo true || echo false)
        o="{\"bound_test\": true, \"gap_tolerance\": $gap, \"control_variate\": $flag, \"bound_test_schedule\": 50, \"min_iterations\": 5, \"max_iterations\": $((5 * ${ITERS:-$(its $case)}))}"
        with_timeout 3600 env SEED=$seed NOSIM=$([ "${CV_SIM:-0}" = 1 ] && echo 0 || echo 1) FAST_OPTS="$o" "$FAST" harness/run.py fast $case neutral 4 cv${cv}_gap${pct}_s$seed \
            2>/dev/null | tail -1 >> "$LOG" || echo "{\"failed\": \"$case cv $cv gap $gap seed $seed\", \"exit\": $?}" >> "$LOG"
      done
    done
  done
done
echo "end $(run_header)" >> "$LOG"
echo CV_DONE >> "$LOG"
