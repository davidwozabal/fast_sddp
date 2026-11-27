#!/usr/bin/env bash
# Timing matrix of fast_sddp on an idle machine: every case and variant at its iteration count, 4 and 1
# threads, seeds 1-3 (SEED, tags time_s1..time_s3), the seeds interleaved so that a disturbance of the
# machine does not hit all runs of one configuration. (Until 2026-10-22: three unseeded repetitions,
# tags time1..time3.)
# Usage: harness/timing.sh   (from anywhere; about 40 minutes on an Apple M1)
# Env: FAST_PYTHON (Python with fast_sddp's dependencies), BENCH_RESULTS (default benchmarks/results),
#      BENCH_ENV (see harness/lib.sh), SEEDS (default "1 2 3"), THREADS (default "4 1"), SKIP_CASES.
# Appends one header line (date, commit, load, machine) and one summary line per run to $BENCH_RESULTS/timing.log.
set -o pipefail
BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$BENCH"
source harness/lib.sh
keep_awake
export_provenance
FAST=${FAST_PYTHON:-python3}
RESULTS=${BENCH_RESULTS:-$BENCH/results}
mkdir -p "$RESULTS"
LOG=$RESULTS/timing.log
run() {  # seed case variant threads tag
    local seed=$1; shift
    SEED=$seed "$FAST" harness/run.py fast "$@" 2>/dev/null | tail -1 >> "$LOG" \
        || echo "{\"failed\": \"fast seed $seed $*\"}" >> "$LOG"
}
SPECS=("riskmeasure neutral" "riskmeasure cvar" "getting_started neutral" "getting_started neutral_pernode"
       "getting_started cvar" "gas neutral" "gas cvar" "battery neutral" "battery cvar" "aggregate neutral"
       "aggregate cvar" "brazil_small neutral" "brazil_small cvar" "brazil50 neutral" "brazil50 cvar")
echo "start $(run_header)" >> "$LOG"
for seed in ${SEEDS:-1 2 3}; do
  for threads in ${THREADS:-4 1}; do
    for spec in "${SPECS[@]}"; do
      set -- $spec; skip_case $1 && continue; run $seed $1 $2 $threads time_s$seed
    done
  done
done
echo "end $(run_header)" >> "$LOG"
echo TIMING_DONE >> "$LOG"
