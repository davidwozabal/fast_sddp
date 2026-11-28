#!/usr/bin/env bash
# Timing pass of MSPPy on an idle machine, sequential: every case and variant serially, then one 4-process
# run, all with the tie-safe CVaR cuts (CVAR_FIX=1, result files msppy_cvarfix_*; the fix changes nothing in
# the risk-neutral variants, which keeps the file names of all timing runs alike). Each run is capped at 2
# hours. The fast_sddp runs at 1 thread that MSPPy is compared with come from harness/timing.sh. Under a
# full Gurobi license nothing is capped (msppy/README.md).
# (StOpt has its own timing pass, stopt/timing.sh; see stopt/README.md.)
# Usage: harness/timing_msppy.sh
# Env: MSPPY_PYTHON, BENCH_RESULTS (default benchmarks/results), BENCH_ENV (see harness/lib.sh).
# Appends one header line (date, commit, load, machine) and one summary line per run to
# $BENCH_RESULTS/timing_others.log. The result JSONs carry the tag time1.
set -o pipefail
BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$BENCH"
source harness/lib.sh
keep_awake
export_provenance
RESULTS=${BENCH_RESULTS:-$BENCH/results}
mkdir -p "$RESULTS"
LOG=$RESULTS/timing_others.log
run() {  # case variant processes
    with_timeout 7200 env CVAR_FIX=1 msppy/run.sh $1 $2 $3 time1 2>/dev/null | tail -1 >> "$LOG" \
        || echo "{\"failed\": \"msppy $*\", \"exit\": $?}" >> "$LOG"
}
echo "start $(run_header)" >> "$LOG"
for spec in "riskmeasure neutral" "riskmeasure cvar" "getting_started neutral" "getting_started neutral_pernode" \
            "getting_started cvar" "gas neutral" "gas cvar" "battery neutral" "battery cvar" "aggregate neutral" \
            "aggregate cvar" "brazil_small neutral" "brazil_small cvar" "brazil50 neutral" "brazil50 cvar"; do
  set -- $spec; skip_case $1 && continue; run $1 $2 1
done
skip_case brazil_small || run brazil_small neutral 4
echo "end $(run_header)" >> "$LOG"
echo OTHERS_DONE >> "$LOG"
