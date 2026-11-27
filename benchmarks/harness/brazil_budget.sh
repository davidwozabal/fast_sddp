#!/usr/bin/env bash
# Time-budget runs of the Brazilian cases (the bound after fixed wall times, harness/brazil_budget.py):
# brazil50 (120 stages) with a budget of 20 minutes and brazil_small (24 stages) with 5 minutes, both
# variants, one seed, for fast_sddp and SDDP.jl with Gurobi and with HiGHS (4 threads each) and MSPPy
# (serial, tie-safe CVaR cuts). Runs stop at the budget or at the memory guard (MEM_LIMIT_GB, default 12).
# Usage: harness/brazil_budget.sh [lib...]   (lib: fast, gurobi, highs, msppy; default all four)
# Env: SEED (default 1), BUDGET_BIG (default 1200 s, brazil50), BUDGET_SMALL (default 300 s, brazil_small),
#      VARIANTS (default "neutral cvar"), SKIP_CASES, FAST_PYTHON, MSPPY_PYTHON, BENCH_RESULTS, BENCH_ENV.
# Tags budget<seconds>_s<seed>; one header line and one summary line per run in $BENCH_RESULTS/budget.log.
set -o pipefail
BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$BENCH"
source harness/lib.sh
keep_awake
export_provenance
FAST=${FAST_PYTHON:-python3}
RESULTS=${BENCH_RESULTS:-$BENCH/results}
mkdir -p "$RESULTS"
LOG=$RESULTS/budget.log
SEED=${SEED:-1}
LIBS=("$@"); [ ${#LIBS[@]} -gt 0 ] || LIBS=(fast gurobi highs msppy)
run() {  # lib case variant budget
    local lib=$1 case=$2 variant=$3 b=$4 tag=budget$4_s$SEED
    local cmd
    case $lib in
        fast)   cmd=("$FAST" harness/run.py fast $case $variant 4 $tag) ;;
        gurobi) cmd=(sddpjl/jl.sh 4 sddpjl/run_sddp.jl $case $variant 4 $tag gurobi) ;;
        highs)  cmd=(sddpjl/jl.sh 4 sddpjl/run_sddp.jl $case $variant 4 $tag highs) ;;
        msppy)  cmd=(env CVAR_FIX=1 msppy/run.sh $case $variant 1 $tag) ;;
    esac
    # the budget plus time for the start, the model and the warm-up
    with_timeout $((b + 1800)) env TIME_LIMIT=$b SEED=$SEED "${cmd[@]}" 2>/dev/null | tail -1 >> "$LOG" \
        || echo "{\"failed\": \"$lib $case $variant budget $b seed $SEED\", \"exit\": $?}" >> "$LOG"
}
echo "start $(run_header)" >> "$LOG"
for lib in "${LIBS[@]}"; do
  for spec in "brazil50 ${BUDGET_BIG:-1200}" "brazil_small ${BUDGET_SMALL:-300}"; do
    set -- $spec; skip_case $1 && continue
    for variant in ${VARIANTS:-neutral cvar}; do
      run $lib $1 $variant $2
    done
  done
done
echo "end $(run_header)" >> "$LOG"
echo BUDGET_DONE >> "$LOG"
