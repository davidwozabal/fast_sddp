#!/usr/bin/env bash
# SDDP.jl runs (correctness and timing in one pass), sequential on the idle machine: every case and variant
# at its iteration count with 4 threads (SDDP.Threaded) and each solver (Gurobi, HiGHS), then Gurobi and HiGHS
# with 1 thread (SDDP.Serial) on two cases. Each run is capped at 2 hours. Clp is no longer a default solver
# (wrong bounds with several threads, README.md, "SDDP.jl"); clp as an argument still runs it with 4 threads.
# Usage: sddpjl/timing.sh [solver...]   (default: gurobi highs, after harness/prepare.py and
#                                        sddpjl/export.py for every case)
# SEEDS="1 2 3": the runs once per seed (SEED, tags time_s<seed>) instead of once unseeded (tag time1);
# ONE_THREAD=0 leaves out the 1-thread runs.
# Env: see jl.sh and harness/lib.sh; BENCH_RESULTS (default benchmarks/results). One header line (date,
# commit, load, machine) and one summary line per run go to $BENCH_RESULTS/sddpjl_timing.log. The result
# JSONs carry the tag time1.
set -o pipefail
BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$BENCH"
source harness/lib.sh
keep_awake
export_provenance
RESULTS=${BENCH_RESULTS:-$BENCH/results}
mkdir -p "$RESULTS"
LOG=$RESULTS/sddpjl_timing.log
run() {  # threads case variant solver tag [seed]
    with_timeout 7200 env ${6:+SEED=$6} sddpjl/jl.sh $1 sddpjl/run_sddp.jl $2 $3 $1 $5 $4 2>/dev/null | tail -1 >> "$LOG" \
        || echo "{\"failed\": \"$*\", \"exit\": $?}" >> "$LOG"
}
SEEDLIST=(${SEEDS:-""})
tagof() { if [ -n "$1" ]; then echo time_s$1; else echo time1; fi; }
SOLVERS=("$@"); [ ${#SOLVERS[@]} -gt 0 ] || SOLVERS=(gurobi highs)
SPECS=("riskmeasure neutral" "riskmeasure cvar" "getting_started neutral" "getting_started neutral_pernode"
       "getting_started cvar" "gas neutral" "battery neutral" "aggregate neutral" "aggregate cvar" "battery cvar"
       "gas cvar" "brazil_small neutral" "brazil_small cvar" "brazil50 neutral" "brazil50 cvar")
echo "start $(run_header)" >> "$LOG"
for seed in "${SEEDLIST[@]}"; do
  for solver in "${SOLVERS[@]}"; do
    for spec in "${SPECS[@]}"; do
      set -- $spec; skip_case $1 && continue; run 4 $1 $2 $solver $(tagof $seed) $seed
    done
  done
  [ "${ONE_THREAD:-1}" = 0 ] && continue
  for solver in "${SOLVERS[@]}"; do
    [ "$solver" = clp ] && continue
    for spec in "gas neutral" "brazil_small neutral"; do
      set -- $spec; skip_case $1 && continue; run 1 $1 $2 $solver $(tagof $seed) $seed
    done
  done
done
echo "end $(run_header)" >> "$LOG"
echo SDDPJL_DONE >> "$LOG"
