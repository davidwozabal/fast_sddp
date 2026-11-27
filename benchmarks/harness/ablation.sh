#!/usr/bin/env bash
# Ablation of fast_sddp's design choices: the risk-neutral variant of each case at its iteration count,
# 4 threads, seeds 1-3, with one option changed per run (FAST_OPTS of harness/run.py, tags
# abl_<setting>_s<seed>). For every seed and case the default (tag abl_default_s<seed>) runs right before the
# ten settings, so that each comparison is made under the same conditions (until 2026-10-28 the baseline
# was harness/timing.sh, tags time_s<seed>). share_cuts=False is the getting_started variant
# neutral_pernode of harness/timing.sh.
# Settings: default no change | pnb0 per_node_basis=False | cutsoff, dominance, activity: cut_selection instead of level1 |
# scr0 scale_cut_rows=False | steep steepest_edge=True | scaling Clp scaling=True | allnodes
# forward_pass="all_nodes" | replay replay_interval=20, replay_batch_size=50, replay_selection="worst" |
# icr256 initial_cut_rows=256.
# Usage: harness/ablation.sh   Env: SEEDS (default "1 2 3"), CASES (default "gas battery aggregate
#        brazil_small brazil50"), SETTINGS (names, default all), FAST_PYTHON, BENCH_RESULTS, BENCH_ENV.
# One header line and one summary line per run in $BENCH_RESULTS/ablation.log. Seeds are the outer loop.
set -o pipefail
BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$BENCH"
source harness/lib.sh
keep_awake
export_provenance
FAST=${FAST_PYTHON:-python3}
RESULTS=${BENCH_RESULTS:-$BENCH/results}
mkdir -p "$RESULTS"
LOG=$RESULTS/ablation.log
opts() {
    case $1 in
        default)   echo '{}' ;;
        pnb0)      echo '{"per_node_basis": false}' ;;
        cutsoff)   echo '{"cut_selection": "off"}' ;;
        dominance) echo '{"cut_selection": "dominance"}' ;;
        activity)  echo '{"cut_selection": "activity"}' ;;
        scr0)      echo '{"lp_options": {"scale_cut_rows": false}}' ;;
        steep)     echo '{"lp_options": {"steepest_edge": true}}' ;;
        scaling)   echo '{"lp_options": {"scaling": true}}' ;;
        allnodes)  echo '{"forward_pass": "all_nodes"}' ;;
        replay)    echo '{"replay_interval": 20, "replay_batch_size": 50, "replay_selection": "worst"}' ;;
        icr256)    echo '{"lp_options": {"initial_cut_rows": 256}}' ;;
    esac
}
echo "start $(run_header)" >> "$LOG"
for seed in ${SEEDS:-1 2 3}; do
  for case in ${CASES:-gas battery aggregate brazil_small brazil50}; do
    for s in ${SETTINGS:-default pnb0 cutsoff dominance activity scr0 steep scaling allnodes replay icr256}; do
      with_timeout 3600 env SEED=$seed FAST_OPTS="$(opts $s)" "$FAST" harness/run.py fast $case neutral 4 abl_${s}_s$seed \
          2>/dev/null | tail -1 >> "$LOG" || echo "{\"failed\": \"$case $s seed $seed\", \"exit\": $?}" >> "$LOG"
    done
  done
done
echo "end $(run_header)" >> "$LOG"
echo ABLATION_DONE >> "$LOG"
