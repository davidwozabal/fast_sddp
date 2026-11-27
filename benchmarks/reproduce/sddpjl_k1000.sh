#!/usr/bin/env bash
# The SDDP.jl run of Table tab:app_scaling with 1,000 nodes per stage: SDDP.jl with Gurobi on brazil_k1000, risk neutral,
# 4 threads, the performance settings, seed 1, ITERS=1, no time limit inside SDDP.jl, no warm-up model (it would build
# the model twice and train it), no final evaluation. It tests whether one iteration ends within 45 minutes.
#   1. Waits until harness/preflight.sh passes and no other benchmark process runs (GATE=0: no wait). If that has not
#      happened by LATEST_START (default 07:00), it ends without running anything (exit 3).
#   2. Runs under with_timeout (harness/lib.sh), whose watchdog ends the run at 14 GB of RSS (MEM_KILL_GB). CAP (default
#      9000 s) only catches a build that does not end.
#   3. k1000.log gets one timestamped line per phase, written by the runner and flushed at once (PHASE_LOG in
#      sddpjl/run_sddp.jl), and once per minute the RSS of the Julia process, its memory as top reports it (with what
#      macOS compressed or swapped out) and the swap usage of the machine. Date and Unix time start every line.
#      benchmarks/tables/tab_app_scaling.py reads this log.
#   4. Stops the run STOP_AFTER seconds (default 2820, 47 minutes) after the training starts, if it has not ended.
# macOS only (top -l, sysctl vm.swapusage, date -j). Other files in OUT (default $BENCH_RESULTS/k1000_iter1): k1000.out
# (the run's output, with Julia's backtrace if it is stopped), gate.log (the idle check), run_sddp.diff (uncommitted
# changes of the runner, if any), and the result file if the run ends by itself.
# Env: OUT, CASE, ITERS, STOP_AFTER, CAP, GATE=0 (no idle check), LATEST_START, MEM_KILL_GB, BENCH_RESULTS.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$HERE/.." || exit 1
source harness/lib.sh
OUT=${OUT:-${BENCH_RESULTS:-$HERE/../results}/k1000_iter1}
CASE=${CASE:-brazil_k1000}
ITERS=${ITERS:-1}
STOP_AFTER=${STOP_AFTER:-2820}
CAP=${CAP:-9000}
GATE=${GATE:-1}
LATEST_START=${LATEST_START:-07:00}
export MEM_KILL_GB=${MEM_KILL_GB:-14}
LOG=$OUT/k1000.log
GATELOG=$OUT/gate.log
mkdir -p "$OUT"
unset TIME_LIMIT CHECKPOINTS CUT_DEL_MIN SIM

stamp() { date '+%Y-%m-%dT%H:%M:%S%z %s'; }
log() { echo "$(stamp) $*" >> "$LOG"; }
swap() { sysctl -n vm.swapusage | awk '{print "swap_total=" $3 " swap_used=" $6 " swap_free=" $9}'; }
others() { pgrep -x julia; pgrep -f 'harness/run\.py|harness/run_rules\.py|msppy/run|stopt/run'; }
sample() {   # one line: RSS of the Julia process (ps), its memory with compressed pages (top), swap, load
    local rss=na mem=na
    if [ -n "$JL" ]; then
        rss=$(ps -o rss= -p "$JL" | awk '{printf "%d", $1 / 1024}')
        mem=$(top -l 1 -pid "$JL" -stats mem 2>/dev/null | tail -1)
    fi
    log "sample rss_mb=${rss:-na} top_mem=${mem:-na} $(swap) load=$(loadavg | tr ' ' ',')"
}

export_provenance
log "driver starts: $(run_header)"
if [ "$GATE" != 0 ]; then
    latest=$(date -j -f '%Y-%m-%d %H:%M:%S' "$(date +%Y-%m-%d) $LATEST_START:00" +%s)
    [ "$latest" -gt "$(date +%s)" ] || latest=$(date -j -v+1d -f '%Y-%m-%d %H:%M:%S' "$(date +%Y-%m-%d) $LATEST_START:00" +%s)
    log "waiting for the idle check, latest start $(date -r "$latest" '+%Y-%m-%dT%H:%M')"
    # While it waits: no system sleep on AC power only, so the wait does not keep the Mac awake on battery
    caffeinate -s -w $$ &
    waker=$!
    failed=0
    while :; do
        if [ "$(date +%s)" -ge "$latest" ]; then
            log "the machine was not idle by the latest start, $failed failed checks: nothing ran"
            rm -f "$OUT/gate_last.txt"
            exit 3
        fi
        other=$(others | tr '\n' ' ')
        # ALLOW_DIRTY: uncommitted changes of the runner are stored below (run_sddp.diff)
        if ALLOW_DIRTY=1 harness/preflight.sh > "$OUT/gate_last.txt" 2>&1 && [ -z "$other" ]; then break; fi
        failed=$((failed + 1))
        echo "$(stamp) not idle: $(sed -n '/^NOT READY/,$p' "$OUT/gate_last.txt" | tail -n +2 | tr -s ' ' | tr '\n' ';')${other:+ other benchmark processes: $other}" >> "$GATELOG"
        sleep 50
    done
    kill "$waker" 2>/dev/null
    { echo "$(stamp) passed after $failed failed checks:"; cat "$OUT/gate_last.txt"; } >> "$GATELOG"
    rm -f "$OUT/gate_last.txt"
    log "idle check passed after $failed failed checks"
fi
keep_awake
git -C "$HERE/../.." diff -- benchmarks/sddpjl/run_sddp.jl > "$OUT/run_sddp.diff" 2>/dev/null
[ -s "$OUT/run_sddp.diff" ] || rm -f "$OUT/run_sddp.diff"

log "swap at the start: $(swap)"
log "run starts: $(run_header)"
JL=
with_timeout "$CAP" env SEED=1 ITERS="$ITERS" WARMUP=0 NOSIM=1 PRINT_LEVEL=0 MEM_LIMIT_GB="$MEM_KILL_GB" PHASE_LOG="$LOG" BENCH_RESULTS="$OUT" \
    sddpjl/jl.sh 4 sddpjl/run_sddp.jl "$CASE" neutral 4 iter1_s1 gurobi > "$OUT/k1000.out" 2>&1 &
WT=$!
PERL=
next=$(date +%s)
train=
stopped=0
while kill -0 "$WT" 2>/dev/null; do
    [ -n "$PERL" ] || PERL=$(pgrep -P "$WT" | head -1)
    [ -n "$JL" ] || JL=$(sed -n 's/.* process starts pid=\([0-9]*\).*/\1/p' "$LOG" | tail -1)
    [ -n "$train" ] || train=$(awk '/ training starts / {t = $2} END {print t}' "$LOG")
    now=$(date +%s)
    if [ "$now" -ge "$next" ]; then
        sample
        next=$((next + 60))
    fi
    if [ -n "$train" ] && [ "$now" -ge $((train + STOP_AFTER)) ]; then
        sample
        log "stopping the run: $STOP_AFTER s after the start of the training"
        stopped=1
        kill -TERM "$PERL"
        break
    fi
    sleep 5
done
wait "$WT"
code=$?
case $code in
    0) what="ended by itself" ;;
    130) what="stopped by this script" ;;
    137) what="ended by the memory guard ($MEM_KILL_GB GB)" ;;
    124) what="ended by the time cap of $CAP s (the training had not started or this script's stop failed)" ;;
    *) what="ended with an error" ;;
esac
log "run ends: exit=$code $what, stopped=$stopped"
log "swap at the end: $(swap)"
log "peak of the RSS samples: $(awk '/ sample rss_mb=/ {split($4, a, "="); if (a[2] + 0 > m) m = a[2] + 0} END {print m + 0}' "$LOG") MB"
