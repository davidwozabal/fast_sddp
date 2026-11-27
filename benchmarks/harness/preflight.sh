#!/usr/bin/env bash
# Checks that the machine is fit for timing runs before a batch starts (macOS, the load and git checks also
# on Linux). Prints what it finds and ends with "OK" (exit 0) or with the reasons it is not (exit 1).
#   CPU        idle share over a 10 s sample (needs >= MIN_IDLE percent, default 95) and the processes that
#              used more than 2 % of a core in it
#   load       the 1-minute load average (needs <= MAX_LOAD, default 1.0)
#   memory     swap in use and the system-wide memory free percentage (information only)
#   power      on AC power and Low Power Mode off (macOS)
#   background Spotlight indexing and a running Time Machine backup (macOS)
#   git        the commit the results will record, and whether the tree has uncommitted changes (the
#              runners record the commit and a dirty flag in every result, ALLOW_DIRTY=1 accepts it)
# Usage: harness/preflight.sh     Env: MIN_IDLE, MAX_LOAD, ALLOW_DIRTY, BENCH_ENV (harness/lib.sh)
BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$BENCH/harness/lib.sh"
MIN_IDLE=${MIN_IDLE:-95}
MAX_LOAD=${MAX_LOAD:-1.0}
problems=()
export_provenance
echo "machine: $(run_header)"

if [ "$(uname)" = Darwin ]; then
    sample=$(top -l 2 -s 10 -n 15 -o cpu -stats pid,cpu,command 2>/dev/null)
    second=$(printf '%s\n' "$sample" | awk '/^Processes:/ {n++} n == 2')
    idle=$(printf '%s\n' "$second" | awk -F'[ ,%]+' '/^CPU usage/ {for (i = 1; i <= NF; i++) if ($i == "idle") print $(i - 1)}')
    echo "CPU idle over 10 s: ${idle}%"
    printf '%s\n' "$second" | awk '/^PID/ {on = 1; next} on && $2 + 0 > 2 {printf "   %6s %5.1f%%  %s\n", $1, $2, substr($0, index($0, $3))}'
    awk -v i="$idle" -v m="$MIN_IDLE" 'BEGIN {exit !(i + 0 < m + 0)}' && problems+=("CPU idle ${idle}% < ${MIN_IDLE}%")
    echo "swap: $(sysctl -n vm.swapusage)"
    echo "memory: $(memory_pressure 2>/dev/null | tail -1)"
    power=$(pmset -g batt 2>/dev/null | head -1)
    echo "power: $power"
    case $power in *"AC Power"*) ;; *) problems+=("not on AC power");; esac
    lpm=$(pmset -g 2>/dev/null | awk '/lowpowermode/ {print $2}')
    echo "low power mode: ${lpm:-unknown}"
    [ "$lpm" = 1 ] && problems+=("Low Power Mode is on")
    if pgrep -x mds_stores >/dev/null && [ "$(ps -A -o %cpu=,comm= | awk '/mds_stores/ {s += $1} END {print int(s)}')" -gt 5 ]; then
        problems+=("Spotlight is indexing (mds_stores)")
    fi
    tm=$(tmutil status 2>/dev/null | awk -F' = ' '/Running/ {gsub(/;/, "", $2); print $2}')
    echo "Time Machine running: ${tm:-unknown}"
    [ "$tm" = 1 ] && problems+=("a Time Machine backup is running")
else
    top -b -n 2 -d 10 | awk '/^top -/ {n++} n == 2' | head -20
fi

load=$(loadavg | cut -d' ' -f1)
echo "load (1 min): $load"
awk -v l="$load" -v m="$MAX_LOAD" 'BEGIN {exit !(l + 0 > m + 0)}' && problems+=("load $load > $MAX_LOAD")

echo "git: commit $BENCH_COMMIT, uncommitted changes: $([ "$BENCH_DIRTY" = 1 ] && echo yes || echo no)"
[ "$BENCH_DIRTY" = 1 ] && [ "${ALLOW_DIRTY:-0}" != 1 ] && problems+=("uncommitted changes (commit first or set ALLOW_DIRTY=1)")

if [ ${#problems[@]} -eq 0 ]; then
    echo "OK: the machine looks idle"
    exit 0
fi
echo "NOT READY:"
for p in "${problems[@]}"; do echo "   - $p"; done
exit 1
