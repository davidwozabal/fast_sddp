# Helpers shared by the timing and correctness drivers (sourced, Linux and macOS).
#   BENCH_ENV    a file to source first with the machine's paths (FAST_PYTHON, MSPPY_PYTHON, JULIA, STOPT_*),
#                default ~/sddp-bench/env.sh when it exists
#   with_timeout <seconds> <command...>   GNU timeout where available (Linux), else a perl watchdog that
#                ends the command's process group (MSPPy's workers included), exit status 124 on timeout.
#                The perl watchdog also ends the group when its resident memory (ps) exceeds MEM_KILL_GB
#                (default 14), exit status 137: a last resort behind the runners' own memory guard
#                (MEM_LIMIT_GB, default 12, which stops a training cleanly), for example while a model is built
#   loadavg      the 1, 5 and 15 minute load averages
#   keep_awake   macOS: no idle or system sleep while the calling driver runs (caffeinate). The display may
#                sleep, which keeps WindowServer quiet
#   run_header   one line with date, commit (+dirty), load and machine, for the driver logs
#   export_provenance   exports BENCH_COMMIT and BENCH_DIRTY, which the runners copy into every result file
#   skip_case <case>    true if <case> is in SKIP_CASES (space-separated case names the drivers leave out)
_bench_env=${BENCH_ENV:-$HOME/sddp-bench/env.sh}
# shellcheck disable=SC1090
[ -f "$_bench_env" ] && source "$_bench_env"
_BENCH_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

with_timeout() {
    local secs=$1; shift
    if command -v timeout >/dev/null 2>&1; then timeout "$secs" "$@"; return; fi
    perl -MPOSIX=WNOHANG -MTime::HiRes=time -e '
        my $secs = shift;
        my $limit_kb = ($ENV{MEM_KILL_GB} || 14) * 1048576;
        my ($done, $status) = (0, 0);
        my $pid = fork() // die "fork: $!";
        if ($pid == 0) { setpgrp(0, 0); exec { $ARGV[0] } @ARGV or exit 127; }
        # The end of the command wakes the wait below through a pipe, also when it ends before the wait.
        pipe(my $rd, my $wr) or die "pipe: $!";
        sub reap { if (!$done && waitpid($pid, WNOHANG) > 0) { ($done, $status) = (1, $?); syswrite($wr, "x"); } }
        sub group_kb {          # resident memory of the process group in KB, -1 if it has no process left
            my ($kb, $n) = (0, 0);
            for (`ps -A -o pgid=,rss=`) { my ($g, $r) = split; if (defined $r && $g == $pid) { $kb += $r; $n++ } }
            return $n ? $kb : -1;
        }
        # TERM to the group, then KILL once the group is empty or after 20 s. Waiting for the whole group lets
        # a nested with_timeout in it end its own group first (a run started by a driver that is ended).
        sub finish {
            my $code = shift;
            kill "TERM", -$pid;
            for (1 .. 200) { reap(); last if group_kb() < 0; select(undef, undef, undef, 0.1); }
            kill "KILL", -$pid; exit $code;
        }
        $SIG{CHLD} = \&reap;
        $SIG{INT} = $SIG{TERM} = sub { finish(130) };
        my $end = time + $secs;
        while (1) {
            reap();
            exit($status & 127 ? 128 + ($status & 127) : $status >> 8) if $done;
            finish(124) if time >= $end;
            my $kb = group_kb();
            if ($kb > $limit_kb) {
                print STDERR "with_timeout: process group $pid uses $kb KB, above MEM_KILL_GB; ended\n";
                finish(137);
            }
            my $wait = $end - time;
            $wait = 5 if $wait > 5;
            my $rin = "";
            vec($rin, fileno($rd), 1) = 1;
            select($rin, undef, undef, $wait) if $wait > 0;
        }
    ' "$secs" "$@"
}

loadavg() {
    if [ -r /proc/loadavg ]; then cut -d' ' -f1-3 /proc/loadavg
    else sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1, $2, $3}'; fi
}

keep_awake() {
    command -v caffeinate >/dev/null 2>&1 && { caffeinate -ims -w $$ & }
    return 0
}

export_provenance() {
    BENCH_COMMIT=$(git -C "$_BENCH_REPO" rev-parse HEAD 2>/dev/null || echo unknown)
    # the result folders do not count: the drivers append to their tracked logs during a batch
    if [ -n "$(git -C "$_BENCH_REPO" status --porcelain --untracked-files=no -- . ':(exclude)benchmarks/results' ':(exclude)benchmarks/results_m1' 2>/dev/null)" ]; then
        BENCH_DIRTY=1; else BENCH_DIRTY=0; fi
    export BENCH_COMMIT BENCH_DIRTY
}

skip_case() {
    [[ " ${SKIP_CASES:-} " == *" $1 "* ]]
}

run_header() {
    local cpu
    cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2-)
    echo "$(date '+%Y-%m-%dT%H:%M:%S%z') commit ${BENCH_COMMIT:-?}$([ "$BENCH_DIRTY" = 1 ] && echo '+dirty') load $(loadavg) host $(hostname -s) cpu ${cpu# }${SKIP_CASES:+ skip $SKIP_CASES}"
}
