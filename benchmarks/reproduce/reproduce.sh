#!/usr/bin/env bash
# Reruns the computations behind the tables and figures of the paper. README.md next to this script says which step
# makes which table, how long each step took on the Apple M1 of the paper, and what a rerun repeats bit for bit.
# Usage: benchmarks/reproduce/reproduce.sh <step>...      (from any folder)
#   steps, in the order of "all": data timing fixed budget policy ablation scaling cv quickstart tables
# Env:
#   BENCH_RESULTS  the folder of the result files, default benchmarks/results_reproduce (with SMOKE=1
#                  benchmarks/results_smoke). The stored results of the paper, benchmarks/results_m1, are refused.
#   LIBS           the libraries to run, default "fast sddpjl msppy stopt"
#   DRY_RUN=1      lists every run with its command and runs nothing
#   SMOKE=1        every run short (2 iterations, budgets and checkpoints of seconds), to test the setup
#   ONLY=<regex>   only the runs whose result file (path below BENCH_RESULTS) matches, e.g. ONLY='^gas/'
#   FAST_PYTHON, MSPPY_PYTHON, JULIA, STOPT_BIN, BENCH_DATA, BENCH_ENV: as for the other drivers (../README.md)
# A run whose result file exists is skipped, so the script goes on where it stopped. Every run appends a start line
# with its command and an end line with its exit status to $BENCH_RESULTS/reproduce.log, and its output goes to
# $BENCH_RESULTS/logs/.
set -u -o pipefail
BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO=$(cd "$BENCH/.." && pwd)
cd "$BENCH" || exit 1
source harness/lib.sh
SMOKE=${SMOKE:-0}
DRY_RUN=${DRY_RUN:-0}
if [ "$SMOKE" = 1 ]; then default=$BENCH/results_smoke; else default=$BENCH/results_reproduce; fi
export BENCH_RESULTS=${BENCH_RESULTS:-$default}
case $(cd "$(dirname "$BENCH_RESULTS")" 2>/dev/null && pwd)/$(basename "$BENCH_RESULTS") in
    "$BENCH/results_m1") echo "reproduce: BENCH_RESULTS is the folder of the stored results" >&2; exit 2 ;;
esac
LIBS=${LIBS:-fast sddpjl msppy stopt}
# the runners of the other libraries read these (BENCH_ENV may set them without exporting them)
for v in MSPPY_PYTHON JULIA JULIA_PROJECT STOPT_BIN STOPT_WORK BENCH_DATA FAST_SDDP_PYTHON; do
    [ -n "${!v:-}" ] && export "${v?}"
done
FAST=${FAST_PYTHON:-python3}
DATA=${BENCH_DATA:-$BENCH/data}
STORED=$BENCH/results_m1
LOG=$BENCH_RESULTS/reproduce.log
WORK=$BENCH_RESULTS/logs                    # outputs, progress logs and guard records of the runs
mkdir -p "$WORK"
# SMOKE: short runs. SMOKE_IT goes into the environment of the runs that use the variants' iteration counts.
if [ "$SMOKE" = 1 ]; then SMOKE_IT=ITERS=2; SMOKE_STOPT="TMAX=10 ITERS=2"; SMOKE_INDEP=INDEP_MAX=2000
else SMOKE_IT=; SMOKE_STOPT=; SMOKE_INDEP=; fi
it() { if [ "$SMOKE" = 1 ]; then echo 2; else echo "$1"; fi; }           # an iteration count
secs() { if [ "$SMOKE" = 1 ]; then echo 10; else echo "$1"; fi; }        # a time budget in seconds
ckp() {                                                                  # a list of checkpoints in seconds
    if [ "$SMOKE" = 1 ]; then echo "$1" | awk -F, '{s = ""; for (i = 1; i <= NF; i++) s = s (i > 1 ? "," : "") 3 * i; print s}'
    else echo "$1"; fi
}
has() { case " $LIBS " in *" $1 "*) return 0 ;; esac; return 1; }
only() { [ -z "${ONLY:-}" ] || echo "$1" | grep -Eq -- "$ONLY"; }

# run <lib> <result file below BENCH_RESULTS> <cap in s> <command...>: the command under with_timeout, unless the
# result file exists or the library is not in LIBS. MEM_KILL_GB (with_timeout's memory watchdog) can be set per run.
run() {
    local lib=$1 file=$2 cap=$3; shift 3
    has "$lib" && only "$file" || return 0
    if [ -e "$BENCH_RESULTS/$file" ]; then
        [ "$DRY_RUN" = 1 ] && echo "exists  $file"
        return 0
    fi
    if [ "$DRY_RUN" = 1 ]; then printf 'run     %s <- ' "$file"; printf '%q ' "$@"; echo; return 0; fi
    local out
    out=$WORK/$(echo "${file%.json}" | tr / _).out
    echo "$(date '+%Y-%m-%dT%H:%M:%S') start $file: $*" >> "$LOG"
    with_timeout "$cap" "$@" < /dev/null > "$out" 2>&1
    local code=$?
    echo "$(date '+%Y-%m-%dT%H:%M:%S') end $file: exit $code$([ -e "$BENCH_RESULTS/$file" ] || echo ', no result file')" >> "$LOG"
}

# guarded <lib> <threads> <case> <variant> <tag> <cap> <env...> -- <runner...>: an SDDP.jl or MSPPy run under
# harness/footprint_guard.py (14 GB). A run that the guard ends writes no result file, so
# harness/salvage_progress.py makes one from its progress log (status MEMORY_LIMIT).
guarded() {
    local lib=$1 t=$2 c=$3 v=$4 tag=$5 cap=$6; shift 6
    local name file label prog guard envs=()
    if [ "$lib" = sddpjl ]; then name=sddpjl_gurobi_t${t}_$tag; else name=msppy_cvarfix_t${t}_$tag; fi
    file=$c/$v/$name.json
    label=${c}_${v}_$name
    prog=$WORK/$label.progress
    guard=$WORK/$label.guard
    while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
    if [ "$lib" = sddpjl ]; then envs+=(WARMUP=0 "PHASE_LOG=$prog"); else envs+=("PROGRESS_LOG=$prog"); fi
    MEM_KILL_GB=14 run "$lib" "$file" "$cap" "$FAST" harness/footprint_guard.py 14 "$guard" env "${envs[@]}" "$@"
    if has "$lib" && [ "$DRY_RUN" != 1 ] && [ ! -e "$BENCH_RESULTS/$file" ] && [ -e "$prog" ]; then
        "$FAST" harness/salvage_progress.py "$lib" "$c" "$v" "$t" "$tag" "$label" "$prog" "$guard" >> "$LOG" 2>&1
    fi
}

# measured <lib> <result file> <cap> <env...> -- <runner...>: a run whose peak memory reproduce/footprint.py records
# (driver.peak_footprint_mb), under harness/disk_guard.py (it ends a run once less than 20 GB of disk are free, since
# macOS swaps to the startup disk), with the memory guards off, so that runs larger than the RAM end normally.
measured() {
    local lib=$1 file=$2 cap=$3; shift 3
    local envs=() label
    label=$(echo "${file%.json}" | tr / _)
    while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
    MEM_KILL_GB=1000 run "$lib" "$file" "$cap" "$FAST" harness/disk_guard.py 20 "$WORK/$label.guard" \
        env "${envs[@]}" MEM_LIMIT_GB=1000 "$FAST" reproduce/footprint.py "$BENCH_RESULTS/$file" "$@"
}

plain() {   # a preparation step: printed with DRY_RUN, else run
    if [ "$DRY_RUN" = 1 ]; then printf 'prepare '; printf '%q ' "$@"; echo; return 0; fi
    echo "$(date '+%Y-%m-%dT%H:%M:%S') $*" >> "$LOG"
    "$@" >> "$LOG" 2>&1 || echo "$(date '+%Y-%m-%dT%H:%M:%S') failed: $*" >> "$LOG"
}

SMALL=("getting_started neutral" "getting_started cvar" "gas neutral" "gas cvar" "battery neutral" "battery cvar"
       "aggregate neutral" "aggregate cvar")
BRAZIL=("brazil_small neutral" "brazil_small cvar" "brazil50 neutral" "brazil50 cvar")
LARGE=("brazil_sa100 neutral" "portfolio100 cvar")

# ------------------------------------------------------------------ data: lattices, paths and the per-node exports
step_data() {
    local c
    [ -d "$DATA/msppy_sa100" ] || plain harness/fetch_sa100.sh
    for c in getting_started gas battery aggregate brazil_small brazil50 brazil_sa100 brazil_k1000 portfolio100 \
             portfolio100_m20_i50 brazil50_k10 brazil50_k20 brazil50_k100 brazil50_k200 brazil50_k500; do
        [ -e "$DATA/$c.fsl" ] || plain "$FAST" harness/prepare.py "$c"
    done
    has sddpjl || has msppy || has stopt || return 0
    for c in getting_started gas battery aggregate brazil_small brazil50 brazil_sa100 brazil_k1000 portfolio100 \
             portfolio100_m20_i50 brazil50_k10 brazil50_k200; do
        [ -e "$DATA/$c.sddpjl.json" ] || plain "$FAST" sddpjl/export.py "$c"
    done
}

# ------------------------------------------------------------------ timing: tab:ttt, the times of tab:app_fixed
step_timing() {
    local seed t spec solver c tag envs
    # fast-sddp: the variants' iteration counts, 4 and 1 threads, seeds 1-3 (as harness/timing.sh); the per-node cut
    # pools of the inventory case for the notes of tab:ablation
    for seed in 1 2 3; do for t in 4 1; do
        for spec in "getting_started neutral_pernode" "${SMALL[@]}" "${BRAZIL[@]}"; do
            set -- $spec
            run fast "$1/$2/fast_t${t}_time_s$seed.json" 3600 \
                env SEED=$seed $SMOKE_IT "$FAST" harness/run.py fast "$1" "$2" $t time_s$seed
        done
    done; done
    for seed in 1 2 3; do for spec in "${LARGE[@]}"; do for t in 4 1; do
        set -- $spec
        run fast "$1/$2/fast_t${t}_time_s$seed.json" 3600 \
            env SEED=$seed ITERS=$(it 300) "$FAST" harness/run.py fast "$1" "$2" $t time_s$seed
    done; done; done
    # SDDP.jl, 4 threads, Gurobi and HiGHS, seeds 1-3; Gurobi only on the two large cases, 300 iterations
    for seed in 1 2 3; do for spec in "${SMALL[@]}" "${BRAZIL[@]}"; do for solver in gurobi highs; do
        set -- $spec
        run sddpjl "$1/$2/sddpjl_${solver}_t4_time_s$seed.json" 7200 \
            env SEED=$seed $SMOKE_IT sddpjl/jl.sh 4 sddpjl/run_sddp.jl "$1" "$2" 4 time_s$seed $solver
    done; done; done
    for seed in 1 2 3; do for spec in "${LARGE[@]}"; do
        set -- $spec
        run sddpjl "$1/$2/sddpjl_gurobi_t4_time_s$seed.json" 7200 \
            env SEED=$seed ITERS=$(it 300) sddpjl/jl.sh 4 sddpjl/run_sddp.jl "$1" "$2" 4 time_s$seed gurobi
    done; done
    # MSPPy, serial, tie-safe CVaR cuts: seed 1; on the two Brazilian cases the unseeded runs of the paper (time1)
    for spec in "${SMALL[@]}"; do
        set -- $spec
        run msppy "$1/$2/msppy_cvarfix_t1_time_s1.json" 7200 \
            env SEED=1 CVAR_FIX=1 $SMOKE_IT msppy/run.sh "$1" "$2" 1 time_s1
    done
    for spec in "${LARGE[@]}"; do
        set -- $spec
        run msppy "$1/$2/msppy_cvarfix_t1_time_s1.json" 7200 \
            env SEED=1 ITERS=$(it 300) CVAR_FIX=1 msppy/run.sh "$1" "$2" 1 time_s1
    done
    for spec in "${BRAZIL[@]}"; do
        set -- $spec
        run msppy "$1/$2/msppy_cvarfix_t1_time1.json" 7200 env CVAR_FIX=1 $SMOKE_IT msppy/run.sh "$1" "$2" 1 time1
    done
    # StOpt, 4 threads: NSIM = 1 at the variants' iteration counts and the sweeps over NSIM, with the targets and time
    # caps of the paper's runs, which the stored files record (reproduce/stopt_configs.py)
    has stopt || return 0
    while read -r c tag envs; do
        run stopt "$c/neutral/stopt_t4_$tag.json" 9000 env $envs $SMOKE_STOPT stopt/run_stopt.sh "$c" neutral 4 "$tag"
    done < <("$FAST" reproduce/stopt_configs.py "$STORED" getting_started gas battery aggregate brazil_small brazil50)
}

# ------------------------------------------------------------------ fixed: the peak memory of tab:app_fixed
FIXED=("getting_started neutral 200" "getting_started cvar 300" "gas neutral 200" "gas cvar 1500" "battery neutral 300"
       "battery cvar 1000" "aggregate neutral 500" "aggregate cvar 800" "brazil_small neutral 600" "brazil_small cvar 600"
       "brazil50 neutral 300" "brazil50 cvar 200" "brazil_sa100 neutral 300" "portfolio100 cvar 300")
step_fixed() {
    local spec seed t
    # the iterations of the table's rows, 4 threads (MSPPy serial), seeds 1-3 (MSPPy seed 1)
    for spec in "${FIXED[@]}"; do for seed in 1 2 3; do
        set -- $spec
        measured fast "$1/$2/fast_t4_b11_fixed_s$seed.json" 1800 SEED=$seed ITERS=$(it $3) -- \
            "$FAST" harness/run.py fast "$1" "$2" 4 b11_fixed_s$seed
    done; done
    for spec in "${FIXED[@]}"; do for seed in 1 2 3; do
        set -- $spec
        measured sddpjl "$1/$2/sddpjl_gurobi_t4_b11_fixed_s$seed.json" 3600 SEED=$seed ITERS=$(it $3) \
            "PHASE_LOG=$WORK/$1_$2_sddpjl_b11_fixed_s$seed.progress" -- sddpjl/jl.sh 4 sddpjl/run_sddp.jl "$1" "$2" 4 b11_fixed_s$seed gurobi
    done; done
    for spec in "${FIXED[@]}"; do
        set -- $spec
        measured msppy "$1/$2/msppy_cvarfix_t1_b11_fixed_s1.json" 7200 SEED=1 ITERS=$(it $3) CVAR_FIX=1 \
            "PROGRESS_LOG=$WORK/$1_$2_msppy_b11_fixed_s1.progress" -- msppy/run.sh "$1" "$2" 1 b11_fixed_s1
    done
    # the portfolio case with 1,000 nodes per stage, 100 iterations; SDDP.jl and MSPPy outgrow 14 GB
    for seed in 1 2 3; do
        for t in 4 1; do
            run fast "portfolio100_m20_i50/cvar/fast_t${t}_fix100_s$seed.json" 3600 env SEED=$seed ITERS=$(it 100) NOSIM=1 \
                "$FAST" reproduce/footprint.py "$BENCH_RESULTS/portfolio100_m20_i50/cvar/fast_t${t}_fix100_s$seed.json" \
                "$FAST" harness/run.py fast portfolio100_m20_i50 cvar $t fix100_s$seed
        done
        guarded sddpjl 4 portfolio100_m20_i50 cvar fix100_s$seed 7200 SEED=$seed ITERS=$(it 100) NOSIM=1 -- \
            sddpjl/jl.sh 4 sddpjl/run_sddp.jl portfolio100_m20_i50 cvar 4 fix100_s$seed gurobi
        [ $seed = 1 ] && guarded msppy 1 portfolio100_m20_i50 cvar fix100_s1 7200 SEED=1 ITERS=$(it 100) NOSIM=1 CVAR_FIX=1 -- \
            msppy/run.sh portfolio100_m20_i50 cvar 1 fix100_s1
    done
}

# ------------------------------------------------------------------ budget: fig:bounds, references of tab:policy
step_budget() {
    local spec v b solver n prog_j prog_m
    # Brazil 120, 1,200 s, both variants, and Brazil 24, 300 s, risk neutral (as harness/brazil_budget.sh)
    for spec in "brazil50 neutral 1200" "brazil50 cvar 1200" "brazil_small neutral 300"; do
        set -- $spec
        v=$2; b=$3
        run fast "$1/$v/fast_t4_budget${b}_s1.json" $((b + 1800)) \
            env TIME_LIMIT=$(secs $b) SEED=1 "$FAST" harness/run.py fast "$1" $v 4 budget${b}_s1
        run msppy "$1/$v/msppy_cvarfix_t1_budget${b}_s1.json" $((b + 1800)) \
            env TIME_LIMIT=$(secs $b) SEED=1 CVAR_FIX=1 msppy/run.sh "$1" $v 1 budget${b}_s1
    done
    # SDDP.jl on Brazil 120 with CVaR (its risk-neutral budgets come from its policy runs, step policy)
    for solver in gurobi highs; do
        run sddpjl "brazil50/cvar/sddpjl_${solver}_t4_budget1200_s1.json" 2100 \
            env SEED=1 TIME_LIMIT=$(secs 1200) sddpjl/jl.sh 4 sddpjl/run_sddp.jl brazil50 cvar 4 budget1200_s1 $solver
    done
    # Brazil SA100, one hour; StOpt: a pilot of 300 s with 400, 800 and 1,600 forward paths, then one hour with 400,
    # the number that the pilot of the paper chose
    run fast brazil_sa100/neutral/fast_t4_budget3600_s1.json 5400 \
        env TIME_LIMIT=$(secs 3600) SEED=1 "$FAST" harness/run.py fast brazil_sa100 neutral 4 budget3600_s1
    run msppy brazil_sa100/neutral/msppy_cvarfix_t1_budget3600_s1.json 5400 \
        env TIME_LIMIT=$(secs 3600) SEED=1 CVAR_FIX=1 msppy/run.sh brazil_sa100 neutral 1 budget3600_s1
    for n in 400 800 1600; do
        run stopt brazil_sa100/neutral/stopt_t4_pilot300_nsim$n.json 2100 \
            env NSIM=$n TMAX=$(secs 300) ITERS=$(it 1000000) INTERVAL=1 stopt/run_stopt.sh brazil_sa100 neutral 4 pilot300_nsim$n
    done
    run stopt brazil_sa100/neutral/stopt_t4_budget3600_nsim400.json 5400 \
        env NSIM=400 TMAX=$(secs 3600) ITERS=$(it 1000000) INTERVAL=1 stopt/run_stopt.sh brazil_sa100 neutral 4 budget3600_nsim400
    # SDDP.jl and MSPPy on Brazil SA100 for fig:bounds: one hour without a memory guard, then cut at the first iteration
    # whose physical footprint exceeds 14 GB (harness/footprint_cut.py, from the footprints in the progress logs)
    local prog_j=$WORK/brazil_sa100_neutral_gurobi_b11_budget3600_s1.progress
    local prog_m=$WORK/brazil_sa100_neutral_msppy_b11_budget3600_s1.progress
    measured sddpjl brazil_sa100/neutral/sddpjl_gurobi_t4_b11_budget3600_s1.json 7200 SEED=1 TIME_LIMIT=$(secs 3600) \
        "PHASE_LOG=$prog_j" -- sddpjl/jl.sh 4 sddpjl/run_sddp.jl brazil_sa100 neutral 4 b11_budget3600_s1 gurobi
    measured msppy brazil_sa100/neutral/msppy_cvarfix_t1_b11_budget3600_s1.json 7200 SEED=1 TIME_LIMIT=$(secs 3600) CVAR_FIX=1 \
        "PROGRESS_LOG=$prog_m" -- msppy/run.sh brazil_sa100 neutral 1 b11_budget3600_s1
    for spec in "sddpjl sddpjl_gurobi_t4 $prog_j" "msppy msppy_cvarfix_t1 $prog_m"; do
        set -- $spec
        has $1 && only "footprint_cut/brazil_sa100/neutral/$2_b11_budget3600_s1.json" || continue
        [ -e "$BENCH_RESULTS/footprint_cut/brazil_sa100/neutral/$2_b11_budget3600_s1.json" ] && continue
        [ -e "$BENCH_RESULTS/brazil_sa100/neutral/$2_b11_budget3600_s1.json" ] || [ "$DRY_RUN" = 1 ] || continue
        plain "$FAST" harness/footprint_cut.py "$BENCH_RESULTS/brazil_sa100/neutral/$2_b11_budget3600_s1.json" "$3" \
            "$BENCH_RESULTS/footprint_cut/brazil_sa100/neutral/$2_b11_budget3600_s1.json"
    done
    # Brazil 120 with 1,000 nodes per stage, one hour: the seconds per iteration of tab:app_scaling, and its memory
    run fast brazil_k1000/neutral/fast_t4_budget3600_s1.json 5400 \
        env TIME_LIMIT=$(secs 3600) SEED=1 "$FAST" harness/run.py fast brazil_k1000 neutral 4 budget3600_s1
    measured fast brazil_k1000/neutral/fast_t4_b11_budget3600_s1.json 7200 SEED=1 TIME_LIMIT=$(secs 3600) -- \
        "$FAST" harness/run.py fast brazil_k1000 neutral 4 b11_budget3600_s1
    # the portfolio case with 1,000 nodes per stage, one hour (fast-sddp's run has the tag nodes_s1)
    run fast portfolio100_m20_i50/cvar/fast_t4_nodes_s1.json 4500 env SEED=1 TIME_LIMIT=$(secs 3600) SIM=1 TRADES=1 \
        "$FAST" harness/run.py fast portfolio100_m20_i50 cvar 4 nodes_s1
    guarded sddpjl 4 portfolio100_m20_i50 cvar budget3600_s1 7200 SEED=1 TIME_LIMIT=$(secs 3600) -- \
        sddpjl/jl.sh 4 sddpjl/run_sddp.jl portfolio100_m20_i50 cvar 4 budget3600_s1 gurobi
    guarded msppy 1 portfolio100_m20_i50 cvar budget3600_s1 7200 SEED=1 TIME_LIMIT=$(secs 3600) CVAR_FIX=1 -- \
        msppy/run.sh portfolio100_m20_i50 cvar 1 budget3600_s1
}

# ------------------------------------------------------------------ policy: tab:policy
step_policy() {
    local spec solver c ck cap
    for spec in "brazil_small 60,300 1500" "brazil50 300,1200 3000" "brazil_sa100 300,3600 5400"; do
        set -- $spec
        c=$1; ck=$(ckp "$2"); cap=$3
        run fast "$c/neutral/fast_t4_policy_s1.json" $cap \
            env CHECKPOINTS=$ck SEED=1 "$FAST" harness/run.py fast $c neutral 4 policy_s1
        for solver in gurobi highs; do
            [ $c = brazil_sa100 ] && [ $solver = highs ] && continue
            run sddpjl "$c/neutral/sddpjl_${solver}_t4_policy_s1.json" $cap \
                env SEED=1 CHECKPOINTS=$ck sddpjl/jl.sh 4 sddpjl/run_sddp.jl $c neutral 4 policy_s1 $solver
        done
        run msppy "$c/neutral/msppy_cvarfix_t1_policy_s1.json" $cap \
            env CHECKPOINTS=$ck SEED=1 CVAR_FIX=1 msppy/run.sh $c neutral 1 policy_s1
    done
    # StOpt with the number of forward paths per checkpoint of the paper
    for spec in "brazil_small 160 60 1260" "brazil_small 1280 300 1500" "brazil50 800 300,1200 3000" \
                "brazil_sa100 400 300,3600 5400"; do
        set -- $spec
        run stopt "$1/neutral/stopt_t4_policy_s1_nsim$2.json" $4 env CHECKPOINTS=$(ckp "$3") SEED=1 NSIM=$2 \
            ITERS=$(it 1000000) INTERVAL=1 stopt/run_stopt.sh "$1" neutral 4 policy_s1_nsim$2
    done
    # SDDP.jl's risk-neutral time budgets: its policy runs up to the last checkpoint (the paper's procedure)
    if has sddpjl; then
        for c in brazil_small brazil50 brazil_sa100; do
            [ -e "$BENCH_RESULTS/$c/neutral/sddpjl_gurobi_t4_policy_s1.json" ] || [ "$DRY_RUN" = 1 ] || continue
            plain "$FAST" harness/sddpjl_budget_from_policy.py $c
        done
    fi
}

# ------------------------------------------------------------------ ablation: tab:ablation (as harness/ablation.sh)
abl_opts() {
    case $1 in
        default) echo '{}' ;;
        pnb0) echo '{"per_node_basis": false}' ;;
        cutsoff) echo '{"cut_selection": "off"}' ;;
        dominance) echo '{"cut_selection": "dominance"}' ;;
        activity) echo '{"cut_selection": "activity"}' ;;
        scr0) echo '{"lp_options": {"scale_cut_rows": false}}' ;;
        steep) echo '{"lp_options": {"steepest_edge": true}}' ;;
        scaling) echo '{"lp_options": {"scaling": true}}' ;;
        replay) echo '{"replay_interval": 20, "replay_batch_size": 50, "replay_selection": "worst"}' ;;
        icr256) echo '{"lp_options": {"initial_cut_rows": 256}}' ;;
    esac
}
step_ablation() {
    local seed c s
    for seed in 1 2 3; do for c in gas aggregate brazil_small brazil50; do
        for s in default pnb0 cutsoff dominance activity scr0 steep scaling replay icr256; do
            run fast "$c/neutral/fast_t4_abl_${s}_s$seed.json" 3600 \
                env SEED=$seed "FAST_OPTS=$(abl_opts $s)" $SMOKE_IT "$FAST" harness/run.py fast $c neutral 4 abl_${s}_s$seed
        done
    done; done
}

# ------------------------------------------------------------------ scaling: tab:app_scaling
step_scaling() {
    local k c t files
    for k in 10 20 50 100 200 500; do
        c=brazil50_k$k; [ $k = 50 ] && c=brazil50
        run fast "$c/neutral/fast_t4_scale_s1.json" 3600 \
            env SEED=1 NOSIM=1 ITERS=$(it 100) "$FAST" harness/run.py fast $c neutral 4 scale_s1
    done
    for c in gas brazil_small brazil50; do
        files=()
        for t in 1 2 4 8; do
            run fast "$c/neutral/fast_t${t}_thr_s1.json" 3600 \
                env SEED=1 NOSIM=1 $SMOKE_IT "$FAST" harness/run.py fast $c neutral $t thr_s1
            files+=("$BENCH_RESULTS/$c/neutral/fast_t${t}_thr_s1.json")
        done
        if has fast && [ "$DRY_RUN" != 1 ] && [ -e "${files[3]}" ]; then
            echo "threads $c: $("$FAST" harness/compare_bounds.py "${files[@]}" 2>&1)" >> "$LOG"
        fi
    done
    # SDDP.jl with Gurobi at K = 10, 50, 200, 50 iterations: the runs on the idle machine, folder batch7_repeat/
    for c in brazil50_k10 brazil50 brazil50_k200; do
        run sddpjl "batch7_repeat/$c/neutral/sddpjl_gurobi_t4_scale_s1.json" 1800 env SEED=1 NOSIM=1 ITERS=$(it 50) \
            "BENCH_RESULTS=$BENCH_RESULTS/batch7_repeat" sddpjl/jl.sh 4 sddpjl/run_sddp.jl $c neutral 4 scale_s1 gurobi
    done
    # SDDP.jl with 1,000 nodes per stage: one iteration, stopped 47 minutes after the training starts
    if has sddpjl && only k1000_iter1/k1000.log && ! grep -q ' run ends: ' "$BENCH_RESULTS/k1000_iter1/k1000.log" 2>/dev/null; then
        if [ "$SMOKE" = 1 ]; then
            plain env GATE=0 OUT="$BENCH_RESULTS/k1000_iter1" CASE=brazil50_k10 STOP_AFTER=20 reproduce/sddpjl_k1000.sh
        else
            plain env GATE=0 OUT="$BENCH_RESULTS/k1000_iter1" reproduce/sddpjl_k1000.sh
        fi
    fi
}

# ------------------------------------------------------------------ cv: tab:cv (harness/run_rules.py)
# One training run per case and seed evaluates several stopping rules, each as a run with that rule alone would.
# The paper's control-variate rules ran in a training of their own (prefix b10_), the classic rules in another
# (b12_, Brazil 120 at 1 % b12p1_). The training does not depend on the rules, so a rule's file is the same whichever
# other rules a training checks: b10_ here checks the control-variate rules only (the paper's run also checked
# classic rules, which spent the error probability over the tests then and are not in the table).
rules() {   # prefix case seed rules max_iterations window [env...]
    local prefix=$1 c=$2 seed=$3 r=$4 mi=$5 w=$6; shift 6
    [ "$SMOKE" = 1 ] && mi=30
    MEM_KILL_GB=14 run fast "$c/neutral/fast_t4_${prefix}rules_s$seed.json" $((2 * 28800 + 14400)) \
        env SEED=$seed RULES=$r TIME_LIMIT=$(secs 28800) ${mi:+MAX_ITERS=$mi} "FAST_OPTS={\"window_size\": $w}" NOSIM=0 \
        INDEP_EVAL=1 $SMOKE_INDEP MEM_FOOTPRINT_GB=14 SAVE_STATE=0 "$@" "$FAST" harness/run_rules.py $c neutral 4 $prefix
}
CV_SMALL=("getting_started 1000" "gas 1000" "battery 1500" "aggregate 2500")
step_cv() {
    local seed spec
    for seed in 1 2 3 4 5 6 7 8 9 10; do for spec in "${CV_SMALL[@]}"; do
        set -- $spec; rules b10_ $1 $seed 1:0.05,1:0.01 $2 20
    done; done
    for seed in 1 2 3 4 5 6 7 8 9 10; do rules b10_ brazil_small $seed 1:0.05,1:0.01 3000 100; done
    for seed in 1 2 3; do
        rules b10_ brazil50 $seed 1:0.05,1:0.01 "" 100
        rules b10_ brazil_k1000 $seed 1:0.05 "" 100
    done
    for seed in 1 2 3 4 5 6 7 8 9 10; do for spec in "${CV_SMALL[@]}"; do
        set -- $spec; rules b12_ $1 $seed 0:0.05,0:0.01 $2 20 TEST_CHANGE=1
    done; done
    for seed in 1 2 3 4 5 6 7 8 9 10; do rules b12_ brazil_small $seed 0:0.05,0:0.01 3000 100 TEST_CHANGE=1; done
    for seed in 1 2 3; do rules b12_ brazil50 $seed 0:0.05 "" 100 TEST_CHANGE=1; done
    for seed in 1 2 3; do rules b12_ brazil_k1000 $seed 0:0.05 "" 100 TEST_CHANGE=1; done
    for seed in 1 2 3; do rules b12p1_ brazil50 $seed 0:0.01 "" 100 TEST_CHANGE=1; done
}

# ------------------------------------------------------------------ quickstart: fig:quickstart (Section 3.7)
step_quickstart() {
    has fast && only figures/quickstart.pdf || return 0
    mkdir -p "$BENCH_RESULTS/figures"
    if [ "$DRY_RUN" = 1 ]; then echo "run     figures/quickstart.pdf <- figures/make_quickstart_figure.py"; return 0; fi
    (cd "$BENCH_RESULTS/figures" && PYTHONPATH="$REPO/python" "$FAST" "$BENCH/figures/make_quickstart_figure.py") \
        > "$BENCH_RESULTS/figures/quickstart.txt" 2>&1
    echo "$(date '+%Y-%m-%dT%H:%M:%S') quickstart: exit $?, figures/quickstart.txt" >> "$LOG"
}

# ------------------------------------------------------------------ tables: the tables, fig:bounds, the comparison
step_tables() {
    [ "$DRY_RUN" = 1 ] && { echo "tables, fig:bounds and the comparison with the stored results"; return 0; }
    mkdir -p "$BENCH_RESULTS/tables" "$BENCH_RESULTS/figures"
    "$FAST" -I tables/make_tables.py --out "$BENCH_RESULTS/tables" > "$BENCH_RESULTS/tables/make_tables.txt" 2>&1
    (cd "$BENCH_RESULTS/figures" && "$FAST" -I "$BENCH/figures/make_bounds_figure.py" "$BENCH_RESULTS") \
        > "$BENCH_RESULTS/figures/bounds.txt" 2>&1
    "$FAST" -I reproduce/compare.py --rerun "$BENCH_RESULTS" --stored "$STORED" --tables | tee "$BENCH_RESULTS/compare.txt"
}

[ $# -gt 0 ] || { sed -n '2,15p' "$0"; exit 2; }
steps=("$@")
[ "$1" = all ] && steps=(data timing fixed budget policy ablation scaling cv quickstart tables)
for s in "${steps[@]}"; do
    case $s in data|timing|fixed|budget|policy|ablation|scaling|cv|quickstart|tables) ;;
        *) echo "reproduce: unknown step $s" >&2; exit 2 ;; esac
done
keep_awake
export_provenance
[ "$DRY_RUN" = 1 ] || echo "$(date '+%Y-%m-%dT%H:%M:%S') steps ${steps[*]}, libraries $LIBS$([ "$SMOKE" = 1 ] && echo ', smoke'): $(run_header)" >> "$LOG"
for s in "${steps[@]}"; do
    [ "$DRY_RUN" = 1 ] && echo "# step $s"
    step_$s
done
[ "$DRY_RUN" = 1 ] || echo "$(date '+%Y-%m-%dT%H:%M:%S') done: $(run_header)" >> "$LOG"
