# Runs one benchmark configuration with SDDP.jl and writes a result JSON in the harness schema.
# Usage (from benchmarks/): sddpjl/jl.sh N sddpjl/run_sddp.jl <case> <variant> <threads> <tag> <solver>
#   (or: julia --project=<benchmarks>/sddpjl --threads=N run_sddp.jl ...); solver: clp (default), highs or
#   gurobi (needs a Gurobi licence; Gurobi_jll ships the library)
#   reads BENCH_DATA/<case>.sddpjl.json and <case>.variants.json (written by export.py); ITERS=<n> overrides
#   the variant's iteration count; the result goes to BENCH_RESULTS/<case>/<variant>/sddpjl_<solver>_t<N>_<tag>.json
#   SEED=<n>: Random.seed!(n) before the warm-up and before the training (recorded as "seed")
#   TIME_LIMIT=<s>: time budget (SDDP.jl's time_limit, no iteration limit); the summary keeps every row, and
#   the policy evaluation is skipped unless SIM=1 (NOSIM=1 skips it always)
#   CHECKPOINTS=<s,...>: policy values at equal training time: SDDP.train with the time left to the next checkpoint,
#   the policy evaluation on the common paths, SDDP.train again on the same model (it keeps the cuts), and so on.
#   "checkpoints" has one entry per checkpoint (the fields of harness/common.py's checkpoint_record, with the
#   per-path costs), status "checkpoints", no final evaluation
#   MEM_LIMIT_GB=<g>: memory guard (default 12), a stopping rule on the peak RSS: status MEMORY_LIMIT
#   WARMUP=0: no warm-up model (see below); PRINT_LEVEL=<n>: SDDP.train's print_level of the training
#   PHASE_LOG=<file>: one line per phase appended to the file and flushed at once, so a kill loses nothing: date, Unix
#   time, the phase, the peak RSS so far and the physical footprint now (macOS; harness/salvage_progress.py reads
#   the iteration ends of a run that harness/footprint_guard.py ended). Phases: process, build and training start, every forward pass and iteration
#   end (SDDP.jl's callbacks), training end, result written. With SDDP.Threaded train returns only when every thread has
#   finished the iteration it is in, so only these lines show when the first iteration ended. Changes no computation.
#   The summary has a row for every iteration, with its LP solves (SDDP.jl's total_solves).
# Performance settings (the settings of SDDP.jl's documentation on performance, always on, not an
# option): JuMP direct mode (direct_mode = true, except with Clp, which has no incremental interface) and no numerical
# stability report (run_numerical_stability_report = false) in every SDDP.train, warm-up and checkpoints included.
# Everything else stays at SDDP.jl's defaults. Direct mode keeps no copy of a subproblem, so SDDP.jl's default recovery
# from numerical difficulties (reset the optimizer and solve again) only warns; recover_cb clears the solver's state
# and solves again instead. Every result records them in "settings" and counts its recoveries.
const T_START = time()
const PHASE_LOG = get(ENV, "PHASE_LOG", "")
# The physical footprint of this process in MB (top's MEM: the resident memory plus what macOS has compressed or swapped
# out, harness/common.py footprint_mb): proc_pid_rusage with RUSAGE_INFO_V2, ri_phys_footprint at byte offset 72. NaN
# where it cannot be read (not macOS).
function footprint_mb()
    Sys.isapple() || return NaN
    buf = zeros(UInt8, 512)
    ccall(:proc_pid_rusage, Cint, (Cint, Cint, Ptr{UInt8}), getpid(), 2, buf) == 0 || return NaN
    return Float64(reinterpret(UInt64, buf[73:80])[1]) / 2^20
end
jsonnum(x) = isfinite(x) ? x : nothing
function phase(what)
    isempty(PHASE_LOG) && return
    now = time()
    line = string(Libc.strftime("%Y-%m-%dT%H:%M:%S%z", now), " ", floor(Int, now), " ", what,
                  " (peak RSS ", round(Int, Sys.maxrss() / 2^20), " MB, footprint ", round(Int, footprint_mb()), " MB)\n")
    # O_APPEND and no buffer: one write per line, which other threads and the driver cannot overwrite (open(file, "a")
    # seeks to the end and can)
    fs = Base.Filesystem
    f = fs.open(PHASE_LOG, fs.JL_O_WRONLY | fs.JL_O_CREAT | fs.JL_O_APPEND, 0o644)
    write(f, line)
    close(f)
    return
end
phase("process starts pid=$(getpid())")
using SDDP, JuMP, JSON3, Random
import Clp, HiGHS

case, variant, nthreads, tag = ARGS[1], ARGS[2], parse(Int, ARGS[3]), ARGS[4]
solver = length(ARGS) >= 5 ? ARGS[5] : "clp"
if solver == "gurobi"
    import Gurobi
end
envdir(name, default) = (v = get(ENV, name, ""); isempty(v) ? default : v)
const BENCH = normpath(joinpath(@__DIR__, ".."))                  # benchmarks/
const DATA = envdir("BENCH_DATA", joinpath(BENCH, "data"))
const RESULTS = envdir("BENCH_RESULTS", joinpath(BENCH, "results"))

# Commit, machine and load of the run, stored as "provenance" in the result (as harness/common.py does for the
# Python runners): BENCH_COMMIT / BENCH_DIRTY from the drivers (harness/lib.sh), else from git.
function provenance()
    git(args...) = try readchomp(pipeline(`git -C $(joinpath(BENCH, "..")) $args`; stderr = devnull)) catch; "" end
    commit = get(ENV, "BENCH_COMMIT", "")
    isempty(commit) && (commit = git("rev-parse", "HEAD"))
    dirty = get(ENV, "BENCH_DIRTY", "")
    isempty(dirty) && (dirty = isempty(git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)benchmarks/results",
                                        ":(exclude)benchmarks/results_m1")) ? "0" : "1")
    return Dict{String,Any}("commit" => isempty(commit) ? "unknown" : commit, "dirty" => dirty == "1",
                            "host" => gethostname(), "platform" => string(Sys.KERNEL, " ", Sys.MACHINE),
                            "cpu" => Sys.cpu_info()[1].model, "cpus" => length(Sys.cpu_info()), "julia" => string(VERSION),
                            "date" => Libc.strftime("%Y-%m-%dT%H:%M:%S%z", time()),
                            "loadavg_start" => round.(Sys.loadavg(), digits = 2))
end
base = joinpath(DATA, case)
# The export as plain named tuples and vectors: indexing a JSON3 array walks it (cost linear in the index),
# which made building a model quadratic in the nodes per stage (K = 1000: more than 50 minutes).
native(x::JSON3.Object) = NamedTuple{Tuple(Symbol(k) for k in keys(x))}(Tuple(native(v) for v in values(x)))
native(x::JSON3.Array) = [native(v) for v in x]
native(x) = x
data = native(JSON3.read(read(base * ".sddpjl.json", String)))
vopts = JSON3.read(read(base * ".variants.json", String))[Symbol(variant)]
iters = haskey(ENV, "ITERS") ? parse(Int, ENV["ITERS"]) : Int(vopts.iterations)
seed = haskey(ENV, "SEED") ? parse(Int, ENV["SEED"]) : nothing
time_limit = haskey(ENV, "TIME_LIMIT") ? parse(Float64, ENV["TIME_LIMIT"]) : nothing
checkpoints = sort(parse.(Float64, split(get(ENV, "CHECKPOINTS", ""), ","; keepempty = false)))
isempty(checkpoints) || time_limit === nothing || error("CHECKPOINTS and TIME_LIMIT exclude each other")
nosim = get(ENV, "NOSIM", "0") == "1" || (time_limit !== nothing && get(ENV, "SIM", "0") != "1")

# Memory guard: stops the training after the iteration in which the peak RSS exceeds the limit.
struct MemoryLimit <: SDDP.AbstractStoppingRule
    bytes::Float64
end
SDDP.stopping_rule_status(::MemoryLimit) = :memory_limit
SDDP.convergence_test(::SDDP.PolicyGraph, ::Vector{SDDP.Log}, rule::MemoryLimit) = Sys.maxrss() > rule.bytes
const MEM_RULE = MemoryLimit(parse(Float64, get(ENV, "MEM_LIMIT_GB", "12")) * 2^30)

const T = Int(data.T)
const K = Int.(collect(data.K))
const maximize = Bool(data.maximize)
const NSLOT = Int(data.num_slots)
gamma = haskey(vopts.fast, :discount_factor) ? Float64(vopts.fast.discount_factor) : 1.0

function val(c, i)
    c isa Number && return Float64(c)
    c isa AbstractString && return c == "inf" ? Inf : -Inf
    return Float64(c.node[i])
end

# per stage: own variables, constraints, slot events
vars = data.vars
nv = length(vars)
stage_vars = [Int[] for _ in 1:T]
for (k, v) in enumerate(vars); push!(stage_vars[Int(v.stage) + 1], k); end
stage_cons = [Int[] for _ in 1:T]
for (k, c) in enumerate(data.cons); push!(stage_cons[Int(c.stage) + 1], k); end
slot = fill(-1, nv); last_use = fill(-1, nv)
for (k, v) in enumerate(vars)
    if haskey(v, :slot); slot[k] = Int(v.slot) + 1; last_use[k] = Int(v.last_use); end
end
# status[s][q]: 0 inactive (out fixed at 0), -1 pass-through, k > 0 created by variable k at stage s
status = [zeros(Int, NSLOT) for _ in 1:T]
for k in 1:nv
    slot[k] < 0 && continue
    s0 = Int(vars[k].stage)
    status[s0 + 1][slot[k]] = k
    for s in s0+1:last_use[k]-1
        status[s + 1][slot[k]] = -1
    end
end

mats = Matrix{Float64}[reshape(Float64.(collect(data.root_probs)), 1, K[1])]
for t in 1:T-1
    M = zeros(K[t], K[t+1])
    tr = data.trans[t]
    for (i, j, p) in zip(tr.i, tr.j, tr.p); M[i+1, j+1] += p; end
    push!(mats, M)
end

const DIRECT = solver != "clp"
if solver == "gurobi"
    # Gurobi: silent, one thread per solve (SDDP.jl parallelises over nodes, and the MSPPy runner sets the
    # same), otherwise Gurobi's defaults. Gurobi environments are not thread-safe, so with SDDP.Threaded
    # every subproblem gets its own environment (SDDP.jl's guide "Threading with Gurobi"). Serial runs
    # share one environment.
    const GRB_PARAMS = Dict{String,Any}("OutputFlag" => 0)
    const GRB_ENV = nthreads > 1 ? nothing : Gurobi.Env(GRB_PARAMS)
    grb_new() = Gurobi.Optimizer(GRB_ENV === nothing ? Gurobi.Env(GRB_PARAMS) : GRB_ENV)
    optimizer = optimizer_with_attributes(grb_new, "OutputFlag" => 0, "Threads" => 1)
elseif solver == "highs"
    optimizer = optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "presolve" => get(ENV, "HIGHS_PRESOLVE", "choose"))
else
    optimizer = optimizer_with_attributes(Clp.Optimizer, "LogLevel" => 0)
end

const NODEVARS = Dict{Tuple{Int,Int},Dict{String,VariableRef}}()
const NODEVARS_LOCK = ReentrantLock()

const NUM_RECOVER = Threads.Atomic{Int}(0)
# The default recovery of cached mode for direct mode (see the settings above): clear the solver's state, solve again.
function recover_cb(model, node; require_dual = false)
    Threads.atomic_add!(NUM_RECOVER, 1)
    JuMP.mode(node.subproblem) == JuMP.DIRECT ||
        return SDDP.default_numerical_difficulty_callback(model, node; require_dual = require_dual)
    if solver == "gurobi"
        Gurobi.GRBreset(JuMP.backend(node.subproblem), 0)
    else
        HiGHS.Highs_clearSolver(JuMP.backend(node.subproblem))
    end
    JuMP.optimize!(node.subproblem)
    return
end

function build()
    bound = Float64(data.bound)
    kw = maximize ? (sense = :Max, upper_bound = bound) : (sense = :Min, lower_bound = bound)
    SDDP.PolicyGraph(SDDP.MarkovianGraph(mats); kw..., optimizer = optimizer, direct_mode = DIRECT) do sp, node
        t, i = node
        s = t - 1
        @variable(sp, x[1:NSLOT], SDDP.State, initial_value = 0.0)
        y = Dict{Int,VariableRef}()
        for k in stage_vars[t]
            if slot[k] > 0
                y[k] = x[slot[k]].out
            else
                y[k] = @variable(sp)
            end
            if t == 1
                lock(NODEVARS_LOCK) do
                    get!(NODEVARS, (t, i), Dict{String,VariableRef}())[String(vars[k].name)] = y[k]
                end
            end
            lb, ub = val(vars[k].lb, i), val(vars[k].ub, i)
            isfinite(lb) && set_lower_bound(y[k], lb)
            isfinite(ub) && set_upper_bound(y[k], ub)
        end
        for q in 1:NSLOT
            st = status[t][q]
            if st == 0
                @constraint(sp, x[q].out == 0)
            elseif st == -1
                @constraint(sp, x[q].out == x[q].in)
            end
        end
        ref(k) = Int(vars[k].stage) == s ? y[k] : x[slot[k]].in
        for kc in stage_cons[t]
            c = data.cons[kc]
            ex = AffExpr(0.0)
            for tm in c.terms
                add_to_expression!(ex, val(tm[2], i), ref(Int(tm[1]) + 1))
            end
            r = val(c.rhs, i)
            if c.sense == "<="
                @constraint(sp, ex <= r)
            elseif c.sense == ">="
                @constraint(sp, ex >= r)
            else
                @constraint(sp, ex == r)
            end
        end
        obj = AffExpr(s == 0 ? Float64(data.obj_const) : 0.0)
        for k in stage_vars[t]
            add_to_expression!(obj, val(vars[k].obj, i), y[k])
        end
        @stageobjective(sp, gamma^s * obj)
    end
end

# SDDP.Threaded sets model.ext[:numerical_issue] at the start of every iteration without the model's lock
# (algorithm.jl, iteration) while other threads insert :total_solves, so the first inserts into the empty
# Dict can run at the same time and corrupt it (UndefRefError, 2 of 9 Clp runs of riskmeasure on the M1).
# With both keys present before training no insert happens. Nothing else changes.
function prime_ext!(m)
    m.ext[:numerical_issue] = false
    m.ext[:total_solves] = 0
    SDDP.set_numerical_difficulty_callback(m, recover_cb)
    return m
end

rm = SDDP.Expectation()
fo = vopts.fast
if haskey(fo, :risk_measure) && lowercase(String(fo.risk_measure)) == "nested_cvar"
    rm = SDDP.EAVaR(lambda = 1.0 - Float64(fo.cvar_lambda), beta = Float64(fo.cvar_alpha))
end
scheme = nthreads > 1 ? SDDP.Threaded() : SDDP.Serial()
# The performance settings, and optional tuning (default: SDDP.jl's defaults): cut_deletion_minimum
train_kw = (run_numerical_stability_report = false,)
haskey(ENV, "CUT_DEL_MIN") && (train_kw = merge(train_kw, (cut_deletion_minimum = parse(Int, ENV["CUT_DEL_MIN"]),)))

out = Dict{String,Any}("lib" => "sddpjl", "case" => case, "variant" => variant, "threads" => nthreads, "tag" => tag,
                       "iterations" => iters, "solver" => solver, "version" => string(pkgversion(SDDP)),
                       "provenance" => provenance(), "seed" => seed, "time_limit" => time_limit,
                       "settings" => Dict{String,Any}("direct_mode" => DIRECT, "run_numerical_stability_report" => false,
                                                      "parallel_scheme" => nthreads > 1 ? "threaded" : "serial",
                                                      "cut_deletion_minimum" => get(train_kw, :cut_deletion_minimum, 1),
                                                      "refine_at_similar_nodes" => true,
                                                      "highs_presolve" => solver == "highs" ? get(ENV, "HIGHS_PRESOLVE", "choose") : nothing))
if solver == "gurobi"
    out["solver_version"] = string(Gurobi._GUROBI_VERSION)
    out["gurobi_env"] = GRB_ENV === nothing ? "per_node" : "shared"
end
out["t_import"] = time() - T_START
# Warm-up on a separate model (JIT compilation of the build, train and simulate paths); WARMUP=0 skips it (for
# the largest models, where building and training it costs much more than compiling; t_solve then includes the
# compilation). PRINT_LEVEL sets SDDP.train's print_level of the training (default 0).
seed === nothing || Random.seed!(seed)
out["warmup"] = get(ENV, "WARMUP", "1") != "0"
out["warmup"] && let t = time()
    m = prime_ext!(build())
    SDDP.train(m; iteration_limit = 2, print_level = 0, risk_measure = rm, parallel_scheme = scheme, train_kw...)
    SDDP.simulate(m, 1)
    out["t_warmup"] = time() - t
end
phase("build starts")
t = time(); model = prime_ext!(build()); out["t_build"] = time() - t
# Policy evaluation on the common lattice paths (each path once, in order): the path totals (the stage
# objectives are discounted).
function path_costs(model)
    tot = Float64[]
    for p in data.paths
        sc = [((s, Int(p[s]) + 1), nothing) for s in 1:T]
        sim = SDDP.simulate(model, 1; sampling_scheme = SDDP.Historical(sc))
        push!(tot, sum(d[:stage_objective] for d in sim[1]))
    end
    return tot
end
function sim_stats(tot)
    n = length(tot)
    mu = sum(tot) / n
    return mu, sqrt(sum((tot .- mu) .^ 2) / (n - 1) / n), n
end
# rows of the summary, one per iteration
rows = (iteration = Int[], bound = Float64[], seconds = Float64[], solves = Int[], issue = Bool[])
# (SDDP.jl counts the solves of all train and simulate calls, eval_solves are those of the evaluations before)
function add_rows!(log, it0, t0, eval_solves = 0)
    append!(rows.iteration, [it0 + l.iteration for l in log])
    append!(rows.bound, [l.bound for l in log])
    append!(rows.seconds, [t0 + l.time for l in log])
    append!(rows.solves, [l.total_solves - eval_solves for l in log])
    append!(rows.issue, [l.serious_numerical_issue for l in log])
end
print_level = parse(Int, get(ENV, "PRINT_LEVEL", "0"))
NUM_RECOVER[] = 0
seed === nothing || Random.seed!(seed)
isempty(PHASE_LOG) || let done = Threads.Atomic{Int}(0)
    global train_kw = merge(train_kw, (forward_pass_callback = _ -> phase("forward pass ends"),
                                       post_iteration_callback = r -> phase("iteration $(Threads.atomic_add!(done, 1) + 1) ends bound=$(r.bound) unix=$(time())")))
end
out["footprint_after_build_mb"] = jsonnum(footprint_mb())
out["maxrss_after_build_mb"] = Sys.maxrss() / 2^20
phase("training starts t_build=$(round(out["t_build"], digits = 2)) unix=$(time())")
t = time()
if isempty(checkpoints)
    SDDP.train(model; iteration_limit = time_limit === nothing ? iters : nothing, time_limit = time_limit,
               stopping_rules = [MEM_RULE], print_level = print_level, risk_measure = rm,
               parallel_scheme = scheme, train_kw...)
    out["t_solve"] = time() - t
    add_rows!(model.most_recent_training_results.log, 0, 0.0)
    train_status = model.most_recent_training_results.status
else
    # Pause and continue: SDDP.train again on the same model keeps its cuts (add_to_existing_cuts) and starts a
    # new log (iterations and seconds from 0), so the rows add the iterations and training seconds of the calls
    # before. The random number generator is saved before an evaluation and restored after it, so the training
    # draws the same samples as without the evaluations.
    cks = Any[]
    t_eval = 0.0
    eval_solves = 0
    train_status = :not_started
    for c in checkpoints
        trained = isempty(rows.seconds) ? 0.0 : rows.seconds[end]
        if train_status != :memory_limit && trained < c
            SDDP.train(model; time_limit = c - trained, stopping_rules = [MEM_RULE], print_level = print_level,
                       risk_measure = rm, parallel_scheme = scheme, add_to_existing_cuts = true, train_kw...)
            add_rows!(model.most_recent_training_results.log, isempty(rows.iteration) ? 0 : rows.iteration[end], trained,
                      eval_solves)
            global train_status = model.most_recent_training_results.status
        end
        rng = copy(Random.default_rng())
        rss_train = Sys.maxrss() / 2^20
        te = time()
        ns = model.ext[:total_solves]
        tot = path_costs(model)
        te = time() - te
        copy!(Random.default_rng(), rng)
        global t_eval += te
        global eval_solves += model.ext[:total_solves] - ns
        mu, se, n = sim_stats(tot)
        push!(cks, Dict{String,Any}("checkpoint" => c, "seconds" => rows.seconds[end], "iteration" => rows.iteration[end],
                                    "bound" => rows.bound[end], "sim_mean" => mu, "sim_se" => se, "sim_n" => n,
                                    "t_sim" => te, "maxrss_mb" => Sys.maxrss() / 2^20, "maxrss_before_eval_mb" => rss_train,
                                    "loadavg" => round.(Sys.loadavg(), digits = 2),
                                    "memory_stop" => train_status == :memory_limit, "costs" => tot))
        train_status == :memory_limit && break
    end
    out["t_solve"] = time() - t - t_eval
    out["t_sim"] = t_eval
    out["solves_sim"] = eval_solves
    out["checkpoints"] = cks
end
phase("training ends")
# every iteration (until 2026-10-28 every variant's interval, 5-20)
out["summary"] = Dict("iteration" => rows.iteration, "bound" => rows.bound, "seconds" => rows.seconds, "cuts" => Int[],
                      "solves" => rows.solves)
out["status"] = train_status == :memory_limit ? "MEMORY_LIMIT" : isempty(checkpoints) ? string(train_status) : "checkpoints"
out["memory_stop"] = train_status == :memory_limit
out["numerical_recoveries"] = NUM_RECOVER[]
out["iterations_with_numerical_issue"] = count(rows.issue)
out["iterations"] = length(rows.iteration)
out["total_solves"] = rows.solves[end]
out["bound"] = rows.bound[end]
# First-stage decisions (root node with the largest probability).
r0 = argmax(collect(data.root_probs))
fs = SDDP.simulate(model, 1; sampling_scheme = SDDP.Historical([((1, r0), nothing)]),
                   custom_recorders = Dict{Symbol,Function}(:fs => sp -> Dict(nm => value(v) for (nm, v) in NODEVARS[(1, r0)])))
out["first_stage"] = Dict(nm => v for (nm, v) in fs[1][1][:fs] if !startswith(nm, "x_"))
# Policy evaluation on the common lattice paths (each path once, in order).
if !isempty(checkpoints)                 # the policy of the last checkpoint
    for k in ("sim_mean", "sim_se", "sim_n"); out[k] = out["checkpoints"][end][k]; end
elseif nosim
    out["sim_mean"], out["sim_se"], out["sim_n"] = nothing, nothing, 0
else
    t = time()
    tot = path_costs(model)
    out["t_sim"] = time() - t
    out["sim_mean"], out["sim_se"], out["sim_n"] = sim_stats(tot)
end
out["t_total"] = time() - T_START
out["maxrss_mb"] = Sys.maxrss() / 2^20
out["footprint_mb"] = jsonnum(footprint_mb())
out["provenance"]["loadavg_end"] = round.(Sys.loadavg(), digits = 2)
dest = joinpath(RESULTS, case, variant, "sddpjl_$(solver)$(haskey(ENV, "CUT_DEL_MIN") ? "_cdm" * ENV["CUT_DEL_MIN"] : "")_t$(nthreads)_$(tag).json")
mkpath(dirname(dest))
open(dest, "w") do f; JSON3.write(f, out); end
phase("result written")
println(JSON3.write(Dict(k => out[k] for k in ("lib", "case", "variant", "threads", "bound", "sim_mean", "sim_se", "t_solve", "t_total"))))
