# Exploration variant of run_sddp.jl: same model, plus SDDP.jl / HiGHS tuning knobs read from environment variables
# (all optional; unset = SDDP.jl's defaults, so NOT the performance settings that run_sddp.jl always uses since
# 2026-11-04: DIRECT=1 NUMSTAB=0 are those settings). The paper's runs use run_sddp.jl.
# Usage (from benchmarks/): sddpjl/jl.sh N sddpjl/run_sddp_tuned.jl <case> <variant> <threads> <tag> <solver>
#   solver: clp (default), highs or gurobi (as in run_sddp.jl: one thread per solve, with several threads one
#   Gurobi environment per subproblem)
#   SEED=<n>                  Random.seed!(n) before the warm-up and before the training (recorded as "seed")
#   MEM_LIMIT_GB=<g>          memory guard (default 12), a stopping rule on the peak RSS: status MEMORY_LIMIT
#   ITERS=<n>                 iteration limit (default: the variant's)
#   CUT_DEL_MIN=<n>           SDDP.train cut_deletion_minimum (default 1; <0 disables cut deletion)
#   HIGHS_PRESOLVE=<s>        HiGHS presolve (default "choose")
#   HIGHS_OPTS=k=v,k=v        further HiGHS options, e.g. simplex_strategy=1,solver=simplex,threads=1
#   DIRECT=1                  PolicyGraph(...; direct_mode = true) (JuMP direct mode, no cache / bridges)
#   REFINE_SIMILAR=0          refine_at_similar_nodes = false (NOT the fast_sddp algorithm)
#   SCHEME=serial|threaded    parallel scheme (default: threaded if threads > 1)
#   NUMSTAB=0                 run_numerical_stability_report = false
#   PRINT_LEVEL=<n>           SDDP.train print_level (2 prints the TimerOutputs table; meaningful with 1 thread)
#   PROFILE=<file>            run the training under Profile (stdlib) and write a flat report to <file>
#   (always) numerical-difficulty callback: counts recoveries; in direct mode it clears HiGHS' solver
#                             state (basis) and re-solves, the analogue of SDDP.jl's default reset in cached mode
#   WARMUP=0                  skip the warm-up model (only for memory measurements: t_solve then includes JIT)
#   NOSIM=1                   skip the 2000-path evaluation (exploration runs)
#   OUTDIR=<dir>              where the result JSON goes (default BENCH_RESULTS/<case>/<variant>)
const T_START = time()
using SDDP, JuMP, JSON3, Random
import Clp, HiGHS
import Profile   # stdlib, used only with PROFILE=<file>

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

# ---- tuning options -------------------------------------------------------------------------
function parse_opt(s)
    s == "true" && return true
    s == "false" && return false
    v = tryparse(Int, s); v !== nothing && return v
    v = tryparse(Float64, s); v !== nothing && return v
    return String(s)
end
highs_attrs = Pair{String,Any}["output_flag" => false, "presolve" => get(ENV, "HIGHS_PRESOLVE", "choose")]
for kv in split(get(ENV, "HIGHS_OPTS", ""), ","; keepempty = false)
    k, v = split(kv, "="; limit = 2)
    push!(highs_attrs, String(k) => parse_opt(String(v)))
end
if solver == "gurobi"
    const GRB_PARAMS = Dict{String,Any}("OutputFlag" => 0)
    const GRB_ENV = nthreads > 1 ? nothing : Gurobi.Env(GRB_PARAMS)
    grb_new() = Gurobi.Optimizer(GRB_ENV === nothing ? Gurobi.Env(GRB_PARAMS) : GRB_ENV)
    optimizer = optimizer_with_attributes(grb_new, "OutputFlag" => 0, "Threads" => 1)
else
    optimizer = solver == "highs" ? optimizer_with_attributes(HiGHS.Optimizer, highs_attrs...) :
                                    optimizer_with_attributes(Clp.Optimizer, "LogLevel" => 0)
end
direct = get(ENV, "DIRECT", "0") == "1"
refine_similar = get(ENV, "REFINE_SIMILAR", "1") != "0"
scheme_name = lowercase(get(ENV, "SCHEME", nthreads > 1 ? "threaded" : "serial"))
numstab = get(ENV, "NUMSTAB", "1") != "0"
print_level = parse(Int, get(ENV, "PRINT_LEVEL", "0"))
prof_file = get(ENV, "PROFILE", "")
nosim = get(ENV, "NOSIM", "0") == "1"
const NODEVARS = Dict{Tuple{Int,Int},Dict{String,VariableRef}}()
const NODEVARS_LOCK = ReentrantLock()

const NUM_RECOVER = Threads.Atomic{Int}(0)
# Same as SDDP.jl's default callback in cached mode (reset the optimizer and re-solve, here also counted);
# in direct mode (where the default only warns and gives up) clear HiGHS' solver state and re-solve from scratch.
function recover_cb(model, node; require_dual = false)
    Threads.atomic_add!(NUM_RECOVER, 1)
    if JuMP.mode(node.subproblem) == JuMP.DIRECT && JuMP.backend(node.subproblem) isa HiGHS.Optimizer
        HiGHS.Highs_clearSolver(JuMP.backend(node.subproblem))
        JuMP.optimize!(node.subproblem)
    else
        SDDP.default_numerical_difficulty_callback(model, node; require_dual = require_dual)
    end
    return
end

function build()
    bound = Float64(data.bound)
    kw = maximize ? (sense = :Max, upper_bound = bound) : (sense = :Min, lower_bound = bound)
    SDDP.PolicyGraph(SDDP.MarkovianGraph(mats); kw..., optimizer = optimizer, direct_mode = direct) do sp, node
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
# Dict can run at the same time and corrupt it (UndefRefError, see run_sddp.jl). With both keys present
# before training no insert happens. Nothing else changes.
function prime_ext!(m)
    m.ext[:numerical_issue] = false
    m.ext[:total_solves] = 0
    return m
end

rm = SDDP.Expectation()
fo = vopts.fast
if haskey(fo, :risk_measure) && lowercase(String(fo.risk_measure)) == "nested_cvar"
    rm = SDDP.EAVaR(lambda = 1.0 - Float64(fo.cvar_lambda), beta = Float64(fo.cvar_alpha))
end
scheme = scheme_name == "threaded" ? SDDP.Threaded() : SDDP.Serial()
train_kw = (refine_at_similar_nodes = refine_similar, run_numerical_stability_report = numstab,
            log_file = joinpath(mkpath(joinpath(BENCH, "logs")), "SDDP_tuned.log"))
if haskey(ENV, "CUT_DEL_MIN")
    train_kw = merge(train_kw, (cut_deletion_minimum = parse(Int, ENV["CUT_DEL_MIN"]),))
end
tuning = Dict{String,Any}("highs" => Dict(k => v for (k, v) in highs_attrs), "direct_mode" => direct,
                          "refine_at_similar_nodes" => refine_similar, "scheme" => scheme_name,
                          "run_numerical_stability_report" => numstab,
                          "cut_deletion_minimum" => get(train_kw, :cut_deletion_minimum, 1),
                          "julia_gc_threads" => Threads.ngcthreads())

outdir = get(ENV, "OUTDIR", joinpath(RESULTS, case, variant))
dest = joinpath(outdir, "sddpjl_$(solver)_t$(nthreads)_$(tag).json")
isfile(dest) && error("refusing to overwrite $dest")

out = Dict{String,Any}("lib" => "sddpjl", "case" => case, "variant" => variant, "threads" => nthreads, "tag" => tag,
                       "iterations" => iters, "solver" => solver, "version" => string(pkgversion(SDDP)),
                       "runner" => "run_sddp_tuned.jl", "tuning" => tuning, "provenance" => provenance(),
                       "seed" => seed)
if solver == "gurobi"
    out["solver_version"] = string(Gurobi._GUROBI_VERSION)
    out["gurobi_env"] = GRB_ENV === nothing ? "per_node" : "shared"
end
out["t_import"] = time() - T_START
# Warm-up on a separate model (JIT compilation of the build, train and simulate paths).
seed === nothing || Random.seed!(seed)
get(ENV, "WARMUP", "1") != "0" && let t = time()
    m = prime_ext!(build())
    SDDP.set_numerical_difficulty_callback(m, recover_cb)
    SDDP.train(m; iteration_limit = 2, print_level = 0, risk_measure = rm, parallel_scheme = scheme, train_kw...)
    SDDP.simulate(m, 1)
    out["t_warmup"] = time() - t
end
t = time(); model = prime_ext!(build()); out["t_build"] = time() - t
SDDP.set_numerical_difficulty_callback(model, recover_cb)
NUM_RECOVER[] = 0
gc0 = Base.gc_num()
seed === nothing || Random.seed!(seed)
t = time()
if isempty(prof_file)
    SDDP.train(model; iteration_limit = iters, stopping_rules = [MEM_RULE], print_level = print_level, risk_measure = rm,
               parallel_scheme = scheme, train_kw...)
else
    Profile.init(n = 10^8, delay = 0.002)
    Profile.@profile SDDP.train(model; iteration_limit = iters, stopping_rules = [MEM_RULE], print_level = print_level,
                                risk_measure = rm, parallel_scheme = scheme, train_kw...)
end
out["t_solve"] = time() - t
gcd = Base.GC_Diff(Base.gc_num(), gc0)
out["train_gc_s"] = gcd.total_time / 1e9
out["train_alloc_gb"] = gcd.allocd / 2^30
if !isempty(prof_file)
    open(prof_file, "w") do io
        Profile.print(IOContext(io, :displaysize => (100000, 400)); format = :flat, sortedby = :count, mincount = 20)
    end
    open(prof_file * ".tree", "w") do io
        Profile.print(IOContext(io, :displaysize => (100000, 400)); format = :tree, maxdepth = 60, mincount = 50,
                      noisefloor = 2.0)
    end
end
log = model.most_recent_training_results.log
out["iterations_done"] = length(log)
out["numerical_recoveries"] = NUM_RECOVER[]
out["iterations_with_numerical_issue"] = count(l -> l.serious_numerical_issue, log)
sel = 1:length(log)                  # every iteration (until 2026-10-28 every variant's interval, 5-20)
out["summary"] = Dict("iteration" => [log[k].iteration for k in sel], "bound" => [log[k].bound for k in sel],
                      "seconds" => [log[k].time for k in sel], "cuts" => Int[],
                      "solves" => [log[k].total_solves for k in sel])
status = model.most_recent_training_results.status
out["status"] = status == :memory_limit ? "MEMORY_LIMIT" : string(status)
out["memory_stop"] = status == :memory_limit
out["total_solves"] = log[end].total_solves
out["bound"] = log[end].bound
# First-stage decisions (root node with the largest probability).
r0 = argmax(collect(data.root_probs))
fs = SDDP.simulate(model, 1; sampling_scheme = SDDP.Historical([((1, r0), nothing)]),
                   custom_recorders = Dict{Symbol,Function}(:fs => sp -> Dict(nm => value(v) for (nm, v) in NODEVARS[(1, r0)])))
out["first_stage"] = Dict(nm => v for (nm, v) in fs[1][1][:fs] if !startswith(nm, "x_"))
if !nosim
    # Policy evaluation on the common lattice paths (each path once, in order).
    t = time()
    tot = Float64[]
    for p in data.paths
        sc = [((s, Int(p[s]) + 1), nothing) for s in 1:T]
        sim = SDDP.simulate(model, 1; sampling_scheme = SDDP.Historical(sc))
        push!(tot, sum(d[:stage_objective] for d in sim[1]))
    end
    out["t_sim"] = time() - t
    n = length(tot)
    mu = sum(tot) / n
    out["sim_mean"] = mu
    out["sim_se"] = sqrt(sum((tot .- mu) .^ 2) / (n - 1) / n)
    out["sim_n"] = n
end
out["t_total"] = time() - T_START
out["maxrss_mb"] = Sys.maxrss() / 2^20
out["provenance"]["loadavg_end"] = round.(Sys.loadavg(), digits = 2)
mkpath(dirname(dest))
open(dest, "w") do f; JSON3.write(f, out); end
println(JSON3.write(Dict(k => get(out, k, nothing) for k in ("lib", "case", "variant", "threads", "tag", "bound", "sim_mean",
                                                             "sim_se", "t_solve", "train_gc_s", "iterations_done", "numerical_recoveries", "t_total",
                                                             "maxrss_mb"))))
