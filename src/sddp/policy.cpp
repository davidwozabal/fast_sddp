// Policy evaluation (Policy, sddp.hpp): single-stage solutions at
// arbitrary states and simulation along sampled or given paths. The policy reads the trained
// Sddp (pools, node images, node bases, slot counts) and solves on LPs of its own.
#include <algorithm>
#include <atomic>
#include <random>
#include <stdexcept>

#include "detail.hpp"

namespace fsddp {

namespace {

// A policy-owned stage LP with the record of the cuts it holds.
struct LocalLp {
    std::unique_ptr<StageLp> lp;
    detail::CutRecord record;
};

// Loads the stage-t LP for a state (value function of the nearest node; the node image when the
// state equals the node's values, otherwise the coefficients evaluated at the state), sets x_in and
// solves. Returns the nearest node.
int solve_state(const Sddp& sddp, LocalLp& e, int t, const double* state, const double* x_in,
                std::vector<double>& image) {
    const Lattice& lat = sddp.lattice();
    const StageTemplate& tm = sddp.templates()[t];
    const int i = lat.nearest(t, state);
    const int g = lat.global_index(t, i);
    if (!e.lp) e.lp = std::make_unique<StageLp>(tm, sddp.options().lp);
    StageLp& lp = *e.lp;
    if (tm.image_size() > 0) {
        if (std::equal(state, state + lat.dim, lat.node(t, i))) {
            if (lp.loaded_node != g) {
                lp.apply_image(sddp.image(t, i).data());
                lp.loaded_node = g;
            }
        } else {
            sddp.image_at(t, state, image);
            lp.apply_image(image.data());
            lp.loaded_node = -1;
        }
    }
    // With per-node bases every solve starts from the nearest node's basis (all-slack when it has
    // none), so results do not depend on the order of the solves or the number of threads.
    // The LP has the training LPs' slot count (or more when a pool outgrew it), so a solve does
    // not depend on the LP's earlier use.
    const bool per_node = sddp.options().per_node_basis;
    const std::vector<std::uint8_t>& basis = sddp.node_basis(t, i);
    lp.ensure_slots(sddp.num_slots(t));
    detail::load_cuts(lp, sddp.pool_key(t, i), sddp.pool(t, i), &e.record);
    if (t > 0) {
        if (!x_in) throw std::runtime_error(format("Policy: stage %d needs the incoming state x_in", t));
        lp.set_initial_state(x_in);
    }
    if (per_node) {
        if (basis.empty()) lp.reset_basis();
        else lp.load_basis(basis);
    }
    detail::solve_or_throw(lp, t, i, sddp.options().error_dir);
    return i;
}

// Shadow prices (user sense) at x_out: slope of the pool's tightest cut, NaN when the pool is empty.
void shadow_prices(const CutPool& pool, const double* x_out, int n, bool maximize, double* out) {
    const int c = pool.tightest(x_out);
    for (int j = 0; j < n; ++j) out[j] = c < 0 ? kNaN : detail::user_sense(maximize, pool.slope(c)[j]);
}

// Index of `name` in names, appended when absent (series names in first-appearance order).
int index_of(std::vector<std::string>& names, const std::string& name) {
    auto it = std::find(names.begin(), names.end(), name);
    if (it != names.end()) return static_cast<int>(it - names.begin());
    names.push_back(name);
    return static_cast<int>(names.size()) - 1;
}

}  // namespace

Policy::Policy(const Sddp& sddp, std::shared_ptr<const MarkovProcess> process)
    : sddp_(sddp), process_(std::move(process)) {}

Solution Policy::solve(int stage, const double* state, const double* x_in) const {
    const int T = static_cast<int>(sddp_.templates().size());
    if (stage < 0 || stage >= T) throw std::out_of_range(format("Policy::solve: stage %d out of range", stage));
    const StageTemplate& tm = sddp_.templates()[stage];
    const Model& model = sddp_.model();
    const bool maximize = model.maximize();
    const int dim = sddp_.lattice().dim;

    LocalLp e;
    std::vector<double> image;
    const int i = solve_state(sddp_, e, stage, state, x_in, image);
    const StageLp& lp = *e.lp;

    Solution s;
    s.stage = stage;
    s.state.assign(state, state + dim);
    std::vector<double> own(tm.own_vars.size());
    lp.own_solution(own.data());
    for (int id : tm.stored_vars) {
        const auto pos = std::find(tm.own_vars.begin(), tm.own_vars.end(), id) - tm.own_vars.begin();
        s.decision_ids.push_back(id);
        s.decisions.push_back(own[pos]);
    }
    for (int r : tm.stored_rows) {
        s.dual_ids.push_back(tm.model_rows[r]);
        s.duals.push_back(detail::user_sense(maximize, lp.row_dual(r)));
    }
    const int n_out = static_cast<int>(tm.final_res.size());
    s.shadow_ids = tm.final_res;
    s.x_out.resize(n_out);
    lp.final_state(s.x_out.data());
    s.shadow_prices.resize(n_out);
    shadow_prices(sddp_.pool(stage, i), s.x_out.data(), n_out, maximize, s.shadow_prices.data());
    s.stage_objective = detail::user_sense(maximize, lp.stage_objective());
    s.objective = detail::user_sense(maximize, lp.objective());
    return s;
}

// Samples the paths (stream make_rng(seed, 2000, p) for path p), then evaluates them with
// simulate_paths.
Simulation Policy::simulate(int num_paths, int num_stages, int num_threads, std::uint64_t seed,
                            const std::atomic<bool>* stop) const {
    const Lattice& lat = sddp_.lattice();
    const int T = static_cast<int>(sddp_.templates().size());
    const int Tn = num_stages > 0 ? num_stages : T;
    if (Tn > T) throw std::runtime_error(format("Policy::simulate: %d stages requested, the model has %d", Tn, T));
    if (num_paths < 0) throw std::runtime_error("Policy::simulate: negative number of paths");
    const int dim = lat.dim;
    if (seed == 0) {
        std::random_device rd;
        seed = (static_cast<std::uint64_t>(rd()) << 32) ^ rd();
    }
    const std::size_t len = static_cast<std::size_t>(Tn) * dim;
    std::vector<double> paths(static_cast<std::size_t>(num_paths) * len);
    // Paths are generated sequentially (processes need not be thread-safe); the stop flag is
    // checked every 1024 paths.
    auto stopped = [stop](int p) {
        if (stop && (p & 1023) == 0 && stop->load(std::memory_order_relaxed)) throw SimulationInterrupted();
    };
    if (process_) {
        if (process_->dim() != dim)
            throw std::runtime_error(format("Policy::simulate: process dimension %d differs from lattice dimension %d",
                                            process_->dim(), dim));
        if (process_->num_stages() < Tn)
            throw std::runtime_error(format("Policy::simulate: the process has %d stages, %d requested",
                                            process_->num_stages(), Tn));
        std::vector<double> buf(static_cast<std::size_t>(process_->num_stages()) * dim);
        for (int p = 0; p < num_paths; ++p) {
            stopped(p);
            Rng rng = make_rng(seed, 2000, static_cast<std::uint64_t>(p));
            process_->sample_path(buf.data(), rng);
            std::copy_n(buf.data(), len, paths.data() + p * len);
        }
    } else {
        std::vector<int> nodes(lat.T);
        for (int p = 0; p < num_paths; ++p) {
            stopped(p);
            Rng rng = make_rng(seed, 2000, static_cast<std::uint64_t>(p));
            lat.sample_path(nodes.data(), rng);
            for (int t = 0; t < Tn; ++t) std::copy_n(lat.node(t, nodes[t]), dim, paths.data() + p * len + t * dim);
        }
    }
    return simulate_paths(paths.data(), num_paths, Tn, num_threads, stop);
}

Simulation Policy::simulate_paths(const double* paths, int num_paths, int num_stages, int num_threads,
                                  const std::atomic<bool>* stop) const {
    const Lattice& lat = sddp_.lattice();
    const Model& model = sddp_.model();
    const auto& templates = sddp_.templates();
    const bool maximize = model.maximize();
    const int T = static_cast<int>(templates.size());
    const int Tn = num_stages > 0 ? num_stages : T;
    if (Tn > T) throw std::runtime_error(format("Policy::simulate_paths: %d stages requested, the model has %d", Tn, T));
    const int dim = lat.dim;

    Simulation sim;
    sim.N = num_paths;
    sim.T = Tn;
    // Names in first-appearance order over stages, and per stage the series each entry maps to.
    std::vector<std::vector<int>> dec_col(Tn), dual_col(Tn), shadow_col(Tn), dec_pos(Tn);
    for (int t = 0; t < Tn; ++t) {
        const StageTemplate& tm = templates[t];
        for (int id : tm.stored_vars) {
            dec_col[t].push_back(index_of(sim.decision_names, model.var(id).name));
            dec_pos[t].push_back(static_cast<int>(std::find(tm.own_vars.begin(), tm.own_vars.end(), id) - tm.own_vars.begin()));
        }
        for (int r : tm.stored_rows) dual_col[t].push_back(index_of(sim.dual_names, model.row(tm.model_rows[r]).name));
        for (int id : tm.final_res) shadow_col[t].push_back(index_of(sim.shadow_names, model.var(id).name));
    }
    for (int d = 0; d < dim; ++d)
        sim.state_names.push_back(lat.names.empty() ? format("s%d", d) : lat.names[d]);
    // One block for all series, NaN where a series does not exist at a stage. Series offsets:
    // stage objectives 0, decisions 1.., duals, shadow prices and states after them (Simulation::series).
    const std::size_t cells = sim.cells();
    sim.data.assign(static_cast<std::size_t>(sim.num_series()) * cells, kNaN);
    if (num_paths == 0) return sim;
    double* const objectives = sim.stage_objective();
    double* const decisions = sim.series(1);
    double* const duals = sim.series(1 + static_cast<int>(sim.decision_names.size()));
    double* const shadows = sim.series(1 + static_cast<int>(sim.decision_names.size() + sim.dual_names.size()));
    double* const states = sim.series(1 + static_cast<int>(sim.decision_names.size() + sim.dual_names.size() +
                                                           sim.shadow_names.size()));

    const int threads = std::max(1, std::min(num_paths, num_threads > 0 ? num_threads : sddp_.num_threads()));
    // With per-node bases every solve starts from a node basis or the all-slack basis, so the
    // results do not depend on which thread rolls out which path: paths are handed out one at a
    // time from a shared counter, so that cores of unequal speed stay busy. Without per-node bases
    // a solve warm-starts from the thread's previous solve of the stage; contiguous blocks of paths
    // per thread then keep the results reproducible for a given thread count.
    const bool dynamic = sddp_.options().per_node_basis;
    std::atomic<int> next{0};
    // Paths evaluated so far; with a stop request the threads start no further path.
    std::atomic<int> done{0};
    auto stop_requested = [stop] { return stop && stop->load(std::memory_order_relaxed); };
    parallel_for(threads, threads, [&](int, int, int k) {
        std::vector<LocalLp> lps(Tn);
        std::vector<std::vector<double>> xo(Tn);
        std::vector<double> image, own, shadow;
        const int chunk = (num_paths + threads - 1) / threads;
        const int first = dynamic ? next++ : k * chunk;
        const int last = dynamic ? num_paths : std::min(num_paths, first + chunk);
        // Roll out each path: stage t solves at the path's state with x_in = x_out of stage t-1,
        // then records the stage objective, decisions, duals, shadow prices and the state.
        for (int p = first; p < last && !stop_requested(); p = dynamic ? next++ : p + 1) {
            for (int t = 0; t < Tn; ++t) {
                const std::size_t cell = static_cast<std::size_t>(p) * Tn + t;
                const double* state = paths + cell * dim;
                const StageTemplate& tm = templates[t];
                const int i = solve_state(sddp_, lps[t], t, state, t > 0 ? xo[t - 1].data() : nullptr, image);
                const StageLp& lp = *lps[t].lp;
                objectives[cell] = detail::user_sense(maximize, lp.stage_objective());
                own.resize(tm.own_vars.size());
                lp.own_solution(own.data());
                for (std::size_t k = 0; k < dec_col[t].size(); ++k)
                    decisions[dec_col[t][k] * cells + cell] = own[dec_pos[t][k]];
                for (std::size_t k = 0; k < dual_col[t].size(); ++k)
                    duals[dual_col[t][k] * cells + cell] = detail::user_sense(maximize, lp.row_dual(tm.stored_rows[k]));
                const int n_out = static_cast<int>(tm.final_res.size());
                xo[t].resize(n_out);
                lp.final_state(xo[t].data());
                shadow.resize(n_out);
                shadow_prices(sddp_.pool(t, i), xo[t].data(), n_out, maximize, shadow.data());
                for (int k = 0; k < n_out; ++k) shadows[shadow_col[t][k] * cells + cell] = shadow[k];
                for (int d = 0; d < dim; ++d) states[d * cells + cell] = state[d];
            }
            done.fetch_add(1, std::memory_order_relaxed);
        }
    });
    if (done.load() < num_paths) throw SimulationInterrupted();
    return sim;
}

std::vector<double> Simulation::total_objective() const {
    std::vector<double> out(N, 0.0);
    for (int p = 0; p < N; ++p)
        for (int t = 0; t < T; ++t) out[p] += stage_objective()[static_cast<std::size_t>(p) * T + t];
    return out;
}

}  // namespace fsddp
