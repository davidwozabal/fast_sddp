// The benchmark optimizer (HorizonSolver, horizon.hpp): sampled
// paths, conditional expectations along paths and forecasts, the coefficient images of horizon
// LPs, the expected-value problem, the reference bases, and the parallel loops of the clairvoyant
// solutions and of the lookahead policy.
//
// Data of a horizon LP from stage t0: every stage s gets the coefficient image of a state. A
// realised state (a sampled or given path value, or the observed state of the lookahead policy)
// takes the expected values of avg() coefficients from forecasts conditional on itself; a forecast
// state (a stage of an expected path) takes them from the same expected path further ahead.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <mutex>
#include <random>
#include <stdexcept>

#include "../sddp/detail.hpp"
#include "fsddp/horizon.hpp"

namespace fsddp {

namespace {

constexpr std::uint64_t kPathPurpose = 2000;   // stream purpose of the paths of Policy::simulate

// N paths of T stages: values (N x T x dim, path-major) and, for lattice paths, the node of every
// stage (empty otherwise).
struct PathSet {
    int N = 0, T = 0, dim = 0;
    std::vector<double> x;
    std::vector<int> nodes;
    const double* state(int p, int t) const { return x.data() + (static_cast<std::size_t>(p) * T + t) * dim; }
    int node(int p, int t) const { return nodes.empty() ? -1 : nodes[static_cast<std::size_t>(p) * T + t]; }
};

// Collects the state ids referenced by a coefficient (Var and Avg nodes).
void collect_ids(const Coef& c, std::vector<char>& used) {
    for (const Coef::Node& n : c.nodes())
        if ((n.op == Coef::Op::Var || n.op == Coef::Op::Avg) && n.id >= 0) {
            if (n.id >= static_cast<int>(used.size())) used.resize(n.id + 1, 0);
            used[n.id] = 1;
        }
}

// Largest number of stages ahead of the Avg nodes of a coefficient (0 without).
int max_stages_ahead(const Coef& c) {
    int k = 0;
    for (const Coef::Node& n : c.nodes())
        if (n.op == Coef::Op::Avg) k = std::max(k, n.k);
    return k;
}

// Index of `name` in names, appended when absent (series names in first-appearance order).
int index_of(std::vector<std::string>& names, const std::string& name) {
    auto it = std::find(names.begin(), names.end(), name);
    if (it != names.end()) return static_cast<int>(it - names.begin());
    names.push_back(name);
    return static_cast<int>(names.size()) - 1;
}

// Where the quantities of a stage go in a Simulation (the layout of Policy::simulate_paths).
struct Layout {
    int Tn = 0;
    std::size_t cells = 0;
    double* objectives = nullptr;
    double* decisions = nullptr;
    double* duals = nullptr;
    double* shadows = nullptr;
    double* states = nullptr;
    std::vector<std::vector<int>> dec_series, dec_pos, dual_series, shadow_series;   // per stage
};

}  // namespace

struct HorizonSolver::Impl {
    std::shared_ptr<const Model> model;
    std::shared_ptr<const MarkovProcess> process;
    std::shared_ptr<const Lattice> lattice;
    HorizonOptions opt;
    int T = 0, dim = 0;
    bool maximize = false;
    std::vector<std::string> names;
    std::vector<StageTemplate> templates;
    std::vector<int> dim_of_state;   // model state id -> state dimension (-1 unused)
    int forecast_end = 0;            // one past the last stage an expected path covers

    // Expected-value problem, computed on first use (ev_mutex).
    mutable std::mutex ev_mutex;
    mutable bool ev_path_done = false, ev_solve_done = false, ev_warned = false;
    mutable std::string ev_path_error, ev_solve_error;   // empty: available
    mutable std::vector<double> ev_path;                 // forecast_end * dim
    mutable std::vector<std::uint8_t> ev_basis;
    mutable std::vector<std::vector<double>> ev_xout;    // final resources per stage
    mutable Simulation ev_sim;

    // Reference bases of the lookahead LPs per first stage, computed on first use (ref_mutex).
    mutable std::mutex ref_mutex;
    mutable std::vector<char> ref_done;
    mutable std::vector<std::vector<std::uint8_t>> refs;
    mutable bool ref_warned = false;

    Impl(std::shared_ptr<const Model> m, std::shared_ptr<const MarkovProcess> p, std::shared_ptr<const Lattice> l,
         HorizonOptions o)
        : model(std::move(m)), process(std::move(p)), lattice(std::move(l)), opt(std::move(o)) {
        if (!model) throw std::runtime_error("benchmark: null model");
        if ((process == nullptr) == (lattice == nullptr))
            throw std::runtime_error("benchmark: give either a process or a lattice");
        T = model->num_stages();
        if (T < 1) throw std::runtime_error("benchmark: the model has no stages");
        if (!(opt.discount > 0.0) || !std::isfinite(opt.discount))
            throw std::runtime_error(format("benchmark: invalid discount factor %g", opt.discount));
        if (lattice) {
            lattice->validate();
            if (lattice->T < T)
                throw std::runtime_error(format("benchmark: the model has %d stages but the lattice only %d", T,
                                                lattice->T));
            dim = lattice->dim;
            names = lattice->names;
        } else {
            if (process->num_stages() < T)
                throw std::runtime_error(format("benchmark: the model has %d stages but the process only %d", T,
                                                process->num_stages()));
            dim = process->dim();
            names = process->names();
        }
        maximize = model->maximize();
        templates = compile_model(*model, opt.discount);
        map_states();
        int kmax = 0;
        for (const StageTemplate& tm : templates)
            for (const Binding& b : tm.bindings) kmax = std::max(kmax, max_stages_ahead(b.coef));
        forecast_end = T + kmax;
        if (lattice) forecast_end = std::min(forecast_end, lattice->T);
    }

    // ----------------------------------------------------------------------- states

    // Maps the state ids used by the coefficients to dimensions by name; without names, state id
    // k is dimension k.
    void map_states() {
        std::vector<char> used;
        for (const StageTemplate& tm : templates)
            for (const Binding& b : tm.bindings) collect_ids(b.coef, used);
        const auto& model_names = model->state_names();
        dim_of_state.assign(model_names.size(), -1);
        std::string missing;
        for (std::size_t id = 0; id < used.size(); ++id) {
            if (!used[id]) continue;
            int d = -1;
            if (names.empty()) {
                if (static_cast<int>(id) < dim) d = static_cast<int>(id);
            } else {
                for (int k = 0; k < dim; ++k)
                    if (names[k] == model_names[id]) d = k;
            }
            if (d < 0) missing += (missing.empty() ? "" : ", ") + model_names[id];
            else dim_of_state[id] = d;
        }
        if (!missing.empty())
            throw std::runtime_error(format("benchmark: state variables missing from the %s: %s", source(),
                                            missing.c_str()));
    }

    const char* source() const { return lattice ? "lattice" : "process"; }

    int dim_of(int id) const {
        const int d = id >= 0 && id < static_cast<int>(dim_of_state.size()) ? dim_of_state[id] : -1;
        if (d < 0) throw std::runtime_error(format("benchmark: state id %d is not a state variable", id));
        return d;
    }

    static std::string no_expectations() {
        return "benchmark: the process provides no conditional expectations (expected_next), which the "
               "expected-value problem and the lookahead policy need; a TimeSeriesSample, a state-space model "
               "without its hidden states and a log or multiplicative model with a non-normal error have none "
               "(use a lattice, or only the clairvoyant solutions)";
    }

    // The error of an avg() coefficient evaluated at a realised state of such a process (every
    // benchmark evaluates it, the clairvoyant solutions included).
    static std::string no_expectations_for_avg() {
        return "benchmark: avg(name, k) coefficients need conditional expectations of the process "
               "(expected_next), which it does not provide (a TimeSeriesSample, a state-space model without its "
               "hidden states and a log or multiplicative model with a non-normal error have none); use a lattice";
    }

    // E[x_{t+k} | x_t = x] for k = 1 .. n into out (n * dim values): on a lattice from the node
    // (the nearest node when node < 0), for a process its expected_ahead. for_avg selects
    // the error message when the process has no expectations (an avg() coefficient at a realised
    // state, see no_expectations_for_avg).
    void forecast(int t, const double* x, int node, int n, double* out, bool for_avg = false) const {
        if (n <= 0) return;
        if (lattice) {
            if (t + n > lattice->T - 1)
                throw std::runtime_error(format("stage %d: expected values %d stages ahead are beyond the last stage of "
                                                "the lattice", t, n));
            const int i = node >= 0 ? node : lattice->nearest(t, x);
            for (int k = 1; k <= n; ++k) lattice->expected(t, i, k, out + static_cast<std::size_t>(k - 1) * dim);
            return;
        }
        if (!process->expected_ahead(t, x, n, out))
            throw std::runtime_error(for_avg ? no_expectations_for_avg() : no_expectations());
    }

    // State view of stage t (see the file comment): a realised state when z is null, otherwise a
    // forecast state whose expectation of stage s is z + (s - z_first) * dim (s < z_first + z_len).
    struct View : StateView {
        const Impl& m;
        int t;
        const double* x;
        int node;
        const double* z;
        int z_first, z_len;
        mutable std::vector<double> buf;
        mutable int buf_n = 0;
        View(const Impl& impl, int t_, const double* x_, int node_, const double* z_ = nullptr, int z_first_ = 0,
             int z_len_ = 0)
            : m(impl), t(t_), x(x_), node(node_), z(z_), z_first(z_first_), z_len(z_len_) {}
        double value(int id) const override { return x[m.dim_of(id)]; }
        double expected(int id, int k) const override {
            const int d = m.dim_of(id);
            if (k <= 0) return x[d];
            if (z) {
                const int i = t + k - z_first;
                if (i < 0 || i >= z_len)
                    throw std::runtime_error(format("stage %d: the expected value %d stages ahead is beyond the last "
                                                    "stage of the %s", t, k, m.source()));
                return z[static_cast<std::size_t>(i) * m.dim + d];
            }
            if (k > buf_n) {
                buf.resize(static_cast<std::size_t>(k) * m.dim);
                m.forecast(t, x, node, k, buf.data(), true);
                buf_n = k;
            }
            return buf[static_cast<std::size_t>(k - 1) * m.dim + d];
        }
    };

    // ----------------------------------------------------------------------- LP data

    void write_image(HorizonLp& lp, int s, const View& v, std::vector<double>& img) const {
        const StageTemplate& tm = templates[s];
        if (tm.image_size() == 0) return;
        img.resize(tm.image_size());
        tm.evaluate(v, img.data());
        lp.apply_image(s, img.data());
    }

    // Data of every stage from the path (clairvoyant solutions).
    void load_path(HorizonLp& lp, const PathSet& ps, int p, std::vector<double>& img) const {
        for (int s = lp.first_stage(); s < T; ++s) write_image(lp, s, View(*this, s, ps.state(p, s), ps.node(p, s)), img);
    }

    // Data of a lookahead LP: the first stage at the realised state (x, node) when x is given, at
    // the forecast otherwise; the later stages along the forecast z (stage s at z + (s - z_first) *
    // dim).
    void load_forecast(HorizonLp& lp, const double* x, int node, const double* z, int z_first, int z_len,
                       std::vector<double>& img) const {
        const int t0 = lp.first_stage();
        for (int s = t0; s < T; ++s) {
            if (s == t0 && x) {
                write_image(lp, s, View(*this, s, x, node), img);
            } else {
                const double* zs = z + static_cast<std::size_t>(s - z_first) * dim;
                write_image(lp, s, View(*this, s, zs, -1, z, z_first, z_len), img);
            }
        }
    }

    // Solves; on failure writes the LP as '<error_dir>/fast_sddp_error_<status>_<tag>.mps' and throws.
    void solve_or_throw(HorizonLp& lp, const std::string& what, const std::string& tag) const {
        const LpStatus st = lp.solve();
        if (st == LpStatus::Optimal) return;
        const std::string name = format("fast_sddp_error_%s_%s.mps", to_string(st), tag.c_str());
        const std::string path = (std::filesystem::path(detail::error_directory(opt.error_dir)) / name).string();
        bool written = false;
        try {
            written = lp.write_mps(path);
        } catch (...) {
        }
        throw std::runtime_error(format("%s: the horizon LP of stages %d..%d is %s after the recovery ladder (%s %s)",
                                        what.c_str(), lp.first_stage(), T - 1, to_string(st),
                                        written ? "model written to" : "could not write the model to", path.c_str()));
    }

    // ----------------------------------------------------------------------- results

    int threads_for(int items, int num_threads) const {
        const int n = num_threads > 0 ? num_threads : opt.num_threads > 0 ? opt.num_threads : default_num_threads();
        return std::max(1, std::min(items, n));
    }

    double user(double v) const { return detail::user_sense(maximize, v); }

    // A simulation of N paths over the stages 0 .. Tn-1 (all NaN) and its layout.
    Simulation new_simulation(int N, int Tn, Layout& lay) const {
        Simulation sim;
        sim.N = N;
        sim.T = Tn;
        lay.Tn = Tn;
        lay.dec_series.assign(Tn, {});
        lay.dec_pos.assign(Tn, {});
        lay.dual_series.assign(Tn, {});
        lay.shadow_series.assign(Tn, {});
        for (int t = 0; t < Tn; ++t) {
            const StageTemplate& tm = templates[t];
            for (int id : tm.stored_vars) {
                lay.dec_series[t].push_back(index_of(sim.decision_names, model->var(id).name));
                lay.dec_pos[t].push_back(
                    static_cast<int>(std::find(tm.own_vars.begin(), tm.own_vars.end(), id) - tm.own_vars.begin()));
            }
            for (int r : tm.stored_rows) lay.dual_series[t].push_back(index_of(sim.dual_names, model->row(tm.model_rows[r]).name));
            for (int id : tm.final_res) lay.shadow_series[t].push_back(index_of(sim.shadow_names, model->var(id).name));
        }
        for (int d = 0; d < dim; ++d) sim.state_names.push_back(names.empty() ? format("s%d", d) : names[d]);
        lay.cells = sim.cells();
        sim.data.assign(static_cast<std::size_t>(sim.num_series()) * lay.cells, kNaN);
        const std::size_t nd = sim.decision_names.size(), nu = sim.dual_names.size(), ns = sim.shadow_names.size();
        lay.objectives = sim.series(0);
        lay.decisions = sim.series(1);
        lay.duals = sim.series(1 + static_cast<int>(nd));
        lay.shadows = sim.series(1 + static_cast<int>(nd + nu));
        lay.states = sim.series(1 + static_cast<int>(nd + nu + ns));
        return sim;
    }

    // Records stage t of path p from an LP whose blocks include t (and t + 1 when t < T - 1):
    // stage objective, decisions, duals, shadow prices (linking duals of stage t + 1) and the state.
    void record(const Layout& lay, int p, int t, const HorizonLp& lp, const double* state,
                std::vector<double>& buf) const {
        const std::size_t cell = static_cast<std::size_t>(p) * lay.Tn + t;
        const StageTemplate& tm = templates[t];
        lay.objectives[cell] = user(lp.stage_objective(t));
        buf.resize(std::max(tm.own_vars.size(), tm.final_res.size()));
        lp.own_solution(t, buf.data());
        for (std::size_t k = 0; k < lay.dec_series[t].size(); ++k)
            lay.decisions[lay.dec_series[t][k] * lay.cells + cell] = buf[lay.dec_pos[t][k]];
        for (std::size_t k = 0; k < lay.dual_series[t].size(); ++k)
            lay.duals[lay.dual_series[t][k] * lay.cells + cell] = user(lp.row_dual(t, tm.stored_rows[k]));
        if (t + 1 < T && !tm.final_res.empty()) {
            lp.linking_duals(t + 1, buf.data());
            for (std::size_t k = 0; k < lay.shadow_series[t].size(); ++k)
                lay.shadows[lay.shadow_series[t][k] * lay.cells + cell] = user(buf[k]);
        }
        for (int d = 0; d < dim; ++d) lay.states[d * lay.cells + cell] = state[d];
    }

    // Logs the mean and standard error of the discounted total objectives of a simulation.
    void log_totals(const Simulation& sim, const char* what) const {
        std::vector<double> totals(sim.N, 0.0);
        for (int p = 0; p < sim.N; ++p) {
            double w = 1.0;
            for (int t = 0; t < sim.T; ++t, w *= opt.discount)
                totals[p] += w * sim.stage_objective()[static_cast<std::size_t>(p) * sim.T + t];
        }
        const Stats st = stats(totals);
        Log::info(format("benchmark: %s, %d paths: mean discounted total objective %.6g, std. error %.3g", what,
                         sim.N, st.mean, st.std_error));
    }

    // ----------------------------------------------------------------------- paths

    PathSet sample(int N, int Tn, std::uint64_t seed, const MarkovProcess* from, const std::atomic<bool>* stop) const {
        if (N < 0) throw std::runtime_error("benchmark: negative number of paths");
        if (seed == 0) {
            std::random_device rd;
            seed = (static_cast<std::uint64_t>(rd()) << 32) ^ rd();
        }
        PathSet ps;
        ps.N = N;
        ps.T = Tn;
        ps.dim = dim;
        ps.x.resize(static_cast<std::size_t>(N) * Tn * dim);
        const std::size_t len = static_cast<std::size_t>(Tn) * dim;
        // Paths are generated sequentially, like Policy::simulate (processes need not be
        // thread-safe), with the same streams; the stop flag is checked every 1024 paths.
        auto stopped = [stop](int p) {
            if (stop && (p & 1023) == 0 && stop->load(std::memory_order_relaxed)) throw SimulationInterrupted();
        };
        if (!from && lattice) {
            ps.nodes.resize(static_cast<std::size_t>(N) * Tn);
            std::vector<int> nodes(lattice->T);
            for (int p = 0; p < N; ++p) {
                stopped(p);
                Rng rng = make_rng(seed, kPathPurpose, static_cast<std::uint64_t>(p));
                lattice->sample_path(nodes.data(), rng);
                for (int t = 0; t < Tn; ++t) {
                    std::copy_n(lattice->node(t, nodes[t]), dim, ps.x.data() + p * len + static_cast<std::size_t>(t) * dim);
                    ps.nodes[static_cast<std::size_t>(p) * Tn + t] = nodes[t];
                }
            }
            return ps;
        }
        const MarkovProcess& proc = from ? *from : *process;
        if (proc.dim() != dim)
            throw std::runtime_error(format("benchmark: process dimension %d differs from %d", proc.dim(), dim));
        if (proc.num_stages() < Tn)
            throw std::runtime_error(format("benchmark: the process has %d stages, %d requested", proc.num_stages(), Tn));
        std::vector<double> buf(static_cast<std::size_t>(proc.num_stages()) * dim);
        for (int p = 0; p < N; ++p) {
            stopped(p);
            Rng rng = make_rng(seed, kPathPurpose, static_cast<std::uint64_t>(p));
            proc.sample_path(buf.data(), rng);
            std::copy_n(buf.data(), len, ps.x.data() + p * len);
        }
        return ps;
    }

    static PathSet given(const double* paths, int N, int Tn, int dim) {
        if (N < 0) throw std::runtime_error("benchmark: negative number of paths");
        PathSet ps;
        ps.N = N;
        ps.T = Tn;
        ps.dim = dim;
        ps.x.assign(paths, paths + static_cast<std::size_t>(N) * Tn * dim);
        return ps;
    }

    // ----------------------------------------------------------------------- expected value

    // The expected path of the stages 0 .. forecast_end-1 (lock held): on a lattice the
    // unconditional expectations, for a process its expected_path.
    void compute_ev_path_locked() const {
        if (ev_path_done) return;
        ev_path_done = true;
        try {
            std::vector<double> z(static_cast<std::size_t>(forecast_end) * dim, 0.0);
            if (lattice) {
                for (int s = 0; s < forecast_end; ++s)
                    for (int i = 0; i < lattice->K[s]; ++i)
                        for (int d = 0; d < dim; ++d) z[static_cast<std::size_t>(s) * dim + d] += lattice->prob[s][i] * lattice->node(s, i)[d];
            } else {
                if (!process->initial_mean(z.data()))
                    throw std::runtime_error("benchmark: the process provides no expected initial state");
                if (!process->expected_path(forecast_end, z.data())) throw std::runtime_error(no_expectations());
            }
            ev_path = std::move(z);
        } catch (const std::exception& e) {
            ev_path_error = e.what();
        }
    }

    // Solves the expected-value problem once (lock held); a failure is recorded in ev_solve_error.
    void ensure_ev_solved_locked() const {
        compute_ev_path_locked();
        if (ev_solve_done) return;
        ev_solve_done = true;
        if (!ev_path_error.empty()) return;
        try {
            HorizonLp lp(templates, 0, opt.lp);
            std::vector<double> img, buf;
            load_forecast(lp, nullptr, -1, ev_path.data(), 0, forecast_end, img);
            lp.reset_basis();
            solve_or_throw(lp, "expected-value problem", "expected_value");
            ev_basis = lp.save_basis();
            ev_xout.assign(T, {});
            for (int t = 0; t < T; ++t) {
                ev_xout[t].resize(templates[t].final_res.size());
                lp.final_state(t, ev_xout[t].data());
            }
            Layout lay;
            ev_sim = new_simulation(1, T, lay);
            for (int t = 0; t < T; ++t) record(lay, 0, t, lp, ev_path.data() + static_cast<std::size_t>(t) * dim, buf);
        } catch (const std::exception& e) {
            ev_solve_error = e.what();
        }
    }

    void require_expectations() const {
        std::lock_guard<std::mutex> lock(ev_mutex);
        compute_ev_path_locked();
        if (!ev_path_error.empty()) throw std::runtime_error(ev_path_error);
    }

    // Starting basis of the clairvoyant solves: the basis of the expected-value problem, or the
    // all-slack basis (empty) when that problem is not available.
    std::vector<std::uint8_t> clairvoyant_basis() const {
        std::lock_guard<std::mutex> lock(ev_mutex);
        ensure_ev_solved_locked();
        if (ev_path_error.empty() && ev_solve_error.empty()) return ev_basis;
        if (!ev_warned) {
            ev_warned = true;
            if (!ev_path_error.empty())
                Log::debug("benchmark: no expected path; clairvoyant solves start from the all-slack basis");
            else
                Log::warn(format("benchmark: %s; clairvoyant solves start from the all-slack basis",
                                 ev_solve_error.c_str()));
        }
        return {};
    }

    // ----------------------------------------------------------------------- reference bases

    // Computes the missing reference bases of the given first stages (in parallel): stage 0 takes
    // the basis of the expected-value problem, stage t > 0 the optimal basis of the expected-value
    // problem's tail (the stages t .. T-1 along the expected path, the incoming resources of the
    // expected-value solution). Each depends on the expected path only, so the lookahead solves
    // start from bases that do not depend on the schedule. Returns copies for the given stages.
    std::vector<std::vector<std::uint8_t>> reference_bases(const std::vector<int>& stages, int num_threads,
                                                          const std::atomic<bool>* stop) const {
        std::lock_guard<std::mutex> lock(ref_mutex);
        bool ev_ok;
        {
            std::lock_guard<std::mutex> l2(ev_mutex);
            ensure_ev_solved_locked();
            if (!ev_path_error.empty()) throw std::runtime_error(ev_path_error);
            ev_ok = ev_solve_error.empty();
            if (!ev_ok && !ref_warned) {
                ref_warned = true;
                Log::warn(format("benchmark: %s; lookahead solves start from the all-slack basis",
                                 ev_solve_error.c_str()));
            }
        }
        if (ref_done.size() != static_cast<std::size_t>(T)) {
            ref_done.assign(T, 0);
            refs.assign(T, {});
        }
        std::vector<int> todo;
        for (int t : stages)
            if (!ref_done[t] && std::find(todo.begin(), todo.end(), t) == todo.end()) todo.push_back(t);
        if (ev_ok) {
            std::atomic<int> next{0};
            std::atomic<bool> abort{false};
            const int n = static_cast<int>(todo.size());
            const int threads = threads_for(n, num_threads);
            parallel_for(threads, threads, [&](int, int, int) {
                std::vector<double> img;
                try {
                    for (int k = next++; k < n && !abort && !(stop && stop->load(std::memory_order_relaxed));
                         k = next++) {
                        const int t = todo[k];
                        if (t == 0) {
                            refs[0] = ev_basis;
                        } else {
                            HorizonLp lp(templates, t, opt.lp);
                            load_forecast(lp, nullptr, -1, ev_path.data(), 0, forecast_end, img);
                            lp.set_initial_state(ev_xout[t - 1].data());
                            lp.reset_basis();
                            const LpStatus st = lp.solve();
                            if (st == LpStatus::Optimal)
                                refs[t] = lp.save_basis();
                            else
                                Log::warn(format("benchmark: the reference problem of stage %d is %s; its "
                                                 "lookahead solves start from the all-slack basis", t, to_string(st)));
                        }
                        ref_done[t] = 1;
                    }
                } catch (...) {
                    abort = true;
                    throw;
                }
            });
        } else {
            for (int t : todo) ref_done[t] = 1;
        }
        for (int t : todo)
            if (!ref_done[t]) throw SimulationInterrupted();
        std::vector<std::vector<std::uint8_t>> out;
        for (int t : stages) out.push_back(refs[t]);
        return out;
    }

    // ----------------------------------------------------------------------- runs

    Simulation run_clairvoyant(const PathSet& ps, int num_threads, const std::atomic<bool>* stop) const {
        Layout lay;
        Simulation sim = new_simulation(ps.N, T, lay);
        for (int p = 0; p < ps.N; ++p)
            for (int t = 0; t < T; ++t)
                for (int d = 0; d < dim; ++d) lay.states[d * lay.cells + static_cast<std::size_t>(p) * T + t] = ps.state(p, t)[d];
        if (ps.N == 0) return sim;
        const std::vector<std::uint8_t> basis = clairvoyant_basis();
        const int threads = threads_for(ps.N, num_threads);
        // Paths are handed out one at a time; every solve starts from `basis`, so the results do
        // not depend on which thread solves which path.
        std::atomic<int> next{0}, done{0};
        std::atomic<bool> abort{false};
        auto halt = [&] { return abort.load() || (stop && stop->load(std::memory_order_relaxed)); };
        parallel_for(threads, threads, [&](int, int, int) {
            HorizonLp lp(templates, 0, opt.lp);
            std::vector<double> img, buf;
            try {
                for (int p = next++; p < ps.N && !halt(); p = next++) {
                    load_path(lp, ps, p, img);
                    if (basis.empty()) lp.reset_basis();
                    else lp.load_basis(basis);
                    solve_or_throw(lp, format("clairvoyant solution of path %d", p), format("clairvoyant_path%d", p));
                    for (int t = 0; t < T; ++t) record(lay, p, t, lp, ps.state(p, t), buf);
                    done.fetch_add(1, std::memory_order_relaxed);
                }
            } catch (...) {
                abort = true;
                throw;
            }
        });
        if (done.load() < ps.N) throw SimulationInterrupted();
        log_totals(sim, "clairvoyant solutions");
        return sim;
    }

    // Loads and solves the lookahead LP of stage t (lp.first_stage() == t) at the realised state
    // (x, node) with incoming resources x_in, from `basis` (all-slack when empty).
    void solve_lookahead(HorizonLp& lp, const double* x, int node, const double* x_in,
                         const std::vector<std::uint8_t>& basis, std::vector<double>& img, std::vector<double>& fc,
                         const std::string& what, const std::string& tag) const {
        const int t = lp.first_stage();
        if (opt.update_expectations) {
            const int n = forecast_end - t - 1;
            fc.resize(static_cast<std::size_t>(std::max(n, 0)) * dim);
            forecast(t, x, node, n, fc.data());
            load_forecast(lp, x, node, fc.data(), t + 1, n, img);
        } else {
            load_forecast(lp, x, node, ev_path.data(), 0, forecast_end, img);
        }
        if (t > 0) lp.set_initial_state(x_in);
        if (basis.empty()) lp.reset_basis();
        else lp.load_basis(basis);
        solve_or_throw(lp, what, tag);
    }

    Simulation run_lookahead(const PathSet& ps, int num_threads, const std::atomic<bool>* stop) const {
        require_expectations();
        const int Tn = ps.T, N = ps.N;
        std::vector<int> stages(Tn);
        for (int t = 0; t < Tn; ++t) stages[t] = t;
        const std::vector<std::vector<std::uint8_t>> bases = reference_bases(stages, num_threads, stop);
        Layout lay;
        Simulation sim = new_simulation(N, Tn, lay);
        if (N == 0) return sim;
        const int threads = threads_for(N, num_threads);
        // Stage by stage over all paths: the LPs of stage t (one per thread) solve every path at
        // stage t from the reference basis of the stage, with the resources the path left at t - 1.
        std::vector<std::vector<double>> x_in(N), x_out(N);
        for (int t = 0; t < Tn; ++t) {
            std::atomic<int> next{0}, done{0};
            std::atomic<bool> abort{false};
            auto halt = [&] { return abort.load() || (stop && stop->load(std::memory_order_relaxed)); };
            parallel_for(threads, threads, [&](int, int, int) {
                HorizonLp lp(templates, t, opt.lp);
                std::vector<double> img, fc, buf;
                try {
                    for (int p = next++; p < N && !halt(); p = next++) {
                        solve_lookahead(lp, ps.state(p, t), ps.node(p, t), t > 0 ? x_in[p].data() : nullptr, bases[t],
                                        img, fc, format("lookahead policy, stage %d of path %d", t, p),
                                        format("lookahead_stage%d_path%d", t, p));
                        record(lay, p, t, lp, ps.state(p, t), buf);
                        x_out[p].resize(templates[t].final_res.size());
                        lp.final_state(t, x_out[p].data());
                        done.fetch_add(1, std::memory_order_relaxed);
                    }
                } catch (...) {
                    abort = true;
                    throw;
                }
            });
            if (done.load() < N) throw SimulationInterrupted();
            std::swap(x_in, x_out);
        }
        log_totals(sim, "lookahead policy");
        return sim;
    }
};

// ------------------------------------------------------------------------------- public API

HorizonSolver::HorizonSolver(std::shared_ptr<const Model> model, std::shared_ptr<const MarkovProcess> process,
                             std::shared_ptr<const Lattice> lattice, HorizonOptions options)
    : impl_(std::make_unique<Impl>(std::move(model), std::move(process), std::move(lattice), std::move(options))) {}

HorizonSolver::~HorizonSolver() = default;

int HorizonSolver::num_stages() const { return impl_->T; }
int HorizonSolver::dim() const { return impl_->dim; }
const std::vector<std::string>& HorizonSolver::state_names() const { return impl_->names; }
const Model& HorizonSolver::model() const { return *impl_->model; }
const std::vector<StageTemplate>& HorizonSolver::templates() const { return impl_->templates; }
const HorizonOptions& HorizonSolver::options() const { return impl_->opt; }

bool HorizonSolver::has_expectations() const {
    std::lock_guard<std::mutex> lock(impl_->ev_mutex);
    impl_->compute_ev_path_locked();
    return impl_->ev_path_error.empty();
}

Simulation HorizonSolver::clairvoyant(int num_paths, std::uint64_t seed, int num_threads,
                                      const std::atomic<bool>* stop) const {
    const PathSet ps = impl_->sample(num_paths, impl_->T, seed, nullptr, stop);
    return impl_->run_clairvoyant(ps, num_threads, stop);
}

Simulation HorizonSolver::clairvoyant_paths(const double* paths, int num_paths, int num_threads,
                                            const std::atomic<bool>* stop) const {
    return impl_->run_clairvoyant(Impl::given(paths, num_paths, impl_->T, impl_->dim), num_threads, stop);
}

Simulation HorizonSolver::expected_value() const {
    const Impl& m = *impl_;
    std::lock_guard<std::mutex> lock(m.ev_mutex);
    m.ensure_ev_solved_locked();
    if (!m.ev_path_error.empty()) throw std::runtime_error(m.ev_path_error);
    if (!m.ev_solve_error.empty()) throw std::runtime_error(m.ev_solve_error);
    m.log_totals(m.ev_sim, "expected-value problem");
    return m.ev_sim;
}

std::vector<double> HorizonSolver::expected_path() const {
    const Impl& m = *impl_;
    std::lock_guard<std::mutex> lock(m.ev_mutex);
    m.compute_ev_path_locked();
    if (!m.ev_path_error.empty()) throw std::runtime_error(m.ev_path_error);
    return std::vector<double>(m.ev_path.begin(), m.ev_path.begin() + static_cast<std::ptrdiff_t>(m.T) * m.dim);
}

Solution HorizonSolver::lookahead_solve(int stage, const double* state, const double* x_in) const {
    const Impl& m = *impl_;
    if (stage < 0 || stage >= m.T) throw std::out_of_range(format("benchmark: stage %d out of range", stage));
    if (stage > 0 && !x_in && !m.templates[stage].initial_res.empty())
        throw std::runtime_error(format("benchmark: stage %d needs the incoming state x_in", stage));
    m.require_expectations();
    const std::vector<std::uint8_t> basis = m.reference_bases({stage}, 1, nullptr)[0];
    HorizonLp lp(m.templates, stage, m.opt.lp);
    std::vector<double> img, fc, buf;
    m.solve_lookahead(lp, state, -1, x_in, basis, img, fc, format("lookahead policy, stage %d", stage),
                      format("lookahead_stage%d", stage));
    const StageTemplate& tm = m.templates[stage];
    Solution s;
    s.stage = stage;
    s.state.assign(state, state + m.dim);
    std::vector<double> own(tm.own_vars.size());
    lp.own_solution(stage, own.data());
    for (int id : tm.stored_vars) {
        s.decision_ids.push_back(id);
        s.decisions.push_back(own[std::find(tm.own_vars.begin(), tm.own_vars.end(), id) - tm.own_vars.begin()]);
    }
    for (int r : tm.stored_rows) {
        s.dual_ids.push_back(tm.model_rows[r]);
        s.duals.push_back(m.user(lp.row_dual(stage, r)));
    }
    const std::size_t n_out = tm.final_res.size();
    s.shadow_ids = tm.final_res;
    s.x_out.resize(n_out);
    lp.final_state(stage, s.x_out.data());
    s.shadow_prices.assign(n_out, kNaN);
    if (stage + 1 < m.T && n_out > 0) {
        lp.linking_duals(stage + 1, s.shadow_prices.data());
        for (double& v : s.shadow_prices) v = m.user(v);
    }
    s.stage_objective = m.user(lp.stage_objective(stage));
    s.objective = m.user(lp.objective());
    return s;
}

Simulation HorizonSolver::lookahead_simulate(int num_paths, int num_stages, std::uint64_t seed, int num_threads,
                                             std::shared_ptr<const MarkovProcess> sample_from,
                                             const std::atomic<bool>* stop) const {
    const Impl& m = *impl_;
    const int Tn = num_stages > 0 ? num_stages : m.T;
    if (Tn > m.T) throw std::runtime_error(format("benchmark: %d stages requested, the model has %d", Tn, m.T));
    m.require_expectations();
    const PathSet ps = m.sample(num_paths, Tn, seed, sample_from.get(), stop);
    return m.run_lookahead(ps, num_threads, stop);
}

Simulation HorizonSolver::lookahead_paths(const double* paths, int num_paths, int num_stages, int num_threads,
                                          const std::atomic<bool>* stop) const {
    const Impl& m = *impl_;
    const int Tn = num_stages > 0 ? num_stages : m.T;
    if (Tn > m.T) throw std::runtime_error(format("benchmark: %d stages requested, the model has %d", Tn, m.T));
    return m.run_lookahead(Impl::given(paths, num_paths, Tn, m.dim), num_threads, stop);
}

}  // namespace fsddp
