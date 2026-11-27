// The SDDP iteration on a scenario lattice (Sddp, sddp.hpp): setup,
// forward pass, stage-synchronous backward pass, root step and bound, stopping rules.
//
// Data per node (t, i), all held in Sddp::Impl:
//   images[t][i]   coefficient image of the node (random LP data evaluated at the node's values)
//   pools[t][i]    the node's value function (CutPool), cuts over the final resources of stage t
//                  (a single pools[t][0] for a stage whose nodes share one, share_cuts)
//   last_cut[t][i] the node's latest cut as a function of its incoming state x_in[t] (value and
//                  fixing duals of its last backward solve); the parent nodes merge these
//   basis[t][i]    basis snapshot of the node's last training solve (per_node_basis): its last
//                  backward solve, for a root its last forward-pass solve
//   tangents[t][i] (control_variate, t >= 1) the node's surrogate of its stage value for the
//                  control variate of the convergence check: tangents of its trial solves
// and per stage: points[t] (trial points, shared by the stage's pools) and slots[t] (cut-slot
// count of every stage-t LP).
//
// Trial points of an iteration: xout[p][t] is the x_out at stage t of trial source p, the forward
// path (SinglePath, p = 0) or node (t, p) (AllNodes). Node (t, i) uses the trial pair
// (xout[trial_in[t][i]][t-1], xout[trial[t][i]][t]) in the backward pass. With SinglePath both
// indices are 0; with AllNodes trial[t][i] = i and trial_in[t][i] is the predecessor drawn for the
// node.
//
// Experience replay (replay iterations, replay_backward_pass): batch[t] holds the replay anchors of
// stage t (point ids of points[t]), chosen while stage t+1 is processed; every node of stage t+1
// is solved at each anchor, and the nodes of stage t merge these cuts at the anchors.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "detail.hpp"

namespace fsddp {

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Purpose code of the test paths of the convergence check: test path i of a run is drawn from
// make_rng(seed, kTestPathPurpose, i), a function of the seed and i only (sddp.hpp, class Sddp).
constexpr std::uint64_t kTestPathPurpose = 3000;
// Purpose code of the random streams of the replay selection Random (make_rng); far above the
// purposes 0 (training paths) and kTestPathPurpose of the other streams.
constexpr std::uint64_t kReplayPurpose = 1ull << 40;
// Purpose code of the predecessor draws of the AllNodes forward pass: kAllNodesPurpose + iteration,
// with the node's global index as the stream index.
constexpr std::uint64_t kAllNodesPurpose = 1ull << 41;
// Purpose code of the paths of evaluate_control_variate: path p draws from
// make_rng(seed of the call, kControlPurpose, p).
constexpr std::uint64_t kControlPurpose = 1ull << 43;
// Replay anchors per solve task (one node, consecutive anchors of the batch): about this many,
// the anchors of a node split into equal chunks. Results do not depend on it (every replay solve
// starts from the node's basis snapshot); it trades LP loads against load balance.
constexpr int kReplayChunk = 8;

// Variance ratio of the control variate: the sample variance of the adjusted objectives over that
// of the raw objectives of the same paths (the squared ratio of their standard errors); NaN for
// fewer than two values and for raw objectives without spread. A raw standard deviation of at
// most kNoSpread times the scale of the row (the largest magnitude of the bound and of the raw and
// adjusted values) counts as no spread: it is round-off of the LP solutions, and the ratio would be
// meaningless (the raw window [0, -2.9e-11] with the adjusted window [0, 2.4] gave 6.7e21).
constexpr double kNoSpread = 1e-9;
double variance_ratio(const std::vector<double>& adjusted, const std::vector<double>& raw, double bound) {
    const Stats a = stats(adjusted), r = stats(raw);
    double scale = std::isfinite(bound) ? std::fabs(bound) : 0.0;
    for (double v : raw) scale = std::max(scale, std::fabs(v));
    for (double v : adjusted) scale = std::max(scale, std::fabs(v));
    const double sd = r.std_error * std::sqrt(static_cast<double>(r.n));
    if (!(sd > kNoSpread * scale)) return kNaN;
    const double q = a.std_error / r.std_error;
    return q * q;
}

// Hash of a point's coordinates in which -0.0 and 0.0 agree (points compared with ==).
std::uint64_t point_hash(const double* x, int dim) {
    std::uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int d = 0; d < dim; ++d) {
        const double v = x[d] == 0.0 ? 0.0 : x[d];
        std::uint64_t bits;
        std::memcpy(&bits, &v, sizeof bits);
        h ^= bits + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    }
    return h;
}

// Collects the state ids referenced by a coefficient (Var and Avg nodes).
void collect_ids(const Coef& c, std::vector<char>& used) {
    for (const Coef::Node& n : c.nodes())
        if ((n.op == Coef::Op::Var || n.op == Coef::Op::Avg) && n.id >= 0) {
            if (n.id >= static_cast<int>(used.size())) used.resize(n.id + 1, 0);
            used[n.id] = 1;
        }
}

}  // namespace

// All state of an Sddp (pimpl). The public Sddp methods at the end of the file forward to it.
struct Sddp::Impl {
    // Pooled LP with a record of the cuts it holds.
    struct LpEntry {
        std::unique_ptr<StageLp> lp;
        detail::CutRecord record;
    };

    // Per-thread scratch buffers (indexed by the parallel_for thread index).
    struct Workspace {
        std::vector<double> image;
        std::vector<double> probs;
        std::vector<const Cut*> children;
        std::vector<Cut> child_store;            // children's replay cuts, as Cut objects for merges
        std::vector<std::vector<double>> xout;   // per stage, for roll-outs that keep no trial pairs
    };

    // Cuts of the nodes of one stage at the replay anchors of the stage before (solves at x_in =
    // x_b): node j at anchor q has the intercept [j * nb + q] and the slope [(j * nb + q) * dim ..].
    struct ReplayCuts {
        int nb = 0, dim = 0;
        std::vector<double> intercept, slope;
    };

    // Surrogate h_t(x, i) of the stage value V_t(x, i) of node (t, i), t >= 1, as a function of
    // the incoming state x, for the control variate of the convergence check
    // (SddpOptions::control_variate): the maximum of the stored tangents
    // intercept + slope . x (minimisation form: value and fixing duals of the node's trial
    // solves), 0 while none is stored. Last: a ring buffer of the last `cap` tangents. All: every
    // tangent (cap 0). Level1: a CutPool with Level1 selection and no archive over the stage's
    // tangent_points; it stores the incoming states of the node's own trial solves (CutPool::add
    // registers the anchor of the new tangent), keeps the highest tangent at each of them and
    // frees for good a tangent that is the highest nowhere. A tangent is evaluated as
    // intercept + (slope . x), the product summed from the first coordinate, as in CutPool::at,
    // so that the stores agree exactly on the tangents they share. Written by the thread that
    // solves the node in the backward pass (one per node and stage), read outside the backward
    // pass.
    struct TangentStore {
        int dim = 0, cap = 0, count = 0, next = 0;
        std::vector<double> intercept, slope;
        std::unique_ptr<CutPool> pool;   // Level1 only

        void init(int d, ControlVariateCuts kind, int size, std::shared_ptr<PointTable> table) {
            dim = d;
            count = next = 0;
            cap = kind == ControlVariateCuts::Last ? size : 0;
            intercept.assign(cap, 0.0);
            slope.assign(static_cast<std::size_t>(cap) * d, 0.0);
            if (kind == ControlVariateCuts::Level1)
                pool = std::make_unique<CutPool>(d, CutSelection::Level1, 0, std::move(table));
        }
        // Stores the tangent a + g . x of a trial solve at incoming state `point` (an id of the
        // stage's tangent_points; used by Level1 only).
        void add(double a, const double* g, int point) {
            if (pool) {
                pool->add(g, a, point);
            } else if (cap == 0) {
                intercept.push_back(a);
                slope.insert(slope.end(), g, g + dim);
                ++count;
            } else {
                intercept[next] = a;
                std::copy_n(g, dim, slope.data() + static_cast<std::size_t>(next) * dim);
                next = (next + 1) % cap;
                if (count < cap) ++count;
            }
        }
        int size() const { return pool ? pool->num_active() : count; }
        // Maximum at x of the `use` most recent tangents (use < 0: of all stored tangents; Last is
        // the only store with an order), 0 when none is used.
        double value(const double* x, int use = -1) const {
            if (pool) return pool->empty() ? 0.0 : pool->value_at(x);
            const int n = use < 0 ? count : std::min(use, count);
            if (n <= 0) return 0.0;
            double best = -kInf;
            for (int m = 0; m < n; ++m) {
                const int l = cap == 0 ? count - 1 - m : (next - 1 - m + cap) % cap;
                const double* g = slope.data() + static_cast<std::size_t>(l) * dim;
                double s = 0.0;
                for (int d = 0; d < dim; ++d) s += g[d] * x[d];
                best = std::max(best, intercept[l] + s);
            }
            return best;
        }
        // Removes every tangent and releases the storage of All (Last keeps its buffer).
        void clear() {
            count = next = 0;
            if (pool) {
                pool->clear();
            } else if (cap == 0) {
                std::vector<double>().swap(intercept);
                std::vector<double>().swap(slope);
            }
        }
    };

    std::shared_ptr<const Model> model;
    std::shared_ptr<const Lattice> lattice;
    std::shared_ptr<const MarkovProcess> process;
    SddpOptions opt;
    int T = 0;
    int nthreads = 1;
    std::uint64_t seed = 0;
    bool maximize = false;

    std::vector<StageTemplate> templates;
    std::vector<int> dim_of_state;                         // model state id -> lattice dimension (-1 unused)
    std::vector<int> node_offset;                          // global index of node (t, 0)
    std::vector<std::vector<std::vector<double>>> images;  // [t][i]
    std::vector<std::shared_ptr<PointTable>> points;       // [t] trial points (cut anchors) of stage t
    std::vector<std::vector<CutPool>> pools;               // [t][i]; [t][0] for a shared stage
    std::vector<char> shared;                              // [t]: the nodes of stage t share pools[t][0]
    std::vector<std::vector<Cut>> last_cut;                // [t][i]
    // Control variate (control_variate only; all empty otherwise): the surrogates of the nodes of
    // stages >= 1, the incoming trial states of stage t (each Level1 store registers those of its
    // own trial solves), and the point id in tangent_points[t] of each trial source at the stage
    // being solved (register_tangent_points).
    std::vector<std::vector<TangentStore>> tangents;       // [t][i], t >= 1
    std::vector<std::shared_ptr<PointTable>> tangent_points;   // [t], t >= 1
    std::vector<int> tangent_point;                        // [source]
    std::vector<std::vector<std::vector<std::uint8_t>>> basis;   // [t][i]
    std::vector<int> slots;                                // [t] cut slots of every stage-t LP
    mutable std::vector<std::vector<LpEntry>> lps;         // [thread][t]
    std::vector<Workspace> workspaces;                     // [thread]

    Rng rng;
    std::vector<double> forward_objective;                 // per iteration, user sense
    // control_variate only: the adjusted forward objective per iteration (user sense), and V_0 of
    // every root at the bound solve of the last iteration (minimisation form; empty before the
    // first iteration and after set_points(0)), the surrogate of the root control.
    std::vector<double> forward_adjusted;
    std::vector<double> root_value;
    std::vector<SummaryRow> summary;
    std::atomic<bool> stop{false};
    std::atomic<long> solves{0};
    std::atomic<long> dropped{0};                          // cut coefficients dropped by cleaning
    std::atomic<long> recovered{0};                        // solves that needed the recovery ladder
    double cum_seconds = 0.0;
    int iterations = 0;                                    // completed training iterations
    bool stamp_binding_cuts = true;                        // Activity: stamp binding cuts after solves
    // State of a convergence check between iterations: the iteration of the last test (0: none),
    // the first iteration of the due scheduled test (0: none), the tests so far.
    struct CheckState {
        int last_test = 0;
        std::int64_t next_scheduled = 0;
        int num_tests = 0;
    };
    // What defines a convergence check besides the run's options: its tolerance, its objectives
    // (adjusted: the adjusted ones on the test paths), its window w >= 1, its spending of the error
    // probability and its relative spacing g. The run's own check takes them from the options
    // (check_rule), a StoppingRule from its fields.
    struct CheckRule {
        double gap_tolerance = 0.05;
        bool adjusted = false;
        int window_size = 20;
        bool spending = true;
        double spacing = 0.1;
    };
    CheckState check;                                      // of the run's own convergence check
    std::vector<ConvergenceTest> tests;                    // the tests of the run's own check
    double q = 0.0;                                        // normal_quantile(confidence_level), the screen's
    double q_fail = 0.0;                                   // normal_quantile(bound_test_fail_level)
    bool header_logged = false;
    std::vector<std::vector<double>> prev_dec, prev_shadow;   // per root, user sense
    bool have_prev = false;

    // Trial pairs of the current iteration (file comment): trial[t][i] = source of the node's x_out,
    // trial_in[t][i] = source of its x_in (all 0 with SinglePath, set by every AllNodes forward
    // pass otherwise); xout[source][t] = x_out.
    std::vector<std::vector<int>> trial, trial_in;
    std::vector<std::vector<std::vector<double>>> xout;
    // AllNodes: stage objectives of the nodes of the stage being solved.
    std::vector<double> node_objectives;
    // Sampled paths (the forward path, or test paths of the convergence check: lattice nodes or
    // process values) and the test paths' objectives.
    std::vector<int> path_nodes;
    std::vector<double> path_vals;
    std::vector<double> path_objectives;
    std::vector<double> path_controls;                     // control_variate: the test paths' controls
    // Point-table id of each source's trial point at the stage being processed (-1 = not used).
    std::vector<int> path_point;

    // Experience replay. batch[t]: replay anchors of stage t in the current (or last) replay
    // iteration, point ids ascending, with their coordinates in batch_x[t]; cursor[t]: the point id
    // at which the next cyclic selection of stage t starts. child_cuts: cuts of the nodes of the
    // stage processed last at the anchors of the stage being processed (merged there); own_cuts:
    // cuts of the stage being processed at the anchors of the stage before. pending_basis[i]: final
    // basis of node i's trial solve in a replay stage, installed after the stage's solves.
    std::vector<std::vector<int>> batch;
    std::vector<std::vector<double>> batch_x;
    std::vector<int> cursor;
    ReplayCuts own_cuts, child_cuts;
    std::vector<std::vector<std::uint8_t>> pending_basis;
    std::atomic<long> replay_solves{0};

    // Turns the stamping of binding cuts (Activity) off for its lifetime: solves that are not part
    // of the training (the bound solves of optimistic_bound(), the test paths of a convergence
    // check) leave the activity bookkeeping unchanged.
    struct NoMarks {
        bool& flag;
        explicit NoMarks(bool& f) : flag(f) { flag = false; }
        ~NoMarks() { flag = true; }
    };

    // ----------------------------------------------------------------------- state views

    // Lattice dimension of a model state id; throws for a state the lattice does not have.
    int dim_of(int id) const {
        const int d = id >= 0 && id < static_cast<int>(dim_of_state.size()) ? dim_of_state[id] : -1;
        if (d < 0) {
            const auto& names = model->state_names();
            throw std::runtime_error(format("state variable '%s' is not a lattice dimension",
                                            id >= 0 && id < static_cast<int>(names.size()) ? names[id].c_str() : "?"));
        }
        return d;
    }

    // State view at lattice node (t, i): values and expectations come from the lattice.
    struct NodeView : StateView {
        const Impl& m;
        int t, i;
        mutable std::vector<double> buf;
        NodeView(const Impl& impl, int t_, int i_) : m(impl), t(t_), i(i_) {}
        double value(int id) const override { return m.lattice->node(t, i)[m.dim_of(id)]; }
        double expected(int id, int k) const override {
            buf.resize(m.lattice->dim);
            m.lattice->expected(t, i, k, buf.data());
            return buf[m.dim_of(id)];
        }
    };

    // State view at an arbitrary state of stage t (process paths, policy evaluation): values from
    // the state, one-stage-ahead expectations from the process's expected_next (computed once).
    struct ContinuousView : StateView {
        const Impl& m;
        int t;
        const double* state;
        std::vector<double>& buf;
        mutable bool have = false;
        ContinuousView(const Impl& impl, int t_, const double* s, std::vector<double>& b)
            : m(impl), t(t_), state(s), buf(b) {}
        double value(int id) const override { return state[m.dim_of(id)]; }
        double expected(int id, int k) const override {
            if (k != 1) throw std::runtime_error(format("stage %d: expected values %d stages ahead are only available at lattice nodes", t, k));
            if (!have) {
                buf.resize(m.lattice->dim);
                if (!m.process)
                    throw std::runtime_error(format(
                        "stage %d: avg() at a state that is not a lattice node needs the process; train with "
                        "DynamicOptimizer(problem, process) or DynamicOptimizer(problem, process, lattice=lattice)", t));
                if (!m.process->expected_next(t, state, buf.data()))
                    throw std::runtime_error(format(
                        "stage %d: the process gives no conditional expectations for avg() (for example a "
                        "StateSpaceModel with expose_hidden=False, or a TimeSeriesSample)", t));
                have = true;
            }
            return buf[m.dim_of(id)];
        }
    };

    // Coefficient image of stage t at an arbitrary state.
    void image_at(int t, const double* state, std::vector<double>& out) const {
        const StageTemplate& tm = templates[t];
        out.resize(tm.image_size());
        if (tm.image_size() == 0) return;
        thread_local std::vector<double> buf;
        tm.evaluate(ContinuousView(*this, t, state, buf), out.data());
    }

    // ----------------------------------------------------------------------- setup

    Impl(std::shared_ptr<const Model> m, std::shared_ptr<const Lattice> l, SddpOptions o,
         std::shared_ptr<const MarkovProcess> p)
        : model(std::move(m)), lattice(std::move(l)), process(std::move(p)), opt(std::move(o)) {
        // Validate the inputs and options.
        if (!model) throw std::runtime_error("Sddp: null model");
        if (!lattice) throw std::runtime_error("Sddp: null lattice");
        lattice->validate();
        T = model->num_stages();
        if (T < 1) throw std::runtime_error("Sddp: the model has no stages");
        if (lattice->T < T)
            throw std::runtime_error(format("Sddp: the model has %d stages but the lattice only %d", T, lattice->T));
        if (opt.forward_on_process && opt.forward_pass == ForwardPassType::AllNodes)
            throw std::runtime_error("Sddp: the AllNodes forward pass solves the lattice nodes and cannot sample the "
                                     "process (forward_on_process)");
        if (opt.forward_on_process && !process)
            throw std::runtime_error("Sddp: forward_on_process requires an attached process");
        if (process) {
            if (process->dim() != lattice->dim)
                throw std::runtime_error(format("Sddp: process dimension %d differs from lattice dimension %d",
                                                process->dim(), lattice->dim));
            if (!lattice->names.empty() && !process->names().empty() && process->names() != lattice->names)
                throw std::runtime_error("Sddp: process and lattice state names differ");
            if (opt.forward_on_process && process->num_stages() < T)
                throw std::runtime_error(format("Sddp: the process has %d stages, the model %d", process->num_stages(), T));
        }
        if (opt.cut_selection == CutSelection::Activity && opt.activity_window < 1)
            throw std::runtime_error(format("Sddp: activity_window must be at least 1 (is %d)", opt.activity_window));
        if (opt.replay_interval < 0)
            throw std::runtime_error(format("Sddp: replay_interval must be at least 0 (is %d)", opt.replay_interval));
        if (opt.replay_batch_size < 0)
            throw std::runtime_error(format("Sddp: replay_batch_size must be at least 0 (is %d)", opt.replay_batch_size));
        if (opt.control_variate_size < 1)
            throw std::runtime_error(
                format("Sddp: control_variate_size must be at least 1 (is %d)", opt.control_variate_size));
        if (opt.bound_test_schedule < 0)
            throw std::runtime_error(
                format("Sddp: bound_test_schedule must be at least 0 (is %d)", opt.bound_test_schedule));
        check.next_scheduled = opt.bound_test_schedule;
        if (!(opt.confidence_level >= 0.5 && opt.confidence_level <= 1.0))
            throw std::runtime_error(
                format("Sddp: confidence_level must lie in [0.5, 1] (is %g)", opt.confidence_level));
        if (!(opt.bound_test_fail_level >= 0.5 && opt.bound_test_fail_level <= 1.0))
            throw std::runtime_error(
                format("Sddp: bound_test_fail_level must lie in [0.5, 1] (is %g)", opt.bound_test_fail_level));
        if (!(opt.bound_test_precision >= 0.0))
            throw std::runtime_error(
                format("Sddp: bound_test_precision must be at least 0 (is %g)", opt.bound_test_precision));
        if (!(opt.bound_test_spacing >= 0.0 && std::isfinite(opt.bound_test_spacing)))
            throw std::runtime_error(
                format("Sddp: bound_test_spacing must be a finite number of at least 0 (is %g)", opt.bound_test_spacing));
        q = normal_quantile(opt.confidence_level);
        q_fail = normal_quantile(opt.bound_test_fail_level);
        const bool by_delta =
            opt.replay_selection == ReplaySelection::Best || opt.replay_selection == ReplaySelection::Worst;
        if (opt.replay_interval > 0 && by_delta && opt.cut_selection != CutSelection::Level1)
            throw std::runtime_error(format("Sddp: replay selection %s needs cut selection level1 (is %s)",
                                            to_string(opt.replay_selection), to_string(opt.cut_selection)));
        // Thread count and the main random stream (the single forward path of every iteration).
        nthreads = opt.num_threads > 0 ? opt.num_threads : default_num_threads();
        nthreads = std::max(1, nthreads);
        seed = opt.seed;
        if (seed == 0) {
            std::random_device rd;
            seed = (static_cast<std::uint64_t>(rd()) << 32) ^ rd();
            if (seed == 0) seed = 1;
        }
        rng = make_rng(seed, 0, 0);
        maximize = model->maximize();

        templates = compile_model(*model, opt.discount);
        map_states();

        // Per-node data: images evaluated once at the node values, empty pools over one shared
        // point table per stage, no cuts, no bases, no trial pairs.
        node_offset.assign(T, 0);
        for (int t = 1; t < T; ++t) node_offset[t] = node_offset[t - 1] + lattice->K[t - 1];
        images.resize(T);
        points.resize(T);
        pools.resize(T);
        shared.assign(T, 0);
        last_cut.resize(T);
        basis.resize(T);
        trial.resize(T);
        trial_in.resize(T);
        for (int t = 0; t < T; ++t) {
            const int K = lattice->K[t];
            const StageTemplate& tm = templates[t];
            images[t].resize(K);
            for (int i = 0; i < K; ++i) {
                images[t][i].resize(tm.image_size());
                if (tm.image_size() > 0) tm.evaluate(NodeView(*this, t, i), images[t][i].data());
            }
            const int dim = static_cast<int>(tm.final_res.size());
            points[t] = std::make_shared<PointTable>(dim);
            CutPool empty(dim, opt.cut_selection, opt.max_archived_cuts, points[t]);
            // The replay selections Best and Worst rank points by the merged values the pools record.
            if (opt.replay_interval > 0 && by_delta) empty.keep_merged_values(true);
            // A shared pool needs equal transition rows (the same expected cost-to-go at every node).
            shared[t] = opt.share_cuts && t + 1 < T && K > 1 && lattice->fwd[t].shared();
            pools[t].assign(shared[t] ? 1 : K, empty);
            last_cut[t].resize(K);
            basis[t].resize(K);
            trial[t].assign(K, 0);
            trial_in[t].assign(K, 0);
        }
        // Control variate: an empty surrogate per node of the stages >= 1 (none without it).
        if (opt.control_variate) {
            tangents.resize(T);
            tangent_points.resize(T);
            for (int t = 1; t < T; ++t) {
                const int d = static_cast<int>(templates[t].initial_res.size());
                tangent_points[t] = std::make_shared<PointTable>(d);
                tangents[t].resize(lattice->K[t]);
                for (TangentStore& s : tangents[t])
                    s.init(d, opt.control_variate_cuts, opt.control_variate_size, tangent_points[t]);
            }
        }
        batch.resize(T);
        batch_x.resize(T);
        cursor.assign(T, 0);
        slots.assign(T, std::max(1, opt.lp.initial_cut_rows));
        lps.resize(nthreads);
        for (auto& row : lps) row.resize(T);
        workspaces.resize(nthreads);
    }

    // Maps the state ids used by the model's coefficients to lattice dimensions by name; without
    // lattice names, state id k is dimension k.
    void map_states() {
        std::vector<char> used;
        for (const StageTemplate& tm : templates)
            for (const Binding& b : tm.bindings) collect_ids(b.coef, used);
        const auto& names = model->state_names();
        dim_of_state.assign(names.size(), -1);
        std::string missing;
        for (std::size_t id = 0; id < used.size(); ++id) {
            if (!used[id]) continue;
            int d = -1;
            if (lattice->names.empty()) {
                if (static_cast<int>(id) < lattice->dim) d = static_cast<int>(id);
            } else {
                for (int k = 0; k < lattice->dim; ++k)
                    if (lattice->names[k] == names[id]) d = k;
            }
            if (d < 0) missing += (missing.empty() ? "" : ", ") + names[id];
            else dim_of_state[id] = d;
        }
        if (!missing.empty()) throw std::runtime_error("Sddp: state variables missing from the lattice: " + missing);
    }

    // ----------------------------------------------------------------------- LP solves

    // Thread k's LP of stage t, created on first use and grown to the stage's slot count.
    LpEntry& entry(int k, int t) const {
        if (k < 0 || k >= nthreads || t < 0 || t >= T)
            throw std::out_of_range(format("Sddp::lp(%d, %d) out of range", k, t));
        LpEntry& e = lps[k][t];
        if (!e.lp) e.lp = std::make_unique<StageLp>(templates[t], opt.lp);
        e.lp->ensure_slots(slots[t]);
        if (e.lp->num_slots() != slots[t])
            throw std::logic_error(format("stage %d: LP has %d cut slots, expected %d", t, e.lp->num_slots(), slots[t]));
        return e;
    }

    // Grows the per-stage slot counts (single-threaded, before a phase that solves) so that every
    // pool fits, with room for the two slots a backward-pass update of a pool can take (a
    // re-activated cut and the new cut) when `adding`. All LPs of a stage are resized to the same
    // count in entry(), which keeps solves independent of the thread that runs them.
    void sync_slots(bool adding) {
        for (int t = 0; t < T; ++t) {
            int needed = 0;
            for (const CutPool& p : pools[t]) needed = std::max(needed, p.slot_count() + (adding ? 2 : 0));
            if (needed > slots[t]) slots[t] = StageLp::slot_growth(slots[t], needed);
        }
    }

    // Solves node (t, i)'s LP with thread k at x_in. image == nullptr uses the node image; otherwise
    // the given image (continuous state) with the node's value function. With Activity the cuts
    // whose rows are binding are stamped with the iteration (unless stamp_binding_cuts is off). The
    // solve starts from the node's basis snapshot basis[t][i] (per_node_basis); `save` (optional)
    // receives its final basis: the node's snapshot itself for backward solves and the
    // forward-pass solves of the roots, a separate buffer for trial solves of a replay stage (whose
    // other solves read the snapshot).
    // Pool of node (t, i) and its key for the cut tags of the stage LPs (detail::load_cuts): nodes
    // with a shared pool use one key, so that their cut rows stay in the LP from node to node.
    CutPool& pool_of(int t, int i) { return pools[t][shared[t] ? 0 : i]; }
    const CutPool& pool_of(int t, int i) const { return pools[t][shared[t] ? 0 : i]; }
    int pool_key(int t, int i) const { return node_offset[t] + (shared[t] ? 0 : i); }

    StageLp& solve(int k, int t, int i, const std::vector<double>* image, const double* x_in,
                   std::vector<std::uint8_t>* save) {
        // Load the node: its image (skipped when the LP holds it already) or the given image, its
        // cuts (only the slots that changed), the incoming state and the starting basis.
        LpEntry& e = entry(k, t);
        StageLp& lp = *e.lp;
        const int g = node_offset[t] + i;
        const StageTemplate& tm = templates[t];
        if (!image) {
            if (lp.loaded_node != g) {
                if (tm.image_size() > 0) lp.apply_image(images[t][i].data());
                lp.loaded_node = g;
            }
        } else {
            if (tm.image_size() > 0) lp.apply_image(image->data());
            lp.loaded_node = -1;
        }
        const bool use_basis = opt.per_node_basis && !basis[t][i].empty();
        detail::load_cuts(lp, pool_key(t, i), pool_of(t, i), &e.record);
        if (t > 0) lp.set_initial_state(x_in);
        // With per-node bases a node without a saved basis starts from the all-slack basis, so a
        // solve never depends on what the pooled LP held before (thread scheduling).
        if (use_basis) lp.load_basis(basis[t][i]);
        else if (opt.per_node_basis) lp.reset_basis();
        solves.fetch_add(1, std::memory_order_relaxed);
        detail::solve_or_throw(lp, t, i, opt.error_dir);
        if (lp.last_attempts() > 1) recovered.fetch_add(1, std::memory_order_relaxed);
        if (opt.per_node_basis && save) *save = lp.save_basis();
        if (opt.cut_selection == CutSelection::Activity && stamp_binding_cuts) mark_binding(lp, pool_of(t, i));
        return lp;
    }

    // Stamps the active cuts of `pool` whose LP rows are binding in `lp`'s last solution with the
    // current iteration. Cost O(slots). Concurrent calls for one pool write the same iteration
    // number.
    void mark_binding(const StageLp& lp, CutPool& pool) const {
        const std::uint32_t now = static_cast<std::uint32_t>(iterations);
        const int n = pool.slot_count();
        for (int s = 0; s < n; ++s) {
            const int id = pool.slot_owner(s);
            if (id >= 0 && lp.cut_binding(s)) pool.mark_binding(id, now);
        }
    }

    // ----------------------------------------------------------------------- forward pass

    // Values per sampled process path.
    int process_stride() const { return process->num_stages() * lattice->dim; }

    // Control of stage t >= 1 of the control variate (minimisation form, undiscounted): the
    // surrogate of node (t, node) at the incoming state x minus its expectation over the
    // successors of node (t-1, prev), sum_q p_q h_t(x, q) in the order of the transition row. No
    // LP is solved; `use` as in TangentStore::value. 0 without stored tangents.
    double control(int t, int prev, int node, const double* x, int use = -1) const {
        const Csr& f = lattice->fwd[t - 1];
        double expected = 0.0;
        for (int q = f.begin(prev); q < f.end(prev); ++q) expected += f.val[q] * tangents[t][f.idx[q]].value(x, use);
        return tangents[t][node].value(x, use) - expected;
    }

    // Root control of the control variate: V_0 of root r at the last bound solve minus the
    // probability-weighted V_0 of all roots; 0 before the first bound solve (and for one root).
    double root_control(int r) const {
        if (root_value.empty()) return 0.0;
        double expected = 0.0;
        for (int q = 0; q < lattice->K[0]; ++q) expected += lattice->prob[0][q] * root_value[q];
        return root_value[r] - expected;
    }

    // Rolls the policy along one path with thread k's LPs: lattice nodes (nodes[t]) or process
    // values (values + t*dim; the value function is the nearest node's, the coefficients are
    // evaluated at the values). Stage t starts from x_in = x_out of stage t-1. Returns the
    // discounted minimisation-form objective; xo[t] receives x_out. With save_root (the training
    // forward pass) the stage-0 solve saves its final basis as the root's snapshot. With
    // `control` (control_variate, lattice paths only) *control receives the discounted sum of the
    // path's controls, root_control of its root plus gamma^t control(t, ...) at the incoming state
    // of every stage t >= 1; the adjusted objective is the result minus *control.
    double roll_out(int k, const int* nodes, const double* values, std::vector<std::vector<double>>& xo,
                    bool save_root = false, double* control = nullptr) {
        xo.resize(T);
        double total = 0.0, disc = 1.0, c = 0.0;
        const bool controls = control && nodes;
        for (int t = 0; t < T; ++t) {
            int i;
            const std::vector<double>* img = nullptr;
            if (values) {
                const double* s = values + static_cast<std::size_t>(t) * lattice->dim;
                i = lattice->nearest(t, s);
                image_at(t, s, workspaces[k].image);
                img = &workspaces[k].image;
            } else {
                i = nodes[t];
            }
            if (controls) c += t == 0 ? root_control(i) : disc * this->control(t, nodes[t - 1], i, xo[t - 1].data());
            StageLp& lp = solve(k, t, i, img, t > 0 ? xo[t - 1].data() : nullptr,
                                t == 0 && save_root ? &basis[0][i] : nullptr);
            xo[t].resize(templates[t].final_res.size());
            lp.final_state(xo[t].data());
            total += disc * lp.stage_objective();
            disc *= opt.discount;
        }
        if (control) *control = c;
        return total;
    }

    // Samples n paths sequentially, path p with make_rng(seed, purpose, first + p), into path_nodes
    // or path_vals (processes need not be thread-safe).
    void sample_paths(int n, std::uint64_t purpose, int first, bool on_process) {
        if (on_process) {
            const int stride = process_stride();
            path_vals.resize(static_cast<std::size_t>(n) * stride);
            for (int p = 0; p < n; ++p) {
                Rng r = make_rng(seed, purpose, static_cast<std::uint64_t>(first + p));
                process->sample_path(path_vals.data() + static_cast<std::size_t>(p) * stride, r);
            }
        } else {
            const int stride = lattice->T;
            path_nodes.resize(static_cast<std::size_t>(n) * stride);
            for (int p = 0; p < n; ++p) {
                Rng r = make_rng(seed, purpose, static_cast<std::uint64_t>(first + p));
                lattice->sample_path(path_nodes.data() + static_cast<std::size_t>(p) * stride, r);
            }
        }
    }

    // Node path / value path p of the last sample_paths call.
    const int* nodes_of(int p) const { return path_nodes.data() + static_cast<std::size_t>(p) * lattice->T; }
    const double* values_of(int p) const { return path_vals.data() + static_cast<std::size_t>(p) * process_stride(); }

    // Forward pass: samples the iteration's path from the main stream and rolls the current policy
    // along it; its trial points (source 0, xout[0]) serve every node of every stage (trial and
    // trial_in stay 0). The root solve saves the root's basis snapshot. Appends the iteration's
    // forward objective and, with control_variate, its adjusted objective (the raw one for a
    // process path): the surrogates were stored by earlier backward passes and bound solves, so
    // they are fixed before the path is drawn. AllNodes: all_nodes_forward_pass.
    void forward_pass() {
        if (opt.forward_pass == ForwardPassType::AllNodes) {
            all_nodes_forward_pass();
            return;
        }
        const bool on_process = opt.forward_on_process;
        if (xout.empty()) xout.resize(1);
        if (on_process) {
            path_vals.resize(process_stride());
            process->sample_path(path_vals.data(), rng);
        } else {
            path_nodes.resize(lattice->T);
            lattice->sample_path(path_nodes.data(), rng);
        }
        double c = 0.0;
        const double objective = roll_out(0, on_process ? nullptr : path_nodes.data(),
                                          on_process ? path_vals.data() : nullptr, xout[0], true,
                                          opt.control_variate && !on_process ? &c : nullptr);
        forward_objective.push_back(detail::user_sense(maximize, objective));
        if (opt.control_variate) forward_adjusted.push_back(detail::user_sense(maximize, objective - c));
    }

    // Predecessor drawn for node (t, i), t >= 1, in the AllNodes forward pass of the given
    // iteration (0-based).
    int predecessor(int iteration, int t, int i) const {
        Rng r = make_rng(seed, kAllNodesPurpose + static_cast<std::uint64_t>(iteration),
                         static_cast<std::uint64_t>(node_offset[t] + i));
        return lattice->sample_prev(t, i, r);
    }

    // AllNodes forward pass: every node is solved once with the current value functions, stage by
    // stage (stage t is finished before t+1 starts; the nodes of a stage are handed out from a
    // shared counter). A root starts from the initial resources, node (t, i) from the x_out of its
    // drawn predecessor m: trial[t][i] = i, trial_in[t][i] = m, xout[i][t] = its x_out. Every solve
    // starts from the node's basis snapshot and leaves it unchanged (a root saves its final basis
    // as its snapshot; each node is solved once), and the draws come from per-node streams, so the
    // iteration does not depend on the thread count. The forward objective is
    // sum_t gamma^t sum_i p(t, i) r(t, i), summed in node order; it is not the objective of a
    // path, so its adjusted objective (control_variate) is the same value.
    void all_nodes_forward_pass() {
        int max_k = 0;
        for (int t = 0; t < T; ++t) max_k = std::max(max_k, lattice->K[t]);
        if (static_cast<int>(xout.size()) < max_k) xout.resize(max_k);
        for (auto& stages : xout) stages.resize(T);
        double objective = 0.0, disc = 1.0;
        for (int t = 0; t < T; ++t) {
            const int K = lattice->K[t];
            const int dim = static_cast<int>(templates[t].final_res.size());
            node_objectives.assign(K, 0.0);
            std::atomic<int> next{0};
            parallel_for(std::min(nthreads, K), nthreads, [&](int, int, int k) {
                for (int i = next++; i < K; i = next++) {
                    const int m = t > 0 ? predecessor(iterations, t, i) : i;
                    trial[t][i] = i;
                    trial_in[t][i] = m;
                    StageLp& lp = solve(k, t, i, nullptr, t > 0 ? xout[m][t - 1].data() : nullptr,
                                        t == 0 ? &basis[0][i] : nullptr);
                    std::vector<double>& x = xout[i][t];
                    x.resize(dim);
                    lp.final_state(x.data());
                    node_objectives[i] = lp.stage_objective();
                }
            });
            double stage = 0.0;
            for (int i = 0; i < K; ++i) stage += lattice->prob[t][i] * node_objectives[i];
            objective += disc * stage;
            disc *= opt.discount;
        }
        forward_objective.push_back(detail::user_sense(maximize, objective));
        if (opt.control_variate) forward_adjusted.push_back(forward_objective.back());
    }

    // Policy evaluation on test paths first, ..., first + count - 1 of the convergence check (path i
    // drawn here from make_rng(seed, kTestPathPurpose, i), on the lattice or, with
    // forward_on_process, on the process): forward roll-outs that record no trial points, cuts,
    // bases or cut stamps. Appends their user-sense discounted objectives to out. With `raw`
    // (control_variate, lattice paths) out receives the adjusted objectives and raw the
    // objectives themselves; the controls solve no LP.
    void sample_test_paths(int first, int count, std::vector<double>& out, std::vector<double>* raw = nullptr) {
        const bool on_process = opt.forward_on_process;
        const NoMarks no_marks(stamp_binding_cuts);
        sample_paths(count, kTestPathPurpose, first, on_process);
        path_objectives.resize(count);
        if (raw) path_controls.assign(count, 0.0);
        parallel_for(count, nthreads, [&](int b, int e, int k) {
            for (int p = b; p < e; ++p)
                path_objectives[p] = roll_out(k, on_process ? nullptr : nodes_of(p),
                                              on_process ? values_of(p) : nullptr, workspaces[k].xout, false,
                                              raw ? &path_controls[p] : nullptr);
        });
        for (int p = 0; p < count; ++p) {
            if (raw) {
                out.push_back(detail::user_sense(maximize, path_objectives[p] - path_controls[p]));
                raw->push_back(detail::user_sense(maximize, path_objectives[p]));
            } else {
                out.push_back(detail::user_sense(maximize, path_objectives[p]));
            }
        }
    }

    // Diagnostic of the control variate (Sddp::evaluate_control_variate).
    // Lattice paths from make_rng(eval_seed,
    // kControlPurpose, p); the roll-outs solve like test paths (no bases saved, no cut stamps, no
    // trial points) and the solve counter is restored, so the training is unchanged. The stage-t
    // control is control(t, ...) with `use` tangents (-1: all stored), at the incoming state x =
    // x_out of stage t-1 (no LP solve); with `exact`, every successor is also solved at x for the
    // transition noise and the local gap. Minimisation form inside, the user's sense in the result.
    ControlVariateSample evaluate_control_variate(int num_paths, std::uint64_t eval_seed, int use, bool exact) {
        if (num_paths < 1)
            throw std::invalid_argument(format("evaluate_control_variate: %d paths (at least 1)", num_paths));
        if (use < -1) throw std::invalid_argument(format("evaluate_control_variate: %d tangents (-1, 0 or more)", use));
        if (use > 0 && (tangents.empty() || opt.control_variate_cuts != ControlVariateCuts::Last))
            throw std::invalid_argument(
                "evaluate_control_variate: a number of most recent tangents needs control_variate with "
                "control_variate_cuts last");
        sync_slots(false);
        const NoMarks no_marks(stamp_binding_cuts);
        const long solves_before = solves.load();
        const double s = maximize ? -1.0 : 1.0;
        ControlVariateSample out;
        out.N = num_paths;
        out.T = T;
        // The bound: the probability-weighted root values.
        double bound = 0.0;
        for (int r = 0; r < lattice->K[0]; ++r)
            bound += lattice->prob[0][r] * solve(0, 0, r, nullptr, nullptr, nullptr).objective();
        out.bound = s * bound;
        const int LT = lattice->T;
        std::vector<int> nodes(static_cast<std::size_t>(num_paths) * LT);
        for (int p = 0; p < num_paths; ++p) {
            Rng r = make_rng(eval_seed, kControlPurpose, static_cast<std::uint64_t>(p));
            lattice->sample_path(nodes.data() + static_cast<std::size_t>(p) * LT, r);
        }
        const std::size_t cells = static_cast<std::size_t>(num_paths) * T;
        out.objective.assign(num_paths, 0.0);
        out.root_value.assign(num_paths, 0.0);
        out.control.assign(cells, 0.0);
        if (exact) {
            out.transition.assign(cells, 0.0);
            out.gap.assign(cells, 0.0);
        }
        parallel_for(num_paths, nthreads, [&](int b, int e, int k) {
            std::vector<std::vector<double>>& xo = workspaces[k].xout;
            xo.resize(T);
            for (int p = b; p < e; ++p) {
                const int* path = nodes.data() + static_cast<std::size_t>(p) * LT;
                const std::size_t row = static_cast<std::size_t>(p) * T;
                double total = 0.0, disc = 1.0, theta_prev = 0.0;
                for (int t = 0; t < T; ++t) {
                    const int i = path[t];
                    const double* x = t > 0 ? xo[t - 1].data() : nullptr;
                    if (t > 0 && use != 0 && !tangents.empty())
                        out.control[row + t] = s * disc * control(t, path[t - 1], i, x, use);
                    StageLp& lp = solve(k, t, i, nullptr, x, nullptr);
                    const double value = lp.objective();
                    const double theta = lp.theta();
                    total += disc * lp.stage_objective();
                    xo[t].resize(templates[t].final_res.size());
                    lp.final_state(xo[t].data());
                    if (t == 0) {
                        out.root_value[p] = s * value;
                        out.control[row] = s * (value - bound);
                        if (exact) out.transition[row] = s * (value - bound);
                    } else if (exact) {
                        // The realised node's value is the solve above; the other successors of
                        // the previous node are solved at x (the LP's solution is read already).
                        const Csr& f = lattice->fwd[t - 1];
                        double expected = 0.0;
                        for (int q = f.begin(path[t - 1]); q < f.end(path[t - 1]); ++q) {
                            const int m = f.idx[q];
                            expected += f.val[q] * (m == i ? value : solve(k, t, m, nullptr, x, nullptr).objective());
                        }
                        out.transition[row + t] = s * disc * (value - expected);
                        out.gap[row + t] = s * disc * (expected - theta_prev);
                    }
                    theta_prev = theta;
                    disc *= opt.discount;
                }
                out.objective[p] = s * total;
            }
        });
        solves.store(solves_before);
        return out;
    }

    // Sddp::evaluate_test_paths: test paths first .. first + count - 1 as a test simulates them;
    // the solve counter is restored, so the training is unchanged.
    std::vector<double> evaluate_test_paths(int first, int count, bool adjusted) {
        if (first < 0 || count < 1)
            throw std::invalid_argument(
                format("evaluate_test_paths: first path %d and %d paths (first >= 0, at least 1 path)", first, count));
        if (adjusted && (!opt.control_variate || opt.forward_on_process))
            throw std::invalid_argument(
                "evaluate_test_paths: adjusted objectives need control_variate and lattice paths");
        sync_slots(false);
        const long solves_before = solves.load();
        std::vector<double> out, raw;
        sample_test_paths(first, count, out, adjusted ? &raw : nullptr);
        solves.store(solves_before);
        return out;
    }

    // ----------------------------------------------------------------------- backward pass

    // Lowers cut coefficients that are negligible (cut cleaning).
    void clean(int t, Cut& cut) {
        const StageTemplate& tm = templates[t];
        const int n = clean_cut(cut, tm.final_res_lb.data(), tm.final_res_ub.data(), opt.cut_impact_tolerance,
                                opt.cut_coef_tolerance);
        if (n > 0) dropped.fetch_add(n, std::memory_order_relaxed);
    }

    // Appends the trial point x_out[t] of every source used at stage t to the stage's point table
    // (single-threaded, in source order) and records its id in path_point. AllNodes: a point with
    // exactly the coordinates of an earlier node's point of the iteration (-0.0 == 0.0) is not
    // appended again and shares that point's id.
    void register_trial_points(int t) {
        path_point.assign(xout.size(), -1);
        if (opt.forward_pass == ForwardPassType::SinglePath) {
            path_point[0] = points[t]->add(xout[0][t].data());
            return;
        }
        const int K = lattice->K[t], dim = points[t]->dim();
        std::unordered_multimap<std::uint64_t, int> seen;   // hash -> source with a new point
        seen.reserve(static_cast<std::size_t>(K));
        for (int p = 0; p < K; ++p) {
            const double* x = xout[p][t].data();
            const std::uint64_t h = point_hash(x, dim);
            const auto range = seen.equal_range(h);
            auto it = range.first;
            while (it != range.second && !std::equal(x, x + dim, xout[it->second][t].data())) ++it;
            if (it != range.second) {
                path_point[p] = path_point[it->second];
            } else {
                path_point[p] = points[t]->add(x);
                seen.emplace(h, p);
            }
        }
    }

    // Merges the children's last cuts at anchor h (point id `point` of the stage's table) into pool
    // (t, i). Every node of stage t+1 was solved earlier in the same backward pass, so every child
    // has its cut. The trial point is registered with the pool even when the merged cut is
    // rejected.
    void merge_into(int t, int i, const double* h, int point, Workspace& w) {
        const Csr& f = lattice->fwd[t];
        w.children.clear();
        w.probs.clear();
        for (int e = f.begin(i); e < f.end(i); ++e) {
            w.children.push_back(&last_cut[t + 1][f.idx[e]]);
            w.probs.push_back(f.val[e]);
        }
        merge_children(t, i, h, point, w);
    }

    // Merges the cuts in w.children (weights w.probs) at anchor h (point id `point`) into pool
    // (t, i): risk measure, cleaning, registration of the point, the merged value (replay
    // selections Best and Worst), rejection threshold, add.
    void merge_children(int t, int i, const double* h, int point, Workspace& w) {
        if (w.children.empty()) return;
        CutPool& pool = pool_of(t, i);
        Cut cut = opt.risk.merge(w.probs.data(), w.children, h, pool.dim());
        clean(t, cut);
        // After the registration the active cuts attain the pool's maximum at h.
        const int k = pool.register_point(point);
        if (pool.keeps_merged_values()) pool.set_merged_value(k, cut.value);
        if (pool.improves(cut, opt.cut_rejection_threshold)) pool.add(cut.slope.data(), cut.intercept, point);
    }

    // Merges the children's replay cuts at replay anchor q of stage t (batch[t][q]) into pool (t, i).
    // Every node of stage t+1 was solved at every anchor, so every child has its cut.
    void merge_replay(int t, int i, int q, Workspace& w) {
        const Csr& f = lattice->fwd[t];
        const int nb = child_cuts.nb, dim = child_cuts.dim;
        w.children.clear();
        w.probs.clear();
        if (static_cast<int>(w.child_store.size()) < f.nnz(i)) w.child_store.resize(f.nnz(i));
        int c = 0;
        for (int e = f.begin(i); e < f.end(i); ++e, ++c) {
            const std::size_t at = static_cast<std::size_t>(f.idx[e]) * nb + q;
            Cut& cut = w.child_store[c];
            cut.intercept = child_cuts.intercept[at];
            cut.slope.assign(child_cuts.slope.data() + at * dim, child_cuts.slope.data() + (at + 1) * dim);
            w.children.push_back(&cut);
            w.probs.push_back(f.val[e]);
        }
        merge_children(t, i, batch_x[t].data() + static_cast<std::size_t>(q) * dim, batch[t][q], w);
    }

    // Activity: archives the cuts of pool (t, i) that were not binding during the last
    // activity_window iterations (before the pool's update in this iteration).
    void retire_idle(int t, int i) {
        if (opt.cut_selection == CutSelection::Activity)
            pool_of(t, i).retire_idle(static_cast<std::uint32_t>(iterations), opt.activity_window);
    }

    // Backward step of node (t, i) on thread k:
    //   1. (t < T-1) Activity: retire idle cuts; merge the children's latest cuts at the node's
    //      trial point x_out[t] into the node's pool;
    //   2. solve the node's LP at its incoming trial state x_in (trial_solve) with the updated
    //      value function; its objective and fixing duals give the node's latest cut
    //      value + slope . (x - x_in), which the parents merge at stage t-1.
    // On a stage with a shared pool step 1 has happened before (update_shared_pool).
    void backward_node(int k, int t, int i) {
        const int p = trial[t][i];
        // Step 1: update the node's value function (leaf nodes have none).
        if (t < T - 1 && !shared[t]) {
            retire_idle(t, i);
            merge_into(t, i, xout[p][t].data(), path_point[p], workspaces[k]);
        }
        // Step 2: solve at the incoming trial state and record the node's latest cut.
        trial_solve(k, t, i, &basis[t][i]);
    }

    // Solves node (t, i) at its incoming trial state x_in (the x_out at stage t-1 of source
    // trial_in[t][i]) and records its latest cut value + slope . (x - x_in); `save` receives the
    // final basis.
    void trial_solve(int k, int t, int i, std::vector<std::uint8_t>* save) {
        const std::vector<double>& x_in = xout[trial_in[t][i]][t - 1];
        StageLp& lp = solve(k, t, i, nullptr, x_in.data(), save);
        Cut& c = last_cut[t][i];
        c.anchor = x_in;
        c.slope.resize(x_in.size());
        lp.fixing_duals(c.slope.data());
        c.value = lp.objective();
        double sx = 0.0;
        for (std::size_t d = 0; d < x_in.size(); ++d) sx += c.slope[d] * x_in[d];
        c.intercept = c.value - sx;
        // The control variate's surrogate stores the same tangent (register_tangent_points has
        // put x_in into the stage's tangent_points before the stage's solves).
        if (!tangents.empty())
            tangents[t][i].add(c.intercept, c.slope.data(),
                               tangent_point.empty() ? -1 : tangent_point[trial_in[t][i]]);
    }

    // Level1 surrogates of the control variate: appends the incoming trial state of every trial
    // source used at stage t >= 1 (SinglePath: the forward path; AllNodes: each distinct drawn
    // predecessor, in node order) to tangent_points[t] and records its id in tangent_point
    // (single-threaded, before the stage's solves, so that the ids do not depend on the thread
    // schedule and the table does not grow while the nodes read it).
    void register_tangent_points(int t) {
        if (tangents.empty() || opt.control_variate_cuts != ControlVariateCuts::Level1) return;
        tangent_point.assign(xout.size(), -1);
        for (int i = 0; i < lattice->K[t]; ++i) {
            const int m = trial_in[t][i];
            if (tangent_point[m] < 0) tangent_point[m] = tangent_points[t]->add(xout[m][t - 1].data());
        }
    }

    // Update of the shared pool of stage t (single-threaded, before the stage's solves): retire idle
    // cuts (Activity), merge the children's latest cuts at every distinct trial point of the stage
    // (ascending source) and, in a replay iteration, at the anchors of batch[t]. The nodes of the
    // stage have the same children and probabilities, so these are the merges each node would make
    // into a pool of its own, made once.
    void update_shared_pool(int t, bool replay) {
        Workspace& w = workspaces[0];
        std::vector<int> sources(trial[t]);
        std::sort(sources.begin(), sources.end());
        sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
        const int nb = replay ? static_cast<int>(batch[t].size()) : 0;
        retire_idle(t, 0);
        for (int p : sources) merge_into(t, 0, xout[p][t].data(), path_point[p], w);
        for (int q = 0; q < nb; ++q) merge_replay(t, 0, q, w);
    }

    // Stage-synchronous backward pass: stage t is finished before stage t-1 starts, because a
    // node's merge needs the latest cuts of all its children. Within a stage the nodes are handed
    // out one at a time from a shared counter (cores of unequal speed stay busy); each node is
    // handled by one thread, so pool updates need no locks. The root stage only merges (its
    // solves happen in solve_roots). Every replay_interval-th iteration is a replay iteration.
    void backward_pass() {
        if (opt.replay_interval > 0 && (iterations + 1) % opt.replay_interval == 0) {
            replay_backward_pass();
            return;
        }
        for (int t = T - 1; t >= 1; --t) {
            // Trial points are appended single-threaded before the parallel loop, so their ids do
            // not depend on the thread schedule.
            if (t < T - 1) register_trial_points(t);
            if (shared[t]) update_shared_pool(t, false);
            register_tangent_points(t);
            std::atomic<int> next{0};
            const int K = lattice->K[t];
            parallel_for(std::min(nthreads, K), nthreads, [&](int, int, int k) {
                for (int i = next++; i < K; i = next++) backward_node(k, t, i);
            });
        }
        // Root step (single-threaded): update the root pools.
        if (T > 1) {
            register_trial_points(0);
            if (shared[0]) update_shared_pool(0, false);
            for (int r = 0; r < lattice->K[0] && !shared[0]; ++r) {
                const int p = trial[0][r];
                retire_idle(0, r);
                merge_into(0, r, xout[p][0].data(), path_point[p], workspaces[0]);
            }
        }
    }

    // ----------------------------------------------------------------------- experience replay

    // Backward pass with experience replay. Stage t (from T-1 down to 1):
    //   1. pool updates (t < T-1), in parallel over the nodes: retire idle cuts (Activity), merge
    //      at the trial point as in an ordinary iteration, then merge the children's replay cuts at
    //      every anchor of batch[t] (ascending point id); then the stage's slot count is grown to
    //      the pools;
    //   2. the batch of stage t-1 is chosen (select_batch; none after a stop request);
    //   3. solves, in parallel over tasks (node, chunk of anchors): the trial solve of every node
    //      (its latest cut) and the solve of every node at every anchor of batch[t-1] (its replay
    //      cut there). All of them start from the node's basis snapshot, which stays unchanged
    //      during the solves; the trial solve's final basis replaces it afterwards. Results
    //      therefore do not depend on the thread count or the chunks.
    // The root pools merge at the trial point and at the anchors of batch[0]. A stop request is
    // honoured between stages: the remaining stages run without replay, as in an ordinary
    // iteration.
    void replay_backward_pass() {
        for (auto& b : batch) b.clear();
        bool replaying = true;
        child_cuts.nb = 0;
        for (int t = T - 1; t >= 1; --t) {
            if (t < T - 1) register_trial_points(t);
            const int K = lattice->K[t];
            if (t < T - 1) {
                if (shared[t]) {
                    update_shared_pool(t, true);
                } else {
                    std::atomic<int> next{0};
                    parallel_for(std::min(nthreads, K), nthreads, [&](int, int, int k) {
                        for (int i = next++; i < K; i = next++) replay_update(k, t, i);
                    });
                }
                sync_stage_slots(t);
            }
            if (replaying && stop.load()) replaying = false;
            if (replaying) select_batch(t - 1);
            register_tangent_points(t);
            replay_solve_stage(t);
            std::swap(own_cuts, child_cuts);
        }
        if (T > 1) {
            register_trial_points(0);
            if (shared[0]) update_shared_pool(0, true);
            else
                for (int r = 0; r < lattice->K[0]; ++r) replay_update(0, 0, r);
        }
    }

    // Pool update of node (t, i) in a replay iteration on thread k (replay_backward_pass, step 1).
    void replay_update(int k, int t, int i) {
        const int p = trial[t][i];
        const int nb = static_cast<int>(batch[t].size());
        retire_idle(t, i);
        Workspace& w = workspaces[k];
        merge_into(t, i, xout[p][t].data(), path_point[p], w);
        for (int q = 0; q < nb; ++q) merge_replay(t, i, q, w);
    }

    // Grows the cut-slot count of stage t to its pools (single-threaded, after the pool updates of
    // a replay stage, which can add more cuts per pool than sync_slots reserves).
    void sync_stage_slots(int t) {
        int needed = 0;
        for (const CutPool& p : pools[t]) needed = std::max(needed, p.slot_count());
        if (needed > slots[t]) slots[t] = StageLp::slot_growth(slots[t], needed);
    }

    // Solves of stage t in a replay iteration (see replay_backward_pass, step 3); fills own_cuts
    // with the cuts at the anchors of batch[t-1].
    void replay_solve_stage(int t) {
        const int K = lattice->K[t];
        const int nb = static_cast<int>(batch[t - 1].size());
        const int dim = points[t - 1]->dim();
        own_cuts.nb = nb;
        own_cuts.dim = dim;
        own_cuts.intercept.resize(static_cast<std::size_t>(K) * nb);
        own_cuts.slope.resize(static_cast<std::size_t>(K) * nb * dim);
        if (static_cast<int>(pending_basis.size()) < K) pending_basis.resize(K);
        // Chunks of about kReplayChunk anchors; the trial solve goes with the node's first chunk.
        const int chunks = nb > 0 ? (nb + kReplayChunk - 1) / kReplayChunk : 1;
        const int size = nb > 0 ? (nb + chunks - 1) / chunks : 0;
        const int tasks = K * chunks;
        std::atomic<int> next{0};
        parallel_for(std::min(nthreads, tasks), nthreads, [&](int, int, int k) {
            for (int m = next++; m < tasks; m = next++) {
                const int i = m / chunks, c = m % chunks;
                if (c == 0) trial_solve(k, t, i, &pending_basis[i]);
                const int end = std::min(nb, (c + 1) * size);
                for (int q = c * size; q < end; ++q) replay_solve(k, t, i, q);
            }
        });
        if (opt.per_node_basis)
            for (int i = 0; i < K; ++i) basis[t][i].swap(pending_basis[i]);
    }

    // Solves node (t, i) at replay anchor q of stage t-1 and stores its cut (as trial_solve does).
    void replay_solve(int k, int t, int i, int q) {
        const int nb = own_cuts.nb, dim = own_cuts.dim;
        const double* x = batch_x[t - 1].data() + static_cast<std::size_t>(q) * dim;
        StageLp& lp = solve(k, t, i, nullptr, x, nullptr);
        replay_solves.fetch_add(1, std::memory_order_relaxed);
        const std::size_t at = static_cast<std::size_t>(i) * nb + q;
        double* g = own_cuts.slope.data() + at * dim;
        lp.fixing_duals(g);
        const double value = lp.objective();
        double sx = 0.0;
        for (int d = 0; d < dim; ++d) sx += g[d] * x[d];
        own_cuts.intercept[at] = value - sx;
    }

    // Chooses the replay batch of stage s (ReplaySelection, sddp.hpp) into batch[s], point ids
    // ascending, and their coordinates into batch_x[s]. Called while stage s+1 is processed,
    // before the trial points of the current iteration at stage s enter the table.
    void select_batch(int s) {
        std::vector<int>& B = batch[s];
        B.clear();
        const PointTable& table = *points[s];
        const int n = table.size(), dim = table.dim();
        if (n == 0) return;
        // canon[id]: the first point of the table with exactly the coordinates of point id.
        std::vector<int> canon(n);
        std::unordered_multimap<std::uint64_t, int> seen;
        seen.reserve(static_cast<std::size_t>(n));
        for (int id = 0; id < n; ++id) {
            const double* x = table.point(id);
            const std::uint64_t h = point_hash(x, dim);
            canon[id] = id;
            const auto range = seen.equal_range(h);
            for (auto it = range.first; it != range.second; ++it)
                if (std::equal(x, x + dim, table.point(it->second))) {
                    canon[id] = it->second;
                    break;
                }
            if (canon[id] == id) seen.emplace(h, id);
        }
        // The current iteration's trial points of stage s (one per trial source used at the stage),
        // sorted by their first coordinate: a point equal to one of them (same_point) differs from
        // it by less than 2e-12 max(1, |x_0|) in the first coordinate, so only that window of the
        // sorted list is compared.
        std::vector<char> used(xout.size(), 0);
        std::vector<std::pair<double, int>> current;   // (first coordinate, source)
        for (int p : trial[s])
            if (!used[p]) {
                used[p] = 1;
                current.emplace_back(dim > 0 ? xout[p][s][0] : 0.0, p);
            }
        std::sort(current.begin(), current.end());
        std::vector<int> cand;
        for (int id = 0; id < n; ++id) {
            if (canon[id] != id) continue;
            const double* x = table.point(id);
            bool is_current = false;
            if (dim == 0) {
                is_current = !current.empty();
            } else {
                const double w = 2e-12 * std::max(1.0, std::fabs(x[0]));
                auto it = std::lower_bound(current.begin(), current.end(), std::make_pair(x[0] - w, -1));
                for (; it != current.end() && it->first <= x[0] + w && !is_current; ++it)
                    is_current = detail::same_point(x, xout[it->second][s].data(), dim);
            }
            if (!is_current) cand.push_back(id);
        }
        const int m = static_cast<int>(cand.size());
        const int K = opt.replay_batch_size;
        const int take = K <= 0 ? m : std::min(K, m);
        switch (opt.replay_selection) {
            case ReplaySelection::Recent:
                B.assign(cand.end() - take, cand.end());
                break;
            case ReplaySelection::Cyclic: {
                if (m == 0) break;
                int start = static_cast<int>(std::lower_bound(cand.begin(), cand.end(), cursor[s]) - cand.begin());
                if (start == m) start = 0;
                for (int j = 0; j < take; ++j) B.push_back(cand[(start + j) % m]);
                cursor[s] = cand[(start + take - 1) % m] + 1;
                break;
            }
            case ReplaySelection::Random: {
                Rng r = make_rng(seed, kReplayPurpose, static_cast<std::uint64_t>(iterations) * T + s);
                for (int j = 0; j < take; ++j) {
                    const int pick = j + static_cast<int>(uniform_below(r, static_cast<std::uint64_t>(m - j)));
                    std::swap(cand[j], cand[pick]);
                    B.push_back(cand[j]);
                }
                break;
            }
            case ReplaySelection::Best:
            case ReplaySelection::Worst: {
                // delta_b = sum_i p(s, i) (V_{s,i}(x_b) - y_{s,i,b}) over the nodes with a merged
                // value at b; +inf for a point stored by some pool but merged by none.
                std::vector<double> delta(n, 0.0);
                std::vector<char> stored(n, 0), known(n, 0);
                for (int i = 0; i < static_cast<int>(pools[s].size()); ++i) {
                    const CutPool& pool = pool_of(s, i);
                    const double prob = shared[s] ? 1.0 : lattice->prob[s][i];
                    for (int k = 0; k < pool.num_points(); ++k) {
                        const int id = canon[pool.point_id(k)];
                        stored[id] = 1;
                        const double y = pool.merged_value(k), v = pool.best_value(k);
                        if (std::isnan(y) || !std::isfinite(v)) continue;
                        delta[id] += prob * (v - y);
                        known[id] = 1;
                    }
                }
                std::vector<std::pair<double, int>> ranked;
                for (int id : cand)
                    if (stored[id]) ranked.emplace_back(known[id] ? delta[id] : kInf, id);
                const bool best = opt.replay_selection == ReplaySelection::Best;
                std::sort(ranked.begin(), ranked.end(), [best](const auto& a, const auto& b) {
                    if (a.first != b.first) return best ? a.first < b.first : a.first > b.first;
                    return a.second < b.second;
                });
                const int count = K <= 0 ? static_cast<int>(ranked.size()) : std::min(K, static_cast<int>(ranked.size()));
                for (int j = 0; j < count; ++j) B.push_back(ranked[j].second);
                break;
            }
        }
        std::sort(B.begin(), B.end());
        batch_x[s].resize(B.size() * static_cast<std::size_t>(dim));
        for (std::size_t q = 0; q < B.size(); ++q)
            std::copy_n(table.point(B[q]), dim, batch_x[s].data() + q * dim);
    }

    // ----------------------------------------------------------------------- root bound

    // Solves every root; returns the probability-weighted objective (minimisation form), the lower
    // bound on the expected cost. The solves start from the roots' basis snapshots (set by the
    // forward passes) and save no basis, so no training solve warm-starts from them. With deltas,
    // also computes the primal delta (probability-weighted L1 change of the root decisions) and the
    // dual delta (same for the root shadow prices, the slopes of the tightest root cut at x_out)
    // against the previous call (NaN the first time); these are diagnostics of the summary rows.
    // With `values`, (*values)[r] receives the objective of root r (the root surrogates of the
    // control variate).
    double solve_roots(double* primal_delta, double* dual_delta, std::vector<double>* values = nullptr) {
        const int K0 = lattice->K[0];
        double bound = 0.0, pd = 0.0, dd = 0.0;
        std::vector<std::vector<double>> dec(K0), shadow(K0);
        std::vector<double> x;
        if (values) values->assign(K0, 0.0);
        for (int r = 0; r < K0; ++r) {
            StageLp& lp = solve(0, 0, r, nullptr, nullptr, nullptr);
            const double prob = lattice->prob[0][r];
            bound += prob * lp.objective();
            if (values) (*values)[r] = lp.objective();
            if (!primal_delta) continue;
            const StageTemplate& tm = templates[0];
            dec[r].resize(tm.own_vars.size());
            lp.own_solution(dec[r].data());
            x.resize(tm.final_res.size());
            lp.final_state(x.data());
            const CutPool& pool = pool_of(0, r);
            const int c = pool.tightest(x.data());
            shadow[r].assign(x.size(), kNaN);
            if (c >= 0)
                for (std::size_t j = 0; j < x.size(); ++j) shadow[r][j] = detail::user_sense(maximize, pool.slope(c)[j]);
            if (have_prev) {
                for (std::size_t v = 0; v < dec[r].size(); ++v) pd += prob * std::fabs(dec[r][v] - prev_dec[r][v]);
                for (std::size_t j = 0; j < shadow[r].size(); ++j) dd += prob * std::fabs(shadow[r][j] - prev_shadow[r][j]);
            }
        }
        if (primal_delta) {
            *primal_delta = have_prev ? pd : kNaN;
            *dual_delta = have_prev ? dd : kNaN;
            prev_dec = std::move(dec);
            prev_shadow = std::move(shadow);
            have_prev = true;
        }
        return bound;
    }

    // Active cuts over all pools.
    long num_cuts() const {
        long n = 0;
        for (const auto& stage : pools)
            for (const CutPool& p : stage) n += p.num_active();
        return n;
    }

    // Archived cuts over all pools.
    long num_archived() const {
        long n = 0;
        for (const auto& stage : pools)
            for (const CutPool& p : stage) n += p.num_archived();
        return n;
    }

    // ----------------------------------------------------------------------- iterate

    // Stopping rules on the summary row of iteration k = row.iteration; the specification is the
    // section "Stopping rules" of docs/source/user_guide/optimizer.rst. In order: user stop, time
    // limit, minimum and maximum iteration count (max_iterations is a hard cap: a min_iterations
    // above it counts as max_iterations). Then, for risk-neutral problems with bound_test on, the
    // convergence check (convergence_check). `test` receives the test that ran (trigger None when
    // none ran), with the statistics of its sample.
    StopStatus stopping_status(const SummaryRow& row, const std::vector<double>& window, ConvergenceTest& test) {
        test = ConvergenceTest{};
        if (stop.load()) return StopStatus::Interrupted;
        if (cum_seconds > opt.time_limit) return StopStatus::TimeLimit;
        const int k = row.iteration;
        if (k < std::min(opt.min_iterations, opt.max_iterations)) return StopStatus::Unfinished;
        if (k >= opt.max_iterations) return StopStatus::IterationLimit;
        if (!opt.bound_test || opt.risk.type != RiskType::Expectation || window.empty()) return StopStatus::Unfinished;
        return convergence_check(row, window, check_rule(), check, test);
    }

    // The run's own convergence check as a CheckRule.
    CheckRule check_rule() const {
        CheckRule r;
        r.gap_tolerance = opt.gap_tolerance;
        r.adjusted = opt.control_variate && !opt.forward_on_process;
        r.window_size = std::max(1, opt.window_size);
        r.spending = opt.bound_test_spending.value_or(r.adjusted);   // unset: spending with the control variate
        r.spacing = opt.bound_test_spacing;
        return r;
    }

    // The convergence check `rule` after iteration k = row.iteration, with its state as a
    // parameter (the window of the rule's objectives is the caller's). Everything is compared in
    // reward scale (s * value with s = 1 for maximisation and -1 for minimisation, larger is better
    // for the policy), so that both senses run the same test: E = s * bound is the optimistic bound,
    // tol = gap_tolerance * |E| the tolerance, E - tol the target, and h = q * s_n / sqrt(n) the
    // half-width of the one-sided normal confidence bound m - h of a sample mean m at the level
    // whose quantile is q (detail::half_width).
    //
    // From k = w on (w = the rule's window_size) every iteration screens the window of the last w
    // training forward objectives: the screen passes when the lower end m - h of their mean, at the
    // level confidence_level, reaches the target (no LP solves). A passed screen runs a test on the
    // test paths (trigger Screen), unless the last test ran fewer than w iterations ago or, with the
    // relative spacing g (the rule's spacing), before iteration (1 + g) last_test. With last_test
    // the iteration of the last test (0 before the first), the screen runs iff k >= w,
    // k - last_test >= w (detail::check_can_run) and k >= (1 + g) last_test or no test ran yet
    // (detail::spacing_allows): after a test the screens of this waiting period could trigger no
    // test, so they are skipped, and the first screen after it sees only iterations after the test
    // (its window holds the last w iterations, and the period lasts at least w). A failed screen has
    // no waiting period. In addition a test runs when a scheduled one is due (trigger Schedule;
    // bound_test_schedule): from iteration s_j on (s_1 = bound_test_schedule, s_(j+1) = 2 s_j) until
    // any test runs, so a due test in the waiting period runs at its end and a screen-triggered test
    // at or after s_j satisfies it (detail::next_scheduled_test).
    //
    // Test j of the rule (j = num_tests after the test, 1 for the first) has the level gamma_j of
    // detail::test_level: with the rule's spending 1 - (1 - confidence_level) / (j (j + 1)), else
    // confidence_level. It simulates the current policy on the first n test paths of the run
    // (sample_test_paths): first bound_test_initial_sample_size paths, then the sample doubles, up
    // to bound_test_max_sample_size paths (the last batch is cut to reach it). After each batch,
    // detail::test_decision with h at gamma_j: the test fails at once when the upper end m + h_f
    // lies below the target, h_f the half-width at the level bound_test_fail_level; otherwise it
    // decides once h <= bound_test_precision * tol or at the cap, and passes when m - h reaches the
    // target. It never passes before. The test starts the waiting period, also when it stops the run
    // (for a later solve() or iterate()), and satisfies the scheduled tests up to k. When it ends,
    // `test` receives its record: the statistics of its sample and, with the control variate, the
    // variance ratio of the sample (NaN for raw objectives).
    StopStatus convergence_check(const SummaryRow& row, const std::vector<double>& window, const CheckRule& rule,
                                 CheckState& state, ConvergenceTest& test) {
        test = ConvergenceTest{};
        const int k = row.iteration;
        const int w = std::max(1, rule.window_size);
        // Waiting period after a test: no screen (it could trigger no test).
        if (!detail::check_can_run(k, w, state.last_test) || !detail::spacing_allows(k, state.last_test, rule.spacing))
            return StopStatus::Unfinished;

        const double s = maximize ? 1.0 : -1.0;
        const double E = s * row.optimistic_bound;
        const double tol = std::fabs(rule.gap_tolerance * E);
        // Screen on the window of training forward objectives, then the schedule.
        const Stats ws = stats(window);
        const bool screen = s * ws.mean - detail::half_width(q, ws) >= E - tol;
        test.trigger = detail::fresh_test_trigger(screen, state.next_scheduled, k);
        if (test.trigger == TestTrigger::None) return StopStatus::Unfinished;

        state.last_test = k;
        state.next_scheduled = detail::next_scheduled_test(state.next_scheduled, k);
        ++state.num_tests;
        const double level = detail::test_level(opt.confidence_level, state.num_tests, rule.spending);
        const double q_test = normal_quantile(level);
        std::vector<double> sample, raw;
        const int n0 = std::max(1, opt.bound_test_initial_sample_size);
        const int N = std::max(1, opt.bound_test_max_sample_size);
        for (;;) {
            const int have = static_cast<int>(sample.size());
            sample_test_paths(have, std::min(std::max(n0, have), N - have), sample, rule.adjusted ? &raw : nullptr);
            const Stats ts = stats(sample);
            const double m = s * ts.mean, h = detail::half_width(q_test, ts), h_fail = detail::half_width(q_fail, ts);
            const detail::TestDecision d =
                detail::test_decision(m, h, h_fail, E, tol, opt.bound_test_precision, ts.n >= N);
            if (d == detail::TestDecision::Continue) continue;
            test.iteration = k;
            test.number = state.num_tests;
            test.optimistic_bound = row.optimistic_bound;
            test.sample_size = ts.n;
            test.mean = ts.mean;
            test.std_dev = ts.std_dev;
            test.level = level;
            test.half_width = h;
            test.certified_gap = E != 0.0 ? (E - (m - h)) / std::fabs(E) : kNaN;
            test.variance_ratio = rule.adjusted ? variance_ratio(sample, raw, row.optimistic_bound) : kNaN;
            test.passed = d == detail::TestDecision::Pass;
            return test.passed ? StopStatus::BoundsConverged : StopStatus::Unfinished;
        }
    }

    // Sddp::evaluate_stopping_rule: the check of `rule` on the window of its objectives, as
    // iteration() prepares it for the run's own check.
    StoppingRuleResult evaluate_stopping_rule(StoppingRule& rule) {
        if (summary.empty()) throw std::logic_error("evaluate_stopping_rule: no iteration yet");
        if (opt.bound_test || opt.risk.type != RiskType::Expectation || opt.forward_pass != ForwardPassType::SinglePath ||
            opt.forward_on_process)
            throw std::logic_error("evaluate_stopping_rule: needs a run with bound_test off, on lattice paths with "
                                   "a SinglePath forward pass and without a risk measure");
        if (rule.control_variate && !opt.control_variate)
            throw std::logic_error("evaluate_stopping_rule: a rule with control_variate needs the run's control_variate");
        CheckRule r;
        r.gap_tolerance = rule.gap_tolerance;
        r.adjusted = rule.control_variate;
        r.window_size = std::max(1, rule.window_size.value_or(opt.window_size));
        // unset: the run's bound_test_spending, and with that unset too spending with the rule's control variate
        r.spending = rule.spending.value_or(opt.bound_test_spending.value_or(r.adjusted));
        r.spacing = rule.spacing.value_or(opt.bound_test_spacing);
        if (!(r.spacing >= 0.0 && std::isfinite(r.spacing)))
            throw std::invalid_argument(
                format("evaluate_stopping_rule: spacing must be a finite number of at least 0 (is %g)", r.spacing));
        const SummaryRow& row = summary.back();
        const std::vector<double>& series = rule.control_variate ? forward_adjusted : forward_objective;
        const int w = r.window_size;
        const std::size_t first = series.size() > static_cast<std::size_t>(w) ? series.size() - w : 0;
        const std::vector<double> window(series.begin() + first, series.end());
        const Stats st = stats(window);
        double ratio = kNaN;
        if (rule.control_variate) {
            const std::vector<double> raw(forward_objective.begin() + first, forward_objective.end());
            ratio = variance_ratio(window, raw, row.optimistic_bound);
        }
        StoppingRuleResult out;
        CheckState state;
        state.last_test = rule.last_test;
        state.next_scheduled = rule.next_scheduled;
        state.num_tests = rule.num_tests;
        const long before = solves.load();
        const auto start = std::chrono::steady_clock::now();
        out.status = convergence_check(row, window, r, state, out.test);
        out.seconds = seconds_since(start);
        out.solves = solves.load() - before;
        rule.last_test = state.last_test;
        rule.next_scheduled = state.next_scheduled;
        rule.num_tests = state.num_tests;
        out.fresh_test = out.test.trigger;
        out.policy_value = st.mean;
        out.std_error = st.std_error;
        out.sample_size = st.n;
        out.variance_ratio = ratio;
        return out;
    }

    // One training iteration and its summary row: forward and backward pass, the root solves for
    // the bound with the primal and dual deltas (and the root values of the control variate), then
    // the stopping rules on the window of the last window_size forward objectives: the adjusted
    // ones with control_variate on lattice paths of a SinglePath forward pass, the raw ones
    // otherwise. The row reports this window also when a test ran, and the sample of the test in
    // the test columns. Appends, logs and returns the row.
    SummaryRow iteration() {
        const auto start = std::chrono::steady_clock::now();
        // The slot counts are synchronised before each phase that solves, so that all threads' LPs
        // of a stage have the same count (sync_slots).
        sync_slots(false);
        forward_pass();
        sync_slots(true);
        backward_pass();
        ++iterations;

        SummaryRow row;
        row.iteration = iterations;
        double pd = kNaN, dd = kNaN;
        sync_slots(false);
        row.optimistic_bound =
            detail::user_sense(maximize, solve_roots(&pd, &dd, opt.control_variate ? &root_value : nullptr));
        row.primal_delta = pd;
        row.dual_delta = dd;
        cum_seconds += seconds_since(start);

        const int w = std::max(1, opt.window_size);
        const bool adjusted_window =
            opt.control_variate && opt.forward_pass == ForwardPassType::SinglePath && !opt.forward_on_process;
        const std::vector<double>& series = adjusted_window ? forward_adjusted : forward_objective;
        const std::size_t first = series.size() > static_cast<std::size_t>(w) ? series.size() - w : 0;
        const std::vector<double> window(series.begin() + first, series.end());
        const Stats st = stats(window);
        double ratio = kNaN;
        if (adjusted_window) {
            const std::vector<double> raw(forward_objective.begin() + first, forward_objective.end());
            ratio = variance_ratio(window, raw, row.optimistic_bound);
        }
        ConvergenceTest test;
        const auto check_start = std::chrono::steady_clock::now();
        row.status = stopping_status(row, window, test);
        cum_seconds += seconds_since(check_start);
        row.fresh_test = test.trigger;
        if (test.trigger != TestTrigger::None) {
            tests.push_back(test);
            const int n = test.sample_size;
            row.test_value = test.mean;
            row.test_std_error = n > 1 ? test.std_dev / std::sqrt(static_cast<double>(n)) : kNaN;   // as stats()
            row.test_sample_size = n;
            row.test_variance_ratio = test.variance_ratio;
        }

        row.policy_value = st.mean;
        row.std_error = st.std_error;
        row.sample_size = st.n;
        row.variance_ratio = ratio;
        row.seconds = cum_seconds;
        row.num_cuts = num_cuts();
        row.num_archived = num_archived();
        row.num_solves = solves.load();
        row.num_replay_solves = replay_solves.load();
        summary.push_back(row);
        log_row(row);
        return row;
    }

    SummaryRow iterate(int n) {
        if (n < 1) throw std::invalid_argument(format("Sddp::iterate: %d iterations (at least 1)", n));
        SummaryRow row;
        for (int p = 0; p < n; ++p) {
            row = iteration();
            if (row.status == StopStatus::Interrupted) break;
        }
        return row;
    }

    // Logs a summary row (one line, with a header line before the first) when its iteration is a
    // multiple of log_interval, when a test ran at it or when its status is final; a test (its
    // trigger, number and level, sample size, mean, half-width, certified gap and outcome) and a
    // final status get a line of their own after it. The row's lines are at most 100 characters wide: short
    // headers for the summary columns iteration, optimistic_bound, policy_value, std_error,
    // sample_size, seconds, num_cuts, num_solves, num_replay_solves (only with experience replay),
    // primal_delta and dual_delta.
    void log_row(const SummaryRow& r) {
        if (Log::level < 1) return;
        const bool fresh = r.fresh_test != TestTrigger::None;
        if (r.iteration % std::max(1, opt.log_interval) != 0 && !fresh && r.status == StopStatus::Unfinished) return;
        const bool replay = opt.replay_interval > 0;
        if (!header_logged) {
            Log::info(format("%6s %12s %12s %8s %6s %7s %7s %9s%s %7s %7s", "iter", "bound", "policy", "std_err", "n",
                             "seconds", "cuts", "solves", replay ? format(" %9s", "replays").c_str() : "", "primal",
                             "dual"));
            header_logged = true;
        }
        Log::info(format("%6d %12.6g %12.6g %8.2g %6d %7.1f %7ld %9ld%s %7.2g %7.2g", r.iteration, r.optimistic_bound,
                         r.policy_value, r.std_error, r.sample_size, r.seconds, r.num_cuts, r.num_solves,
                         replay ? format(" %9ld", r.num_replay_solves).c_str() : "", r.primal_delta, r.dual_delta));
        if (fresh && !tests.empty() && tests.back().iteration == r.iteration) {
            const ConvergenceTest& t = tests.back();
            Log::info(format("test after iteration %d (%s, test %d at the level %.6g %%): %d paths, mean %.6g, "
                             "half-width %.3g, certified gap %.3g %%, %s",
                             r.iteration, t.trigger == TestTrigger::Screen ? "screen" : "schedule", t.number,
                             100.0 * t.level, t.sample_size, t.mean, t.half_width, 100.0 * t.certified_gap,
                             t.passed ? "passed" : "failed"));
        }
        if (r.status != StopStatus::Unfinished) Log::info(format("status %s", to_string(r.status)));
        if (Log::level >= 2) {
            Log::debug(format("cut cleaning: %ld coefficients dropped so far", dropped.load()));
            Log::debug(format("stage LPs: %ld solves needed the recovery ladder so far", recovered.load()));
        }
    }
};

// ---------------------------------------------------------------------------------------------
// Sddp
// ---------------------------------------------------------------------------------------------

Sddp::Sddp(std::shared_ptr<const Model> model, std::shared_ptr<const Lattice> lattice, SddpOptions options,
           std::shared_ptr<const MarkovProcess> process)
    : impl_(std::make_unique<Impl>(std::move(model), std::move(lattice), std::move(options), std::move(process))) {}

Sddp::~Sddp() = default;

SummaryRow Sddp::iterate(int num_iterations) { return impl_->iterate(num_iterations); }

// One iteration at a time until a row's status is final; max_iterations is a hard cap: without
// iterations left solve() returns IterationLimit at once (no iteration, no summary row).
StopStatus Sddp::solve() {
    for (;;) {
        if (impl_->iterations >= impl_->opt.max_iterations) return StopStatus::IterationLimit;
        const SummaryRow row = impl_->iterate(1);
        if (row.status != StopStatus::Unfinished) return row.status;
    }
}

void Sddp::request_stop() { impl_->stop.store(true); }
void Sddp::reset_stop() { impl_->stop.store(false); }

const std::vector<SummaryRow>& Sddp::summary() const { return impl_->summary; }
const std::vector<double>& Sddp::forward_objective() const { return impl_->forward_objective; }
const std::vector<double>& Sddp::adjusted_forward_objective() const {
    return impl_->opt.control_variate ? impl_->forward_adjusted : impl_->forward_objective;
}
const SddpOptions& Sddp::options() const { return impl_->opt; }
const Model& Sddp::model() const { return *impl_->model; }
const Lattice& Sddp::lattice() const { return *impl_->lattice; }
const std::vector<StageTemplate>& Sddp::templates() const { return impl_->templates; }
std::shared_ptr<const MarkovProcess> Sddp::process() const { return impl_->process; }

// The root solves made here save no bases and leave the activity stamps unchanged, so calling it
// does not change the further training.
double Sddp::optimistic_bound() {
    impl_->sync_slots(false);
    const Impl::NoMarks no_marks(impl_->stamp_binding_cuts);
    return detail::user_sense(impl_->maximize, impl_->solve_roots(nullptr, nullptr));
}

ControlVariateSample Sddp::evaluate_control_variate(int num_paths, std::uint64_t seed, int tangents, bool exact) {
    return impl_->evaluate_control_variate(num_paths, seed, tangents, exact);
}

StoppingRuleResult Sddp::evaluate_stopping_rule(StoppingRule& rule) { return impl_->evaluate_stopping_rule(rule); }

const std::vector<ConvergenceTest>& Sddp::convergence_tests() const { return impl_->tests; }

std::vector<double> Sddp::evaluate_test_paths(int first, int count, bool adjusted) {
    return impl_->evaluate_test_paths(first, count, adjusted);
}

int Sddp::num_tangents(int t, int i) const {
    const Impl& m = *impl_;
    if (t < 0 || t >= m.T || i < 0 || i >= m.lattice->K[t])
        throw std::out_of_range(format("Sddp::num_tangents(%d, %d) out of range", t, i));
    return t == 0 || m.tangents.empty() ? 0 : m.tangents[t][i].size();
}

double Sddp::tangent_value(int t, int i, const double* x) const {
    const Impl& m = *impl_;
    if (t < 1 || t >= m.T || i < 0 || i >= m.lattice->K[t])
        throw std::out_of_range(format("Sddp::tangent_value(%d, %d) out of range", t, i));
    return m.tangents.empty() ? 0.0 : m.tangents[t][i].value(x);
}

int Sddp::num_slots(int t) const { return impl_->slots.at(t); }

CutPool& Sddp::pool(int t, int i) {
    if (i < 0 || i >= impl_->lattice->K.at(t)) throw std::out_of_range(format("Sddp::pool(%d, %d) out of range", t, i));
    return impl_->pool_of(t, i);
}
const CutPool& Sddp::pool(int t, int i) const {
    if (i < 0 || i >= impl_->lattice->K.at(t)) throw std::out_of_range(format("Sddp::pool(%d, %d) out of range", t, i));
    return impl_->pool_of(t, i);
}
bool Sddp::shared_pool(int t) const { return impl_->shared.at(t) != 0; }
int Sddp::pool_key(int t, int i) const { return impl_->pool_key(t, i); }

const CutPool& Sddp::pool_for_state(int t, const double* state) const {
    return impl_->pool_of(t, impl_->lattice->nearest(t, state));
}

const PointTable& Sddp::points(int t) const { return *impl_->points.at(t); }

// Imported cut: cleaned like a merged cut, anchored at a new point of the stage's table, kept active.
int Sddp::add_cut(int t, int i, const double* anchor, const double* slope, double intercept) {
    CutPool& pool = this->pool(t, i);
    if (impl_->shared[t] && i > 0) return -1;
    const int dim = pool.dim();
    Cut c;
    c.anchor.assign(anchor, anchor + dim);
    c.slope.assign(slope, slope + dim);
    c.intercept = intercept;
    c.value = c.at(anchor);
    impl_->clean(t, c);
    return pool.add(c.slope.data(), c.intercept, impl_->points[t]->add(anchor), true);
}

void Sddp::set_points(int t, const double* x, int n) {
    PointTable& table = *impl_->points.at(t);
    if (n < 0) throw std::invalid_argument(format("Sddp::set_points: negative point count %d", n));
    for (CutPool& pool : impl_->pools[t]) pool.clear();
    table.clear();
    const int dim = table.dim();
    for (int k = 0; k < n; ++k) table.add(x + static_cast<std::size_t>(k) * dim);
    impl_->cursor[t] = 0;
    impl_->batch[t].clear();
    // The control variate's surrogates of the stage values that use these pools are stale.
    Impl& m = *impl_;
    if (!m.tangents.empty()) {
        if (t == 0) {
            m.root_value.clear();
        } else {
            for (Impl::TangentStore& s : m.tangents[t]) s.clear();
            m.tangent_points[t]->clear();
        }
    }
}

int Sddp::restore_pool(int t, int i, const int* points, int num_points, const double* slopes,
                       const double* intercepts, const int* anchors, int num_cuts, const std::uint8_t* flags,
                       const int* best, const int* slots, int slot_count) {
    CutPool& pool = this->pool(t, i);
    if (impl_->shared[t] && i > 0) return 0;
    return pool.restore(points, num_points, slopes, intercepts, anchors, num_cuts, flags, best, slots, slot_count);
}

// Validates everything before changing the optimizer. A basis has one Clp status code (0 .. 5)
// per column and row of the LP it was saved from, whose cut-slot count may be below the stage's.
void Sddp::restore_lp_state(int t, int num_slots, const std::vector<std::vector<std::uint8_t>>& bases) {
    Impl& m = *impl_;
    if (t < 0 || t >= m.T) throw std::out_of_range(format("Sddp::restore_lp_state: stage %d out of range", t));
    if (static_cast<int>(bases.size()) != m.lattice->K[t])
        throw std::invalid_argument(format("Sddp::restore_lp_state: stage %d has %d nodes, %zu bases given", t,
                                           m.lattice->K[t], bases.size()));
    if (num_slots < 1) throw std::invalid_argument(format("Sddp::restore_lp_state: %d cut slots", num_slots));
    // The count the stage's LPs grow to from the current one (StageLp::ensure_slots), so that every
    // LP of the stage has exactly this many slots: the saved count when it lies on the growth
    // sequence of this optimizer's initial count (the same lp options), else the next count on it.
    const int slots = num_slots <= m.slots[t] ? m.slots[t] : StageLp::slot_growth(m.slots[t], num_slots);
    const StageTemplate& tm = m.templates[t];
    const std::size_t lo = static_cast<std::size_t>(tm.num_cols()) + tm.row_lb.size();
    const std::size_t hi = lo + static_cast<std::size_t>(slots);
    for (std::size_t i = 0; i < bases.size(); ++i) {
        const auto& b = bases[i];
        if (b.empty()) continue;
        if (b.size() < lo || b.size() > hi)
            throw std::invalid_argument(format("Sddp::restore_lp_state: stage %d node %zu: basis of %zu entries, expected "
                                               "%zu to %zu", t, i, b.size(), lo, hi));
        for (std::uint8_t s : b)
            if (s > 5) throw std::invalid_argument(format("Sddp::restore_lp_state: stage %d node %zu: invalid basis status %d", t, i, s));
    }
    m.slots[t] = slots;
    for (std::size_t i = 0; i < bases.size(); ++i) m.basis[t][i] = bases[i];
}

long Sddp::num_dropped_coefficients() const { return impl_->dropped.load(); }
long Sddp::num_recovered_solves() const { return impl_->recovered.load(); }
long Sddp::num_replay_solves() const { return impl_->replay_solves.load(); }
const std::vector<int>& Sddp::replay_batch(int t) const { return impl_->batch.at(t); }

int Sddp::all_nodes_predecessor(int iteration, int t, int i) const {
    const Impl& m = *impl_;
    if (iteration < 0 || t < 1 || t >= m.T || i < 0 || i >= m.lattice->K[t])
        throw std::out_of_range(format("Sddp::all_nodes_predecessor(%d, %d, %d) out of range", iteration, t, i));
    return m.predecessor(iteration, t, i);
}

Policy Sddp::policy(std::shared_ptr<const MarkovProcess> process) const { return Policy(*this, std::move(process)); }

const std::vector<double>& Sddp::image(int t, int i) const { return impl_->images.at(t).at(i); }

void Sddp::image_at(int t, const double* state, std::vector<double>& out) const {
    if (t < 0 || t >= impl_->T) throw std::out_of_range(format("Sddp::image_at: stage %d out of range", t));
    impl_->image_at(t, state, out);
}

const std::vector<std::uint8_t>& Sddp::node_basis(int t, int i) const { return impl_->basis.at(t).at(i); }

StageLp& Sddp::lp(int thread, int t) const { return *impl_->entry(thread, t).lp; }
int Sddp::num_threads() const { return impl_->nthreads; }

}  // namespace fsddp
