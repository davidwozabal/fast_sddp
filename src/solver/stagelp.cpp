// Stage templates compiled from the model (compile_model) and the Clp-backed stage LP with
// preallocated cut slots (StageLp); the LP layout is described in stagelp.hpp.
//
// Performance notes: the stage LPs are small (the Brazilian case has about 140 columns and 13
// structural rows plus the cut slots) and solved millions of times, so StageLp avoids every rebuild of the
// Clp model: random coefficients, cuts and incoming states are written in place, cut rows are
// preallocated "slots" whose matrix positions are recorded once, and the LU work areas are kept
// per thread (thread_factorization).
#include "fsddp/stagelp.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "ClpSimplex.hpp"
#include "ClpDualRowDantzig.hpp"
#include "ClpDualRowSteepest.hpp"
#include "ClpFactorization.hpp"
#include "CoinError.hpp"
#include "CoinFinite.hpp"
#include "CoinPackedMatrix.hpp"

namespace fsddp {

// ---------------------------------------------------------------------------------------------
// compile_model
// ---------------------------------------------------------------------------------------------

void StageTemplate::evaluate(const StateView& view, double* image) const {
    for (std::size_t i = 0; i < bindings.size(); ++i) image[i] = bindings[i].sign * bindings[i].coef.eval(view);
}

namespace {

double const_or(const Coef& c, double fallback) { return c.is_constant() ? c.constant_value() : fallback; }

// Builds the template of stage t (column and row layout in stagelp.hpp).
StageTemplate compile_stage(const Model& model, const ResourceInfo& res, int t, double gamma) {
    StageTemplate st;
    st.stage = t;
    st.gamma = gamma;
    st.maximize = model.maximize();
    const double obj_sign = model.maximize() ? -1.0 : 1.0;

    // Column numbering: own variables, theta, copy columns of the initial resources.
    // col_of_var maps model var ids to columns of this stage (-1: not available at stage t).
    std::vector<int> col_of_var(model.num_vars(), -1);
    st.own_vars = model.vars_of_stage(t);
    const int n_own = static_cast<int>(st.own_vars.size());
    st.theta_col = n_own;
    st.initial_res = res.initial_res[t];
    for (int j = 0; j < n_own; ++j) col_of_var[st.own_vars[j]] = j;
    for (std::size_t j = 0; j < st.initial_res.size(); ++j)
        col_of_var[st.initial_res[j]] = n_own + 1 + static_cast<int>(j);

    // Columns: bounds and objective, random ones bound with placeholder 0.
    const int n_cols = st.num_cols();
    st.col_lb.assign(n_cols, 0.0);
    st.col_ub.assign(n_cols, 0.0);
    st.col_obj.assign(n_cols, 0.0);
    for (int j = 0; j < n_own; ++j) {
        const int id = st.own_vars[j];
        const Var& v = model.var(id);
        if (v.lb.is_constant()) st.col_lb[j] = v.lb.constant_value();
        else st.bindings.push_back({BindKind::ColLb, j, -1, v.lb, 1.0});
        if (v.ub.is_constant()) st.col_ub[j] = v.ub.constant_value();
        else st.bindings.push_back({BindKind::ColUb, j, -1, v.ub, 1.0});
        if (v.obj.is_constant()) st.col_obj[j] = obj_sign * v.obj.constant_value();
        else st.bindings.push_back({BindKind::ColObj, j, -1, v.obj, obj_sign});
        if (v.report) st.stored_vars.push_back(id);
    }
    st.col_obj[st.theta_col] = gamma;   // theta bounds stay [0, 0] until a value function is loaded
    for (std::size_t j = 0; j < st.initial_res.size(); ++j) {
        const Var& v = model.var(st.initial_res[j]);
        const int c = n_own + 1 + static_cast<int>(j);
        st.col_lb[c] = const_or(v.lb, -kInf);
        st.col_ub[c] = const_or(v.ub, kInf);
    }

    // Rows: model rows of the stage, then the fixing rows; elements collected per column.
    std::vector<std::vector<std::pair<int, double>>> col_entries(n_cols);
    st.model_rows = model.rows_of_stage(t);
    st.num_model_rows = static_cast<int>(st.model_rows.size());
    for (int r = 0; r < st.num_model_rows; ++r) {
        const Row& row = model.row(st.model_rows[r]);
        // Merge repeated variables: constant parts are summed, random parts combined into one binding.
        std::vector<int> cols;
        std::vector<Coef> coefs;
        for (const auto& term : row.terms) {
            const int c = col_of_var[term.first];
            if (c < 0)
                throw std::runtime_error(format("stage %d, row '%s': variable '%s' is not available at this stage",
                                                t, row.name.c_str(), model.var(term.first).name.c_str()));
            auto it = std::find(cols.begin(), cols.end(), c);
            if (it == cols.end()) {
                cols.push_back(c);
                coefs.push_back(term.second);
            } else {
                Coef& acc = coefs[it - cols.begin()];
                acc = acc.add(term.second);
            }
        }
        for (std::size_t k = 0; k < cols.size(); ++k) {
            if (coefs[k].is_constant()) {
                const double v = coefs[k].constant_value();
                if (v != 0.0) col_entries[cols[k]].push_back({r, v});
            } else {
                col_entries[cols[k]].push_back({r, 0.0});   // explicit element, value from the image
                st.bindings.push_back({BindKind::RowLhs, r, cols[k], coefs[k], 1.0});
            }
        }
        double rhs = 0.0;
        if (row.rhs.is_constant()) rhs = row.rhs.constant_value();
        else st.bindings.push_back({BindKind::RowRhs, r, -1, row.rhs, 1.0});
        st.row_lb.push_back(row.sense == Sense::Leq ? -kInf : rhs);
        st.row_ub.push_back(row.sense == Sense::Geq ? kInf : rhs);
        if (row.report) st.stored_rows.push_back(r);
    }
    for (std::size_t j = 0; j < st.initial_res.size(); ++j) {
        const int r = st.num_model_rows + static_cast<int>(j);
        col_entries[n_own + 1 + j].push_back({r, 1.0});
        st.fixing_rows.push_back(r);
        st.row_lb.push_back(0.0);
        st.row_ub.push_back(0.0);
    }

    // CSC with rows sorted inside each column.
    st.col_start.push_back(0);
    for (auto& entries : col_entries) {
        std::sort(entries.begin(), entries.end());
        for (const auto& e : entries) {
            st.row_index.push_back(e.first);
            st.elements.push_back(e.second);
        }
        st.col_start.push_back(static_cast<int>(st.row_index.size()));
    }

    // Final resources: read from the own column or the copy column, clamped to constant bounds.
    st.final_res = res.final_res[t];
    for (int id : st.final_res) {
        const Var& v = model.var(id);
        st.final_res_col.push_back(col_of_var[id]);
        st.final_res_lb.push_back(const_or(v.lb, -kInf));
        st.final_res_ub.push_back(const_or(v.ub, kInf));
    }
    return st;
}

}  // namespace

std::vector<StageTemplate> compile_model(const Model& model, double gamma) {
    const ResourceInfo res = model.resources();
    std::vector<StageTemplate> out;
    for (int t = 0; t < model.num_stages(); ++t) out.push_back(compile_stage(model, res, t, gamma));
    return out;
}

// ---------------------------------------------------------------------------------------------
// StageLp
// ---------------------------------------------------------------------------------------------

namespace {

// Factorization used by every solve on the calling thread. Clp's LU factorization allocates and
// frees its work areas (sized at least 20000 elements) on every refactorization, and with the
// small stage LPs that allocation takes about a third of the factorization time. A factorization
// with persistent arrays keeps them between refactorizations; one per thread, swapped into the
// LP for the duration of a solve, keeps the memory at one set of work areas per thread rather
// than per stage LP. Every solve factorizes its starting basis from scratch (dual(0, 0) never
// reuses a factorization), so results are bit-identical to those with the LP's own factorization.
std::unique_ptr<ClpFactorization>& thread_factorization() {
    thread_local std::unique_ptr<ClpFactorization> fact;
    if (!fact) {
        fact = std::make_unique<ClpFactorization>();
        fact->setPersistenceFlag(1);
    }
    return fact;
}

constexpr double kArtificialBound = 99999.0;
constexpr int kRandomSeed = 1234567;   // Clp's own initial seed

// Clp's default working parameters, read from a fresh model and factorization. Clp raises some of
// them during a run that meets numerical difficulties and keeps them for later runs of the same
// model (dual bound, infeasibility weight of the primal) or factorization (LU pivot and zero
// tolerances; the factorization belongs to the thread and serves all its stage LPs). Resetting
// them before every run makes a solve independent of the solves before it on this LP and thread.
struct ClpDefaults {
    double dual_bound, infeasibility_cost, pivot_tolerance, zero_tolerance;
};
const ClpDefaults& clp_defaults() {
    static const ClpDefaults d = [] {
        ClpSimplex model;
        ClpFactorization fact;
        return ClpDefaults{model.dualBound(), model.infeasibilityCost(), fact.pivotTolerance(), fact.zeroTolerance()};
    }();
    return d;
}

// Clp represents infinite bounds by COIN_DBL_MAX.
double to_clp(double v) {
    if (v >= COIN_DBL_MAX) return COIN_DBL_MAX;
    if (v <= -COIN_DBL_MAX) return -COIN_DBL_MAX;
    return v;
}

// Clp's ClpSimplex::status() codes to LpStatus.
LpStatus map_status(int s) {
    switch (s) {
        case 0: return LpStatus::Optimal;
        case 1: return LpStatus::Infeasible;
        case 2: return LpStatus::Unbounded;
        case 3: return LpStatus::Limit;
        default: return LpStatus::Error;
    }
}

}  // namespace

// State of a StageLp. Everything written into the Clp model (image, incoming state, cut slots,
// theta bounds, artificial bounds) is also recorded here, so that load() can rebuild the Clp model
// from scratch (slot growth, last step of the recovery ladder) and arrive at the same LP.
struct StageLp::Impl {
    const StageTemplate& t;
    StageLpOptions opt;
    std::unique_ptr<ClpSimplex> lp;
    // Explicit zero elements with recorded positions (unscaled mode). Clp's scaling breaks on rows
    // made of explicit zeros, so with scaling on elements are inserted and removed on write instead.
    bool keep_zeros = true;

    int n_struct_rows = 0;   // model rows + fixing rows
    int width = 0;           // entries per cut row: theta + final resources

    // Replayable state (written into every freshly loaded LP).
    std::vector<double> image;       // empty until apply_image
    std::vector<double> x_in;
    int n_slots = 0;
    std::vector<double> slot_coef;   // n_slots * width, as written
    std::vector<double> slot_lb;     // cut row lower bound, -inf when the slot is free
    std::vector<double> slot_scale;  // divisor s of the cut row (1 for a free or unscaled slot)
    std::vector<SlotTag> tags;
    bool theta_active = false;
    double shift = 0.0;

    // Element positions in the Clp matrix.
    std::vector<CoinBigIndex> slot_pos;   // n_slots * width
    std::vector<CoinBigIndex> lhs_pos;    // per binding (RowLhs only, else -1)

    // Artificial bounds applied by the last solve: column and its original bounds.
    struct Boxed { int col; double lb, ub; };
    std::vector<Boxed> boxed;

    std::vector<int> row_kind;   // per structural row: 0 Eq, 1 Leq, 2 Geq (for RHS bindings)
    LpStatus status = LpStatus::Error;
    int attempts = 0;            // simplex runs of the last solve()

    Impl(const StageTemplate& tmpl, const StageLpOptions& o) : t(tmpl), opt(o), keep_zeros(!o.scaling) {
        n_struct_rows = static_cast<int>(t.row_lb.size());
        width = 1 + static_cast<int>(t.final_res_col.size());
        x_in.assign(t.initial_res.size(), 0.0);
        for (int r = 0; r < n_struct_rows; ++r)
            row_kind.push_back(t.row_lb[r] == -kInf ? 1 : t.row_ub[r] == kInf ? 2 : 0);
        resize_slots(std::max(1, opt.initial_cut_rows));
        load();
    }

    double round(double v) const {
        if (std::isnan(v)) return 0.0;
        return std::fabs(v) < opt.coefficient_rounding ? 0.0 : v;
    }

    void resize_slots(int n) {
        n_slots = n;
        slot_coef.resize(static_cast<std::size_t>(n) * width, 0.0);
        slot_lb.resize(n, -kInf);
        slot_scale.resize(n, 1.0);
        tags.resize(n);
    }

    // Column of entry k of a cut row: theta for k = 0, final resource k-1 otherwise.
    int cut_col(int k) const { return k == 0 ? t.theta_col : t.final_res_col[k - 1]; }

    // Creates a fresh ClpSimplex holding the structural block plus the current slots, then replays
    // image, initial state, theta bounds and artificial bounds.
    void load() {
        const int n_cols = t.num_cols();
        const int n_rows = n_struct_rows + n_slots;
        std::vector<int> slot_k(n_cols, -1);   // column -> index into a cut row, or -1
        for (int k = 0; k < width; ++k) slot_k[cut_col(k)] = k;

        std::vector<CoinBigIndex> start{0};
        std::vector<int> index;
        std::vector<double> value;
        for (int c = 0; c < n_cols; ++c) {
            for (int e = t.col_start[c]; e < t.col_start[c + 1]; ++e) {
                index.push_back(t.row_index[e]);
                value.push_back(t.elements[e]);
            }
            if (slot_k[c] >= 0)
                for (int s = 0; s < n_slots; ++s) {
                    index.push_back(n_struct_rows + s);
                    value.push_back(slot_coef[static_cast<std::size_t>(s) * width + slot_k[c]]);
                }
            start.push_back(static_cast<CoinBigIndex>(index.size()));
        }
        std::vector<double> clb(n_cols), cub(n_cols), rlb(n_rows), rub(n_rows);
        for (int c = 0; c < n_cols; ++c) {
            clb[c] = to_clp(t.col_lb[c]);
            cub[c] = to_clp(t.col_ub[c]);
        }
        for (int r = 0; r < n_struct_rows; ++r) {
            rlb[r] = to_clp(t.row_lb[r]);
            rub[r] = to_clp(t.row_ub[r]);
        }
        for (int s = 0; s < n_slots; ++s) {
            rlb[n_struct_rows + s] = to_clp(slot_lb[s]);
            rub[n_struct_rows + s] = COIN_DBL_MAX;
        }

        lp = std::make_unique<ClpSimplex>();
        lp->setLogLevel(opt.log_level);
        lp->setSmallElementValue(0.0);   // keeps the explicit zeros of cut rows and random elements
        lp->loadProblem(n_cols, n_rows, start.data(), index.data(), value.data(), clb.data(), cub.data(),
                        t.col_obj.data(), rlb.data(), rub.data());
        // loadProblem drops zero elements; install a matrix that keeps them (Clp takes ownership).
        if (keep_zeros)
            lp->replaceMatrix(new CoinPackedMatrix(true, n_rows, n_cols, start.back(), value.data(), index.data(),
                                                   start.data(), nullptr),
                              true);
        lp->scaling(opt.scaling ? 3 : 0);
        lp->setPrimalTolerance(opt.primal_tolerance);
        lp->setDualTolerance(opt.dual_tolerance);
        lp->setPerturbation(opt.perturbation);
        // Safety limit against cycling: the stage LPs need about ten iterations per warm solve, so
        // the limit is never reached in normal operation; a solve that reaches it is retried by the
        // recovery ladder in solve() instead of hanging.
        lp->setMaximumIterations(opt.max_simplex_iterations > 0 ? opt.max_simplex_iterations
                                                                : std::max(10000, 100 * (n_rows + n_cols)));
        if (!opt.steepest_edge) set_dual_pricing(false);
        index_positions();

        lp->setColumnBounds(t.theta_col, 0.0, 0.0);
        if (theta_active) lp->setColumnBounds(t.theta_col, -COIN_DBL_MAX, COIN_DBL_MAX);
        if (!image.empty()) write_image();
        write_initial_state();
        for (const Boxed& b : boxed) box_column(b.col);
    }

    // Records the matrix position of every cut-row entry and every random matrix element.
    void index_positions() {
        slot_pos.assign(static_cast<std::size_t>(n_slots) * width, -1);
        lhs_pos.assign(t.bindings.size(), -1);
        if (!keep_zeros) return;
        const CoinPackedMatrix* m = lp->matrix();
        const CoinBigIndex* starts = m->getVectorStarts();
        const int* lengths = m->getVectorLengths();
        const int* rows = m->getIndices();
        for (int k = 0; k < width; ++k) {
            const int c = cut_col(k);
            for (CoinBigIndex e = starts[c]; e < starts[c] + lengths[c]; ++e)
                if (rows[e] >= n_struct_rows) slot_pos[static_cast<std::size_t>(rows[e] - n_struct_rows) * width + k] = e;
        }
        for (std::size_t i = 0; i < t.bindings.size(); ++i) {
            const Binding& b = t.bindings[i];
            if (b.kind != BindKind::RowLhs) continue;
            for (CoinBigIndex e = starts[b.col]; e < starts[b.col] + lengths[b.col]; ++e)
                if (rows[e] == b.index) lhs_pos[i] = e;
        }
        for (CoinBigIndex p : slot_pos)
            if (p < 0) throw std::logic_error(format("stage %d: cut slot element missing from the Clp matrix", t.stage));
    }

    // Writes one matrix element: at its recorded position (re-indexing if Clp moved it), or through
    // modifyCoefficient when zeros are not kept.
    void set_element(CoinBigIndex& pos, int row, int col, double v) {
        if (!keep_zeros) {
            lp->modifyCoefficient(row, col, v, false);
            return;
        }
        CoinPackedMatrix* m = lp->matrix();
        // A position is valid when it lies inside column col and carries row.
        auto valid = [&] {
            const CoinBigIndex begin = m->getVectorStarts()[col];
            return pos >= begin && pos < begin + m->getVectorLengths()[col] && m->getIndices()[pos] == row;
        };
        if (!valid()) {
            index_positions();
            if (!valid()) {
                lp->modifyCoefficient(row, col, v, true);
                return;
            }
        }
        m->getMutableElements()[pos] = v;
        lp->setWhatsChanged(lp->whatsChanged() & ~15);   // same invalidation as modifyCoefficient
    }

    // Writes the recorded image (coefficient rounding applied) through Clp's modification API.
    void write_image() {
        for (std::size_t i = 0; i < t.bindings.size(); ++i) {
            const Binding& b = t.bindings[i];
            const double v = round(image[i]);
            switch (b.kind) {
                case BindKind::ColLb: lp->setColumnLower(b.index, to_clp(v)); break;
                case BindKind::ColUb: lp->setColumnUpper(b.index, to_clp(v)); break;
                case BindKind::ColObj: lp->setObjectiveCoefficient(b.index, v); break;
                case BindKind::RowLhs: set_element(lhs_pos[i], b.index, b.col, v); break;
                case BindKind::RowRhs: {
                    const int kind = row_kind[b.index];
                    lp->setRowBounds(b.index, kind == 1 ? -COIN_DBL_MAX : to_clp(v), kind == 2 ? COIN_DBL_MAX : to_clp(v));
                    break;
                }
            }
        }
    }

    void write_initial_state() {
        for (std::size_t j = 0; j < x_in.size(); ++j) lp->setRowBounds(t.fixing_rows[j], x_in[j], x_in[j]);
    }

    // Writes the recorded coefficients and lower bound of one cut slot.
    void write_slot(int slot) {
        for (int k = 0; k < width; ++k) {
            const std::size_t i = static_cast<std::size_t>(slot) * width + k;
            set_element(slot_pos[i], n_struct_rows + slot, cut_col(k), slot_coef[i]);
        }
        lp->setRowBounds(n_struct_rows + slot, to_clp(slot_lb[slot]), COIN_DBL_MAX);
    }

    // Replaces the infinite bounds of a column by +/-kArtificialBound.
    void box_column(int col) {
        const double* lo = lp->columnLower();
        const double* up = lp->columnUpper();
        lp->setColumnBounds(col, lo[col] <= -COIN_DBL_MAX ? -kArtificialBound : lo[col],
                            up[col] >= COIN_DBL_MAX ? kArtificialBound : up[col]);
    }

    // Boxes final-resource columns with an infinite bound at +/-99999; returns false if none.
    bool apply_artificial_bounds() {
        const double* lo = lp->columnLower();
        const double* up = lp->columnUpper();
        bool any = false;
        for (std::size_t j = 0; j < t.final_res_col.size(); ++j) {
            const int c = t.final_res_col[j];
            if (lo[c] > -COIN_DBL_MAX && up[c] < COIN_DBL_MAX) continue;
            if (std::any_of(boxed.begin(), boxed.end(), [c](const Boxed& b) { return b.col == c; })) continue;
            boxed.push_back({c, lo[c], up[c]});
            box_column(c);
            any = true;
        }
        return any;
    }

    // Restores the original bounds of the columns boxed by apply_artificial_bounds.
    void release_artificial_bounds() {
        for (const Boxed& b : boxed) lp->setColumnBounds(b.col, b.lb, b.ub);
        boxed.clear();
    }

    // Simplex variants of the recovery ladder in StageLp::solve.
    enum class Algo { Dual, DualSteepest, Primal };

    // Installs the dual pricing rule: Dantzig (largest primal infeasibility; cheaper iterations
    // than Clp's default steepest edge and, on the stage LPs, fewer of them) or Clp's dual
    // steepest edge.
    void set_dual_pricing(bool steepest) {
        if (steepest) {
            ClpDualRowSteepest pricing;
            lp->setDualRowPivotAlgorithm(pricing);
        } else {
            ClpDualRowDantzig pricing;
            lp->setDualRowPivotAlgorithm(pricing);
        }
    }

    // One simplex run from the installed basis: the dual simplex with the configured pricing
    // (Dual), the dual simplex with steepest-edge pricing (DualSteepest; the configured pricing is
    // re-installed afterwards) or the primal simplex (Primal).
    LpStatus run(Algo algo = Algo::Dual) {
        ++attempts;
        // Clp's perturbation draws from the model's generator; a fixed seed per solve keeps the
        // result independent of earlier solves of this LP.
        lp->setRandomSeed(kRandomSeed);
        // The simplex runs on this thread's factorization (see thread_factorization()); the LP's
        // own factorization object is put back afterwards.
        struct Swap {
            ClpSimplex& lp;
            ClpFactorization* own;
            explicit Swap(ClpSimplex& l) : lp(l), own(l.swapFactorization(thread_factorization().release())) {}
            ~Swap() { thread_factorization().reset(lp.swapFactorization(own)); }
        } swap(*lp);
        const ClpDefaults& d = clp_defaults();
        lp->setDualBound(d.dual_bound);
        lp->setInfeasibilityCost(d.infeasibility_cost);
        lp->setPerturbation(opt.perturbation);
        lp->factorization()->pivotTolerance(d.pivot_tolerance);
        lp->factorization()->zeroTolerance(d.zero_tolerance);
        if (algo == Algo::Primal) {
            lp->primal(0, 0);
        } else if (algo == Algo::DualSteepest && !opt.steepest_edge) {
            set_dual_pricing(true);
            lp->dual(0, 0);
            set_dual_pricing(false);
        } else {
            lp->dual(0, 0);
        }
        return map_status(lp->status());
    }

    // Clp starts a solve from the stored primal activities wherever the status does not pin a
    // value (free or superbasic nonbasics, "fixed" columns whose bounds have become a range). They
    // are zeroed whenever a basis is installed, so that the solve depends on the basis only. With
    // scaling on, Clp's scale factors go too: Clp computes them in the first solve and keeps them
    // (or its decision not to scale) for every later matrix, so the next solve scales the current
    // matrix (node image and cut rows).
    void clear_activities() {
        std::fill_n(lp->primalColumnSolution(), lp->numberColumns(), 0.0);
        std::fill_n(lp->primalRowSolution(), lp->numberRows(), 0.0);
        if (opt.scaling) {
            lp->scaling(0);
            lp->scaling(3);
        }
    }

    // Basis status of every column and row (low three bits of Clp's status array).
    std::vector<std::uint8_t> basis() const {
        if (!lp->statusExists()) return {};
        const int n = lp->numberColumns() + lp->numberRows();
        const unsigned char* s = lp->statusArray();
        std::vector<std::uint8_t> out(n);
        for (int i = 0; i < n; ++i) out[i] = s[i] & 7;
        return out;
    }
};

StageLp::StageLp(const StageTemplate& tmpl, const StageLpOptions& options)
    : impl_(std::make_unique<Impl>(tmpl, options)), tmpl_(&tmpl) {}

StageLp::~StageLp() = default;

void StageLp::apply_image(const double* image) {
    impl_->release_artificial_bounds();
    impl_->image.assign(image, image + tmpl_->image_size());
    impl_->write_image();
}

void StageLp::set_initial_state(const double* x_in) {
    for (std::size_t j = 0; j < impl_->x_in.size(); ++j) impl_->x_in[j] = impl_->round(x_in[j]);
    impl_->write_initial_state();
}

int StageLp::num_slots() const { return impl_->n_slots; }

void StageLp::ensure_slots(int n) {
    Impl& m = *impl_;
    if (n <= m.n_slots) return;
    const int old_slots = m.n_slots;
    std::vector<std::uint8_t> old_basis = m.basis();
    m.resize_slots(slot_growth(old_slots, n));
    m.load();
    if (!old_basis.empty()) {
        old_basis.resize(old_basis.size() + (m.n_slots - old_slots), ClpSimplex::basic);   // new slack rows basic
        m.lp->copyinStatus(old_basis.data());
    }
    Log::debug(format("stage %d: cut slots grown from %d to %d", tmpl_->stage, old_slots, m.n_slots));
}

// Doubling; growth by a factor 1.5 or by a fixed 32 slots is not faster on the Brazilian
// benchmark.
int StageLp::slot_growth(int current, int needed) { return std::max(2 * current, needed); }

void StageLp::write_cut(int slot, const double* slope, double intercept_shifted) {
    Impl& m = *impl_;
    if (slot < 0 || slot >= m.n_slots) throw std::out_of_range(format("write_cut: slot %d out of range", slot));
    double* coef = &m.slot_coef[static_cast<std::size_t>(slot) * m.width];
    // Cut data are not changed beyond the exact scaling (cut cleaning happens in the SDDP layer and
    // keeps cuts valid). The divisor is a power of two, so the scaled row describes the same set;
    // what changes is the row's tolerance: Clp's absolute primal tolerance (1e-7) now applies to
    // terms of the size of the incoming resources instead of slope times resource (up to 5e8 in
    // risk-averse models, where the round-off of the row activity reaches the tolerance).
    double s = 1.0;
    if (m.opt.scale_cut_rows) {
        double big = 1.0;
        for (int k = 1; k < m.width; ++k) big = std::max(big, std::fabs(slope[k - 1]));
        int e = 0;
        if (big > 1.0 && std::isfinite(big)) s = std::ldexp(1.0, std::frexp(big, &e) == 0.5 ? e - 1 : e);
    }
    coef[0] = 1.0 / s;
    for (int k = 1; k < m.width; ++k) coef[k] = -slope[k - 1] / s;
    m.slot_lb[slot] = intercept_shifted / s;
    m.slot_scale[slot] = s;
    m.write_slot(slot);
}

void StageLp::free_slot(int slot) {
    Impl& m = *impl_;
    if (slot < 0 || slot >= m.n_slots) throw std::out_of_range(format("free_slot: slot %d out of range", slot));
    std::fill_n(&m.slot_coef[static_cast<std::size_t>(slot) * m.width], m.width, 0.0);
    m.slot_lb[slot] = -kInf;
    m.slot_scale[slot] = 1.0;
    m.tags[slot] = SlotTag{};
    m.write_slot(slot);
}

void StageLp::set_shift(double q) { impl_->shift = q; }

void StageLp::set_theta_active(bool active) {
    impl_->theta_active = active;
    if (active) impl_->lp->setColumnBounds(tmpl_->theta_col, -COIN_DBL_MAX, COIN_DBL_MAX);
    else impl_->lp->setColumnBounds(tmpl_->theta_col, 0.0, 0.0);
}

SlotTag StageLp::slot_tag(int slot) const { return impl_->tags.at(slot); }
void StageLp::set_slot_tag(int slot, SlotTag tag) { impl_->tags.at(slot) = tag; }
void StageLp::clear_slot_tags() { std::fill(impl_->tags.begin(), impl_->tags.end(), SlotTag{}); }

// Recovery ladder (documented in stagelp.hpp): each step runs only when the previous ones did not
// reach an optimal solution.
//
// Why steps 3 to 5 use other algorithms: a stage LP with large cut slopes (risk-averse value
// functions reach water values of several thousand per unit next to storages of 1e5) has cut rows
// whose terms g_j x_j reach 5e8 or more while the row activity is of order 1e8. The activities are
// then recomputed with a round-off of about 6e-8 per term, the size of Clp's absolute primal
// tolerance (1e-7), and the dual simplex with Dantzig pricing can stop at an optimal basis whose
// recomputed activities violate two cut rows by 2e-7 and report the feasible LP as infeasible, or
// stall in degenerate pivots until the iteration limit. Steepest-edge pricing chooses other pivots,
// and the primal simplex treats such residuals as phase-1 infeasibilities; both solve these LPs.
LpStatus StageLp::solve() {
    Impl& m = *impl_;
    m.release_artificial_bounds();
    m.attempts = 0;
    // Step 1: dual simplex from the installed basis.
    LpStatus st = m.run();
    if (st == LpStatus::Optimal) return m.status = st;
    // Step 2: re-solve from the basis the first run ended with; an unbounded LP gets artificial
    // bounds on its unbounded final resources and one more solve.
    Log::debug(format("stage %d: %s, re-solving", tmpl_->stage, to_string(st)));
    st = m.run();
    if (st == LpStatus::Unbounded && m.opt.artificial_bounds && m.apply_artificial_bounds()) {
        Log::warn(format("stage %d: unbounded, added artificial bounds +/-%g to final resources", tmpl_->stage,
                         kArtificialBound));
        st = m.run();
    }
    if (st == LpStatus::Optimal) return m.status = st;
    // Step 3: dual simplex with steepest-edge pricing from the basis reached so far (the same run
    // as step 2 when steepest edge is the configured pricing).
    Log::debug(format("stage %d: %s, retrying with steepest-edge pricing", tmpl_->stage, to_string(st)));
    st = m.run(Impl::Algo::DualSteepest);
    if (st == LpStatus::Optimal) return m.status = st;
    // Step 4: primal simplex from the all-slack basis.
    Log::debug(format("stage %d: %s, retrying with the primal simplex from an all-slack basis", tmpl_->stage,
                      to_string(st)));
    m.clear_activities();
    m.lp->allSlackBasis(true);
    st = m.run(Impl::Algo::Primal);
    if (st == LpStatus::Optimal) return m.status = st;
    // Step 5: rebuild the Clp model from the template and the recorded data, then solve from its
    // all-slack basis with the dual simplex (steepest edge) and, if that fails, the primal simplex.
    Log::debug(format("stage %d: %s, rebuilding the LP", tmpl_->stage, to_string(st)));
    m.load();
    st = m.run(Impl::Algo::DualSteepest);
    if (st == LpStatus::Optimal) return m.status = st;
    m.clear_activities();
    m.lp->allSlackBasis(true);
    return m.status = m.run(Impl::Algo::Primal);
}

LpStatus StageLp::last_status() const { return impl_->status; }
int StageLp::last_attempts() const { return impl_->attempts; }

double StageLp::objective() const { return impl_->lp->objectiveValue() + tmpl_->gamma * impl_->shift; }
double StageLp::theta() const { return impl_->lp->primalColumnSolution()[tmpl_->theta_col] + impl_->shift; }
double StageLp::stage_objective() const { return objective() - tmpl_->gamma * theta(); }
double StageLp::primal(int col) const { return impl_->lp->primalColumnSolution()[col]; }
double StageLp::row_dual(int row) const { return impl_->lp->dualRowSolution()[row]; }

void StageLp::own_solution(double* out) const {
    const double* x = impl_->lp->primalColumnSolution();
    std::copy(x, x + tmpl_->own_vars.size(), out);
}

void StageLp::final_state(double* out) const {
    const double* x = impl_->lp->primalColumnSolution();
    for (std::size_t j = 0; j < tmpl_->final_res_col.size(); ++j)
        out[j] = std::min(std::max(x[tmpl_->final_res_col[j]], tmpl_->final_res_lb[j]), tmpl_->final_res_ub[j]);
}

void StageLp::fixing_duals(double* out) const {
    const double* y = impl_->lp->dualRowSolution();
    for (std::size_t j = 0; j < tmpl_->fixing_rows.size(); ++j) out[j] = y[tmpl_->fixing_rows[j]];
}

bool StageLp::cut_binding(int slot) const {
    const Impl& m = *impl_;
    const double lb = m.slot_lb[slot];
    if (lb == -kInf) return false;
    const int row = m.n_struct_rows + slot;
    // In the units of the unscaled cut: the scaled row's dual is s times the cut's, its activity
    // and bound 1/s times.
    const double s = m.slot_scale[slot];
    if (std::fabs(m.lp->dualRowSolution()[row]) > 1e-9 * s) return true;
    return s * (m.lp->primalRowSolution()[row] - lb) <= 1e-9 * std::max(1.0, s * std::fabs(lb));
}

std::vector<std::uint8_t> StageLp::save_basis() const { return impl_->basis(); }

// Accepts a basis of the current size, or one saved before a slot growth (padded with basic slacks).
void StageLp::load_basis(const std::vector<std::uint8_t>& basis) {
    Impl& m = *impl_;
    const std::size_t full = static_cast<std::size_t>(m.lp->numberColumns() + m.lp->numberRows());
    const std::size_t min_size = static_cast<std::size_t>(m.lp->numberColumns() + m.n_struct_rows);
    if (basis.size() > full || basis.size() < min_size) {
        Log::debug(format("stage %d: ignoring basis of size %zu (expected %zu)", tmpl_->stage, basis.size(), full));
        return;
    }
    m.clear_activities();
    if (basis.size() == full) {
        m.lp->copyinStatus(basis.data());
        return;
    }
    std::vector<unsigned char> s(basis.begin(), basis.end());
    s.resize(full, ClpSimplex::basic);
    m.lp->copyinStatus(s.data());
}

void StageLp::reset_basis() {
    impl_->clear_activities();
    impl_->lp->allSlackBasis(true);
}

// Format type 1 ("extra accuracy") keeps the values readable by other solvers and closer to the LP
// than Clp's default of 11 digits. Clp reports an unwritable file by a return code or a CoinError.
bool StageLp::write_mps(const std::string& path) const {
    try {
        return impl_->lp->writeMps(path.c_str(), 1) == 0;
    } catch (const CoinError&) {
        return false;
    }
}

}  // namespace fsddp
