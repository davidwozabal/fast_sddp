// The deterministic LP of a range of stages (HorizonLp, horizon.hpp): assembly from the stage
// templates, data updates through Clp's modification API, the solve with its recovery ladder and
// the per-stage accessors.
//
// Performance notes: a horizon LP of the Brazilian case has 120 blocks, the first of 133 columns
// and 9 rows, the others of 137 columns and 13 rows (16436 columns and 1556 rows in all). Random
// data are written in place (bounds, objective coefficients, right-hand sides and recorded matrix
// positions), so one LP per thread serves every path; the copy columns and linking rows keep
// every block identical to the stage LP of the SDDP iteration, so the same templates and
// coefficient images serve both.
#include "fsddp/horizon.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "ClpDualRowDantzig.hpp"
#include "ClpDualRowSteepest.hpp"
#include "ClpFactorization.hpp"
#include "ClpSimplex.hpp"
#include "CoinError.hpp"
#include "CoinFinite.hpp"
#include "CoinPackedMatrix.hpp"

namespace fsddp {

namespace {

constexpr int kRandomSeed = 1234567;   // Clp's own initial seed

// Clp's default working parameters, which Clp may raise during a difficult run and keep for later
// runs of the model (as in stagelp.cpp, where they are explained).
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

// State of a HorizonLp. The constant part of the LP is kept in horizon numbering, and everything
// written later (images, incoming state) is recorded, so that load() can rebuild the Clp model
// from scratch (last step of the recovery ladder) and arrive at the same LP.
struct HorizonLp::Impl {
    const std::vector<StageTemplate>& tm;
    StageLpOptions opt;
    int t0 = 0, nb = 0;              // first stage, number of blocks
    // Explicit zero elements with recorded positions (unscaled mode). Clp's scaling breaks on
    // explicit zeros, so with scaling on elements are written through modifyCoefficient instead.
    bool keep_zeros = true;

    std::vector<double> weight;      // gamma^(s - t0) per block
    std::vector<int> col_off, row_off;   // first column / row of each block (nb + 1 entries)

    // Constant part (random entries hold placeholders until an image is written).
    std::vector<double> col_lb, col_ub, col_obj, row_lb, row_ub;
    std::vector<CoinBigIndex> start;
    std::vector<int> index;
    std::vector<double> value;
    std::vector<int> row_kind;       // 0 Eq, 1 Leq, 2 Geq (for right-hand-side bindings)

    // Recorded data: undiscounted objective coefficient of every column as last written, the image
    // of every block (empty until written) and the incoming state of stage t0.
    std::vector<double> cost;
    std::vector<std::vector<double>> images;
    std::vector<double> x_in;
    std::vector<std::vector<CoinBigIndex>> lhs_pos;   // per block and binding (RowLhs), else -1

    std::unique_ptr<ClpSimplex> lp;
    LpStatus status = LpStatus::Error;
    int attempts = 0;
    int iterations = 0;

    Impl(const std::vector<StageTemplate>& templates, int first, const StageLpOptions& o)
        : tm(templates), opt(o), t0(first), keep_zeros(!o.scaling) {
        const int T = static_cast<int>(tm.size());
        if (t0 < 0 || t0 >= T) throw std::out_of_range(format("HorizonLp: first stage %d out of range [0, %d)", t0, T));
        nb = T - t0;
        assemble();
        load();
    }

    const StageTemplate& block(int b) const { return tm[t0 + b]; }

    // Horizon column of column j of block b's template (theta has none).
    int col(int b, int j) const {
        const StageTemplate& st = block(b);
        if (j == st.theta_col) throw std::logic_error(format("stage %d: theta has no column in a horizon LP", t0 + b));
        return col_off[b] + (j < st.theta_col ? j : j - 1);
    }

    double round(double v) const {
        if (std::isnan(v)) return 0.0;
        return std::fabs(v) < opt.coefficient_rounding ? 0.0 : v;
    }

    // Builds the constant part in horizon numbering: the template blocks without theta, plus the
    // -1 entries of the linking rows on the previous block's final-resource columns.
    void assemble() {
        const double gamma = block(0).gamma;
        weight.assign(nb, 1.0);
        for (int b = 1; b < nb; ++b) weight[b] = weight[b - 1] * gamma;
        col_off.assign(nb + 1, 0);
        row_off.assign(nb + 1, 0);
        for (int b = 0; b < nb; ++b) {
            col_off[b + 1] = col_off[b] + block(b).num_cols() - 1;
            row_off[b + 1] = row_off[b] + static_cast<int>(block(b).row_lb.size());
        }
        const int n_cols = col_off[nb], n_rows = row_off[nb];
        col_lb.assign(n_cols, 0.0);
        col_ub.assign(n_cols, 0.0);
        col_obj.assign(n_cols, 0.0);
        cost.assign(n_cols, 0.0);
        row_lb.assign(n_rows, 0.0);
        row_ub.assign(n_rows, 0.0);
        std::vector<std::vector<std::pair<int, double>>> entries(n_cols);
        for (int b = 0; b < nb; ++b) {
            const StageTemplate& st = block(b);
            for (int j = 0; j < st.num_cols(); ++j) {
                if (j == st.theta_col) continue;
                const int c = col(b, j);
                col_lb[c] = st.col_lb[j];
                col_ub[c] = st.col_ub[j];
                cost[c] = st.col_obj[j];
                col_obj[c] = weight[b] * st.col_obj[j];
                for (int e = st.col_start[j]; e < st.col_start[j + 1]; ++e)
                    entries[c].push_back({row_off[b] + st.row_index[e], st.elements[e]});
            }
            for (std::size_t r = 0; r < st.row_lb.size(); ++r) {
                row_lb[row_off[b] + r] = st.row_lb[r];
                row_ub[row_off[b] + r] = st.row_ub[r];
            }
            if (b == 0) continue;
            // Linking rows: copy_j - x_out_{s-1}[j] = 0, with final_res[s-1] == initial_res[s].
            const StageTemplate& prev = block(b - 1);
            if (prev.final_res != st.initial_res)
                throw std::logic_error(format("stage %d: final resources of stage %d differ from its initial resources",
                                              t0 + b - 1, t0 + b));
            for (std::size_t j = 0; j < st.initial_res.size(); ++j)
                entries[col(b - 1, prev.final_res_col[j])].push_back(
                    {row_off[b] + st.num_model_rows + static_cast<int>(j), -1.0});
        }
        start.assign(1, 0);
        index.clear();
        value.clear();
        for (auto& e : entries) {
            std::sort(e.begin(), e.end());
            for (const auto& [r, v] : e) {
                index.push_back(r);
                value.push_back(v);
            }
            start.push_back(static_cast<CoinBigIndex>(index.size()));
        }
        row_kind.resize(n_rows);
        for (int r = 0; r < n_rows; ++r) row_kind[r] = row_lb[r] == -kInf ? 1 : row_ub[r] == kInf ? 2 : 0;
        images.assign(nb, {});
        lhs_pos.assign(nb, {});
        x_in.assign(block(0).initial_res.size(), 0.0);
    }

    // Creates a fresh ClpSimplex from the constant part, then replays the recorded images and the
    // incoming state.
    void load() {
        const int n_cols = col_off[nb], n_rows = row_off[nb];
        std::vector<double> clb(n_cols), cub(n_cols), rlb(n_rows), rub(n_rows);
        for (int c = 0; c < n_cols; ++c) {
            clb[c] = to_clp(col_lb[c]);
            cub[c] = to_clp(col_ub[c]);
        }
        for (int r = 0; r < n_rows; ++r) {
            rlb[r] = to_clp(row_lb[r]);
            rub[r] = to_clp(row_ub[r]);
        }
        lp = std::make_unique<ClpSimplex>();
        lp->setLogLevel(opt.log_level);
        lp->setSmallElementValue(0.0);   // keeps the explicit zeros of random elements
        lp->loadProblem(n_cols, n_rows, start.data(), index.data(), value.data(), clb.data(), cub.data(),
                        col_obj.data(), rlb.data(), rub.data());
        // loadProblem drops zero elements; install a matrix that keeps them (Clp takes ownership).
        if (keep_zeros)
            lp->replaceMatrix(new CoinPackedMatrix(true, n_rows, n_cols, start.back(), value.data(), index.data(),
                                                   start.data(), nullptr),
                              true);
        lp->scaling(opt.scaling ? 3 : 0);
        lp->setPrimalTolerance(opt.primal_tolerance);
        lp->setDualTolerance(opt.dual_tolerance);
        lp->setPerturbation(opt.perturbation);
        lp->setMaximumIterations(opt.max_simplex_iterations > 0 ? opt.max_simplex_iterations
                                                                : std::max(10000, 100 * (n_rows + n_cols)));
        set_dual_pricing(opt.steepest_edge);
        index_positions();
        for (int b = 0; b < nb; ++b)
            if (!images[b].empty()) write_image(b);
        write_initial_state();
    }

    // Records the matrix position of every random matrix element.
    void index_positions() {
        for (int b = 0; b < nb; ++b) lhs_pos[b].assign(block(b).bindings.size(), -1);
        if (!keep_zeros) return;
        const CoinPackedMatrix* m = lp->matrix();
        const CoinBigIndex* starts = m->getVectorStarts();
        const int* lengths = m->getVectorLengths();
        const int* rows = m->getIndices();
        for (int b = 0; b < nb; ++b) {
            const StageTemplate& st = block(b);
            for (std::size_t i = 0; i < st.bindings.size(); ++i) {
                const Binding& bd = st.bindings[i];
                if (bd.kind != BindKind::RowLhs) continue;
                const int c = col(b, bd.col), r = row_off[b] + bd.index;
                for (CoinBigIndex e = starts[c]; e < starts[c] + lengths[c]; ++e)
                    if (rows[e] == r) lhs_pos[b][i] = e;
            }
        }
    }

    // Writes one matrix element: at its recorded position (re-indexing if Clp moved it), or through
    // modifyCoefficient when zeros are not kept.
    void set_element(CoinBigIndex& pos, int row, int c, double v) {
        if (!keep_zeros) {
            lp->modifyCoefficient(row, c, v, false);
            return;
        }
        CoinPackedMatrix* m = lp->matrix();
        auto valid = [&] {
            const CoinBigIndex begin = m->getVectorStarts()[c];
            return pos >= begin && pos < begin + m->getVectorLengths()[c] && m->getIndices()[pos] == row;
        };
        if (!valid()) {
            index_positions();
            if (!valid()) {
                lp->modifyCoefficient(row, c, v, true);
                return;
            }
        }
        m->getMutableElements()[pos] = v;
        lp->setWhatsChanged(lp->whatsChanged() & ~15);   // same invalidation as modifyCoefficient
    }

    // Writes the recorded image of block b (coefficient rounding applied).
    void write_image(int b) {
        const StageTemplate& st = block(b);
        const std::vector<double>& img = images[b];
        for (std::size_t i = 0; i < st.bindings.size(); ++i) {
            const Binding& bd = st.bindings[i];
            const double v = round(img[i]);
            switch (bd.kind) {
                case BindKind::ColLb: lp->setColumnLower(col(b, bd.index), to_clp(v)); break;
                case BindKind::ColUb: lp->setColumnUpper(col(b, bd.index), to_clp(v)); break;
                case BindKind::ColObj: {
                    const int c = col(b, bd.index);
                    cost[c] = v;
                    lp->setObjectiveCoefficient(c, weight[b] * v);
                    break;
                }
                case BindKind::RowLhs: set_element(lhs_pos[b][i], row_off[b] + bd.index, col(b, bd.col), v); break;
                case BindKind::RowRhs: {
                    const int r = row_off[b] + bd.index;
                    const int kind = row_kind[r];
                    lp->setRowBounds(r, kind == 1 ? -COIN_DBL_MAX : to_clp(v), kind == 2 ? COIN_DBL_MAX : to_clp(v));
                    break;
                }
            }
        }
    }

    void write_initial_state() {
        const StageTemplate& st = block(0);
        for (std::size_t j = 0; j < x_in.size(); ++j) {
            const int r = row_off[0] + st.num_model_rows + static_cast<int>(j);
            lp->setRowBounds(r, x_in[j], x_in[j]);
        }
    }

    void set_dual_pricing(bool steepest) {
        if (steepest) {
            ClpDualRowSteepest pricing;
            lp->setDualRowPivotAlgorithm(pricing);
        } else {
            ClpDualRowDantzig pricing;
            lp->setDualRowPivotAlgorithm(pricing);
        }
    }

    enum class Algo { Dual, DualSteepest, Primal };

    // One simplex run from the installed basis; the configured pricing is restored after a
    // steepest-edge run.
    LpStatus run(Algo algo = Algo::Dual) {
        ++attempts;
        // Clp's perturbation draws from the model's generator; a fixed seed per solve keeps the
        // result independent of earlier solves of this LP.
        lp->setRandomSeed(kRandomSeed);
        // Every run starts from Clp's default working parameters.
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
        iterations += lp->numberIterations();
        return map_status(lp->status());
    }

    // Zeroes the stored primal activities, from which Clp starts wherever the basis status does not
    // pin a value, so that a solve depends on the installed basis only. With scaling on, Clp's
    // scale factors go too: Clp computes them in the first solve and keeps them (or its decision
    // not to scale) for every later matrix, so the next solve scales the current matrix.
    void clear_activities() {
        std::fill_n(lp->primalColumnSolution(), lp->numberColumns(), 0.0);
        std::fill_n(lp->primalRowSolution(), lp->numberRows(), 0.0);
        if (opt.scaling) {
            lp->scaling(0);
            lp->scaling(3);
        }
    }

    void all_slack() {
        clear_activities();
        lp->allSlackBasis(true);
    }

    double unweight(int b, double v) const { return weight[b] == 0.0 ? kNaN : v / weight[b]; }
};

HorizonLp::HorizonLp(const std::vector<StageTemplate>& templates, int t0, const StageLpOptions& options)
    : impl_(std::make_unique<Impl>(templates, t0, options)) {}

HorizonLp::~HorizonLp() = default;

int HorizonLp::first_stage() const { return impl_->t0; }
int HorizonLp::num_stages() const { return impl_->nb; }
int HorizonLp::num_cols() const { return impl_->col_off[impl_->nb]; }
int HorizonLp::num_rows() const { return impl_->row_off[impl_->nb]; }

void HorizonLp::apply_image(int s, const double* image) {
    Impl& m = *impl_;
    const int b = s - m.t0;
    if (b < 0 || b >= m.nb) throw std::out_of_range(format("HorizonLp::apply_image: stage %d out of range", s));
    m.images[b].assign(image, image + m.block(b).image_size());
    m.write_image(b);
}

void HorizonLp::set_initial_state(const double* x_in) {
    Impl& m = *impl_;
    for (std::size_t j = 0; j < m.x_in.size(); ++j) m.x_in[j] = m.round(x_in[j]);
    m.write_initial_state();
}

// Recovery ladder (documented in horizon.hpp): each step runs only when the previous ones did not
// reach an optimal solution. A horizon LP has no value-function rows, so an unbounded result means
// an unbounded model and is reported as such.
LpStatus HorizonLp::solve() {
    Impl& m = *impl_;
    m.attempts = 0;
    m.iterations = 0;
    // Step 1: dual simplex from the installed basis.
    LpStatus st = m.run();
    if (st == LpStatus::Optimal) return m.status = st;
    // Step 2: dual simplex with steepest-edge pricing from the all-slack basis.
    Log::debug(format("horizon LP of stages %d..%d: %s, retrying with steepest-edge pricing from an all-slack basis",
                      m.t0, m.t0 + m.nb - 1, to_string(st)));
    m.all_slack();
    st = m.run(Impl::Algo::DualSteepest);
    if (st == LpStatus::Optimal) return m.status = st;
    // Step 3: primal simplex from the all-slack basis.
    Log::debug(format("horizon LP of stages %d..%d: %s, retrying with the primal simplex", m.t0, m.t0 + m.nb - 1,
                      to_string(st)));
    m.all_slack();
    st = m.run(Impl::Algo::Primal);
    if (st == LpStatus::Optimal) return m.status = st;
    // Step 4: rebuild the Clp model from the recorded data; dual simplex with steepest edge, then
    // the primal simplex, both from the all-slack basis.
    Log::debug(format("horizon LP of stages %d..%d: %s, rebuilding the LP", m.t0, m.t0 + m.nb - 1, to_string(st)));
    m.load();
    st = m.run(Impl::Algo::DualSteepest);
    if (st == LpStatus::Optimal) return m.status = st;
    m.all_slack();
    return m.status = m.run(Impl::Algo::Primal);
}

LpStatus HorizonLp::last_status() const { return impl_->status; }
int HorizonLp::last_attempts() const { return impl_->attempts; }
int HorizonLp::last_iterations() const { return impl_->iterations; }

double HorizonLp::objective() const { return impl_->lp->objectiveValue(); }

double HorizonLp::stage_objective(int s) const {
    const Impl& m = *impl_;
    const int b = s - m.t0;
    const double* x = m.lp->primalColumnSolution();
    double sum = 0.0;
    for (int c = m.col_off[b]; c < m.col_off[b + 1]; ++c)
        if (m.cost[c] != 0.0) sum += m.cost[c] * x[c];
    return sum;
}

void HorizonLp::own_solution(int s, double* out) const {
    const Impl& m = *impl_;
    const int b = s - m.t0;
    const double* x = m.lp->primalColumnSolution() + m.col_off[b];
    std::copy(x, x + m.block(b).own_vars.size(), out);
}

double HorizonLp::row_dual(int s, int r) const {
    const Impl& m = *impl_;
    const int b = s - m.t0;
    return m.unweight(b, m.lp->dualRowSolution()[m.row_off[b] + r]);
}

void HorizonLp::final_state(int s, double* out) const {
    const Impl& m = *impl_;
    const int b = s - m.t0;
    const StageTemplate& st = m.block(b);
    const double* x = m.lp->primalColumnSolution();
    for (std::size_t j = 0; j < st.final_res_col.size(); ++j)
        out[j] = std::min(std::max(x[m.col(b, st.final_res_col[j])], st.final_res_lb[j]), st.final_res_ub[j]);
}

void HorizonLp::linking_duals(int s, double* out) const {
    const Impl& m = *impl_;
    const int b = s - m.t0;
    const StageTemplate& st = m.block(b);
    const double* y = m.lp->dualRowSolution();
    for (std::size_t j = 0; j < st.initial_res.size(); ++j)
        out[j] = m.unweight(b, y[m.row_off[b] + st.num_model_rows + static_cast<int>(j)]);
}

std::vector<std::uint8_t> HorizonLp::save_basis() const {
    const ClpSimplex& lp = *impl_->lp;
    if (!lp.statusExists()) return {};
    const int n = lp.numberColumns() + lp.numberRows();
    const unsigned char* s = lp.statusArray();
    std::vector<std::uint8_t> out(n);
    for (int i = 0; i < n; ++i) out[i] = s[i] & 7;
    return out;
}

void HorizonLp::load_basis(const std::vector<std::uint8_t>& basis) {
    Impl& m = *impl_;
    const std::size_t full = static_cast<std::size_t>(m.lp->numberColumns() + m.lp->numberRows());
    if (basis.size() != full) {
        Log::debug(format("horizon LP of stages %d..%d: ignoring basis of size %zu (expected %zu)", m.t0,
                          m.t0 + m.nb - 1, basis.size(), full));
        m.all_slack();
        return;
    }
    m.clear_activities();
    m.lp->copyinStatus(basis.data());
}

void HorizonLp::reset_basis() { impl_->all_slack(); }

bool HorizonLp::write_mps(const std::string& path) const {
    try {
        return impl_->lp->writeMps(path.c_str(), 1) == 0;
    } catch (const CoinError&) {
        return false;
    }
}

}  // namespace fsddp
