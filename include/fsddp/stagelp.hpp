// Stage subproblem: the LP template of one stage compiled from the model, and the Clp-backed stage
// LP with preallocated cut slots that the SDDP iteration solves millions of times.
//
// Architecture: compile_model (once per optimizer) turns the Model into one StageTemplate per
// stage. Sddp keeps one StageLp per stage and worker thread and reuses it for every node of the
// stage: before a solve, the node's coefficient image (random data evaluated at the node), the
// node's cuts and the incoming state are written into the LP, so the LP is never rebuilt between
// nodes.
//
// Layout of the stage-t LP (minimisation form; R = number of final resources of the stage):
//
//   columns: own variables of stage t (model creation order) | theta | one copy column per
//            initial resource
//   rows:    model rows of stage t | one fixing row  copy_j = x_in[j]  per initial resource |
//            cut slots  theta - g . x_out >= c - q,  each over the R + 1 columns [theta, x_out]
//   objective: the stage costs + gamma * theta
//
// x_out[j] is the column of final resource j: its own column when the variable belongs to stage t,
// otherwise its copy column (a resource that only passes through the stage). theta is the
// future-value variable; it is fixed at 0 while the node's value function is empty. q is the
// "intercept shift": every cut intercept is written as c - q with q the largest intercept of the
// pool, which keeps the right-hand sides small, and objective() and theta() add q back.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fsddp/common.hpp"
#include "fsddp/model.hpp"

class ClpSimplex;

namespace fsddp {

/// Kind of LP datum a random coefficient is written to.
enum class BindKind { ColLb, ColUb, ColObj, RowLhs, RowRhs };

/// A random coefficient of the stage LP: where it goes and the expression that gives its value.
struct Binding {
    BindKind kind;
    int index = -1;     // column (ColLb/ColUb/ColObj) or row (RowLhs/RowRhs)
    int col = -1;       // column for RowLhs
    Coef coef;
    double sign = 1.0;  // multiplier applied after evaluation (objective negation for maximisation)
};

/// Minimisation-form LP layout of one stage (see the file comment).
///
/// The constant part of the LP is stored as a CSC matrix with bounds and objective; random data
/// are listed in `bindings`. Evaluating the bindings at a state gives the coefficient "image" of
/// that state (one double per binding), which StageLp::apply_image writes into the LP.
struct StageTemplate {
    int stage = 0;
    double gamma = 1.0;                    ///< discount factor (objective coefficient of theta)
    bool maximize = false;                 // original sense (for reporting only)

    std::vector<int> own_vars;             // model var ids, column order 0..n_own-1
    int theta_col = -1;                    // column n_own
    std::vector<int> initial_res;          // var ids with copy columns n_own+1 ...
    std::vector<int> final_res;            // var ids
    std::vector<int> final_res_col;        // column that carries x_out[j]
    std::vector<double> final_res_lb, final_res_ub;   // constant bounds used to clamp x_out (may be +/-inf)

    int num_cols() const { return static_cast<int>(own_vars.size()) + 1 + static_cast<int>(initial_res.size()); }
    int num_model_rows = 0;
    std::vector<int> model_rows;           // model row ids in row order
    std::vector<int> fixing_rows;          // row index of copy_j = x_in[j]

    // Structural block (constant part), CSC
    std::vector<double> col_lb, col_ub, col_obj;
    std::vector<double> row_lb, row_ub;
    std::vector<int> col_start, row_index;
    std::vector<double> elements;

    std::vector<Binding> bindings;         // evaluated per state into an image
    std::vector<int> stored_vars;          // own vars with report
    std::vector<int> stored_rows;          // model rows with report (row index in LP)

    /// Fills image[k] = bindings[k].sign * bindings[k].coef evaluated at the view.
    void evaluate(const StateView& view, double* image) const;
    int image_size() const { return static_cast<int>(bindings.size()); }
};

/// One StageTemplate per model stage. gamma is the discount factor; a maximisation model gets its
/// objective coefficients negated. Throws for rows that use a variable which is not available at
/// the row's stage.
std::vector<StageTemplate> compile_model(const Model& model, double gamma);

/// Options of the stage LPs (part of SddpOptions).
struct StageLpOptions {
    int initial_cut_rows = 32;          // initial cut slots (grown by doubling); fastest on the Brazilian benchmark
    bool scaling = false;               // Clp scaling (off by default)
    double primal_tolerance = 1e-7;
    double dual_tolerance = 1e-7;
    int perturbation = 100;             // Clp default
    bool steepest_edge = false;         // dual pricing: false = Dantzig (fastest on the Brazilian benchmark), true = Clp's steepest edge
    bool scale_cut_rows = true;         // divide each cut row by the power of two at or above its largest coefficient (StageLp::write_cut)
    double coefficient_rounding = 1e-9; // image values and x_in with |v| below this are written as 0 (cut data are not rounded)
    bool artificial_bounds = true;      // box unbounded final resources at +/-99999 when a solve is unbounded
    int max_simplex_iterations = 0;     // simplex iteration limit per solve; 0 = 100 * (rows + columns), at least 10000.
                                        // A solve that hits it goes through the recovery ladder of solve().
    int log_level = 0;                  // Clp log level
};

/// What a cut slot holds, as recorded by the caller: the node whose pool the cut belongs to and the
/// cut's serial number in that pool (CutPool::serial). A free slot has node -1 and serial 0.
struct SlotTag {
    int node = -1;                  // global node index
    std::uint64_t cut_serial = 0;   // serial of the cut in that node's pool, 0 = no cut
};

/// The LP of one stage (one ClpSimplex), reused for all nodes of the stage.
///
/// Typical use per solve: apply_image (node data, skipped when the node's image is already loaded,
/// see loaded_node), write the node's cuts into the slots (detail::load_cuts in the SDDP layer),
/// set_initial_state, load_basis or reset_basis, solve, then read objective(), final_state() and
/// fixing_duals(). Every change goes through Clp's modification API so that Clp's internal change
/// tracking stays valid. Not thread-safe: each thread uses its own StageLp.
class StageLp {
public:
    /// Loads the template's structural block plus options.initial_cut_rows empty cut slots.
    StageLp(const StageTemplate& tmpl, const StageLpOptions& options);
    ~StageLp();
    StageLp(const StageLp&) = delete;
    StageLp& operator=(const StageLp&) = delete;

    const StageTemplate& tmpl() const { return *tmpl_; }

    /// Writes a coefficient image (tmpl().image_size() values: bounds, objective coefficients,
    /// matrix elements and right-hand sides) with coefficient rounding, and releases artificial
    /// bounds of an earlier solve.
    void apply_image(const double* image);
    /// Sets the right-hand sides of the fixing rows copy_j = x_in[j] (rounded like the image).
    void set_initial_state(const double* x_in);    // size initial_res.size()

    int num_slots() const;
    /// Grows to slot_growth(num_slots(), n) slots when fewer than n exist (rebuilds the LP and
    /// re-maps the basis, new slots basic); never shrinks.
    void ensure_slots(int n);
    /// Slot count after growing from `current` slots when `needed` are required: max(2 * current,
    /// needed).
    static int slot_growth(int current, int needed);
    /// Writes the cut theta - slope . x_out >= intercept_shifted into a slot. With scale_cut_rows the
    /// row is divided by s, the power of two at or above max(1, max |slope_j|): an exact scaling
    /// (the LP is the same), under which Clp's absolute feasibility tolerance applies relative to the
    /// row's size. Otherwise the values are written as given.
    void write_cut(int slot, const double* slope, double intercept_shifted);
    /// Makes a slot a free row (no cut) and clears its tag.
    void free_slot(int slot);
    /// Stores the intercept shift q that objective() and theta() add back.
    void set_shift(double q);
    /// Frees theta (value function present) or fixes it at 0 (no cuts).
    void set_theta_active(bool active);
    SlotTag slot_tag(int slot) const;
    void set_slot_tag(int slot, SlotTag tag);
    void clear_slot_tags();

    /// Runs the dual simplex with the recovery ladder: (1) solve from the installed basis; (2)
    /// re-solve; with artificial_bounds and an unbounded result, box the unbounded final resources
    /// at +/-99999 (logged as a warning) and re-solve; (3) dual simplex with steepest-edge pricing
    /// from the basis reached so far; (4) primal simplex from the all-slack basis; (5) rebuild the
    /// Clp model from the template and the recorded LP data, then dual simplex with steepest edge
    /// and, failing that, primal simplex from the all-slack basis. Returns the first Optimal status
    /// or the status of the last attempt. Steps 3 and 4 solve the feasible LPs on which the dual
    /// simplex with Dantzig pricing stops at round-off level infeasibilities of cut rows with large
    /// slopes. Every simplex run
    /// starts from Clp's default working parameters (dual bound, infeasibility weight, perturbation,
    /// LU pivot and zero tolerances), which Clp may raise during a difficult run.
    LpStatus solve();
    LpStatus last_status() const;
    /// Number of simplex runs of the last solve() (1 when the first run was optimal).
    int last_attempts() const;

    double objective() const;          // includes gamma * q
    double theta() const;              // includes q
    double stage_objective() const;    // objective() - gamma * theta(): the immediate objective
    double primal(int col) const;
    double row_dual(int row) const;
    void own_solution(double* out) const;           // size own_vars.size()
    void final_state(double* out) const;            // size final_res.size(), clamped
    /// Duals of the fixing rows: the slope of the stage's optimal value in x_in (minimisation form),
    /// i.e. the cut gradient for the predecessor stage.
    void fixing_duals(double* out) const;           // size initial_res.size()
    /// True when the cut row in `slot` is binding at the last solution: its dual is above 1e-9 in
    /// absolute value or its slack is at most 1e-9 * max(1, |row bound|), both in the units of the
    /// unscaled cut. False for a free slot.
    bool cut_binding(int slot) const;

    /// Basis status of every column and row (Clp status codes), empty before the first solve.
    std::vector<std::uint8_t> save_basis() const;
    /// Installs a saved basis (one of the current size, or one saved before a slot growth, padded
    /// with basic slot slacks) and zeroes the stored primal activities.
    void load_basis(const std::vector<std::uint8_t>& basis);
    /// Replaces the current basis by the all-slack basis (ClpSimplex::allSlackBasis(true)) and
    /// zeroes the stored primal activities, so that the next solve does not depend on what the LP
    /// solved before. Every solve also restarts Clp's random number generator (used by its cost
    /// perturbation) from a fixed seed; after load_basis or reset_basis the outcome of a solve
    /// therefore depends only on the LP data (cut slot count included) and the installed basis.
    void reset_basis();
    /// Writes the current LP in MPS format with 16 significant digits (error reports); returns
    /// false when the file cannot be written.
    bool write_mps(const std::string& path) const;

    /// The node whose image is currently loaded (-1 = none); maintained by the caller.
    int loaded_node = -1;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    const StageTemplate* tmpl_;
};

}  // namespace fsddp
