// Deterministic multistage LPs over a range of stages ("horizon LPs") and the benchmark optimizer
// built on them: the clairvoyant (perfect-foresight) solutions of sampled or given paths, the
// expected-value problem, and the rolling-horizon lookahead policy, which solves a horizon LP with
// the future random data replaced by conditional expectations at every stage and implements its
// first-stage decision.
//
// Architecture: a HorizonLp is assembled from the stage templates of compile_model (stagelp.hpp):
// the blocks of the stages t0 .. T-1 side by side without theta columns, the copy columns of a
// stage tied to the final-resource columns of the previous stage by linking rows. HorizonSolver
// evaluates the random coefficients of every stage along a path (sampled from a MarkovProcess or
// a Lattice, given by the caller, or an expected path), writes them into the LP blocks and solves
// with Clp's dual simplex, in parallel over paths. Results are Simulation objects (sddp.hpp), so
// that the Python layer hands them out like policy simulations.
//
// Layout of the horizon LP for the stages t0 .. T-1 (minimisation form; block s holds stage s):
//
//   columns: per stage s: own variables of s (model creation order) | one copy column per initial
//            resource of s (bounds: the variable's constant bounds, free where a bound is random)
//   rows:    per stage s: model rows of s | one linking row per initial resource j of s:
//              s = t0:  copy_j = x_in[j]                    (right-hand side set per solve)
//              s > t0:  copy_j - x_out_{s-1}[j] = 0         (x_out_{s-1}[j]: the column carrying
//                                                            final resource j of stage s-1)
//   objective: sum_s gamma^(s - t0) * (costs of stage s)
//
// Duals of a horizon LP are derivatives of the discounted total; the accessors divide them by
// gamma^(s - t0), so that they are in the units of stage s like the duals of a stage LP. The dual
// of the linking row of resource j in block s + 1 is then the marginal value of one more unit of
// j carried from stage s into stage s + 1, the deterministic counterpart of the slope of the value
// function that a trained SDDP policy reports as shadow price.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fsddp/common.hpp"
#include "fsddp/lattice.hpp"
#include "fsddp/model.hpp"
#include "fsddp/process.hpp"
#include "fsddp/sddp.hpp"
#include "fsddp/stagelp.hpp"

namespace fsddp {

/// The deterministic LP of the stages [t0, T) of a model, T = templates.size() (see the file
/// comment for the layout).
///
/// Typical use per solve: apply_image for every stage (random data of the path), set_initial_state
/// (t0 > 0), load_basis or reset_basis, solve, then read the solution per stage. Every datum is
/// written through Clp's modification API, so one HorizonLp serves any number of paths; after
/// load_basis or reset_basis the result of a solve depends only on the LP data and the installed
/// basis, not on what the LP solved before. Not thread-safe: each thread uses its own HorizonLp.
class HorizonLp {
public:
    /// Assembles the blocks of the stages t0 .. T-1 from the templates (which must outlive the
    /// LP; their gamma is the discount factor). Options: the tolerances, scaling, perturbation,
    /// pricing (steepest_edge), coefficient rounding, iteration limit and log level of
    /// StageLpOptions; initial_cut_rows and artificial_bounds do not apply.
    HorizonLp(const std::vector<StageTemplate>& templates, int t0, const StageLpOptions& options);
    ~HorizonLp();
    HorizonLp(const HorizonLp&) = delete;
    HorizonLp& operator=(const HorizonLp&) = delete;

    int first_stage() const;
    int num_stages() const;    ///< T - t0
    int num_cols() const;
    int num_rows() const;

    /// Writes the coefficient image of stage s (templates[s].image_size() values, as
    /// StageTemplate::evaluate fills it) into block s, with coefficient rounding; objective
    /// coefficients are weighted by gamma^(s - t0).
    void apply_image(int s, const double* image);
    /// Sets the incoming resources of stage t0 (templates[t0].initial_res.size() values, rounded
    /// like the image).
    void set_initial_state(const double* x_in);

    /// Dual simplex with a recovery ladder, each step only after the previous ones failed: (1)
    /// dual simplex with the configured pricing from the installed basis; (2) dual simplex with
    /// steepest-edge pricing from the all-slack basis; (3) primal simplex from the all-slack basis;
    /// (4) rebuild the Clp model from the recorded data, then the dual simplex with steepest-edge
    /// pricing and, failing that, the primal simplex from the all-slack basis. Returns the first
    /// Optimal status or the status of the last attempt. There are no artificial bounds: an
    /// unbounded horizon LP means an unbounded model.
    LpStatus solve();
    LpStatus last_status() const;
    /// Number of simplex runs of the last solve() (1 when the first run was optimal).
    int last_attempts() const;
    /// Simplex iterations of the last solve() (all attempts).
    int last_iterations() const;

    /// Optimal objective, minimisation form, discounted to stage t0.
    double objective() const;
    /// Undiscounted stage objective of stage s at the solution (minimisation form): its own
    /// columns times their objective coefficients as last written.
    double stage_objective(int s) const;
    /// Values of the own variables of stage s (templates[s].own_vars.size() values).
    void own_solution(int s, double* out) const;
    /// Dual of model row r (row index of templates[s]) divided by gamma^(s - t0); NaN when that
    /// weight is 0.
    double row_dual(int s, int r) const;
    /// Final resources of stage s (templates[s].final_res.size() values), clamped to their
    /// constant bounds like StageLp::final_state.
    void final_state(int s, double* out) const;
    /// Duals of the linking rows of stage s (templates[s].initial_res.size() values) divided by
    /// gamma^(s - t0), NaN when that weight is 0: the marginal value, in stage-s units and
    /// minimisation form, of one more unit of each initial resource of stage s.
    void linking_duals(int s, double* out) const;

    /// Basis status of every column and row (Clp status codes), empty before the first solve.
    std::vector<std::uint8_t> save_basis() const;
    /// Installs a basis saved from a HorizonLp of the same stages and zeroes the stored primal
    /// activities; a basis of another size installs the all-slack basis (with a debug log line).
    void load_basis(const std::vector<std::uint8_t>& basis);
    /// Installs the all-slack basis and zeroes the stored primal activities.
    void reset_basis();
    /// Writes the current LP in MPS format with 16 significant digits; false when the file
    /// cannot be written.
    bool write_mps(const std::string& path) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Options of the HorizonSolver.
struct HorizonOptions {
    double discount = 1.0;              ///< gamma > 0: stage s of a horizon LP from t0 is weighted by gamma^(s - t0)
    int num_threads = 0;                ///< default thread count of all calls; 0 = hardware concurrency
    /// Lookahead policy: true re-conditions the expected future on the current state at every
    /// stage (E[x_s | x_t]); false keeps the expected path of the stage-0 forecast (E[x_s], the
    /// expected-value path) for the future stages, while the current stage always uses the
    /// observed state.
    bool update_expectations = false;
    std::string error_dir;              ///< directory of MPS dumps of failing LPs; empty = system temporary directory
    StageLpOptions lp;                  ///< horizon LP settings (see HorizonLp)
};

/// Benchmarks for a multistage stochastic program without value functions: clairvoyant
/// (wait-and-see) solutions, the expected-value problem and the rolling-horizon lookahead policy.
///
/// The random data come from a MarkovProcess or from a Lattice (exactly one is given). Paths are
/// sampled with the streams make_rng(seed, 2000, p) of Policy::simulate, so the same seed gives
/// the same paths as a simulation of an SDDP policy on the same lattice, or on the same process
/// built for the same number of stages (paired comparisons; lookahead_simulate's sample_from
/// serves simulations of fewer stages). Conditional expectations E[x_s | x_t] are exact on a
/// lattice (transition probabilities; off-lattice states use the nearest node) and, for a
/// process, MarkovProcess::expected_ahead: exact for linear, multiplicative and log
/// autoregressive models (log with normal errors: the lognormal moments of the Gaussian log
/// recursion), geometric ones with lognormal errors, independent processes and linear rows of a
/// state-space model over a linear hidden process; the plug-in approximation
/// E[x_{s+1} | x_s = E[x_s]] for geometric models with other errors and geometric rows. The
/// expected path from the beginning is MarkovProcess::expected_path (on a lattice: the
/// unconditional expectations of every stage).
///
/// Determinism: every solve starts from a basis that does not depend on the schedule (the basis
/// of the expected-value problem for clairvoyant solves, one reference basis per stage for the
/// lookahead policy, computed before the parallel loops), so results do not depend on the number
/// of threads. Thread safety: all const methods may be called concurrently; the lazily computed
/// expected path and reference bases are guarded by a mutex.
class HorizonSolver {
public:
    /// With a process (lattice null) or a lattice (process null). The model must have at least
    /// one stage; the process or lattice at least as many stages as the model, and every state
    /// variable that a random coefficient names.
    HorizonSolver(std::shared_ptr<const Model> model, std::shared_ptr<const MarkovProcess> process,
                  std::shared_ptr<const Lattice> lattice, HorizonOptions options);
    ~HorizonSolver();

    int num_stages() const;
    int dim() const;
    const std::vector<std::string>& state_names() const;
    const Model& model() const;
    const std::vector<StageTemplate>& templates() const;
    const HorizonOptions& options() const;
    /// True when conditional expectations are available (a lattice, or a process whose
    /// expected_next and initial_mean succeed at the expected initial state).
    bool has_expectations() const;

    /// Perfect-foresight solutions of num_paths sampled paths (from the process, or lattice paths),
    /// one horizon LP over all stages per path. num_threads <= 0: options().num_threads. `stop`
    /// (optional, set from any thread) is checked between paths; once set, no further path starts
    /// and SimulationInterrupted is thrown unless every path was done. avg() coefficients need
    /// conditional expectations here too: without them (a process without expected_next) the
    /// call throws std::runtime_error.
    Simulation clairvoyant(int num_paths, std::uint64_t seed, int num_threads = 0,
                           const std::atomic<bool>* stop = nullptr) const;
    /// Perfect-foresight solutions of given paths: num_paths * num_stages() * dim() values
    /// (path-major, then stage, then dimension).
    Simulation clairvoyant_paths(const double* paths, int num_paths, int num_threads = 0,
                                 const std::atomic<bool>* stop = nullptr) const;
    /// The expected-value problem: the horizon LP over all stages along the expected path (one
    /// series). Throws when no expectations are available.
    Simulation expected_value() const;
    /// The expected path (num_stages() * dim() values): E[x_0] and the expectations from it.
    std::vector<double> expected_path() const;

    /// Lookahead decision at stage t: the horizon LP of the stages t .. T-1 with the stage-t data
    /// at `state`, the future along the expected path (re-conditioned on `state` with
    /// update_expectations) and incoming resources x_in (ignored at t = 0). Shadow prices are the
    /// undiscounted linking duals of stage t + 1 (user sense); objective is the horizon LP's value
    /// (user sense, discounted to stage t).
    Solution lookahead_solve(int stage, const double* state, const double* x_in) const;
    /// Rolls the lookahead policy forward along num_paths sampled paths: from `sample_from` when
    /// given (another process with the same dimension), else from the optimizer's process or
    /// lattice. num_stages <= 0 means all stages (the horizon always ends at the last stage of
    /// the model).
    Simulation lookahead_simulate(int num_paths, int num_stages, std::uint64_t seed, int num_threads = 0,
                                  std::shared_ptr<const MarkovProcess> sample_from = nullptr,
                                  const std::atomic<bool>* stop = nullptr) const;
    /// Rolls the lookahead policy forward along given paths (num_paths * num_stages * dim()
    /// values, path-major); num_stages <= 0 means all stages of the model.
    Simulation lookahead_paths(const double* paths, int num_paths, int num_stages, int num_threads = 0,
                               const std::atomic<bool>* stop = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fsddp
