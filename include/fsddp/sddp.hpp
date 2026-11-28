// SDDP on a scenario lattice (Markov-chain SDDP): value functions as cut pools, cut selection,
// risk measures, the training iteration (Sddp), and the trained policy (Policy) with simulation.
//
// Architecture: Sddp combines a Model (compiled into per-stage LP templates, stagelp.hpp), a
// Lattice (one value function per node) and optionally the original MarkovProcess (forward passes
// and simulation on the process instead of the lattice). Each node (t, i) owns a CutPool (the
// nodes of a stage with one shared transition row share one, see share_cuts), the
// piecewise-linear lower approximation V_{t,i}(x) = max_k (c_k + g_k . x) of its expected future
// cost as a function of the final resources x of stage t (minimization form; maximization models
// are negated at the boundary). One training iteration is:
//   1. forward pass: sample a lattice path (or a process path), solve the stage LPs along it with
//      the current value functions and record the trial points x_out[t] (ForwardPassType: or
//      every lattice node with an incoming state of a drawn predecessor);
//   2. backward pass, stage by stage from T-1 down to 1, all nodes of a stage in parallel: merge
//      the children's latest cuts at the trial point into the node's pool, then solve the node's
//      LP at the incoming trial state to obtain the node's own latest cut (value and fixing duals);
//   3. root step: merge the stage-1 cuts into the root pools.
// With experience replay (SddpOptions::replay_interval), the backward pass of every
// replay_interval-th iteration also refreshes the value functions at a batch of stored trial
// points of earlier iterations per stage.
// After every iteration the root LPs are solved; their probability-weighted objective is the lower
// bound (on costs) of the iteration's summary row, on which the stopping rules are evaluated.
// The implementation is in src/sddp/ (sddp.cpp: iteration; cutpool.cpp: pools, cleaning,
// merges; policy.cpp: Policy).
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "fsddp/common.hpp"
#include "fsddp/lattice.hpp"
#include "fsddp/model.hpp"
#include "fsddp/process.hpp"
#include "fsddp/stagelp.hpp"

namespace fsddp {

/// One supporting hyperplane in minimization form: V(x) >= intercept + slope . x, taken at anchor.
/// Used for the latest cut of a node and for merged cuts before they enter a pool (pools store
/// cuts as structure of arrays).
struct Cut {
    std::vector<double> anchor;
    std::vector<double> slope;
    double intercept = 0.0;
    double value = 0.0;       // intercept + slope . anchor
    double at(const double* x) const;
};

/// Cut selection of a pool.
/// Off: every accepted cut stays active.
/// Dominance: adding a cut deletes every active cut whose value at its own
/// anchor is not above the new cut's value there, and every active cut with the same anchor.
/// Level1: a cut is active while it attains the pool's maximum at one of the stored trial points
/// at least; other cuts are archived and re-activated when they become the best at a new trial point.
/// Activity: a cut whose LP row was not binding in any training solve of the node during the last
/// activity_window iterations is archived; an archived cut is re-activated when it is the best cut
/// at a new trial point.
enum class CutSelection { Off, Dominance, Level1, Activity };
/// Lower-case name of a rule ("level1", ...), the option value of the Python layer.
const char* to_string(CutSelection s);

/// Append-only table of trial points of one stage (dim values per point; id = insertion index).
/// All pools of a stage share the table and refer to their cut anchors and stored points by id.
/// With dim 0 (a stage without resources) only the count is kept.
class PointTable {
public:
    explicit PointTable(int dim = 0) : dim_(dim) {}
    int dim() const { return dim_; }
    int size() const { return dim_ > 0 ? static_cast<int>(x_.size() / dim_) : count_; }
    /// Appends a point and returns its id.
    int add(const double* x);
    /// Coordinates of point id (valid until the next add).
    const double* point(int id) const { return x_.data() + static_cast<std::size_t>(id) * dim_; }
    /// Removes all points (pools over the table must be cleared as well).
    void clear();

private:
    int dim_;
    int count_ = 0;   // number of points when dim is 0
    std::vector<double> x_;
};

/// Status of a cut id in a CutPool: Free (storage unused, reusable), Active (in the LP, holds a
/// slot), Archived (kept outside the LP, can be re-activated).
enum class CutStatus : std::uint8_t { Free, Active, Archived };

/// Cuts of one node, stored as structure of arrays and addressed by id. The storage of a freed cut
/// is reused by a later add (free list), so ids are not unique over time; every added cut gets a
/// serial number that is unique within the pool for its lifetime (also across clear()), and stage
/// LPs tag their cut slots with it. Active cuts hold an LP slot; archived cuts hold none.
///
/// With Level1 the pool keeps the trial points registered with it (ids into the stage's
/// PointTable), the best cut at each point (maximum value, ties to the lower serial) and per cut
/// the number of points at which it is the best. Invariant: at every stored point the maximum over
/// the active cuts equals the maximum over all cuts held by the pool (active and archived).
/// With Activity the pool keeps the registered points (without the best cut at each) and per cut
/// the last iteration in which its LP row was binding; Off and Dominance keep no points.
///
/// Slots: every active cut holds an LP slot index; freed slots are reused lowest first, so the
/// slots in use stay compact and the stage LP needs about as many cut rows as the pool has active
/// cuts. version() changes whenever the active set or the slot assignment changes, which lets a
/// stage LP skip rewriting cuts it already holds (detail::load_cuts).
///
/// Thread safety: a pool is modified by one thread at a time (the backward pass handles each
/// node on one thread); concurrent solves of the same node may only call mark_binding.
class CutPool {
public:
    /// A pool over the given point table (a private table when null). max_archived < 0: unlimited.
    explicit CutPool(int dim = 0, CutSelection selection = CutSelection::Level1, int max_archived = -1,
                     std::shared_ptr<PointTable> points = nullptr);
    int dim() const { return dim_; }
    CutSelection selection() const { return selection_; }
    int max_archived() const { return max_archived_; }
    const PointTable& points() const { return *table_; }
    PointTable& points() { return *table_; }

    /// Number of ids in use (active, archived or free).
    int size() const { return static_cast<int>(intercept_.size()); }
    int num_active() const { return num_active_; }
    int num_archived() const { return num_archived_; }
    bool empty() const { return num_active_ == 0; }
    /// Incremented whenever the set of active cuts or their slots change.
    std::uint64_t version() const { return version_; }

    double value_at(const double* x) const;         // max over active cuts, -inf when empty
    int tightest(const double* x) const;            // id of an active cut attaining value_at (lowest slot on ties), -1 if empty
    /// True when the pool is empty or cut.value > value_at(cut.anchor) + rel * (|cut.intercept| +
    /// sum_j |cut.slope_j cut.anchor_j|).
    bool improves(const Cut& cut, double rel) const;

    /// Level1 and Activity: makes point `point` (an id of the point table) a stored point of the
    /// pool unless it (or a point with the same coordinates within 1e-12 relative) already is one;
    /// the best cut there (over active and archived cuts) is re-activated if it was archived.
    /// Returns the index k of the stored point (point_id(k) is `point` or the earlier point with
    /// the same coordinates). Off and Dominance: does nothing and returns -1.
    int register_point(int point);
    /// Adds the cut (theta >= intercept + slope . x) anchored at point `point` and returns its id.
    /// Level1: registers the point first; the new cut becomes the best at every stored point where it
    /// exceeds the best value by more than 1e-12 relative, cuts that are then best nowhere are
    /// archived (also the new cut itself), and the oldest archived cuts are freed beyond
    /// max_archived. Dominance: first frees every active cut c (except kept ones) with the same
    /// anchor (within 1e-12 relative) or with at(new, anchor(c)) >= value(c); the new cut is active.
    /// Activity: registers the point first; the new cut is active and counts as binding in the
    /// current iteration (clock()). Off: the cut is active and nothing is archived or freed. With
    /// keep_active the cut stays active for its lifetime (imported cuts); remove() and clear()
    /// still free it.
    int add(const double* slope, double intercept, int point, bool keep_active = false);
    /// Appends cut.anchor to the point table and adds the cut there.
    int add(const Cut& cut);
    /// Frees a cut permanently (Level1: the best cut of the points it was best at is recomputed).
    void remove(int id);
    /// Removes all cuts and stored points and releases the storage; serials keep counting.
    void clear();
    /// Rebuilds the pool from a saved state (value-function import with trial points). Clears the
    /// pool, adds the cuts (slopes: num_cuts * dim, intercepts, anchor point ids) in the given order
    /// (oldest first), all active, and, with Level1, makes `points` (point ids in registration
    /// order, distinct coordinates) its stored points. The best cut at each stored point is the one
    /// a chronological replay through register_point and add would give for these cuts alone: point
    /// p is registered before the first cut anchored at p or later. Cuts are not cleaned. A cut that
    /// is the best at no stored point (possible after near ties within 1e-12 relative) stays active
    /// without the keep flag until it is demoted by a later add. Returns the number of such cuts.
    /// Activity: `points` become the stored points, every cut counts as binding at clock(),
    /// returns 0. Off and Dominance: the points are ignored, returns 0.
    ///
    /// `flags` (optional, one per cut) carries the saved status of each cut: kRestoreKept restores
    /// the keep flag (the cut stays active for its lifetime; it is not counted in the return value),
    /// kRestoreArchived restores an archived cut (Level1, Activity: archived in the given order and
    /// left out of the best-cut computation, then the archive cap is enforced; Off, Dominance: the
    /// cut is skipped). Without flags every cut is active and not kept.
    ///
    /// `best` (optional, Level1 only, one per stored point): index (into the given cuts) of the best
    /// cut at each stored point as saved, -1 for none; it must be an active cut. The assignment is
    /// then taken as given (cost O(points * dim)) instead of the replay above (O(points * cuts *
    /// dim)), which restores the saved pool's bookkeeping exactly.
    ///
    /// `slots` (optional, one per cut) with `slot_count`: the LP slot of each active cut as saved
    /// (entries of archived and skipped cuts are ignored), distinct and below slot_count; the pool
    /// then hands out exactly these slots, and the unused slots below slot_count are free, so that
    /// the stage LPs hold the cuts in the saved row order (the simplex then returns the same
    /// solutions as before the save). Without `slots` the active cuts take the slots 0, 1, ... in
    /// the given order.
    static constexpr std::uint8_t kRestoreArchived = 1;
    static constexpr std::uint8_t kRestoreKept = 2;
    int restore(const int* points, int num_points, const double* slopes, const double* intercepts,
                const int* anchors, int num_cuts, const std::uint8_t* flags = nullptr, const int* best = nullptr,
                const int* slots = nullptr, int slot_count = 0);

    /// Activity: records that the LP row of active cut `id` was binding in iteration `iteration`.
    /// Safe to call concurrently for the same pool (also for the same cut) while nothing else
    /// modifies the pool.
    void mark_binding(int id, std::uint32_t iteration);
    /// Activity: sets the clock to `iteration` and archives every active cut (except kept ones)
    /// that has not been binding in iterations iteration - window + 1 .. iteration (i.e.
    /// iteration - last_binding >= window), then frees the oldest archived cuts beyond
    /// max_archived. Cost O(active cuts). Returns the number of archived cuts. Other rules: does
    /// nothing.
    int retire_idle(std::uint32_t iteration, int window);
    /// Iteration number given to new and re-activated cuts as their last binding iteration
    /// (Activity).
    std::uint32_t clock() const { return clock_; }
    /// Last iteration in which the cut was binding (Activity; 0 for other rules).
    std::uint32_t last_binding(int id) const;

    CutStatus status(int id) const { return static_cast<CutStatus>(status_[id]); }
    bool active(int id) const { return status_[id] == static_cast<std::uint8_t>(CutStatus::Active); }
    bool archived(int id) const { return status_[id] == static_cast<std::uint8_t>(CutStatus::Archived); }
    const double* slope(int id) const { return slope_.data() + static_cast<std::size_t>(id) * dim_; }
    double intercept(int id) const { return intercept_[id]; }
    int anchor_point(int id) const { return anchor_[id]; }
    const double* anchor(int id) const { return table_->point(anchor_[id]); }
    double at(int id, const double* x) const;        // intercept + slope . x
    double value(int id) const { return at(id, anchor(id)); }   // value at the anchor
    /// Copy of a cut (anchor coordinates from the point table).
    Cut cut(int id) const;
    int slot(int id) const { return slot_[id]; }
    /// Id of the active cut in slot s, -1 when the slot is unused (s < slot_count()).
    int slot_owner(int s) const { return slot_owner_[s]; }
    /// Number of slots handed out so far: every active cut's slot is below it. One add (with the
    /// register_point before it) uses at most two more.
    int slot_count() const { return static_cast<int>(slot_owner_.size()); }
    /// Serial number of the cut currently stored under id (> 0; 0 for an id that never held a cut).
    std::uint64_t serial(int id) const { return serial_[id]; }
    /// Number of stored points at which the cut is the best (Level1).
    int num_best(int id) const { return nbest_[id]; }
    /// True for a cut added with keep_active.
    bool kept(int id) const { return keep_[id] != 0; }
    double shift() const;                            // max intercept over active cuts, 0 when empty

    /// Stored points (Level1, Activity): point ids; with Level1 also the best cut at each (-1 while
    /// the pool has no cut, and always -1 for other rules) and its value (-inf for other rules).
    int num_points() const { return static_cast<int>(pts_.size()); }
    int point_id(int k) const { return pts_[k]; }
    int best_cut(int k) const { return k < static_cast<int>(pt_best_.size()) ? pt_best_[k] : -1; }
    double best_value(int k) const { return k < static_cast<int>(pt_val_.size()) ? pt_val_[k] : -kInf; }

    /// Merged values (Level1; used by the replay selections Best and Worst of Sddp): with
    /// keep_merged_values(true) the pool keeps, per stored point, the value there of the merged
    /// cut most recently offered to it at that point (set_merged_value, whether or not the cut was
    /// accepted); NaN where none was recorded. clear() and restore() reset the values to NaN.
    void keep_merged_values(bool on);
    bool keeps_merged_values() const { return keep_merged_; }
    /// Records value v at stored point k (ignored unless merged values are kept).
    void set_merged_value(int k, double v);
    /// Value recorded at stored point k, NaN when none (or when merged values are not kept).
    double merged_value(int k) const {
        return k < static_cast<int>(merged_.size()) ? merged_[k] : kNaN;
    }

private:
    // Free-list management and status transitions (cutpool.cpp).
    int new_id();
    void activate(int id);
    void archive(int id);
    void free_cut(int id);
    void enforce_archive_cap();
    int find_point(int point) const;
    int best_held_cut(const double* x, double* value) const;
    void add_level1(int id, bool keep_active);
    void add_dominance(int id, int point);
    void replay_best(const std::vector<int>& active_ids, const std::vector<int>& active_index, const int* anchors);
    void place_slots(const std::vector<int>& active_ids, const std::vector<int>& active_index, const int* slots,
                     int slot_count);

    // Last binding iteration of a cut. Copyable so that the vector can grow; stores and loads are
    // relaxed atomics because concurrent solves with one pool (replay tasks, the nodes of a shared
    // pool) all write the same iteration number.
    struct Stamp {
        std::atomic<std::uint32_t> v{0};
        Stamp() = default;
        Stamp(const Stamp& o) : v(o.v.load(std::memory_order_relaxed)) {}
        Stamp& operator=(const Stamp& o) {
            v.store(o.v.load(std::memory_order_relaxed), std::memory_order_relaxed);
            return *this;
        }
    };

    int dim_;
    CutSelection selection_;
    int max_archived_;
    std::shared_ptr<PointTable> table_;
    // Cuts (structure of arrays, indexed by id).
    std::vector<double> slope_;                      // size() * dim
    std::vector<double> intercept_;
    std::vector<int> anchor_;                        // point id
    std::vector<std::uint8_t> status_;               // CutStatus
    std::vector<std::uint64_t> serial_;
    std::vector<int> slot_;                          // -1 unless active
    std::vector<int> nbest_;
    std::vector<std::uint8_t> keep_;                 // 1: never archived (keep_active)
    std::vector<std::uint32_t> archived_at_;         // archive sequence number (with an archive cap only)
    std::vector<Stamp> stamp_;                       // last binding iteration (Activity only)
    std::vector<int> free_ids_;                      // ids of freed cuts, reused last-in first-out
    std::vector<int> free_slots_;                    // min-heap
    std::vector<int> slot_owner_;                    // slot -> active cut id or -1
    // Stored points (Level1, Activity) and the best cut at each with its value (Level1 only).
    std::vector<int> pts_, pt_best_;
    std::vector<double> pt_val_;
    // Merged value per stored point (Level1 with keep_merged_values only).
    bool keep_merged_ = false;
    std::vector<double> merged_;
    // Archive order (with an archive cap): (id, archive sequence number); stale entries are skipped.
    std::vector<std::pair<int, std::uint32_t>> archive_fifo_;
    std::size_t archive_head_ = 0;
    std::uint32_t archive_seq_ = 0;
    int num_active_ = 0;
    int num_archived_ = 0;
    std::uint64_t next_serial_ = 1;
    std::uint64_t version_ = 0;
    std::uint32_t clock_ = 0;                        // current iteration (Activity)
};

/// Cut cleaning: sets slope j to zero when |g_j| max(|lb_j|, |ub_j|) <=
/// impact_tol * max(1, |value|) or |g_j| <= coef_tol * max(1, max_k |g_k|), provided the bound that
/// the dropped term's worst case needs is finite (lb_j for g_j > 0, ub_j for g_j < 0); the
/// intercept is lowered by that worst case, min(g_j lb_j, g_j ub_j), so that the cleaned cut lies
/// below the original on the box [lb, ub]. Recomputes cut.value at cut.anchor. Returns the number
/// of dropped coefficients.
int clean_cut(Cut& cut, const double* lb, const double* ub, double impact_tol, double coef_tol);

enum class RiskType { Expectation, NestedCVaR, WorstCase };

/// Risk measure applied when the children's cuts are merged into a node's cut.
///
/// Expectation weights child j with its transition probability p_j. NestedCVaR(alpha, lambda) uses
/// the weights of (1 - lambda) E + lambda CVaR_alpha, computed from the children's costs at the
/// anchor (worst child first). WorstCase puts weight 1 on the costliest child.
struct RiskMeasure {
    RiskType type = RiskType::Expectation;
    double alpha = 0.1;
    double lambda = 0.0;
    /// Weighted merge of child cuts evaluated at anchor h: returns the
    /// cut anchored at h with value sum_j w_j (c_j + g_j . h) and slope sum_j w_j g_j.
    Cut merge(const double* probs, const std::vector<const Cut*>& children, const double* h, int dim) const;
};

/// SinglePath: one sampled path per iteration, whose trial points serve every node of a stage.
/// AllNodes: no path sampling; every node of the lattice is solved once per iteration, stage by
/// stage (the nodes of a stage in parallel). A root starts from the initial resources; node (t, i),
/// t >= 1, takes as incoming resources the final resources of one predecessor drawn with the
/// posterior probabilities P(m | i) (Sddp::all_nodes_predecessor). Every node thus has a trial
/// pair of its own: it merges its children's latest cuts (computed at the children's own incoming
/// states, so tight only for the children that drew it) at its x_out and solves at its x_in. The
/// forward objective of the iteration is sum_t gamma^t sum_i p(t, i) r(t, i), with r(t, i) the
/// node's stage objective. Lattice only (not with forward_on_process).
enum class ForwardPassType { SinglePath, AllNodes };
/// Lower-case name of a forward-pass type ("single_path", "all_nodes"), the option value of the
/// Python layer.
const char* to_string(ForwardPassType f);

/// Experience replay: which stored trial points of a stage form its replay batch. The
/// candidates are the distinct points of the stage's point table (a point
/// bitwise equal to an earlier one is left out) except those equal to a trial point of the
/// current iteration; K is SddpOptions::replay_batch_size (0: all candidates).
/// Cyclic: K candidates round robin in insertion order, continuing where the previous replay of
/// the stage stopped. Random: K candidates uniformly without replacement (own random stream per
/// iteration and stage). Recent: the K most recently stored candidates.
/// Best / Worst (Level1 only): the K candidates with the smallest / largest
/// delta_b = sum_i p(t, i) (V_{t,i}(x_b) - y_{t,i,b}), where p(t, i) is the node probability,
/// V_{t,i}(x_b) the value of pool (t, i) at stored point b and y_{t,i,b} the value at x_b of the
/// merged cut most recently offered to that pool at b (nodes without one do not contribute; a
/// point no node has one for counts as delta = +inf); ties by point id.
enum class ReplaySelection { Cyclic, Random, Recent, Best, Worst };
/// Lower-case name of a selection ("cyclic", ...), the option value of the Python layer.
const char* to_string(ReplaySelection s);

/// Control variate of the convergence check (SddpOptions::control_variate): which tangents
/// every node (t, i), t >= 1, stores as the surrogate of its stage value.
/// Last: the tangents of the last control_variate_size trial solves of the node (a ring buffer).
/// All: every tangent. Level1: the Level 1 dominance rule of the cut pools in minimization form:
/// the node keeps the incoming states of its own trial solves (with SinglePath the trial states of
/// its stage) and, at each, the highest tangent (a new tangent takes over a point where it is
/// higher by more than 1e-12 relative); a tangent that is the highest at no stored point is
/// removed for good. Level1 keeps a subset of the tangents of All, so it is never above All; at the
/// stored points the two are equal while no cuts are removed (CutSelection::Off), and under cut
/// selection Level1 can be lower there too.
enum class ControlVariateCuts { Last, All, Level1 };
/// Lower-case name ("last", "all", "level1"), the option value of the Python layer.
const char* to_string(ControlVariateCuts c);

/// Result of the stopping rules after an iteration (the status of its summary row); Unfinished
/// means "continue". Failures are reported by exceptions, not by a status.
enum class StopStatus { Unfinished, TimeLimit, IterationLimit, Interrupted, BoundsConverged };
/// Upper-case name of a status ("BOUNDS_CONVERGED", ...).
const char* to_string(StopStatus s);

/// What triggered the test of the convergence check on the test paths after an iteration: none
/// ran, a passed screen, or the schedule of SddpOptions::bound_test_schedule (a passed screen counts
/// as the trigger when both apply).
enum class TestTrigger { None, Screen, Schedule };
/// Upper-case name of a trigger ("NONE", "SCREEN", "SCHEDULE").
const char* to_string(TestTrigger t);

/// Options of the SDDP iteration.
struct SddpOptions {
    double discount = 1.0;
    int num_threads = 0;                 // 0 = hardware concurrency
    ForwardPassType forward_pass = ForwardPassType::SinglePath;
    bool forward_on_process = false;     // requires an attached process; not with AllNodes
    RiskMeasure risk;
    // Defaults: the fastest configuration on the Brazilian benchmark.
    CutSelection cut_selection = CutSelection::Level1;
    int max_archived_cuts = 0;           // per node (Level1, Activity); -1 = unlimited, 0 = archived cuts are freed
    int activity_window = 50;            // Activity: iterations without a binding solve before archiving
    double cut_rejection_threshold = 1e-9;   // a merged cut must exceed the value function at its anchor by this
                                             // fraction of |intercept| + sum_j |slope_j anchor_j| (CutPool::improves)
    double cut_impact_tolerance = 1e-9;  // cut cleaning: relative to max(1, |value at the anchor|)
    double cut_coef_tolerance = 1e-9;    // cut cleaning: relative to max(1, max_k |slope_k|)
    // Experience replay: the backward pass of every iteration whose
    // 1-based number is a multiple of replay_interval also refreshes the cuts at a batch of stored
    // trial points per stage. Best and Worst need cut_selection Level1.
    int replay_interval = 0;             // 0 = off
    int replay_batch_size = 20;          // points per stage and replay; 0 = all candidates
    ReplaySelection replay_selection = ReplaySelection::Cyclic;
    // Stopping rules, checked after every iteration (Impl::stopping_status in sddp.cpp; the
    // specification is the section "Stopping rules" of docs/source/user_guide/optimizer.rst).
    int log_interval = 5;                // the log shows every log_interval-th summary row (and the
                                         // rows of tests on the test paths and the final row)
    int min_iterations = 5;
    int max_iterations = 1 << 30;
    double time_limit = kInf;            // seconds
    int window_size = 20;                // iterations in the window of forward objectives that the
                                         // convergence check screens, and the waiting period after a
                                         // test (tests on the test paths at least this far apart)
    bool bound_test = true;              // false: no convergence check (no policy evaluations during training)
    // The convergence check (Impl::convergence_check in sddp.cpp): test j of a run (j = 1, 2, ...)
    // passes when the one-sided normal confidence bound m - q_j s / sqrt(n) of the policy value
    // reaches the target bound - gap_tolerance |bound| (for costs: m + q_j s / sqrt(n) at most
    // bound + gap_tolerance |bound|), q_j the quantile of the standard normal distribution at the
    // level gamma_j of the test: 1 - (1 - confidence_level) / (j (j + 1)) with bound_test_spending,
    // confidence_level without.
    double gap_tolerance = 0.05;         // relative tolerance epsilon of the convergence check (>= 0)
    double confidence_level = 0.95;      // level gamma in [0.5, 1] of the screen, and of the check of a
                                         // run (with bound_test_spending) or of each test (without)
    // Level of the one-sided bound with which a test fails at once, before its sample is precise
    // enough: when m + q_f s / sqrt(n) lies below the target, q_f its quantile (in [0.5, 1]). Every
    // test simulates the same test paths, so an early failure that their first paths cause by
    // chance would repeat in every later test and the run could never stop. The default makes
    // such a failure rare.
    double bound_test_fail_level = 0.999;
    int bound_test_initial_sample_size = 1000;   // test paths of the first batch of a test (then doubling)
    double bound_test_precision = 0.25;  // r: the sample grows until q s / sqrt(n) <= r gap_tolerance |bound| (>= 0)
    int bound_test_max_sample_size = 100000;     // test paths per test at most
    // Scheduled tests in addition to the screen: s_1 = bound_test_schedule, s_(j+1) = 2 s_j; from
    // iteration s_j on a test is due until any test runs; 0 = no schedule.
    int bound_test_schedule = 50;
    // The error probability 1 - confidence_level spent over the tests of a run: test j passes at the
    // level gamma_j = 1 - (1 - confidence_level) / (j (j + 1)). The probabilities
    // 1 - gamma_j sum to 1 - confidence_level, so by the union bound a run stops at a policy whose
    // gap exceeds the tolerance with a probability of at most 1 - confidence_level (in the normal
    // approximation of each test), whatever the dependence between its tests. false: every test at
    // confidence_level. Unset (the default): spending exactly when the check uses the control
    // variate (control_variate on lattice paths). The classic check simulates the same test paths
    // in every test, and their objectives change little between tests, so its tests err together
    // and a run errs about as often as one test. With the control variate the surrogates change
    // between tests, and with them the adjusted objectives of the same paths, so the errors of its
    // tests are largely new at every test.
    std::optional<bool> bound_test_spending;
    // Relative spacing g of the tests (finite, >= 0): after a test at iteration l the next one runs at
    // the earliest at iteration (1 + g) l, in addition to the waiting period of window_size
    // iterations, so that the number of tests grows with the logarithm of the iterations; 0: none.
    double bound_test_spacing = 0.1;
    // Convergence check with the control variate: false is the classic
    // check (Shapiro 2011) on the raw objectives; true screens and tests the adjusted objectives,
    // the objective minus the centered controls of per-node tangent surrogates of the stage values
    // (lattice paths only: forward_on_process keeps the raw objectives, AllNodes a raw screen).
    // The Python wrapper's default turns it on when a convergence check can run (bound_test, risk
    // neutral, iterations not fixed, lattice paths) and off otherwise, so that runs without a check
    // do not keep the tangent store.
    bool control_variate = false;
    ControlVariateCuts control_variate_cuts = ControlVariateCuts::Last;
    int control_variate_size = 20;       // tangents per node of ControlVariateCuts::Last (>= 1)
    std::uint64_t seed = 0;              // 0 = random device
    bool per_node_basis = true;          // start every solve from the node's saved basis (thread-count independent results)
    // One cut pool for all nodes of a stage whose transition rows are equal (Csr::shared, stagewise
    // independent processes): their expected cost-to-go functions are the same function.
    bool share_cuts = true;
    std::string error_dir;               // where a failing stage LP is written as MPS; empty = system temporary directory
    StageLpOptions lp;
};

/// One row of the training summary, written after every iteration. Values are in the user's
/// sense (rewards for maximization, costs for minimization).
struct SummaryRow {
    int iteration = 0;           // iterations so far
    double optimistic_bound = kNaN;  // root bound (lower bound on costs, upper bound on rewards)
    double policy_value = kNaN;  // mean of the window, the forward objectives of the last window_size
                                 // iterations (all so far while fewer), also at a test; with the control
                                 // variate, of the adjusted objectives where they apply
    double std_error = kNaN;     // its standard error (NaN for n < 2)
    int sample_size = 0;         // n, the size of the window
    double variance_ratio = kNaN;   // sample variance of the adjusted objectives of the window over that
                                    // of the raw ones; NaN when the window holds raw objectives, for
                                    // n < 2 and when the raw ones have no spread (a standard deviation of
                                    // at most 1e-9 times the largest magnitude of the bound and the values)
    double seconds = 0.0;        // cumulative training time
    long num_cuts = 0;           // active cuts
    long num_archived = 0;       // archived cuts (Level1, Activity)
    long num_solves = 0;         // LP solves so far
    long num_replay_solves = 0;  // of which experience-replay solves
    double primal_delta = kNaN;  // change of the root decisions since the previous row (diagnostic)
    double dual_delta = kNaN;    // change of the root shadow prices since the previous row (diagnostic)
    TestTrigger fresh_test = TestTrigger::None;  // the test on the test paths after this iteration and its trigger
    // The sample of that test (fresh_test not None): the mean, standard error, size and variance ratio
    // of the objectives of its test paths, defined as those of the window. NaN and 0 when no test ran.
    // The test's complete record is in Sddp::convergence_tests().
    double test_value = kNaN;
    double test_std_error = kNaN;
    int test_sample_size = 0;
    double test_variance_ratio = kNaN;
    StopStatus status = StopStatus::Unfinished;
};

/// One test of the convergence check (Sddp::convergence_tests): after iteration `iteration`, the
/// current policy on the first n test paths of the run. Values in the user's sense (rewards for
/// maximization, costs for minimization), with the control variate the adjusted objectives.
struct ConvergenceTest {
    int iteration = 0;
    TestTrigger trigger = TestTrigger::None;
    int number = 0;                  // j, the test's number in its check (1 for the first test)
    double optimistic_bound = kNaN;  // z, the bound after the iteration
    int sample_size = 0;             // n
    double mean = kNaN;              // m_n
    double std_dev = kNaN;           // s_n (NaN for n = 1)
    double level = kNaN;             // gamma_j, the level of the test (SddpOptions::bound_test_spending)
    double half_width = kNaN;        // h_n = q_j s_n / sqrt(n), q_j the gamma_j-quantile of the standard
                                     // normal distribution (0 for n = 1 and for a sample without spread)
    // The gap the test certifies: (z - (m_n - h_n)) / |z| for maximization, ((m_n + h_n) - z) / |z|
    // for minimization; NaN for z = 0. The test passes exactly when it is at most gap_tolerance.
    double certified_gap = kNaN;
    double variance_ratio = kNaN;    // with the control variate: the sample's adjusted over raw variance
    bool passed = false;
};

/// A stopping rule evaluated alongside a training run without a convergence check of its own
/// (Sddp::evaluate_stopping_rule, for experiments: several rules on one training run). The training
/// does not depend on the checks (per_node_basis, the default), so a rule ends at the iteration
/// where a run with bound_test, this gap_tolerance, this control_variate and the rule's window_size,
/// spending and spacing would end. Unset, these three are the run's window_size,
/// bound_test_spending and bound_test_spacing, and with bound_test_spending unset too the rule
/// spends exactly when it uses the control variate (as a run with this control_variate would); the
/// other options of the check are always the run's.
/// last_test, next_scheduled and num_tests are the rule's state between calls, as in such a run:
/// start with next_scheduled = bound_test_schedule of that run and the other two at 0.
struct StoppingRule {
    double gap_tolerance = 0.05;
    bool control_variate = false;
    std::optional<int> window_size;
    std::optional<bool> spending;
    std::optional<double> spacing;
    int last_test = 0;
    std::int64_t next_scheduled = 0;
    int num_tests = 0;
};

/// Result of one call of Sddp::evaluate_stopping_rule: what the summary row of the iteration would
/// show in such a run (status, fresh_test and the statistics of the rule's window, also when a test
/// ran), the test that ran (`test`, whose trigger is None when none ran, with the statistics of its
/// sample), and what the check itself cost: its LP solves and seconds.
struct StoppingRuleResult {
    StopStatus status = StopStatus::Unfinished;
    TestTrigger fresh_test = TestTrigger::None;
    double policy_value = kNaN;
    double std_error = kNaN;
    int sample_size = 0;
    double variance_ratio = kNaN;
    ConvergenceTest test;
    long solves = 0;
    double seconds = 0.0;
};

/// Solution of one stage LP at a given state (Policy::solve).
struct Solution {
    int stage = 0;
    std::vector<double> state;           // realized state values (dim)
    std::vector<int> decision_ids;       // model var ids (stored variables of the stage)
    std::vector<double> decisions;
    std::vector<int> dual_ids;           // model row ids with report
    std::vector<double> duals;           // user sense
    std::vector<int> shadow_ids;         // final resource var ids
    std::vector<double> shadow_prices;   // user sense; slope of the value function's tightest cut at x_out (NaN without cuts)
    std::vector<double> x_out;           // final resource values
    double stage_objective = kNaN;       // immediate objective of the stage, user sense
    double objective = kNaN;             // stage objective incl. discounted future value, user sense
};

/// Result of a policy simulation over N paths and T stages. Every series is an N x T array
/// (path-major: entry p * T + t), NaN where a quantity does not exist at a stage.
///
/// All series live in one contiguous block `data`, series after series: the stage objectives, then the
/// decisions, duals, shadow prices and states in the order of their name lists. The Python layer
/// hands this block to numpy (and pandas) without copying it.
struct Simulation {
    int N = 0, T = 0;
    std::vector<std::string> decision_names;   // stored variables, first-appearance order over stages
    std::vector<std::string> dual_names;       // rows with report
    std::vector<std::string> shadow_names;     // final resources
    std::vector<std::string> state_names;      // lattice state variables
    std::vector<double> data;                  // num_series() * cells() values

    std::size_t cells() const { return static_cast<std::size_t>(N) * T; }
    int num_series() const {
        return static_cast<int>(1 + decision_names.size() + dual_names.size() + shadow_names.size() + state_names.size());
    }
    /// First value of series s (0 = stage objectives; see the class comment for the order).
    double* series(int s) { return data.data() + static_cast<std::size_t>(s) * cells(); }
    const double* series(int s) const { return data.data() + static_cast<std::size_t>(s) * cells(); }
    double* stage_objective() { return series(0); }
    const double* stage_objective() const { return series(0); }
    const double* decision(int k) const { return series(1 + k); }
    const double* dual(int k) const { return series(1 + static_cast<int>(decision_names.size()) + k); }
    const double* shadow_price(int k) const {
        return series(1 + static_cast<int>(decision_names.size() + dual_names.size()) + k);
    }
    const double* state(int k) const {
        return series(1 + static_cast<int>(decision_names.size() + dual_names.size() + shadow_names.size()) + k);
    }
    std::vector<double> total_objective() const;   // per path, undiscounted sum over stages
};

/// Result of Sddp::evaluate_control_variate (a diagnostic of the control variate).
/// N lattice paths, T stages; per-stage arrays are path-major (entry p * T + t). All values are
/// discounted and in the user's sense (rewards for maximization, costs for minimization).
struct ControlVariateSample {
    int N = 0, T = 0;
    double bound = kNaN;                 // v = sum_r q_r V_0^r, the optimistic bound
    std::vector<double> objective;       // N: Y, the discounted objective of the path
    std::vector<double> root_value;      // N: V_0 of the path's root
    /// N * T: the centered controls C_t of the stored tangents (stage 0: the root control
    /// V_0 - bound); the adjusted objective is objective - sum_t control.
    std::vector<double> control;
    /// With exact: N * T transition noise gamma^t (V_t(x) - expected V_t(x)) and local gaps
    /// gamma^t (expected V_t(x) - value function of the previous node at x), x the incoming state
    /// (stage 0: V_0 - bound and 0); objective = bound + sum_t (transition + gap). Empty otherwise.
    std::vector<double> transition, gap;
};

class Sddp;

/// Thrown by Policy::simulate and Policy::simulate_paths when their stop flag was set before every
/// path was evaluated (the Python layer turns it into KeyboardInterrupt).
struct SimulationInterrupted : std::runtime_error {
    SimulationInterrupted() : std::runtime_error("simulation interrupted") {}
};

/// The policy defined by the trained value functions of an Sddp (which must outlive the Policy).
///
/// A decision at stage t and state s solves the stage-t LP with the coefficients evaluated at s
/// and the value function of the nearest node of s. The Policy owns no LPs between calls; each
/// call creates its own, so a Policy may be used concurrently with other Policies, but not while
/// the Sddp trains.
class Policy {
public:
    Policy(const Sddp& sddp, std::shared_ptr<const MarkovProcess> process);   // process may be null (lattice)
    /// Solves stage `stage` at the given state (lattice dimension values) with incoming resources
    /// x_in (ignored at stage 0).
    Solution solve(int stage, const double* state, const double* x_in) const;
    /// Samples num_paths paths (from the process when one was given, else from the lattice) with
    /// streams derived from seed (0 = random) and rolls the policy forward along them;
    /// num_stages <= 0 means all stages. `stop` (optional, may be set from any thread) is checked
    /// between paths: once it is set, no further path is started, the running ones finish and
    /// SimulationInterrupted is thrown (unless every path was already done).
    Simulation simulate(int num_paths, int num_stages, int num_threads, std::uint64_t seed,
                        const std::atomic<bool>* stop = nullptr) const;
    /// Evaluates the policy along given paths (e.g. historical records): paths holds
    /// num_paths * num_stages * dim values (path-major, then stage, then dimension); num_stages <= 0
    /// means all stages of the model. `stop` as for simulate().
    Simulation simulate_paths(const double* paths, int num_paths, int num_stages, int num_threads,
                              const std::atomic<bool>* stop = nullptr) const;
private:
    const Sddp& sddp_;
    std::shared_ptr<const MarkovProcess> process_;
};

/// The SDDP optimizer: owns the stage templates, the cut pools of all nodes, the per-thread stage
/// LPs and the training state (see the file comment for one iteration).
///
/// Determinism: with a fixed seed and per_node_basis on, the results do not depend on the number of
/// threads (per-node bases, random streams per test path and per AllNodes draw, ties broken by cut
/// serials), and the training does not depend on the convergence checks (their test paths come from
/// streams of their own, the bound solves and the test paths save no bases and the test paths stamp
/// no cuts). The control variate draws nothing and solves no LP, so the training with and without
/// it is the same. Not thread-safe apart from request_stop(); the accessors and import functions
/// must not be called while iterate() runs.
///
/// Test paths: test path i (i = 0, 1, ...) of a run is drawn from the stream
/// make_rng(seed, 3000, i), from the lattice or, with forward_on_process, from the process. It is a
/// function of the seed and i only, so every test simulates the first n paths of one fixed sequence
/// (the samples of later tests extend those of earlier ones), whatever the thread count and the
/// sample sizes of earlier tests. The training never uses these paths. A path is drawn when a test
/// needs it; nothing is stored between tests.
class Sddp {
public:
    /// Compiles the model, evaluates the coefficient image of every lattice node and creates one
    /// empty cut pool per node (one per stage for a stage with a shared transition row when
    /// share_cuts is on). The model must not have more stages than the lattice; a process
    /// (optional) must have the lattice's dimension and state names.
    Sddp(std::shared_ptr<const Model> model, std::shared_ptr<const Lattice> lattice,
         SddpOptions options, std::shared_ptr<const MarkovProcess> process = nullptr);
    ~Sddp();

    /// Runs num_iterations (>= 1, else std::invalid_argument) training iterations (forward pass,
    /// backward pass with root step, with experience replay in every replay_interval-th
    /// iteration). After each one it solves the roots for the bound, evaluates the stopping rules
    /// and appends a summary row with their status; returns the last row. A final status does not
    /// end the call (the iterations run also beyond max_iterations), except Interrupted: a stop
    /// request ends the call after the running iteration (the first one for a request made before
    /// the call), whose row has that status. In a replay iteration the request is honored between
    /// stages: the remaining stages run without replay, so that it ends as an ordinary iteration.
    SummaryRow iterate(int num_iterations);
    /// Runs one iteration at a time (iterate(1)) until a row's status is not Unfinished, and
    /// returns that status. max_iterations is a hard cap on the total number of iterations (a
    /// min_iterations above it counts as max_iterations): when no iteration is left, solve()
    /// returns IterationLimit at once, without an iteration or a summary row.
    StopStatus solve();
    /// Asks a running iterate()/solve() to stop after the current iteration (callable from any
    /// thread).
    void request_stop();
    void reset_stop();

    /// One row per iteration: the window of the last forward objectives at every iteration, and
    /// the sample of a test in the test columns of the row of its iteration.
    const std::vector<SummaryRow>& summary() const;
    /// Discounted objective of every forward pass so far (user sense; the probability-weighted sum
    /// over the nodes of an AllNodes iteration), one entry per iteration.
    const std::vector<double>& forward_objective() const;
    /// With control_variate: the adjusted objective of every forward pass so far (user sense), the
    /// forward objective minus the centered controls of the surrogates the path met (stored before
    /// the path was drawn); the forward objective itself where no control applies
    /// (forward_on_process, AllNodes). Without control_variate: forward_objective().
    const std::vector<double>& adjusted_forward_objective() const;
    /// Runs the convergence check of `rule` after the last iteration, with the rule's own state and
    /// without changing the training (no cuts, bases or cut stamps; the LP solves count in the
    /// summary's num_solves). For a training run with bound_test off, on lattice paths with a
    /// SinglePath forward pass and without a risk measure; a rule with control_variate needs the
    /// run's control_variate. Time limits and iteration limits are the caller's. Call it at most
    /// once per iteration and rule. std::logic_error before the first iteration or for such a run.
    StoppingRuleResult evaluate_stopping_rule(StoppingRule& rule);
    /// The tests of the run's own convergence check so far, in the order they ran (one per
    /// iteration at most; empty without bound_test).
    const std::vector<ConvergenceTest>& convergence_tests() const;
    /// Objectives of the current policy on test paths first, ..., first + count - 1 (first >= 0,
    /// count >= 1), simulated as a test simulates them (no bases saved, no cuts stamped, no trial
    /// points; the solve counter is restored, so the training is unchanged), in the user's sense:
    /// the adjusted objectives with `adjusted` (needs control_variate and lattice paths,
    /// std::invalid_argument otherwise), the objectives themselves without. A diagnostic of the
    /// fixed test paths: entry j is the value that a test with at least first + j + 1 paths would
    /// sample for path first + j after the same iteration.
    std::vector<double> evaluate_test_paths(int first, int count, bool adjusted);
    const SddpOptions& options() const;
    const Model& model() const;
    const Lattice& lattice() const;
    const std::vector<StageTemplate>& templates() const;
    std::shared_ptr<const MarkovProcess> process() const;

    /// Root bound in the user's sense (re-solves the root LPs): the optimistic bound, a lower bound
    /// on costs or an upper bound on rewards. The solves start from the roots' basis snapshots and
    /// change nothing (no bases saved, no cuts stamped), so the call does not change the training.
    double optimistic_bound();
    /// Diagnostic of the control variate: rolls the current
    /// policy along num_paths lattice paths drawn from streams of `seed` (as test paths: no bases
    /// saved, no cuts stamped, no trial points, so the training is unchanged) and returns the
    /// objectives with the controls of the stored tangents of every node: all of them for
    /// tangents = -1, none (zero controls at stages >= 1) for 0, the `tangents` most recent ones for
    /// a positive count (ControlVariateCuts::Last only, std::invalid_argument otherwise). Without
    /// control_variate no tangents are stored. With `exact`, also the transition noise and the
    /// local gaps, which solve every successor of the path's node at the path's state (one LP per
    /// successor).
    ControlVariateSample evaluate_control_variate(int num_paths, std::uint64_t seed, int tangents, bool exact);
    /// Number of tangents node (t, i) stores for the control variate (0 for t = 0 and without
    /// control_variate); std::out_of_range for a bad index.
    int num_tangents(int t, int i) const;
    /// Surrogate of node (t, i), t >= 1, at incoming state x (minimization form): the maximum of
    /// its stored tangents, 0 when it stores none; std::out_of_range for a bad index.
    double tangent_value(int t, int i, const double* x) const;
    /// Cut pool (value function) of node (t, i); throws std::out_of_range for a bad index. All
    /// nodes of a stage with a shared pool (shared_pool(t)) return the same pool.
    CutPool& pool(int t, int i);
    const CutPool& pool(int t, int i) const;
    /// Whether the nodes of stage t share one pool (share_cuts and equal transition rows).
    bool shared_pool(int t) const;
    /// Key of node (t, i)'s pool for the cut tags of the stage LPs (detail::load_cuts): the global
    /// node index, the stage's first node for a shared pool.
    int pool_key(int t, int i) const;
    /// Value function used for an arbitrary state at stage t (nearest node's pool).
    const CutPool& pool_for_state(int t, const double* state) const;
    /// Trial points of stage t (anchors of the stage's cuts).
    const PointTable& points(int t) const;
    /// Adds a cut (minimization form) to pool (t, i): the anchor is appended to the stage's point
    /// table, the cut is cleaned (cut_impact_tolerance, cut_coef_tolerance) and added with the
    /// pool's selection; the imported cut stays active (CutPool::add with keep_active), so that an
    /// imported value function is used as given.
    /// Returns the cut id; on a stage with a shared pool only node 0 adds (other nodes return -1).
    /// Not to be called while iterate() runs.
    int add_cut(int t, int i, const double* anchor, const double* slope, double intercept);
    /// Replaces the point table of stage t by n points (n * dim values, row-major) and clears every
    /// pool of the stage (their stored points and cut anchors refer to the table); the replay
    /// state of the stage restarts (cyclic position at the oldest point, no merged values). The
    /// control variate's surrogates of the stage values that depend on these pools are cleared:
    /// the tangents of the stage-t nodes for t >= 1, the root values for t = 0 (until the next
    /// iteration stores new ones, their controls are 0). Not to be called while iterate() runs.
    void set_points(int t, const double* x, int n);
    /// Restores pool (t, i) from a saved state through CutPool::restore (points and anchors are ids
    /// of the stage's point table, set with set_points; flags and best as there, may be null).
    /// Returns the number of cuts that are the best at no stored point. On a stage with a shared
    /// pool only node 0 restores (other nodes change nothing and return 0). Not to be called while
    /// iterate() runs.
    int restore_pool(int t, int i, const int* points, int num_points, const double* slopes,
                     const double* intercepts, const int* anchors, int num_cuts,
                     const std::uint8_t* flags = nullptr, const int* best = nullptr, const int* slots = nullptr,
                     int slot_count = 0);
    /// Restores the LP state that decides which optimal solution the simplex returns at a node:
    /// raises the cut-slot count of stage t to at least `num_slots` (to the count the stage's LPs
    /// grow to, StageLp::slot_growth from the current count; it never shrinks) and installs
    /// node bases (`bases[i]` for node i, empty for none; invalid status codes or sizes throw).
    /// Used by load_value_function. Not to be called while iterate() runs.
    void restore_lp_state(int t, int num_slots, const std::vector<std::vector<std::uint8_t>>& bases);
    /// Number of cut coefficients set to zero by cut cleaning so far.
    long num_dropped_coefficients() const;
    /// Number of training solves (forward, backward, root, test paths) so far whose first simplex
    /// run did not end optimal, so that the recovery ladder of StageLp::solve ran.
    long num_recovered_solves() const;
    /// Number of experience-replay solves so far (included in SummaryRow::num_solves).
    long num_replay_solves() const;
    /// Replay batch of stage t in the last replay iteration: point ids of the stage's table,
    /// ascending (the order in which the pools merge at them); empty before the first replay
    /// iteration and for stages the last replay iteration did not replay (stop request).
    const std::vector<int>& replay_batch(int t) const;
    /// Predecessor (index at stage t-1) whose final resources node (t, i) takes as its incoming
    /// resources in the AllNodes forward pass of training iteration `iteration` (0-based, the
    /// iteration's index before it runs): a draw with the posteriors bwd[t] from the random stream
    /// of (seed, iteration, node). A function of the seed, the iteration and the node only,
    /// defined for every forward-pass type; 1 <= t < number of model stages (std::out_of_range
    /// otherwise).
    int all_nodes_predecessor(int iteration, int t, int i) const;

    /// The trained policy; its simulate() samples from `process` when given, else from the lattice.
    Policy policy(std::shared_ptr<const MarkovProcess> process = nullptr) const;

    /// Per-stage coefficient image at a node (precomputed) and at an arbitrary state (evaluated).
    const std::vector<double>& image(int t, int i) const;
    void image_at(int t, const double* state, std::vector<double>& out) const;

    /// Basis snapshot of node (t, i) saved by the training solves (empty when there is none or
    /// per_node_basis is off): the backward solves for t >= 1, the forward-pass solves for the
    /// roots (the bound solves and the test paths of a convergence check save none). Policy
    /// evaluation and the bound solves start their solves from it.
    const std::vector<std::uint8_t>& node_basis(int t, int i) const;

    /// Cut-slot count of every stage-t LP used by the iteration (the same for all threads, so that
    /// solves do not depend on which thread's LP they run on).
    int num_slots(int t) const;

    /// Thread-local LP for stage t (creates on first use); thread index in [0, num_threads).
    StageLp& lp(int thread, int t) const;
    int num_threads() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fsddp
