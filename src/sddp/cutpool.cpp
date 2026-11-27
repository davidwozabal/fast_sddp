// Cuts, trial-point tables, cut pools with their selection rules (dominance, level-1, activity),
// cut cleaning, risk-measure merges and the cut synchronisation into stage LPs (sddp.hpp,
// detail.hpp).
//
// CutPool bookkeeping in brief: a cut id is Free, Active or Archived. activate() gives a cut the
// lowest free LP slot, archive() and free_cut() release its slot; ids of freed cuts are reused.
// Level1 keeps, per stored trial point, the best cut there (pt_best_, pt_val_) and per cut the
// number of points where it is the best (nbest_); a cut whose count drops to 0 is archived.
// With an archive cap, archived cuts are queued (archive_fifo_) and the earliest are freed.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>

#include "detail.hpp"

namespace fsddp {

namespace {

double dot(const std::vector<double>& a, const double* x) {
    double s = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) s += a[k] * x[k];
    return s;
}

double dot(const double* a, const double* x, int n) {
    double s = 0.0;
    for (int k = 0; k < n; ++k) s += a[k] * x[k];
    return s;
}

using detail::same_point;

constexpr std::uint8_t kFree = static_cast<std::uint8_t>(CutStatus::Free);
constexpr std::uint8_t kActive = static_cast<std::uint8_t>(CutStatus::Active);
constexpr std::uint8_t kArchived = static_cast<std::uint8_t>(CutStatus::Archived);

}  // namespace

double Cut::at(const double* x) const { return intercept + dot(slope, x); }

// ---------------------------------------------------------------------------------------------
// PointTable
// ---------------------------------------------------------------------------------------------

int PointTable::add(const double* x) {
    if (dim_ == 0) return count_++;
    x_.insert(x_.end(), x, x + dim_);
    return size() - 1;
}

void PointTable::clear() {
    std::vector<double>().swap(x_);
    count_ = 0;
}

// ---------------------------------------------------------------------------------------------
// CutPool
// ---------------------------------------------------------------------------------------------

CutPool::CutPool(int dim, CutSelection selection, int max_archived, std::shared_ptr<PointTable> points)
    : dim_(dim), selection_(selection), max_archived_(max_archived), table_(std::move(points)) {
    if (!table_) table_ = std::make_shared<PointTable>(dim);
    if (table_->dim() != dim)
        throw std::runtime_error(format("CutPool: point table of dimension %d for a pool of dimension %d", table_->dim(), dim));
}

double CutPool::at(int id, const double* x) const { return intercept_[id] + dot(slope(id), x, dim_); }

Cut CutPool::cut(int id) const {
    Cut c;
    const double* a = anchor(id);
    c.anchor.assign(a, a + dim_);
    c.slope.assign(slope(id), slope(id) + dim_);
    c.intercept = intercept_[id];
    c.value = at(id, a);
    return c;
}

double CutPool::value_at(const double* x) const {
    double best = -kInf;
    for (int id : slot_owner_)
        if (id >= 0) best = std::max(best, at(id, x));
    return best;
}

int CutPool::tightest(const double* x) const {
    int best = -1;
    double best_v = -kInf;
    for (int id : slot_owner_) {
        if (id < 0) continue;
        const double v = at(id, x);
        if (best < 0 || v > best_v) {
            best = id;
            best_v = v;
        }
    }
    return best;
}

// The tolerance is relative to the size of the terms that make up the cut's value at its anchor,
// |intercept| + sum_j |slope_j anchor_j|: the precision to which that value is computed, whatever
// the units of the objective.
bool CutPool::improves(const Cut& cut, double rel) const {
    if (empty()) return true;
    double scale = std::fabs(cut.intercept);
    for (std::size_t j = 0; j < cut.slope.size(); ++j) scale += std::fabs(cut.slope[j] * cut.anchor[j]);
    return cut.value > value_at(cut.anchor.data()) + rel * scale;
}

double CutPool::shift() const {
    double q = -kInf;
    for (int id : slot_owner_)
        if (id >= 0) q = std::max(q, intercept_[id]);
    return num_active_ == 0 ? 0.0 : q;
}

// Returns a Free id for a new cut (a reused one or a new column of every array) with a fresh
// serial; the caller fills in the data and the status.
int CutPool::new_id() {
    int id;
    if (!free_ids_.empty()) {
        id = free_ids_.back();
        free_ids_.pop_back();
    } else {
        id = size();
        slope_.resize(slope_.size() + dim_);
        intercept_.push_back(0.0);
        anchor_.push_back(-1);
        status_.push_back(kFree);
        serial_.push_back(0);
        slot_.push_back(-1);
        nbest_.push_back(0);
        keep_.push_back(0);
        if (max_archived_ >= 0) archived_at_.push_back(0);
        if (selection_ == CutSelection::Activity) stamp_.emplace_back();
    }
    serial_[id] = next_serial_++;
    nbest_[id] = 0;
    slot_[id] = -1;
    return id;
}

// Gives a free or archived cut the lowest free slot (Activity: it counts as binding now).
void CutPool::activate(int id) {
    int s;
    if (!free_slots_.empty()) {
        std::pop_heap(free_slots_.begin(), free_slots_.end(), std::greater<int>());
        s = free_slots_.back();
        free_slots_.pop_back();
    } else {
        s = slot_count();
        slot_owner_.push_back(-1);
    }
    if (status_[id] == kArchived) --num_archived_;
    slot_[id] = s;
    slot_owner_[s] = id;
    status_[id] = kActive;
    if (selection_ == CutSelection::Activity) stamp_[id].v.store(clock_, std::memory_order_relaxed);
    ++num_active_;
    ++version_;
}

// Moves a free (just created) or active cut to the archive.
void CutPool::archive(int id) {
    if (status_[id] == kActive) {
        const int s = slot_[id];
        slot_owner_[s] = -1;
        free_slots_.push_back(s);
        std::push_heap(free_slots_.begin(), free_slots_.end(), std::greater<int>());
        slot_[id] = -1;
        --num_active_;
        ++version_;
    }
    status_[id] = kArchived;
    ++num_archived_;
    if (max_archived_ >= 0) {
        archived_at_[id] = archive_seq_++;
        archive_fifo_.emplace_back(id, archived_at_[id]);
    }
}

// Frees a cut permanently: its slot (if active) and its id become reusable.
void CutPool::free_cut(int id) {
    if (status_[id] == kActive) {
        const int s = slot_[id];
        slot_owner_[s] = -1;
        free_slots_.push_back(s);
        std::push_heap(free_slots_.begin(), free_slots_.end(), std::greater<int>());
        slot_[id] = -1;
        --num_active_;
        ++version_;
    } else if (status_[id] == kArchived) {
        --num_archived_;
    }
    status_[id] = kFree;
    nbest_[id] = 0;
    free_ids_.push_back(id);
}

// Frees the archived cuts archived earliest until at most max_archived remain. Queue entries whose
// cut was re-activated or freed in the meantime are stale (sequence number differs) and skipped;
// the consumed front of the queue is erased once it has more than 64 entries and is more than
// half of the queue.
void CutPool::enforce_archive_cap() {
    if (max_archived_ < 0) return;
    while (num_archived_ > max_archived_ && archive_head_ < archive_fifo_.size()) {
        const auto [id, seq] = archive_fifo_[archive_head_++];
        if (status_[id] == kArchived && archived_at_[id] == seq) free_cut(id);
    }
    if (archive_head_ > 64 && archive_head_ * 2 > archive_fifo_.size()) {
        archive_fifo_.erase(archive_fifo_.begin(), archive_fifo_.begin() + static_cast<std::ptrdiff_t>(archive_head_));
        archive_head_ = 0;
    }
}

// Index k in pts_ of a stored point equal to `point` (same id or same coordinates), -1 if none.
// Stored points are pairwise unequal (registration skips equal points), so a stored id is the only
// match; it is looked up first (an integer scan; replay merges register old ids), then the
// coordinates are compared.
int CutPool::find_point(int point) const {
    const auto it = std::find(pts_.begin(), pts_.end(), point);
    if (it != pts_.end()) return static_cast<int>(it - pts_.begin());
    const double* x = table_->point(point);
    for (std::size_t k = 0; k < pts_.size(); ++k)
        if (same_point(table_->point(pts_[k]), x, dim_)) return static_cast<int>(k);
    return -1;
}

// Best cut held by the pool (active or archived) at x, ties to the lower serial; -1 when the pool
// holds no cut. Cost O(cuts * dim).
int CutPool::best_held_cut(const double* x, double* value) const {
    int best = -1;
    double best_v = -kInf;
    for (int id = 0; id < size(); ++id) {
        if (status_[id] == kFree) continue;
        const double v = at(id, x);
        if (best < 0 || v > best_v || (v == best_v && serial_[id] < serial_[best])) {
            best = id;
            best_v = v;
        }
    }
    *value = best_v;
    return best;
}

// Level1/Activity: stores a new trial point. The best held cut there (active or archived) becomes
// the point's best cut (Level1) and is re-activated if archived, which restores the invariant
// "the active cuts attain the pool's maximum at every stored point".
int CutPool::register_point(int point) {
    if (selection_ != CutSelection::Level1 && selection_ != CutSelection::Activity) return -1;
    if (point < 0 || point >= table_->size())
        throw std::out_of_range(format("CutPool::register_point: point %d not in the table", point));
    // The backward pass registers a point and then adds the merged cut there: skip the rescan.
    if (!pts_.empty() && pts_.back() == point) return num_points() - 1;
    const int found = find_point(point);
    if (found >= 0) return found;
    double best_v;
    const int best = best_held_cut(table_->point(point), &best_v);
    pts_.push_back(point);
    if (selection_ == CutSelection::Level1) {
        pt_best_.push_back(best);
        pt_val_.push_back(best_v);
        if (best >= 0) ++nbest_[best];
        if (keep_merged_) merged_.push_back(kNaN);
    }
    if (best >= 0 && status_[best] == kArchived) activate(best);
    return num_points() - 1;
}

void CutPool::keep_merged_values(bool on) {
    keep_merged_ = on && selection_ == CutSelection::Level1;
    merged_.assign(keep_merged_ ? pts_.size() : 0, kNaN);
}

void CutPool::set_merged_value(int k, double v) {
    if (keep_merged_ && k >= 0 && k < static_cast<int>(merged_.size())) merged_[k] = v;
}

// Common part of every rule: store the cut data under a new id, then apply the rule.
int CutPool::add(const double* slope, double intercept, int point, bool keep_active) {
    if (point < 0 || point >= table_->size())
        throw std::out_of_range(format("CutPool::add: anchor point %d not in the table", point));
    register_point(point);
    const int id = new_id();
    std::copy_n(slope, dim_, slope_.data() + static_cast<std::size_t>(id) * dim_);
    intercept_[id] = intercept;
    anchor_[id] = point;
    keep_[id] = keep_active ? 1 : 0;
    switch (selection_) {
        case CutSelection::Off:
        case CutSelection::Activity:
            activate(id);
            break;
        case CutSelection::Dominance:
            add_dominance(id, point);
            break;
        case CutSelection::Level1:
            add_level1(id, keep_active);
            break;
    }
    return id;
}

// Dominance: frees the active cuts the new cut `id` (anchored at `point`, not yet active) is at
// least as high as at their own anchors, and those with the same anchor; then activates the new cut.
void CutPool::add_dominance(int id, int point) {
    const double* x = table_->point(point);
    for (int s = 0; s < slot_count(); ++s) {
        const int c = slot_owner_[s];
        if (c < 0 || keep_[c]) continue;
        const double* a = anchor(c);
        if (anchor_[c] == point || same_point(a, x, dim_) || at(id, a) >= at(c, a)) free_cut(c);
    }
    activate(id);
}

// Level1: the new cut `id` takes over every stored point where it is higher by more than 1e-12
// relative; cuts that are then the best nowhere are archived, the new cut is activated (or archived
// when it is the best nowhere and not kept) and the archive cap is enforced.
void CutPool::add_level1(int id, bool keep_active) {
    thread_local std::vector<int> demoted;
    demoted.clear();
    for (std::size_t k = 0; k < pts_.size(); ++k) {
        const double v = at(id, table_->point(pts_[k]));
        const int b = pt_best_[k];
        if (b >= 0 && !(v > pt_val_[k] + 1e-12 * std::max(1.0, std::fabs(pt_val_[k])))) continue;
        if (b >= 0 && --nbest_[b] == 0 && !keep_[b]) demoted.push_back(b);
        pt_best_[k] = id;
        pt_val_[k] = v;
        ++nbest_[id];
    }
    // Archive first, so that the new cut can take a slot that became free.
    for (int b : demoted)
        if (nbest_[b] == 0 && status_[b] == kActive) archive(b);
    if (nbest_[id] > 0 || keep_active) activate(id);
    else archive(id);
    enforce_archive_cap();
}

int CutPool::add(const Cut& cut) {
    if (static_cast<int>(cut.slope.size()) != dim_ || static_cast<int>(cut.anchor.size()) != dim_)
        throw std::runtime_error(format("CutPool::add: cut of dimension %zu in a pool of dimension %d",
                                        cut.slope.size(), dim_));
    return add(cut.slope.data(), cut.intercept, table_->add(cut.anchor.data()));
}

void CutPool::remove(int id) {
    if (id < 0 || id >= size() || status_[id] == kFree) return;
    const bool reassign = selection_ == CutSelection::Level1 && nbest_[id] > 0;
    free_cut(id);
    if (!reassign) return;
    // The points the cut was best at get the best of the remaining cuts.
    for (std::size_t k = 0; k < pts_.size(); ++k) {
        if (pt_best_[k] != id) continue;
        double best_v;
        const int best = best_held_cut(table_->point(pts_[k]), &best_v);
        pt_best_[k] = best;
        pt_val_[k] = best_v;
        if (best >= 0) {
            ++nbest_[best];
            if (status_[best] == kArchived) activate(best);
        }
    }
}

void CutPool::mark_binding(int id, std::uint32_t iteration) {
    if (selection_ == CutSelection::Activity) stamp_[id].v.store(iteration, std::memory_order_relaxed);
}

std::uint32_t CutPool::last_binding(int id) const {
    return selection_ == CutSelection::Activity ? stamp_[id].v.load(std::memory_order_relaxed) : 0;
}

// Activity: archives the active cuts (except kept ones) not binding during the last `window`
// iterations.
int CutPool::retire_idle(std::uint32_t iteration, int window) {
    if (selection_ != CutSelection::Activity) return 0;
    clock_ = iteration;
    int retired = 0;
    for (int s = 0; s < slot_count(); ++s) {
        const int c = slot_owner_[s];
        if (c < 0 || keep_[c]) continue;
        const std::uint32_t last = stamp_[c].v.load(std::memory_order_relaxed);
        if (iteration > last && iteration - last >= static_cast<std::uint32_t>(window)) {
            archive(c);
            ++retired;
        }
    }
    enforce_archive_cap();
    return retired;
}

// Releases all storage; serial numbers keep counting so that LP slot tags never match a new cut.
void CutPool::clear() {
    std::vector<double>().swap(slope_);
    std::vector<double>().swap(intercept_);
    std::vector<int>().swap(anchor_);
    std::vector<std::uint8_t>().swap(status_);
    std::vector<std::uint64_t>().swap(serial_);
    std::vector<int>().swap(slot_);
    std::vector<int>().swap(nbest_);
    std::vector<std::uint8_t>().swap(keep_);
    std::vector<std::uint32_t>().swap(archived_at_);
    std::vector<Stamp>().swap(stamp_);
    std::vector<int>().swap(free_ids_);
    std::vector<int>().swap(free_slots_);
    std::vector<int>().swap(slot_owner_);
    std::vector<int>().swap(pts_);
    std::vector<int>().swap(pt_best_);
    std::vector<double>().swap(pt_val_);
    std::vector<double>().swap(merged_);
    std::vector<std::pair<int, std::uint32_t>>().swap(archive_fifo_);
    archive_head_ = 0;
    num_active_ = 0;
    num_archived_ = 0;
    ++version_;
}

int CutPool::restore(const int* points, int num_points, const double* slopes, const double* intercepts,
                     const int* anchors, int num_cuts, const std::uint8_t* flags, const int* best, const int* slots,
                     int slot_count) {
    // Step 1: validate everything before the pool changes.
    const int n_table = table_->size();
    for (int c = 0; c < num_cuts; ++c)
        if (anchors[c] < 0 || anchors[c] >= n_table)
            throw std::out_of_range(format("CutPool::restore: anchor point %d not in the table", anchors[c]));
    for (int k = 0; k < num_points; ++k)
        if (points[k] < 0 || points[k] >= n_table)
            throw std::out_of_range(format("CutPool::restore: point %d not in the table", points[k]));
    if (flags)
        for (int c = 0; c < num_cuts; ++c)
            if ((flags[c] & ~(kRestoreArchived | kRestoreKept)) != 0 ||
                (flags[c] & (kRestoreArchived | kRestoreKept)) == (kRestoreArchived | kRestoreKept))
                throw std::invalid_argument(format("CutPool::restore: invalid flags %d of cut %d", flags[c], c));
    const bool use_best = best && selection_ == CutSelection::Level1;
    if (use_best)
        for (int k = 0; k < num_points; ++k)
            if (best[k] < -1 || best[k] >= num_cuts || (best[k] >= 0 && flags && (flags[best[k]] & kRestoreArchived)))
                throw std::invalid_argument(format("CutPool::restore: best cut %d of point %d is not an active cut", best[k], k));
    const bool has_archive = selection_ == CutSelection::Level1 || selection_ == CutSelection::Activity;
    if (slots) {
        std::vector<char> used(slot_count > 0 ? slot_count : 0, 0);
        for (int c = 0; c < num_cuts; ++c) {
            const bool archived = flags && (flags[c] & kRestoreArchived);
            if (archived) continue;
            if (slots[c] < 0 || slots[c] >= slot_count || used[slots[c]])
                throw std::invalid_argument(format("CutPool::restore: slot %d of cut %d is out of range or used twice",
                                                   slots[c], c));
            used[slots[c]] = 1;
        }
    }
    // Step 2: re-create the cuts.
    clear();
    // Cuts in the given order: active ones (with their keep flag) take slots in this order, archived
    // ones are archived in this order (the archive cap frees the first ones first). Rules without an
    // archive skip archived cuts.
    std::vector<int> active_ids;      // pool ids of the active cuts, given order
    std::vector<int> active_index;    // their index in the input
    std::vector<int> id_of(use_best ? num_cuts : 0, -1);   // input index -> pool id
    active_ids.reserve(num_cuts);
    active_index.reserve(num_cuts);
    for (int c = 0; c < num_cuts; ++c) {
        const bool archived = flags && (flags[c] & kRestoreArchived);
        if (archived && !has_archive) continue;
        const int id = new_id();
        std::copy_n(slopes + static_cast<std::size_t>(c) * dim_, dim_, slope_.data() + static_cast<std::size_t>(id) * dim_);
        intercept_[id] = intercepts[c];
        anchor_[id] = anchors[c];
        keep_[id] = flags && (flags[c] & kRestoreKept) ? 1 : 0;
        if (archived) {
            archive(id);
        } else {
            activate(id);
            active_ids.push_back(id);
            active_index.push_back(c);
            if (use_best) id_of[c] = id;
        }
    }
    if (slots) place_slots(active_ids, active_index, slots, slot_count);
    if (!has_archive) return 0;
    // Step 3: stored points; under Level1 also the best cut at each of them.
    pts_.assign(points, points + num_points);
    if (selection_ == CutSelection::Activity) {
        enforce_archive_cap();
        return 0;
    }

    pt_best_.assign(num_points, -1);
    pt_val_.assign(num_points, -kInf);
    if (keep_merged_) merged_.assign(num_points, kNaN);
    if (use_best) {
        // Level1 with the saved assignment: the best cut at each stored point as given, its value
        // recomputed (the same arithmetic as when it was assigned). Cost O(points * dim).
        for (int k = 0; k < num_points; ++k) {
            if (best[k] < 0) continue;
            pt_best_[k] = id_of[best[k]];
            pt_val_[k] = at(pt_best_[k], table_->point(pts_[k]));
            ++nbest_[pt_best_[k]];
        }
    } else {
        replay_best(active_ids, active_index, anchors);
    }
    enforce_archive_cap();
    int idle = 0;
    for (int id : active_ids)
        if (nbest_[id] == 0 && !keep_[id]) ++idle;
    return idle;
}

// Moves the active cuts (pool ids, their input indices) to their saved slots (validated by the
// caller); the other slots below slot_count become free.
void CutPool::place_slots(const std::vector<int>& active_ids, const std::vector<int>& active_index, const int* slots,
                          int slot_count) {
    slot_owner_.assign(slot_count, -1);
    for (std::size_t k = 0; k < active_ids.size(); ++k) {
        const int id = active_ids[k];
        slot_[id] = slots[active_index[k]];
        slot_owner_[slot_[id]] = id;
    }
    free_slots_.clear();
    for (int s = 0; s < slot_count; ++s)
        if (slot_owner_[s] < 0) free_slots_.push_back(s);
    std::make_heap(free_slots_.begin(), free_slots_.end(), std::greater<int>());
    ++version_;
}

// Level1: best cut per stored point by a chronological replay over the active cuts (pool ids in
// input order, their input indices for the anchors); sets pt_best_, pt_val_ and nbest_.
void CutPool::replay_best(const std::vector<int>& active_ids, const std::vector<int>& active_index, const int* anchors) {
    const int num_points = static_cast<int>(pts_.size());
    const int n_active = static_cast<int>(active_ids.size());
    // Registration of point k: the exact maximum over the first `added` active cuts, ties to the older cut.
    auto register_at = [&](int k, int added) {
        const double* x = table_->point(pts_[k]);
        for (int r = 0; r < added; ++r) {
            const double v = at(active_ids[r], x);
            if (pt_best_[k] < 0 || v > pt_val_[k]) {
                pt_best_[k] = active_ids[r];
                pt_val_[k] = v;
            }
        }
    };
    int registered = 0;
    for (int r = 0; r < n_active; ++r) {
        while (registered < num_points && pts_[registered] <= anchors[active_index[r]]) {
            register_at(registered, r);
            ++registered;
        }
        // Add: the cut takes over every registered point where it is higher by more than 1e-12 relative.
        const int id = active_ids[r];
        for (int k = 0; k < registered; ++k) {
            const double v = at(id, table_->point(pts_[k]));
            if (pt_best_[k] >= 0 && !(v > pt_val_[k] + 1e-12 * std::max(1.0, std::fabs(pt_val_[k])))) continue;
            pt_best_[k] = id;
            pt_val_[k] = v;
        }
    }
    for (; registered < num_points; ++registered) register_at(registered, n_active);
    for (int k = 0; k < num_points; ++k)
        if (pt_best_[k] >= 0) ++nbest_[pt_best_[k]];
}

// ---------------------------------------------------------------------------------------------
// Cut cleaning
// ---------------------------------------------------------------------------------------------

// A coefficient g_j is dropped when it is negligible by impact or relative size and the bound at
// which g_j x_j is smallest is finite; the intercept absorbs g_j times that bound, so the cleaned
// cut is below the original on the box [lb, ub].
int clean_cut(Cut& cut, const double* lb, const double* ub, double impact_tol, double coef_tol) {
    const int n = static_cast<int>(cut.slope.size());
    double gmax = 0.0;
    for (double g : cut.slope) gmax = std::max(gmax, std::fabs(g));
    const double coef_limit = coef_tol * std::max(1.0, gmax);
    const double impact_limit = impact_tol * std::max(1.0, std::fabs(cut.value));
    int dropped = 0;
    for (int j = 0; j < n; ++j) {
        const double g = cut.slope[j];
        if (g == 0.0) continue;
        const double bound = g > 0.0 ? lb[j] : ub[j];   // where g_j x_j is smallest on [lb_j, ub_j]
        if (!std::isfinite(bound)) continue;
        const double reach = std::max(std::fabs(lb[j]), std::fabs(ub[j]));
        const bool small_impact = std::isfinite(reach) && std::fabs(g) * reach <= impact_limit;
        if (!small_impact && !(std::fabs(g) <= coef_limit)) continue;
        cut.intercept += g * bound;
        cut.slope[j] = 0.0;
        ++dropped;
    }
    if (dropped > 0 && cut.anchor.size() == cut.slope.size()) cut.value = cut.at(cut.anchor.data());
    return dropped;
}

// ---------------------------------------------------------------------------------------------
// RiskMeasure
// ---------------------------------------------------------------------------------------------

Cut RiskMeasure::merge(const double* probs, const std::vector<const Cut*>& children, const double* h,
                       int dim) const {
    // Child costs at the anchor, then the weights of the risk measure, then the weighted cut.
    const int n = static_cast<int>(children.size());
    if (n == 0) throw std::runtime_error("RiskMeasure::merge: no children");
    thread_local std::vector<double> cost, w;
    thread_local std::vector<int> order;
    cost.resize(n);
    w.assign(n, 0.0);
    for (int j = 0; j < n; ++j) cost[j] = children[j]->at(h);

    switch (type) {
        case RiskType::Expectation:
            for (int j = 0; j < n; ++j) w[j] = probs[j];
            break;
        case RiskType::WorstCase: {
            int worst = 0;
            for (int j = 1; j < n; ++j)
                if (cost[j] > cost[worst]) worst = j;
            w[worst] = 1.0;
            break;
        }
        case RiskType::NestedCVaR: {
            // Weights of (1 - lambda) E + lambda CVaR_alpha: walking from the costliest child, a
            // child entirely inside the upper alpha tail gets the extra weight lambda / alpha, the
            // child that crosses the tail boundary gets the remaining tail mass, the others none.
            // The last child's weight closes the sum to 1.
            if (!(alpha > 0.0 && alpha <= 1.0)) throw std::runtime_error(format("NestedCVaR: alpha %g not in (0, 1]", alpha));
            order.resize(n);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cost[a] > cost[b]; });
            double before = 0.0, sum = 0.0;
            bool closed = false;
            for (int r = 0; r < n; ++r) {
                const int j = order[r];
                const double p = probs[j];
                double f = 1.0 - lambda;
                if (before + p < alpha) {
                    f += lambda / alpha;
                } else if (!closed) {
                    if (p > 0.0) f += (lambda - (lambda / alpha) * before) / p;
                    closed = true;
                }
                w[j] = r == n - 1 ? 1.0 - sum : p * f;
                sum += w[j];
                before += p;
            }
            break;
        }
    }

    Cut out;
    out.anchor.assign(h, h + dim);
    out.slope.assign(dim, 0.0);
    out.value = 0.0;
    for (int j = 0; j < n; ++j) {
        if (w[j] == 0.0) continue;
        out.value += w[j] * cost[j];
        const double* g = children[j]->slope.data();
        for (int d = 0; d < dim; ++d) out.slope[d] += w[j] * g[d];
    }
    out.intercept = out.value - dot(out.slope, h);
    return out;
}

const char* to_string(CutSelection s) {
    switch (s) {
        case CutSelection::Off: return "off";
        case CutSelection::Dominance: return "dominance";
        case CutSelection::Level1: return "level1";
        case CutSelection::Activity: return "activity";
    }
    return "UNKNOWN";
}

const char* to_string(ForwardPassType f) {
    switch (f) {
        case ForwardPassType::SinglePath: return "single_path";
        case ForwardPassType::AllNodes: return "all_nodes";
    }
    return "UNKNOWN";
}

const char* to_string(ReplaySelection s) {
    switch (s) {
        case ReplaySelection::Cyclic: return "cyclic";
        case ReplaySelection::Random: return "random";
        case ReplaySelection::Recent: return "recent";
        case ReplaySelection::Best: return "best";
        case ReplaySelection::Worst: return "worst";
    }
    return "UNKNOWN";
}

const char* to_string(ControlVariateCuts c) {
    switch (c) {
        case ControlVariateCuts::Last: return "last";
        case ControlVariateCuts::All: return "all";
        case ControlVariateCuts::Level1: return "level1";
    }
    return "UNKNOWN";
}

const char* to_string(StopStatus s) {
    switch (s) {
        case StopStatus::Unfinished: return "UNFINISHED";
        case StopStatus::TimeLimit: return "TIME_LIMIT";
        case StopStatus::IterationLimit: return "ITERATION_LIMIT";
        case StopStatus::Interrupted: return "INTERRUPTED";
        case StopStatus::BoundsConverged: return "BOUNDS_CONVERGED";
    }
    return "UNKNOWN";
}

const char* to_string(TestTrigger t) {
    switch (t) {
        case TestTrigger::None: return "NONE";
        case TestTrigger::Screen: return "SCREEN";
        case TestTrigger::Schedule: return "SCHEDULE";
    }
    return "UNKNOWN";
}

// ---------------------------------------------------------------------------------------------
// LP helpers
// ---------------------------------------------------------------------------------------------

namespace detail {

// Shift q: every intercept is written as c - q with q the largest active intercept, and the LP
// adds gamma * q back in objective(). Slot tags (node, cut serial) let a slot that already holds
// the right cut be skipped; they were written with the shift of the record, so they are reused
// only while the shift is unchanged.
void load_cuts(StageLp& lp, int node, const CutPool& pool, CutRecord* record) {
    if (record && record->node == node && record->version == pool.version()) return;
    const double q = pool.shift();
    // Tags of this node were written with record->shift; they stay valid while the shift is unchanged.
    const bool reuse = record && record->node == node && record->shift == q;
    // Highest slot in use + 1.
    int used = pool.slot_count();
    while (used > 0 && pool.slot_owner(used - 1) < 0) --used;
    lp.ensure_slots(used);
    const int n_slots = lp.num_slots();
    for (int s = 0; s < n_slots; ++s) {
        const int id = s < used ? pool.slot_owner(s) : -1;
        const SlotTag tag = lp.slot_tag(s);
        if (id < 0) {
            if (tag.cut_serial != 0) lp.free_slot(s);   // written slot not used by this pool
            continue;
        }
        const std::uint64_t serial = pool.serial(id);
        if (reuse && tag.node == node && tag.cut_serial == serial) continue;
        // Overwrites whatever the slot held (another node's cut or a stale one).
        lp.write_cut(s, pool.slope(id), pool.intercept(id) - q);
        lp.set_slot_tag(s, SlotTag{node, serial});
    }
    lp.set_shift(q);
    lp.set_theta_active(!pool.empty());
    if (record) *record = CutRecord{node, pool.version(), q};
}

std::string error_directory(const std::string& dir) {
    if (!dir.empty()) return dir;
    std::error_code ec;
    const std::filesystem::path tmp = std::filesystem::temp_directory_path(ec);
    return ec ? std::string(".") : tmp.string();
}

// The MPS file goes to error_directory(dir); a failure to write it is reported in the message
// instead of replacing the solver error.
void solve_or_throw(StageLp& lp, int t, int node, const std::string& dir) {
    const LpStatus st = lp.solve();
    if (st == LpStatus::Optimal) return;
    const std::string name = format("fast_sddp_error_%s_stage%d_node%d.mps", to_string(st), t, node);
    const std::string path = (std::filesystem::path(error_directory(dir)) / name).string();
    bool written = false;
    try {
        written = lp.write_mps(path);
    } catch (...) {
    }
    throw std::runtime_error(format("stage %d, node %d: stage LP is %s after the recovery ladder (%s %s)", t, node,
                                    to_string(st), written ? "model written to" : "could not write the model to",
                                    path.c_str()));
}

}  // namespace detail
}  // namespace fsddp
