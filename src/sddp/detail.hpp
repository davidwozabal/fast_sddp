// Helpers shared by the SDDP iteration (sddp.cpp) and the policy evaluation (policy.cpp); not part
// of the public API. Implemented in cutpool.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "fsddp/sddp.hpp"

namespace fsddp {
namespace detail {

/// Points are equal when every component agrees within 1e-12 relative (absolute below 1). Pools
/// treat equal points as one stored point / one anchor; the replay selection skips points equal
/// to a trial point of the current iteration.
inline bool same_point(const double* a, const double* b, int n) {
    for (int k = 0; k < n; ++k) {
        const double scale = std::max(1.0, std::max(std::fabs(a[k]), std::fabs(b[k])));
        if (std::fabs(a[k] - b[k]) > 1e-12 * scale) return false;
    }
    return true;
}

/// The convergence check after iteration k (Impl::stopping_status in sddp.cpp; the specification is
/// the section "Stopping rules" of docs/source/user_guide/optimizer.rst). A check can run when the
/// window is full (k >= w) and the waiting period of w iterations after the last test
/// (last_test, 0 before the first) is over; min_iterations, the iteration limit, bound_test and the
/// risk measure are checked before.
inline bool check_can_run(int k, int w, int last_test) { return k >= w && k - last_test >= w; }

/// The relative spacing g of the tests (SddpOptions::bound_test_spacing), checked after
/// check_can_run: after a test at iteration last_test >= 1 the next one runs at the earliest at
/// iteration (1 + g) last_test, rounded up; before the first test (last_test 0) it allows every
/// iteration. The comparison k - last_test >= g last_test has a relative slack of 1e-12, so that
/// a product g last_test that is an integer in exact arithmetic but rounds above it (0.1 * 100 as
/// 1.1 * 100 = 110.00000000000001) allows that integer (110 after a test at 100).
inline bool spacing_allows(int k, int last_test, double spacing) {
    return last_test <= 0 ||
           static_cast<double>(k - last_test) >= spacing * static_cast<double>(last_test) * (1.0 - 1e-12);
}

/// The level gamma_j of test j >= 1 of a check at the level gamma (SddpOptions::confidence_level):
/// with spending (SddpOptions::bound_test_spending, by default with the control variate only)
/// 1 - (1 - gamma) / (j (j + 1)), so that the
/// probabilities 1 - gamma_j of the tests sum to 1 - gamma, without spending gamma itself.
inline double test_level(double gamma, int j, bool spending) {
    return spending ? 1.0 - (1.0 - gamma) / (j * (j + 1.0)) : gamma;
}

/// The trigger of the test on the test paths of a check that can run: the screen if it passed, else the
/// schedule if a scheduled test is due (next_scheduled > 0 and k >= next_scheduled), else none.
inline TestTrigger fresh_test_trigger(bool screen_passed, std::int64_t next_scheduled, int k) {
    if (screen_passed) return TestTrigger::Screen;
    return next_scheduled > 0 && k >= next_scheduled ? TestTrigger::Schedule : TestTrigger::None;
}

/// The next scheduled iteration after a test at iteration k (any trigger): the test
/// satisfies every scheduled iteration s_j <= k, so next_scheduled doubles until it lies beyond k
/// (0, no schedule, stays 0).
inline std::int64_t next_scheduled_test(std::int64_t next_scheduled, int k) {
    while (next_scheduled > 0 && next_scheduled <= k) next_scheduled *= 2;
    return next_scheduled;
}

/// Half-width h = q s / sqrt(n) of the one-sided normal confidence bound of the mean of a sample
/// (st: its stats(), whose std_error is s / sqrt(n); q: normal_quantile of the level). 0 for fewer
/// than two values and for a sample without spread (also for q = +infinity, the level 1).
inline double half_width(double q, const Stats& st) {
    return st.n >= 2 && st.std_error > 0.0 ? q * st.std_error : 0.0;
}

/// The decision of a test of the convergence check after a batch of its sample, in reward scale
/// (larger is better for the policy): m the sample mean, h its half-width at the level gamma_j of
/// the test (test_level), h_fail its half-width at bound_test_fail_level, E the optimistic bound,
/// tol = gap_tolerance |E|
/// (so E - tol is the target), precision the factor r of bound_test_precision and at_cap whether
/// the sample has reached bound_test_max_sample_size. Fail at once when the upper end m + h_fail
/// lies below the target. Otherwise, once h <= r tol or at the cap, pass when the lower end m - h
/// reaches the target and fail when it does not. Before that, continue with a doubled sample: a
/// test never passes early. With h_fail = h the early failure uses the level of the pass.
enum class TestDecision { Continue, Pass, Fail };
inline TestDecision test_decision(double m, double h, double h_fail, double E, double tol, double precision, bool at_cap) {
    const double target = E - tol;
    if (m + h_fail < target) return TestDecision::Fail;
    if (h <= precision * tol || at_cap) return m - h >= target ? TestDecision::Pass : TestDecision::Fail;
    return TestDecision::Continue;
}

/// What a pooled LP currently holds in its cut slots: the node whose pool was written, that
/// pool's version and the intercept shift used. node = -1 means unknown (write everything).
struct CutRecord {
    int node = -1;
    std::uint64_t version = 0;
    double shift = 0.0;
};

/// Writes the active cuts of `pool` (belonging to the node with global index `node`) into the cut
/// slots of `lp`, frees every other written slot, and sets the shift and the theta bounds. With a
/// record, nothing is done when the LP already holds this pool version, and cuts whose slot tag is
/// current are not rewritten. Pool slot s maps to LP slot s, so the LP is grown to the pool's
/// highest used slot + 1 when needed.
void load_cuts(StageLp& lp, int node, const CutPool& pool, CutRecord* record);

/// Solves lp; on failure writes an MPS dump of the LP into `dir` (the system temporary directory
/// when empty) and throws a runtime_error naming stage, node, status and the dump's path.
void solve_or_throw(StageLp& lp, int t, int node, const std::string& dir);

/// Directory for error dumps: `dir`, or the system temporary directory when it is empty.
std::string error_directory(const std::string& dir);

/// Minimisation-form value -> user sense.
inline double user_sense(bool maximize, double v) { return maximize ? -v : v; }

}  // namespace detail
}  // namespace fsddp
