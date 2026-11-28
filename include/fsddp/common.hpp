// Shared basics of the C++ core: random number streams (random.hpp), compressed sparse rows, LP
// status codes, the logger, the thread pool behind parallel_for and small statistics helpers.
//
// Architecture: this header depends only on random.hpp; every other module (process, lattice,
// model, stagelp, sddp, persist) includes it.
#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "fsddp/random.hpp"

namespace fsddp {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// Compressed sparse rows with double values (transition probabilities, posteriors).
///
/// Row r owns the entries begin(r) .. end(r)-1 of idx (column index) and val (value).
/// General matrix (shared_rows < 0): ptr.size() == rows() + 1, ptr[0] == 0, ptr is non-decreasing
/// and idx.size() == val.size() == ptr.back(). Shared matrix (shared_rows >= 0, the transitions
/// and posteriors of a stagewise independent stage): one stored row that is the row of every one
/// of the shared_rows rows, ptr == {0, n} and idx.size() == val.size() == n.
struct Csr {
    std::vector<int> ptr;      ///< row pointers, size rows() + 1 (shared: {0, n})
    std::vector<int> idx;      ///< column index per entry
    std::vector<double> val;   ///< value per entry
    int shared_rows = -1;      ///< number of rows of a shared matrix; -1 for a general one

    bool shared() const { return shared_rows >= 0; }
    int rows() const { return shared() ? shared_rows : static_cast<int>(ptr.size()) - 1; }
    /// First entry of row r.
    int begin(int r) const { return shared() ? 0 : ptr[r]; }
    /// One past the last entry of row r.
    int end(int r) const { return shared() ? ptr[1] : ptr[r + 1]; }
    /// Number of entries in row r.
    int nnz(int r) const { return end(r) - begin(r); }
    /// Number of stored entries (of the one row of a shared matrix).
    int stored() const { return ptr.empty() ? 0 : ptr.back(); }
    /// Number of entries of the matrix (a shared matrix counts its row once per row).
    long long entries() const { return shared() ? static_cast<long long>(shared_rows) * stored() : stored(); }
    /// Turns a general matrix with at least one row whose rows are all equal (same columns and
    /// values, bit for bit) into a shared one; returns whether it did.
    bool share_equal_rows();
    /// The matrix as a general one (a copy; the rows of a shared matrix repeated).
    Csr expanded() const;
};

/// Outcome of a stage-LP solve (mapped from Clp's status codes).
enum class LpStatus { Optimal, Infeasible, Unbounded, Limit, Error };
/// Upper-case name of a status ("OPTIMAL", ...).
const char* to_string(LpStatus s);

/// Minimal process-wide logger.
///
/// `level` filters info and debug messages: 0 shows warnings only, 1 adds info, 2 adds debug.
/// Warnings are always passed to the sink. The sink defaults to stderr and can be replaced; the
/// Python extension installs a sink that forwards to the Python logger "fast_sddp". Logging is
/// thread-safe as long as the sink is (the default sink serializes its output with a mutex).
struct Log {
    static int level;
    /// Receives (level, message) with level 0 = warning, 1 = info, 2 = debug.
    static std::function<void(int, const std::string&)> sink;
    static void info(const std::string& msg);
    static void debug(const std::string& msg);
    static void warn(const std::string& msg);
};

/// Runs f(begin, end, thread_index) over [0, n) split into contiguous chunks, one per thread.
///
/// The chunk size is ceil(n / threads); chunk k covers [k * chunk, min(n, (k + 1) * chunk)) and
/// runs with thread_index k. num_threads <= 0 means default_num_threads(); the thread count is
/// capped at n, and with one thread f runs inline. Chunk 0 runs on the calling thread, the others
/// on persistent worker threads that sleep between calls; a nested or concurrent call (the pool is
/// busy) runs its chunks on freshly created threads instead. A child created by fork() starts its
/// own workers. Exceptions thrown in chunks are caught and the first one (by chunk index) is
/// rethrown on the calling thread after all chunks have finished.
///
/// Callers that want dynamic load balancing call parallel_for(num_threads, num_threads, ...) and
/// hand out work items from a shared atomic counter inside f.
void parallel_for(int n, int num_threads, const std::function<void(int, int, int)>& f);

/// Default thread count: std::thread::hardware_concurrency() (at least 1). On Apple silicon this
/// includes the efficiency cores, which shorten the Brazilian benchmark by a fifth at 8 threads
/// against 4.
int default_num_threads();

/// The p-quantile of the standard normal distribution (Wichura 1988, algorithm AS 241, PPND16:
/// rational approximations with a relative error of about 1e-16): -inf for p = 0, +inf for p = 1,
/// NaN outside [0, 1]. The convergence check uses q = normal_quantile(confidence_level).
double normal_quantile(double p);

/// Sample mean, standard deviation, standard error and size of a series (see stats()).
struct Stats {
    double mean = kNaN;
    double std_dev = kNaN;     ///< sample standard deviation (denominator n - 1); NaN for n < 2
    double std_error = kNaN;   ///< std_dev / sqrt(n); NaN for n < 2
    int n = 0;
};
/// Mean, standard deviation and standard error of `values` (NaN fields for an empty input).
Stats stats(const std::vector<double>& values);

/// printf-style formatting into a std::string.
std::string format(const char* fmt, ...);

}  // namespace fsddp
