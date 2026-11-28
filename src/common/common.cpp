// Implementation of common.hpp: the logger, the persistent worker pool behind parallel_for, and the
// small statistics helpers used by the stopping rule (random streams: random.cpp).
#include "fsddp/common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <mutex>
#include <thread>

#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace fsddp {

bool Csr::share_equal_rows() {
    if (shared()) return false;
    const int n = rows();
    if (n < 1) return false;
    const int len = nnz(0);
    for (int r = 1; r < n; ++r) {
        if (nnz(r) != len) return false;
        const int b = ptr[r];
        if (!std::equal(idx.begin() + b, idx.begin() + b + len, idx.begin())) return false;
        // Bitwise comparison: a shared row must reproduce every row exactly.
        if (len > 0 && std::memcmp(val.data() + b, val.data(), sizeof(double) * static_cast<std::size_t>(len)) != 0)
            return false;
    }
    idx.resize(len);
    idx.shrink_to_fit();
    val.resize(len);
    val.shrink_to_fit();
    ptr = {0, len};
    shared_rows = n;
    return true;
}

Csr Csr::expanded() const {
    if (!shared()) return *this;
    Csr c;
    const int len = stored();
    c.ptr.resize(static_cast<std::size_t>(shared_rows) + 1);
    c.idx.reserve(static_cast<std::size_t>(shared_rows) * len);
    c.val.reserve(static_cast<std::size_t>(shared_rows) * len);
    for (int r = 0; r <= shared_rows; ++r) c.ptr[r] = r * len;
    for (int r = 0; r < shared_rows; ++r) {
        c.idx.insert(c.idx.end(), idx.begin(), idx.end());
        c.val.insert(c.val.end(), val.begin(), val.end());
    }
    return c;
}

const char* to_string(LpStatus s) {
    switch (s) {
        case LpStatus::Optimal: return "OPTIMAL";
        case LpStatus::Infeasible: return "INFEASIBLE";
        case LpStatus::Unbounded: return "UNBOUNDED";
        case LpStatus::Limit: return "LIMIT";
        case LpStatus::Error: return "ERROR";
    }
    return "UNKNOWN";
}

int Log::level = 1;
// Default sink: one line per message on stderr, serialized by a mutex.
std::function<void(int, const std::string&)> Log::sink = [](int lvl, const std::string& msg) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    std::cerr << (lvl == 0 ? "[WARN] " : lvl == 1 ? "[INFO] " : "[DEBUG] ") << msg << std::endl;
};

void Log::info(const std::string& msg) { if (level >= 1 && sink) sink(1, msg); }
void Log::debug(const std::string& msg) { if (level >= 2 && sink) sink(2, msg); }
void Log::warn(const std::string& msg) { if (sink) sink(0, msg); }

namespace {

// Runs job(k) for chunk indices k = 0 .. n-1 on freshly created threads (chunk 0 on the caller).
// Used when the persistent pool is busy (nested or concurrent parallel_for calls).
void run_on_new_threads(int n, const std::function<void(int)>& job) {
    std::vector<std::thread> threads;
    threads.reserve(n - 1);
    for (int k = 1; k < n; ++k) threads.emplace_back(job, k);
    job(0);
    for (auto& t : threads) t.join();
}

// Persistent worker threads for parallel_for. Worker w (1-based) runs chunk w of a round; the
// caller runs chunk 0 and waits until every chunk of the round has finished. Workers sleep on a
// condition variable between rounds, so a round costs one wake-up per worker instead of a thread
// creation and a join. One round runs at a time: a second caller (another thread, or a chunk of
// the running round calling parallel_for again) finds the pool busy and falls back to new threads.
// The job must not throw (parallel_for's job catches every exception of its chunk).
class WorkerPool {
public:
    // Returns false (nothing run) when another round is in progress.
    bool run(int n, const std::function<void(int)>& job) {
        bool expected = false;
        if (!busy_.compare_exchange_strong(expected, true, std::memory_order_acquire)) return false;
        struct Release {
            std::atomic<bool>& flag;
            ~Release() { flag.store(false, std::memory_order_release); }
        } release{busy_};
        {
            std::lock_guard<std::mutex> lock(mu_);
            while (static_cast<int>(workers_.size()) < n - 1) {
                const int w = static_cast<int>(workers_.size()) + 1;
                workers_.emplace_back([this, w] { work(w); });
            }
            job_ = &job;
            chunks_ = n;
            pending_ = n - 1;
            ++round_;
        }
        wake_.notify_all();
        job(0);
        std::unique_lock<std::mutex> lock(mu_);
        done_.wait(lock, [this] { return pending_ == 0; });
        job_ = nullptr;
        return true;
    }

private:
    void work(int w) {
        std::uint64_t seen = 0;
        for (;;) {
            const std::function<void(int)>* job;
            {
                std::unique_lock<std::mutex> lock(mu_);
                wake_.wait(lock, [&] { return round_ != seen; });
                seen = round_;
                if (w >= chunks_) continue;   // not needed in this round
                job = job_;
            }
            (*job)(w);
            std::lock_guard<std::mutex> lock(mu_);
            if (--pending_ == 0) done_.notify_one();
        }
    }

    std::atomic<bool> busy_{false};      // set by the caller for the whole round
    std::mutex mu_;                      // guards the round state below
    std::condition_variable wake_, done_;
    std::vector<std::thread> workers_;   // never joined: the pool lives until the process ends
    const std::function<void(int)>* job_ = nullptr;
    int chunks_ = 0;                     // chunks of the current round (workers 1 .. chunks_-1 take part)
    int pending_ = 0;                    // worker chunks of the current round not finished yet
    std::uint64_t round_ = 0;
};

// The process's pool, created on first use and never destroyed (workers may still be parked when
// static destructors run). A child process created by fork() has none of the parent's threads,
// and the parent's pool may have been in any state (a mutex held, a round in progress) at the
// fork: the child forgets it (leaks it) and creates its own on first use.
std::atomic<WorkerPool*> g_pool{nullptr};

#if !defined(_WIN32)
void forget_pool_in_child() { g_pool.store(nullptr, std::memory_order_relaxed); }
#endif

WorkerPool& worker_pool() {
    WorkerPool* pool = g_pool.load(std::memory_order_acquire);
    if (pool) return *pool;
#if !defined(_WIN32)
    static const bool registered = (::pthread_atfork(nullptr, nullptr, forget_pool_in_child), true);
    (void)registered;
#endif
    WorkerPool* fresh = new WorkerPool();
    if (g_pool.compare_exchange_strong(pool, fresh, std::memory_order_acq_rel)) return *fresh;
    delete fresh;   // another thread installed its pool first (no workers were started in ours)
    return *pool;
}

}  // namespace

void parallel_for(int n, int num_threads, const std::function<void(int, int, int)>& f) {
    // Thread count: default when not given, at most one thread per item, at least one.
    if (n <= 0) return;
    if (num_threads <= 0) num_threads = default_num_threads();
    num_threads = std::max(1, std::min(num_threads, n));
    if (num_threads == 1) {
        f(0, n, 0);
        return;
    }
    // Chunk k covers [k * chunk, min(n, (k + 1) * chunk)); its exception (if any) is kept in
    // errors[k] and rethrown here once every chunk has finished.
    std::vector<std::exception_ptr> errors(num_threads);
    const int chunk = (n + num_threads - 1) / num_threads;
    const std::function<void(int)> job = [&](int k) {
        const int b = k * chunk, e = std::min(n, b + chunk);
        try {
            if (b < e) f(b, e, k);
        } catch (...) {
            errors[k] = std::current_exception();
        }
    };
    if (!worker_pool().run(num_threads, job)) run_on_new_threads(num_threads, job);
    for (auto& err : errors)
        if (err) std::rethrow_exception(err);
}

int default_num_threads() { return std::max(1, static_cast<int>(std::thread::hardware_concurrency())); }

// Wichura, "Algorithm AS 241: The percentage points of the normal distribution", Applied
// Statistics 37 (1988), PPND16: a rational function of q = p - 0.5 in the center (|q| <= 0.425)
// and of r = sqrt(-log(min(p, 1 - p))) in the tails (r <= 5 and beyond), with the coefficients
// of the paper.
double normal_quantile(double p) {
    if (!(p >= 0.0 && p <= 1.0)) return kNaN;
    if (p == 0.0) return -kInf;
    if (p == 1.0) return kInf;
    const double q = p - 0.5;
    if (std::fabs(q) <= 0.425) {
        const double r = 0.180625 - q * q;
        return q *
               (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r +
                    45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r +
                 133.14166789178437745) * r + 3.387132872796366608) /
               (((((((5226.495278852545925 * r + 28729.085735721942674) * r + 39307.89580009271061) * r +
                    21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r +
                 42.313330701600911252) * r + 1.0);
    }
    double r = std::sqrt(-std::log(q < 0.0 ? p : 1.0 - p));
    double v;
    if (r <= 5.0) {
        r -= 1.6;
        v = (((((((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r + 0.24178072517745061177) * r +
                 1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r +
              4.6303378461565452959) * r + 1.42343711074968357734) /
            (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r +
                 0.14810397642748007459) * r + 0.68976733498510000455) * r + 1.6763848301838038494) * r +
              2.05319162663775882187) * r + 1.0);
    } else {
        r -= 5.0;
        v = (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r +
                 0.026532189526576123093) * r + 0.29656057182850489123) * r + 1.7848265399172913358) * r +
              5.4637849111641143699) * r + 6.6579046435011037772) /
            (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r +
                 7.868691311456132591e-4) * r + 0.0148753612908506148525) * r + 0.13692988092273580531) * r +
              0.59983220655588793769) * r + 1.0);
    }
    return q < 0.0 ? -v : v;
}

Stats stats(const std::vector<double>& values) {
    Stats s;
    s.n = static_cast<int>(values.size());
    if (s.n == 0) return s;
    double sum = 0.0;
    for (double v : values) sum += v;
    s.mean = sum / s.n;
    if (s.n > 1) {
        double ss = 0.0;
        for (double v : values) ss += (v - s.mean) * (v - s.mean);
        s.std_dev = std::sqrt(ss / (s.n - 1));
        s.std_error = s.std_dev / std::sqrt(static_cast<double>(s.n));
    }
    return s;
}

std::string format(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    va_list copy;
    va_copy(copy, args);
    const int n = std::vsnprintf(nullptr, 0, fmt, copy);
    va_end(copy);
    std::string s(n > 0 ? n : 0, '\0');
    if (n > 0) std::vsnprintf(&s[0], s.size() + 1, fmt, args);
    va_end(args);
    return s;
}

}  // namespace fsddp
