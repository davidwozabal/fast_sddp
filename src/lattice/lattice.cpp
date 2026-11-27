// Lattice queries (nearest node, sampling, conditional expectations), the conversion of raw
// counts into probabilities (finalize, derive_probabilities), validation, and the lattice viewed
// as a process (lattice.hpp).
#include "fsddp/lattice.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numeric>
#include <stdexcept>

namespace fsddp {

namespace {

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("Lattice: ") + msg);
}

// The message is formatted only when the check fails (these checks run once per transition entry).
template <class... Args>
void require(bool cond, const char* fmt, Args... args) {
    if (!cond) throw std::runtime_error("Lattice: " + format(fmt, args...));
}

// Csr with `rows` rows and no entries.
Csr empty_csr(int rows) {
    Csr c;
    c.ptr.assign(rows + 1, 0);
    return c;
}

// Inverse-CDF draw over vals[b..e); the last entry absorbs rounding.
int draw(const std::vector<int>& idx, const std::vector<double>& val, int b, int e, Rng& rng) {
    const double u = uniform01(rng);
    double cum = 0.0;
    for (int k = b; k < e; ++k) {
        cum += val[k];
        if (u < cum) return idx[k];
    }
    return idx[e - 1];
}

}  // namespace

int Lattice::num_nodes() const { return std::accumulate(K.begin(), K.end(), 0); }

int Lattice::global_index(int t, int i) const {
    int g = 0;
    for (int s = 0; s < t; ++s) g += K[s];
    return g + i;
}

double Lattice::distance(int t, int i, const double* v) const {
    const double* c = node(t, i);
    double d = 0.0;
    if (distance_weights.empty()) {
        for (int k = 0; k < dim; ++k) d += (c[k] - v[k]) * (c[k] - v[k]);
    } else {
        for (int k = 0; k < dim; ++k) d += distance_weights[k] * (c[k] - v[k]) * (c[k] - v[k]);
    }
    return d;
}

// Partial-distance pruning: the sum over dimensions stops as soon as it reaches the best distance
// found so far; an exact match ends the search.
int Lattice::nearest(int t, const double* v) const {
    const double* c = x[t].data();
    const bool weighted = !distance_weights.empty();
    int best = 0;
    double best_d = kInf;
    for (int i = 0; i < K[t]; ++i, c += dim) {
        double d = 0.0;
        for (int k = 0; k < dim && d < best_d; ++k) {
            const double diff = c[k] - v[k];
            d += weighted ? distance_weights[k] * diff * diff : diff * diff;
        }
        if (d < best_d) {
            best_d = d;
            best = i;
            if (d == 0.0) break;
        }
    }
    return best;
}

int Lattice::sample_root(Rng& rng) const {
    const double u = uniform01(rng);
    double cum = 0.0;
    for (int i = 0; i < K[0]; ++i) {
        cum += prob[0][i];
        if (u < cum) return i;
    }
    return K[0] - 1;
}

int Lattice::sample_next(int t, int i, Rng& rng) const {
    const Csr& c = fwd[t];
    if (c.nnz(i) == 0) throw std::runtime_error(format("Lattice: node (%d, %d) has no successors", t, i));
    return draw(c.idx, c.val, c.begin(i), c.end(i), rng);
}

int Lattice::sample_prev(int t, int i, Rng& rng) const {
    const Csr& c = bwd[t];
    if (c.nnz(i) == 0) throw std::runtime_error(format("Lattice: node (%d, %d) has no predecessors", t, i));
    return draw(c.idx, c.val, c.begin(i), c.end(i), rng);
}

void Lattice::sample_path(int* nodes, Rng& rng) const {
    nodes[0] = sample_root(rng);
    for (int t = 1; t < T; ++t) nodes[t] = sample_next(t - 1, nodes[t - 1], rng);
}

// Entry (t, k): E[x_{t+k} | (t, i)] = sum_j p_ij E[x_{t+k} | (t+1, j)], with x_{t+1, j} for k = 1.
// The entries of the diagonal d = t + k are made from k = 1 up, each from the one below it (from
// the node values of stage d for k = 1), so the diagonal holds the horizons 1 .. n and a request
// makes n+1 .. k; its index has no empty slots, whatever the order of requests. Every value is
// summed over its transition row in order from 0, as a full table of all nodes and horizons would
// sum it, so the values are the same bit for bit. All nodes of a stage with shared rows have the same expectation: one value, stride 0.
const double* Lattice::expected_entry(int t, int k) const {
    auto& diagonals = expected_cache_.diagonals;
    if (diagonals.size() != static_cast<std::size_t>(T)) diagonals.resize(T);
    const int d = t + k;
    std::vector<std::unique_ptr<double[]>>& diag = diagonals[d];
    for (int h = static_cast<int>(diag.size()) + 1; h <= k; ++h) {
        const int s = d - h;
        const double* prev = h == 1 ? x[d].data() : diag[h - 2].get();
        const int prev_stride = h > 1 && fwd[s + 1].shared() ? 0 : dim;
        const Csr& f = fwd[s];
        const int rows = f.shared() ? 1 : K[s];
        auto entry = std::make_unique<double[]>(static_cast<std::size_t>(rows) * dim);   // zeros
        for (int a = 0; a < rows; ++a) {
            double* v = entry.get() + static_cast<std::size_t>(a) * dim;
            for (int e = f.begin(a); e < f.end(a); ++e) {
                const double p = f.val[e];
                const double* w = prev + static_cast<std::size_t>(f.idx[e]) * prev_stride;
                for (int c = 0; c < dim; ++c) v[c] += p * w[c];
            }
        }
        diag.push_back(std::move(entry));
    }
    return diag[k - 1].get();
}

void Lattice::expected(int t, int i, int k, double* out) const {
    if (t < 0 || t >= T || i < 0 || i >= K[t] || k < 1 || t + k > T - 1)
        throw std::runtime_error(format("Lattice: expected(%d, %d, %d) out of range", t, i, k));
    // Entries are never changed or moved once made, so the copy needs no lock.
    const double* v;
    {
        std::lock_guard<std::mutex> lock(expected_cache_.mutex);
        v = expected_entry(t, k);
    }
    if (!fwd[t].shared()) v += static_cast<std::size_t>(i) * dim;
    std::copy(v, v + dim, out);
}

std::size_t Lattice::expected_cache_size() const {
    std::lock_guard<std::mutex> lock(expected_cache_.mutex);
    std::size_t n = 0;
    for (std::size_t d = 0; d < expected_cache_.diagonals.size(); ++d)
        for (std::size_t h = 1; h <= expected_cache_.diagonals[d].size(); ++h)
            n += static_cast<std::size_t>(fwd[d - h].shared() ? 1 : K[d - h]) * dim;
    return n;
}

void Lattice::finalize() {
    // Step 1: structural checks of the raw input.
    require(T >= 1, "T must be at least 1");
    require(static_cast<int>(K.size()) == T && static_cast<int>(x.size()) == T, "K and x must have T entries");
    require(static_cast<int>(fwd.size()) >= T - 1, "fwd must have at least T-1 entries");
    require(distance_weights.empty() || static_cast<int>(distance_weights.size()) == dim,
            "distance weights must be empty or of size dim");
    for (int t = 0; t < T; ++t) {
        require(K[t] >= 1, "stage %d has no nodes", t);
        require(x[t].size() == static_cast<std::size_t>(K[t]) * dim, "x[%d] has wrong size", t);
    }
    for (int t = 0; t + 1 < T; ++t) {
        const Csr& f = fwd[t];
        require(!f.ptr.empty() && f.rows() == K[t], "fwd[%d] has wrong row count", t);
        require(f.ptr[0] == 0 && f.idx.size() == static_cast<std::size_t>(f.ptr.back()) && f.val.size() == f.idx.size(),
                "fwd[%d] has inconsistent array sizes", t);
        require(!f.shared() || f.ptr.size() == 2, "fwd[%d] is shared but stores %zu row pointers", t, f.ptr.size());
        for (std::size_t i = 0; i + 1 < f.ptr.size(); ++i)
            require(f.ptr[i] <= f.ptr[i + 1], "fwd[%d] row pointers are not monotone", t);
        for (int e = 0; e < f.ptr.back(); ++e) {
            require(f.idx[e] >= 0 && f.idx[e] < K[t + 1], "fwd[%d] has a column out of range", t);
            require(f.val[e] >= 0.0 && std::isfinite(f.val[e]), "fwd[%d] has a negative or non-finite weight", t);
        }
    }
    // Step 2: root weights, prob[0] if given, otherwise uniform.
    std::vector<double> root_w(K[0], 1.0);
    if (!prob.empty() && prob[0].size() == static_cast<std::size_t>(K[0])) root_w = prob[0];
    for (double w : root_w) require(w >= 0.0 && std::isfinite(w), "root probabilities must be non-negative");

    // Step 3: forward reachability from roots with positive weight, then backward pruning of nodes
    // without a live child (a node is kept when it lies on a path from a root to a leaf).
    std::vector<std::vector<char>> alive(T);
    for (int t = 0; t < T; ++t) alive[t].assign(K[t], 0);
    for (int i = 0; i < K[0]; ++i) alive[0][i] = root_w[i] > 0.0;
    for (int t = 0; t + 1 < T; ++t) {
        const Csr& f = fwd[t];
        for (int i = 0; i < K[t]; ++i)
            if (alive[t][i])
                for (int e = f.begin(i); e < f.end(i); ++e)
                    if (f.val[e] > 0.0) alive[t + 1][f.idx[e]] = 1;
    }
    for (int t = T - 2; t >= 0; --t) {
        const Csr& f = fwd[t];
        for (int i = 0; i < K[t]; ++i) {
            if (!alive[t][i]) continue;
            bool has_child = false;
            for (int e = f.begin(i); e < f.end(i) && !has_child; ++e) has_child = f.val[e] > 0.0 && alive[t + 1][f.idx[e]];
            alive[t][i] = has_child;
        }
    }

    // Step 4: compact renumbering per stage (order preserved) and the surviving node values.
    std::vector<std::vector<int>> new_index(T);
    std::vector<int> new_K(T, 0);
    for (int t = 0; t < T; ++t) {
        new_index[t].assign(K[t], -1);
        for (int i = 0; i < K[t]; ++i)
            if (alive[t][i]) new_index[t][i] = new_K[t]++;
        require(new_K[t] > 0, "stage %d has no nodes reachable from a root and reaching a leaf", t);
    }

    std::vector<std::vector<double>> new_x(T);
    for (int t = 0; t < T; ++t) {
        new_x[t].resize(static_cast<std::size_t>(new_K[t]) * dim);
        for (int i = 0; i < K[t]; ++i)
            if (new_index[t][i] >= 0)
                std::copy_n(node(t, i), dim, new_x[t].data() + static_cast<std::size_t>(new_index[t][i]) * dim);
    }

    // Step 5: forward transitions, the surviving positive arcs sorted by column, duplicates merged,
    // normalised per row. All surviving rows of a shared matrix are its one row, computed once.
    std::vector<Csr> new_fwd(T);
    for (int t = 0; t + 1 < T; ++t) {
        const Csr& f = fwd[t];
        Csr& g = new_fwd[t];
        g.ptr.assign(1, 0);
        std::vector<std::pair<int, double>> row;
        for (int i = 0; i < K[t]; ++i) {
            if (new_index[t][i] < 0) continue;
            row.clear();
            for (int e = f.begin(i); e < f.end(i); ++e) {
                const int j = new_index[t + 1][f.idx[e]];
                if (f.val[e] > 0.0 && j >= 0) row.emplace_back(j, f.val[e]);
            }
            std::sort(row.begin(), row.end());
            // Merge duplicate columns.
            std::size_t m = 0;
            for (std::size_t r = 0; r < row.size(); ++r) {
                if (m > 0 && row[m - 1].first == row[r].first)
                    row[m - 1].second += row[r].second;
                else
                    row[m++] = row[r];
            }
            row.resize(m);
            double sum = 0.0;
            for (const auto& a : row) sum += a.second;
            for (const auto& a : row) {
                g.idx.push_back(a.first);
                g.val.push_back(a.second / sum);
            }
            g.ptr.push_back(static_cast<int>(g.idx.size()));
            if (f.shared()) break;
        }
        if (f.shared()) g.shared_rows = new_K[t];
    }
    new_fwd[T - 1] = empty_csr(new_K[T - 1]);

    // Step 6: root probabilities (normalised over the surviving roots), then the unconditional
    // probabilities and posteriors.
    std::vector<double> new_root(new_K[0], 0.0);
    double root_sum = 0.0;
    for (int i = 0; i < K[0]; ++i)
        if (new_index[0][i] >= 0) root_sum += root_w[i];
    for (int i = 0; i < K[0]; ++i)
        if (new_index[0][i] >= 0) new_root[new_index[0][i]] = root_w[i] / root_sum;

    K = std::move(new_K);
    x = std::move(new_x);
    fwd = std::move(new_fwd);
    prob.assign(T, {});
    prob[0] = std::move(new_root);
    derive_probabilities();
}

void Lattice::derive_probabilities() {
    // A stage whose transition rows are all equal stores its row once.
    for (int t = 0; t + 1 < T; ++t) fwd[t].share_equal_rows();

    // Unconditional probabilities, stage by stage: P(j at t+1) = sum_i P(i at t) p(i -> j).
    prob.resize(T);
    for (int t = 0; t + 1 < T; ++t) {
        prob[t + 1].assign(K[t + 1], 0.0);
        const Csr& g = fwd[t];
        for (int i = 0; i < K[t]; ++i)
            for (int e = g.begin(i); e < g.end(i); ++e) prob[t + 1][g.idx[e]] += prob[t][i] * g.val[e];
    }

    // Posteriors P(pred | node) = P(pred) p(pred -> node) / P(node), rows ordered by predecessor
    // index. bwd[t] is the transpose of fwd[t-1] (counting sort by column) with each entry weighted
    // by the predecessor's probability, then every row is normalised. When fwd[t-1] is shared and
    // its row reaches every node of stage t, the posterior of every node is P(pred) / sum P(pred),
    // stored as a shared row.
    bwd.assign(T, Csr());
    bwd[0] = empty_csr(K[0]);
    for (int t = 1; t < T; ++t) {
        Csr& b = bwd[t];
        if (fwd[t - 1].shared()) {
            const Csr& g = fwd[t - 1];
            bool reaches_all = g.stored() == K[t];
            for (int e = 0; e < g.stored() && reaches_all; ++e) reaches_all = g.idx[e] == e && g.val[e] > 0.0;
            if (reaches_all) {
                const int n = K[t - 1];
                b.ptr = {0, n};
                b.shared_rows = K[t];
                b.idx.resize(n);
                b.val.resize(n);
                double sum = 0.0;
                for (int j = 0; j < n; ++j) sum += prob[t - 1][j];
                for (int j = 0; j < n; ++j) {
                    b.idx[j] = j;
                    b.val[j] = prob[t - 1][j] / sum;
                }
                continue;
            }
        }
        Csr expanded;
        const Csr& g = fwd[t - 1].shared() ? (expanded = fwd[t - 1].expanded()) : fwd[t - 1];
        b.ptr.assign(K[t] + 1, 0);
        for (int e = 0; e < g.ptr.back(); ++e) ++b.ptr[g.idx[e] + 1];
        for (int i = 0; i < K[t]; ++i) b.ptr[i + 1] += b.ptr[i];
        b.idx.resize(g.ptr.back());
        b.val.resize(g.ptr.back());
        std::vector<int> fill(b.ptr.begin(), b.ptr.end() - 1);
        for (int j = 0; j < K[t - 1]; ++j)
            for (int e = g.begin(j); e < g.end(j); ++e) {
                const int pos = fill[g.idx[e]]++;
                b.idx[pos] = j;
                b.val[pos] = prob[t - 1][j] * g.val[e];
            }
        for (int i = 0; i < K[t]; ++i) {
            double sum = 0.0;
            for (int e = b.begin(i); e < b.end(i); ++e) sum += b.val[e];
            for (int e = b.begin(i); e < b.end(i); ++e) b.val[e] /= sum;
        }
    }
    expected_cache_.clear();
}

void Lattice::validate() const {
    const double tol = 1e-9;
    require(T >= 1 && dim >= 1, "T and dim must be positive");
    require(static_cast<int>(K.size()) == T && static_cast<int>(x.size()) == T && static_cast<int>(prob.size()) == T &&
                static_cast<int>(fwd.size()) == T && static_cast<int>(bwd.size()) == T,
            "K, x, prob, fwd and bwd must have T entries");
    require(names.empty() || static_cast<int>(names.size()) == dim, "names must be empty or of size dim");
    require(distance_weights.empty() || static_cast<int>(distance_weights.size()) == dim,
            "distance weights must be empty or of size dim");
    auto check_csr = [&](const Csr& c, int rows, int cols, bool stochastic, const char* what, int t) {
        require(!c.ptr.empty() && c.rows() == rows, "%s[%d] has %d rows, expected %d", what, t, c.rows(), rows);
        require(c.ptr[0] == 0 && c.idx.size() == static_cast<std::size_t>(c.ptr.back()) && c.val.size() == c.idx.size(),
                "%s[%d] has inconsistent array sizes", what, t);
        require(!c.shared() || c.ptr.size() == 2, "%s[%d] is shared but stores %zu row pointers", what, t, c.ptr.size());
        // The rows of a shared matrix are its one row: checking row 0 checks them all.
        const int checked = c.shared() ? std::min(rows, 1) : rows;
        for (int i = 0; i < checked; ++i) {
            require(c.begin(i) <= c.end(i), "%s[%d] row pointers are not monotone", what, t);
            double sum = 0.0;
            for (int e = c.begin(i); e < c.end(i); ++e) {
                require(c.idx[e] >= 0 && c.idx[e] < cols, "%s[%d] row %d has a column out of range", what, t, i);
                require(c.val[e] >= 0.0, "%s[%d] row %d has a negative probability", what, t, i);
                sum += c.val[e];
            }
            if (stochastic)
                require(std::fabs(sum - 1.0) <= tol, "%s[%d] row %d sums to %.15g", what, t, i, sum);
            else
                require(c.nnz(i) == 0, "%s[%d] must be empty", what, t);
        }
    };
    for (int t = 0; t < T; ++t) {
        require(K[t] >= 1, "stage %d has no nodes", t);
        require(x[t].size() == static_cast<std::size_t>(K[t]) * dim, "x[%d] has wrong size", t);
        require(prob[t].size() == static_cast<std::size_t>(K[t]), "prob[%d] has wrong size", t);
        double sum = 0.0;
        for (double p : prob[t]) {
            require(p >= 0.0, "prob[%d] has a negative entry", t);
            sum += p;
        }
        require(std::fabs(sum - 1.0) <= tol, "prob[%d] sums to %.15g", t, sum);
        check_csr(fwd[t], K[t], t + 1 < T ? K[t + 1] : 0, t + 1 < T, "fwd", t);
        check_csr(bwd[t], K[t], t > 0 ? K[t - 1] : 0, t > 0, "bwd", t);
    }
}

// ---------------------------------------------------------------- LatticeProcess

LatticeProcess::LatticeProcess(std::shared_ptr<const Lattice> lattice) : lattice_(std::move(lattice)) {
    if (!lattice_) throw std::runtime_error("LatticeProcess: null lattice");
}

int LatticeProcess::num_stages() const { return lattice_->T; }
int LatticeProcess::dim() const { return lattice_->dim; }
const std::vector<std::string>& LatticeProcess::names() const { return lattice_->names; }

void LatticeProcess::sample_path(double* path, Rng& rng) const {
    const Lattice& l = *lattice_;
    std::vector<int> nodes(l.T);
    l.sample_path(nodes.data(), rng);
    for (int t = 0; t < l.T; ++t) std::copy_n(l.node(t, nodes[t]), l.dim, path + static_cast<std::size_t>(t) * l.dim);
}

bool LatticeProcess::expected_next(int t, const double* x, double* out) const {
    const Lattice& l = *lattice_;
    if (t < 0 || t + 1 >= l.T) return false;
    l.expected(t, l.nearest(t, x), 1, out);
    return true;
}

bool LatticeProcess::initial_mean(double* out) const {
    const Lattice& l = *lattice_;
    std::fill_n(out, l.dim, 0.0);
    for (int r = 0; r < l.K[0]; ++r)
        for (int d = 0; d < l.dim; ++d) out[d] += l.prob[0][r] * l.node(0, r)[d];
    return true;
}

}  // namespace fsddp
