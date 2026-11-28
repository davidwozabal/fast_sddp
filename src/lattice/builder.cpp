// Lattice construction (build_lattice, lattice.hpp): streaming k-means node placement per stage
// and transition estimation by counting nearest-node arcs along sample paths, with one shared row
// per stage for stagewise independent processes. The four phases are
// marked in build_lattice below.
#include "fsddp/lattice.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <utility>

namespace fsddp {

namespace {

// Purpose code of the builder's random stream (make_rng).
constexpr std::uint64_t kBuilderPurpose = 0x1a7715ceULL;

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Generates n paths of the process sequentially with rng into buf (n x Tp x dim, Tp the
// process's stage count). A non-finite value in the first T stages (the lattice's) is an error: it
// would turn node coordinates into NaN without any notice. It comes from the model (for example a
// geometric autoregressive model whose errors can be zero or negative, so that the next stage
// takes the logarithm of a non-positive value), so it is reported, not repaired.
void generate_paths(const MarkovProcess& process, int n, int T, std::vector<double>& buf, Rng& rng) {
    const int dim = process.dim();
    const std::size_t len = static_cast<std::size_t>(process.num_stages()) * dim;
    buf.resize(static_cast<std::size_t>(n) * len);
    for (int p = 0; p < n; ++p) {
        double* path = buf.data() + p * len;
        process.sample_path(path, rng);
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < dim; ++d) {
                const double v = path[static_cast<std::size_t>(t) * dim + d];
                if (!std::isfinite(v))
                    throw std::runtime_error(format(
                        "build_lattice: the process gave the non-finite value %g for '%s' at stage %d of a sample "
                        "path; a lattice needs finite values (a geometric model needs positive errors, for "
                        "example a lognormal distribution)",
                        v, process.names()[d].c_str(), t));
            }
    }
}

// Per-node state of the stochastic-approximation phase at one stage.
struct StageSa {
    std::vector<long long> count;   // updates per node
    std::vector<double> hbar;       // running diagonal Hessian average per node and dimension (Fourth)
};

// Moves the nearest center towards v. The initial center counts as the first observation, so the
// k-th update uses step 1/(k+1). Squared: c += (v - c) / (k + 1), the running mean of the values
// assigned to the center. Fourth: one diagonal Newton step on (v - c)^4 per dimension, with the
// curvature averaged over the updates (hbar) and skipped while it is not positive and finite.
void sa_update(Lattice& lat, int t, const double* v, Distance distance, StageSa& sa) {
    const int j = lat.nearest(t, v);
    double* c = lat.x[t].data() + static_cast<std::size_t>(j) * lat.dim;
    const double step = 1.0 / static_cast<double>(++sa.count[j] + 1);
    if (distance == Distance::Squared) {
        for (int d = 0; d < lat.dim; ++d) c[d] += step * (v[d] - c[d]);
        return;
    }
    double* hbar = sa.hbar.data() + static_cast<std::size_t>(j) * lat.dim;
    for (int d = 0; d < lat.dim; ++d) {
        const double diff = v[d] - c[d];
        const double g = diff * diff * diff;
        const double h = 3.0 * diff * diff;
        hbar[d] += step * (h - hbar[d]);
        if (std::isfinite(hbar[d]) && hbar[d] > 0.0) c[d] += step * g / hbar[d];
    }
}

// Sparse arc counts of one row: (child, count), linear scan (rows are short).
using ArcRow = std::vector<std::pair<int, long long>>;

void add_arc(ArcRow& row, int j) {
    for (auto& a : row)
        if (a.first == j) {
            ++a.second;
            return;
        }
    row.emplace_back(j, 1);
}

}  // namespace

Lattice build_lattice(const MarkovProcess& process, int num_stages, const LatticeBuilderOptions& options) {
    const int T = num_stages;
    const int dim = process.dim();
    const int Tp = process.num_stages();
    if (T < 1 || T > Tp)
        throw std::runtime_error(format("build_lattice: num_stages %d must be in [1, %d]", T, Tp));
    if (dim < 1) throw std::runtime_error("build_lattice: process has no state variables");

    std::vector<int> K = options.nodes_per_stage;
    if (K.empty()) {
        if (options.default_nodes < 1) throw std::runtime_error("build_lattice: default_nodes must be positive");
        K.assign(T, options.default_nodes);
        K[0] = 1;
    }
    if (static_cast<int>(K.size()) != T)
        throw std::runtime_error(format("build_lattice: nodes_per_stage has %d entries, expected %d", (int)K.size(), T));
    for (int t = 0; t < T; ++t)
        if (K[t] < 1) throw std::runtime_error(format("build_lattice: stage %d needs at least one node", t));
    if (!options.distance_weights.empty() && static_cast<int>(options.distance_weights.size()) != dim)
        throw std::runtime_error("build_lattice: distance weights must be empty or of size dim");
    for (double w : options.distance_weights)
        if (!(w >= 0.0)) throw std::runtime_error("build_lattice: distance weights must be non-negative");
    if (options.placement_sample_size < 0 || options.transition_sample_size < 1)
        throw std::runtime_error("build_lattice: sample sizes must be positive");

    const int threads = options.num_threads > 0 ? options.num_threads : default_num_threads();
    const int chunk = std::max(1, options.chunk_paths);
    const std::uint64_t seed = options.seed != 0 ? options.seed : (static_cast<std::uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}();
    Rng rng = make_rng(seed, kBuilderPurpose, 0);
    const std::size_t path_len = static_cast<std::size_t>(Tp) * dim;

    Lattice lat;
    lat.T = T;
    lat.dim = dim;
    lat.names = process.names();
    lat.K = K;
    lat.distance_weights = options.distance_weights;
    lat.x.resize(T);

    // Phase 1, initial centers: node (t, j) is the stage-t value of sample path j.
    const int kmax = *std::max_element(K.begin(), K.end());
    std::vector<double> buf;
    generate_paths(process, kmax, T, buf, rng);
    for (int t = 0; t < T; ++t) {
        lat.x[t].resize(static_cast<std::size_t>(K[t]) * dim);
        for (int j = 0; j < K[t]; ++j)
            std::copy_n(buf.data() + j * path_len + static_cast<std::size_t>(t) * dim, dim,
                        lat.x[t].data() + static_cast<std::size_t>(j) * dim);
    }

    // Phase 2, stochastic approximation: chunks of paths are generated sequentially, then the
    // stages are updated in parallel (each stage's centers see the paths in the same order for any
    // thread count).
    auto start = std::chrono::steady_clock::now();
    Log::info(format("Lattice: placing nodes (%d paths)...", options.placement_sample_size));
    std::vector<StageSa> sa(T);
    for (int t = 0; t < T; ++t) {
        sa[t].count.assign(K[t], 0);
        if (options.distance_measure == Distance::Fourth) sa[t].hbar.assign(static_cast<std::size_t>(K[t]) * dim, 1.0);
    }
    for (int done = 0; done < options.placement_sample_size;) {
        const int n = std::min(chunk, options.placement_sample_size - done);
        generate_paths(process, n, T, buf, rng);
        parallel_for(T, threads, [&](int b, int e, int) {
            for (int t = b; t < e; ++t)
                for (int p = 0; p < n; ++p)
                    sa_update(lat, t, buf.data() + p * path_len + static_cast<std::size_t>(t) * dim, options.distance_measure, sa[t]);
        });
        done += n;
    }
    Log::info(format("Lattice: nodes placed (%.3f seconds)", seconds_since(start)));

    // Phase 3, transition estimation: nearest node of every path and stage (paths in parallel),
    // then arc and visit counts per stage (stages in parallel). Counts are integers, so the result
    // does not depend on the thread count.
    start = std::chrono::steady_clock::now();
    Log::info(format("Lattice: counting transitions (%d paths)...", options.transition_sample_size));
    // A stagewise independent process needs the visit counts only (phase 4).
    const bool independent = process.is_stagewise_independent();
    std::vector<std::vector<ArcRow>> arcs(T);            // arcs[t][i]: counts of (t, i) -> (t+1, j)
    std::vector<std::vector<long long>> visits(T);
    for (int t = 0; t < T; ++t) {
        arcs[t].assign(K[t], ArcRow());
        visits[t].assign(K[t], 0);
    }
    std::vector<int> assign;
    std::vector<double> path_dist;
    double total_dist = 0.0;
    for (int done = 0; done < options.transition_sample_size;) {
        const int n = std::min(chunk, options.transition_sample_size - done);
        generate_paths(process, n, T, buf, rng);
        assign.resize(static_cast<std::size_t>(n) * T);
        path_dist.assign(n, 0.0);
        parallel_for(n, threads, [&](int b, int e, int) {
            for (int p = b; p < e; ++p)
                for (int t = 0; t < T; ++t) {
                    const double* v = buf.data() + p * path_len + static_cast<std::size_t>(t) * dim;
                    const int i = lat.nearest(t, v);
                    assign[static_cast<std::size_t>(p) * T + t] = i;
                    path_dist[p] += lat.distance(t, i, v);
                }
        });
        parallel_for(T, threads, [&](int b, int e, int) {
            for (int t = b; t < e; ++t)
                for (int p = 0; p < n; ++p) {
                    const int i = assign[static_cast<std::size_t>(p) * T + t];
                    ++visits[t][i];
                    if (!independent && t + 1 < T) add_arc(arcs[t][i], assign[static_cast<std::size_t>(p) * T + t + 1]);
                }
        });
        for (int p = 0; p < n; ++p) total_dist += path_dist[p];
        done += n;
    }

    // Phase 4: counts become the raw input of finalize(): fwd values are arc counts, prob[0] root
    // visits (prob[t] for t > 0 is recomputed by finalize). For a stagewise independent process
    // every node of stage t gets the same row, the visits of the stage-(t+1) nodes (the column
    // totals of the arc counts), stored once as a shared row, so that all nodes of a stage have the
    // same successor distribution; nodes without visits get weight 0 there and are dropped by
    // finalize() as unreachable.
    lat.fwd.resize(T);
    lat.prob.resize(T);
    for (int t = 0; t < T; ++t) {
        Csr& f = lat.fwd[t];
        f.ptr.assign(1, 0);
        if (independent && t + 1 < T) {
            for (int j = 0; j < K[t + 1]; ++j)
                if (visits[t + 1][j] > 0) {
                    f.idx.push_back(j);
                    f.val.push_back(static_cast<double>(visits[t + 1][j]));
                }
            f.ptr.push_back(static_cast<int>(f.idx.size()));
            f.shared_rows = K[t];
        } else {
            for (int i = 0; i < K[t]; ++i) {
                ArcRow& row = arcs[t][i];
                std::sort(row.begin(), row.end());
                for (const auto& a : row) {
                    f.idx.push_back(a.first);
                    f.val.push_back(static_cast<double>(a.second));
                }
                f.ptr.push_back(static_cast<int>(f.idx.size()));
            }
        }
        lat.prob[t].assign(visits[t].begin(), visits[t].end());
    }
    Log::info(format("Lattice: transitions counted, mean quantization distance %.6g (%.3f seconds)",
                     total_dist / options.transition_sample_size, seconds_since(start)));

    const int before = lat.num_nodes();
    lat.finalize();
    lat.validate();
    long long num_arcs = 0;
    for (int t = 0; t + 1 < T; ++t) num_arcs += lat.fwd[t].entries();
    Log::info(format("Lattice: %d stages, %d nodes, %lld arcs, dropped %d nodes", T, lat.num_nodes(), num_arcs,
                     before - lat.num_nodes()));
    return lat;
}

}  // namespace fsddp
