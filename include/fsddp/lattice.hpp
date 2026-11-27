// Scenario lattice: a discretisation of a Markov process into a time-inhomogeneous Markov chain
// with K_t nodes at stage t, and its construction from sample paths.
//
// Architecture: the SDDP iteration (sddp.hpp) keeps one value function (cut pool) per lattice
// node, or one per stage when the stage's transition rows are shared (share_cuts). A node's values determine the random coefficients of the stage LP at that node, and the
// forward transition probabilities weight the children's cuts when a node's cut is computed in the
// backward pass. States that are not nodes (forward passes on the original process, policy
// evaluation) use the value function of the nearest node. build_lattice places the nodes by
// streaming k-means over sample paths and estimates the transitions by counting.
// Binary lattice files are in persist.hpp.
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "fsddp/common.hpp"
#include "fsddp/process.hpp"

namespace fsddp {

/// Scenario lattice stored as structure of arrays per stage.
///
/// Node (t, i), 0 <= i < K[t], has the state values node(t, i) (dim values), the unconditional
/// probability prob[t][i], forward transitions fwd[t] (row i: successors at stage t+1 with their
/// conditional probabilities) and posteriors bwd[t] (row i: predecessors at stage t-1 with
/// P(predecessor | node)). Invariants after finalize() (checked by validate()): every stage has at
/// least one node, prob[t] sums to 1, every row of fwd[t] (t < T-1) and of bwd[t] (t > 0) sums to
/// 1, fwd[T-1] and bwd[0] are empty, and every node is reachable from a root and reaches a leaf.
struct Lattice {
    int T = 0;                                ///< number of stages
    int dim = 0;                              ///< state dimension
    std::vector<std::string> names;           ///< state names (empty or dim entries)
    std::vector<int> K;                       // nodes per stage
    std::vector<std::vector<double>> x;       // x[t]: K_t * dim node values, row-major
    std::vector<std::vector<double>> prob;    // prob[t]: unconditional probability per node
    std::vector<Csr> fwd;                     // fwd[t], t < T-1: K_t x K_{t+1}, rows sum to 1
    std::vector<Csr> bwd;                     // bwd[t], t > 0: K_t x K_{t-1}, posterior rows sum to 1
    std::vector<double> distance_weights;     // per-dimension distance weights (empty = all 1)

    /// Values of node (t, i) (dim entries).
    const double* node(int t, int i) const { return x[t].data() + static_cast<std::size_t>(i) * dim; }
    /// Total number of nodes over all stages.
    int num_nodes() const;
    /// Running node index used by the Python layer and JSON export: sum_{s<t} K_s + i.
    int global_index(int t, int i) const;

    /// Squared weighted Euclidean distance between node (t, i) and v.
    double distance(int t, int i, const double* v) const;
    /// Index of the nearest node at stage t (brute force with partial-distance pruning; ties go to
    /// the lower index).
    int nearest(int t, const double* v) const;

    /// Draws a root node with the probabilities prob[0].
    int sample_root(Rng& rng) const;
    /// Draws a successor of node (t, i) with the transition probabilities fwd[t]; t < T-1.
    int sample_next(int t, int i, Rng& rng) const;
    /// Draws a predecessor of node (t, i) with the posteriors bwd[t]; t > 0.
    int sample_prev(int t, int i, Rng& rng) const;
    /// Samples a path of node indices: nodes[t] for t = 0..T-1.
    void sample_path(int* nodes, Rng& rng) const;

    /// E[x_{t+k} | node (t, i)] by recursion over transitions (k >= 1, t + k <= T-1). Cached per
    /// (t, k) for all nodes of stage t on first request, with the entries (t+1, k-1), ...,
    /// (t+k-1, 1) the recursion needs; one value per stage with shared transition rows.
    /// Thread-safe.
    void expected(int t, int i, int k, double* out) const;
    /// Number of doubles held by the cache of expected() (for tests of its memory use).
    std::size_t expected_cache_size() const;

    /// Converts raw counts into probabilities. Input: fwd[t].val holds
    /// non-negative arc weights (counts), prob[0] optional non-negative root weights (uniform when
    /// absent). Steps: drop the nodes not reachable from a root with positive weight or not
    /// reaching a leaf (with their arcs) and renumber the rest in order, merge duplicate arcs and
    /// normalise each row of fwd, normalise the root weights, then derive_probabilities().
    void finalize();
    /// Computes prob[t] for t >= 1 from prob[0] and the forward transitions, and the posteriors bwd,
    /// without pruning or normalising fwd and prob[0]. finalize() ends with it; load_lattice
    /// (persist.hpp) applies it to the stored root probabilities and transitions, which reproduces
    /// the saved lattice bit for bit.
    void derive_probabilities();
    /// Consistency checks (sizes, ranges, probabilities summing to 1 within 1e-9); throws on violation.
    void validate() const;

private:
    // Cache of expected() (lattice.cpp), by diagonal t + k: diagonals[t + k][k-1] holds
    // E[x_{t+k} | (t, i)] at i * stride for the nodes i of stage t (stride 0, one value for all
    // nodes, when fwd[t] is shared, else dim). A diagonal holds the horizons 1 .. size(), made in
    // that order. Entries are immutable and keep their address until clear(); a copied (or moved)
    // cache starts empty, so the lattice stays copyable.
    struct ExpectationCache {
        std::mutex mutex;
        std::vector<std::vector<std::unique_ptr<double[]>>> diagonals;
        ExpectationCache() = default;
        ExpectationCache(const ExpectationCache&) noexcept {}
        ExpectationCache& operator=(const ExpectationCache&) {
            clear();
            return *this;
        }
        void clear() {
            std::lock_guard<std::mutex> lock(mutex);
            diagonals.clear();
        }
    };
    // Entry (t, k), made with the missing horizons below it on its diagonal; the cache's lock held.
    const double* expected_entry(int t, int k) const;
    mutable ExpectationCache expected_cache_;
};

/// A lattice viewed as a MarkovProcess: a path is the sequence of node values along a sampled
/// node path, and expected_next uses the nearest node's transitions.
class LatticeProcess : public MarkovProcess {
public:
    explicit LatticeProcess(std::shared_ptr<const Lattice> lattice);
    int num_stages() const override;
    int dim() const override;
    const std::vector<std::string>& names() const override;
    void sample_path(double* path, Rng& rng) const override;
    bool expected_next(int t, const double* x, double* out) const override;
    /// Root values weighted by the root probabilities.
    bool initial_mean(double* out) const override;
    const Lattice& lattice() const { return *lattice_; }
private:
    std::shared_ptr<const Lattice> lattice_;
};

/// Loss minimised when nodes are placed: squared (k-means, the default) or fourth power of the
/// distance between a sample value and its nearest node.
enum class Distance { Squared, Fourth };

/// Options of build_lattice.
struct LatticeBuilderOptions {
    std::vector<int> nodes_per_stage;         // size T, or empty = default_nodes per stage with K_0 = 1
    int default_nodes = 100;
    int placement_sample_size = 100000;       // paths for node placement
    int transition_sample_size = 100000;      // paths for transition counting
    Distance distance_measure = Distance::Squared;
    std::vector<double> distance_weights;     // per dimension, empty = 1
    int num_threads = 0;                      // 0 = hardware concurrency
    std::uint64_t seed = 0;                   // 0 = random device
    int chunk_paths = 1024;                   // paths generated per chunk in both phases
};

/// Builds a lattice for the first num_stages stages of `process` (the "diffusion" method):
///  1. initial node values: node (t, j) starts at stage t of sample path j;
///  2. node placement by stochastic approximation over options.placement_sample_size paths: every
///     sample value moves its nearest node towards it (streaming k-means for Squared, a diagonal
///     Newton step for Fourth);
///  3. transition counting over options.transition_sample_size fresh paths: each path is mapped
///     to its nearest nodes, and the arcs between consecutive nodes are counted. For a stagewise
///     independent process (MarkovProcess::is_stagewise_independent) every node of a stage gets
///     the same row instead, the visit counts of the next stage's nodes;
///  4. Lattice::finalize() turns the counts into probabilities.
/// Paths are generated sequentially from one random stream (processes need not be thread-safe);
/// the stages (phase 2) and paths (phase 3) are processed in parallel, and the result does not
/// depend on the number of threads.
Lattice build_lattice(const MarkovProcess& process, int num_stages, const LatticeBuilderOptions& options);

}  // namespace fsddp
