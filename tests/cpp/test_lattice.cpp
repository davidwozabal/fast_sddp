// Tests for lattice queries, finalization and the DIFFUSION builder.
#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

#include "fsddp/lattice.hpp"
#include "testing.hpp"

using namespace fsddp;

namespace {

// Gaussian random walk x_0 = 0, x_{t+1} = x_t + N(0, 1).
AutoregressiveModel random_walk(int T) {
    auto eps = std::make_shared<NormalDist>(NormalDist::diagonal({0.0}, {1.0}));
    return AutoregressiveModel(T, {"x"}, AutoregressiveModel::Kind::Linear, {{{0.0}, {1.0}, eps}}, 0, {0.0});
}

LatticeBuilderOptions options(std::vector<int> K, int paths, int threads, std::uint64_t seed) {
    LatticeBuilderOptions o;
    o.nodes_per_stage = std::move(K);
    o.placement_sample_size = paths;
    o.transition_sample_size = paths;
    o.num_threads = threads;
    o.seed = seed;
    return o;
}

double normal_cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }

// Voronoi cell [lo, hi) of node i at stage t of a one-dimensional lattice.
void cell(const Lattice& l, int t, int i, double& lo, double& hi) {
    const double v = l.node(t, i)[0];
    lo = -kInf;
    hi = kInf;
    for (int j = 0; j < l.K[t]; ++j) {
        const double w = l.node(t, j)[0];
        if (w < v) lo = std::max(lo, 0.5 * (v + w));
        if (w > v) hi = std::min(hi, 0.5 * (v + w));
    }
}

double fwd_prob(const Lattice& l, int t, int i, int j) {
    const Csr& f = l.fwd[t];
    for (int e = f.begin(i); e < f.end(i); ++e)
        if (f.idx[e] == j) return f.val[e];
    return 0.0;
}

// A finalized lattice with K[t] nodes of dim random values per stage and random transition weights
// (about 30 % of the arcs zero, column 0 always positive); every node of a stage in `shared` has
// the same row (stored once by finalize()).
Lattice random_lattice(int dim, const std::vector<int>& K, const std::vector<int>& shared, std::uint64_t seed) {
    Rng rng = make_rng(seed, 0, 0);
    Lattice l;
    l.T = static_cast<int>(K.size());
    l.dim = dim;
    l.K = K;
    l.x.resize(l.T);
    for (int t = 0; t < l.T; ++t) {
        l.x[t].resize(static_cast<std::size_t>(K[t]) * dim);
        for (double& v : l.x[t]) v = t + 3.0 * standard_normal(rng);
    }
    l.fwd.resize(l.T);
    for (int t = 0; t + 1 < l.T; ++t) {
        const bool same = std::find(shared.begin(), shared.end(), t) != shared.end();
        Csr& f = l.fwd[t];
        f.ptr = {0};
        std::vector<double> row(K[t + 1]);
        for (int i = 0; i < K[t]; ++i) {
            if (i == 0 || !same)
                for (int j = 0; j < K[t + 1]; ++j) row[j] = j > 0 && uniform01(rng) < 0.3 ? 0.0 : 0.1 + uniform01(rng);
            for (int j = 0; j < K[t + 1]; ++j) {
                f.idx.push_back(j);
                f.val.push_back(row[j]);
            }
            f.ptr.push_back(static_cast<int>(f.idx.size()));
        }
    }
    l.fwd[l.T - 1].ptr.assign(K[l.T - 1] + 1, 0);
    l.finalize();
    l.validate();
    return l;
}

// E[x_{t+k} | (t, i)] for all stages, horizons and nodes by the backward recursion over the
// transition matrices (shared ones expanded), each row summed in order from 0 as in
// Lattice::expected: ref[t][k - 1][i * dim + d].
std::vector<std::vector<std::vector<double>>> recursion_reference(const Lattice& l) {
    std::vector<std::vector<std::vector<double>>> ref(l.T);
    for (int t = l.T - 2; t >= 0; --t) {
        const Csr f = l.fwd[t].expanded();
        ref[t].resize(l.T - 1 - t);
        for (int k = 1; t + k <= l.T - 1; ++k) {
            const std::vector<double>& next = k == 1 ? l.x[t + 1] : ref[t + 1][k - 2];
            std::vector<double>& v = ref[t][k - 1];
            v.assign(static_cast<std::size_t>(l.K[t]) * l.dim, 0.0);
            for (int i = 0; i < l.K[t]; ++i)
                for (int e = f.begin(i); e < f.end(i); ++e)
                    for (int d = 0; d < l.dim; ++d) v[i * l.dim + d] += f.val[e] * next[f.idx[e] * l.dim + d];
        }
    }
    return ref;
}

// E[x_{t+k} | (t, i)] from the distribution of the node k stages ahead, propagated forward through
// the transition matrices (another summation order than the recursion).
std::vector<double> forward_expectation(const Lattice& l, int t, int i, int k) {
    std::vector<double> p(l.K[t], 0.0);
    p[i] = 1.0;
    for (int s = t; s < t + k; ++s) {
        const Csr& f = l.fwd[s];
        std::vector<double> q(l.K[s + 1], 0.0);
        for (int a = 0; a < l.K[s]; ++a)
            for (int e = f.begin(a); e < f.end(a); ++e) q[f.idx[e]] += p[a] * f.val[e];
        p = std::move(q);
    }
    std::vector<double> m(l.dim, 0.0);
    for (int j = 0; j < l.K[t + k]; ++j)
        for (int d = 0; d < l.dim; ++d) m[d] += p[j] * l.node(t + k, j)[d];
    return m;
}

// Every valid (t, i, k) of expected() in a random order.
struct Query {
    int t, i, k;
};
std::vector<Query> all_queries(const Lattice& l, std::uint64_t seed) {
    std::vector<Query> q;
    for (int t = 0; t + 1 < l.T; ++t)
        for (int k = 1; t + k <= l.T - 1; ++k)
            for (int i = 0; i < l.K[t]; ++i) q.push_back({t, i, k});
    Rng rng = make_rng(seed, 0, 0);
    fisher_yates_shuffle(q.begin(), q.end(), rng);
    return q;
}

// A hand-built lattice with counts: stage 1 node 2 is unreachable, stage 1 node 1 cannot reach a leaf.
Lattice hand_lattice() {
    Lattice l;
    l.T = 3;
    l.dim = 1;
    l.names = {"x"};
    l.K = {1, 3, 2};
    l.x = {{0.0}, {-1.0, 0.0, 1.0}, {-2.0, 2.0}};
    l.prob = {{1.0}, {}, {}};
    l.fwd.resize(3);
    l.fwd[0] = Csr{{0, 2}, {0, 1}, {3.0, 1.0}};
    l.fwd[1] = Csr{{0, 2, 2, 3}, {1, 0, 0}, {2.0, 2.0, 5.0}};   // row 0 unsorted on purpose
    return l;
}

}  // namespace

TEST(finalize_prunes_and_normalises) {
    Lattice l = hand_lattice();
    l.finalize();
    l.validate();
    CHECK(l.K[0] == 1 && l.K[1] == 1 && l.K[2] == 2);
    CHECK(l.node(1, 0)[0] == -1.0);
    CHECK(l.num_nodes() == 4);
    CHECK(l.global_index(2, 1) == 3);
    CHECK_CLOSE(l.fwd[0].val[0], 1.0, 1e-15);
    CHECK(l.fwd[1].idx[0] == 0 && l.fwd[1].idx[1] == 1);
    CHECK_CLOSE(l.fwd[1].val[0], 0.5, 1e-15);
    CHECK_CLOSE(l.prob[2][1], 0.5, 1e-15);
    CHECK(l.fwd[2].rows() == 2 && l.fwd[2].ptr.back() == 0);
    CHECK(l.bwd[0].rows() == 1 && l.bwd[0].ptr.back() == 0);
    CHECK_CLOSE(l.bwd[2].val[0], 1.0, 1e-15);
    double e;
    l.expected(0, 0, 2, &e);
    CHECK_CLOSE(e, 0.0, 1e-15);
    l.expected(0, 0, 1, &e);
    CHECK_CLOSE(e, -1.0, 1e-15);
    bool threw = false;
    try {
        Lattice bad = hand_lattice();
        bad.fwd[1].idx.pop_back();
        bad.finalize();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        l.expected(1, 0, 2, &e);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

TEST(finalize_posteriors_and_expectations) {
    // Two roots with weights 1:3, two children, dense transitions.
    Lattice l;
    l.T = 2;
    l.dim = 1;
    l.K = {2, 2};
    l.x = {{0.0, 1.0}, {10.0, 20.0}};
    l.prob = {{1.0, 3.0}, {}};
    l.fwd = {Csr{{0, 2, 4}, {0, 1, 0, 1}, {1.0, 1.0, 1.0, 3.0}}};
    l.finalize();
    l.validate();
    CHECK_CLOSE(l.prob[0][0], 0.25, 1e-15);
    // P(child 0) = 0.25 * 0.5 + 0.75 * 0.25 = 0.3125.
    CHECK_CLOSE(l.prob[1][0], 0.3125, 1e-15);
    // P(root 0 | child 0) = 0.125 / 0.3125 = 0.4.
    CHECK_CLOSE(l.bwd[1].val[0], 0.4, 1e-15);
    double e;
    l.expected(0, 1, 1, &e);
    CHECK_CLOSE(e, 0.25 * 10.0 + 0.75 * 20.0, 1e-12);
    Rng rng = make_rng(1, 0, 0);
    int roots = 0;
    for (int k = 0; k < 40000; ++k) roots += l.sample_root(rng);
    CHECK_CLOSE(roots / 40000.0, 0.75, 0.01);
    int prev = 0;
    for (int k = 0; k < 40000; ++k) prev += l.sample_prev(1, 0, rng);
    CHECK_CLOSE(prev / 40000.0, 0.6, 0.01);
}

TEST(nearest_matches_brute_force_weighted) {
    Lattice l;
    l.T = 1;
    l.dim = 3;
    l.K = {200};
    l.distance_weights = {1.0, 4.0, 0.25};
    Rng rng = make_rng(2, 0, 0);
    l.x.assign(1, std::vector<double>(600));
    for (double& v : l.x[0]) v = standard_normal(rng);
    for (int q = 0; q < 2000; ++q) {
        double v[3] = {standard_normal(rng), standard_normal(rng), standard_normal(rng)};
        int best = 0;
        for (int i = 1; i < 200; ++i)
            if (l.distance(0, i, v) < l.distance(0, best, v)) best = i;
        CHECK(l.nearest(0, v) == best);
    }
    // Weighted distance.
    double v[3] = {1.0, 1.0, 1.0};
    const double* c = l.node(0, 7);
    CHECK_CLOSE(l.distance(0, 7, v), (c[0] - 1) * (c[0] - 1) + 4 * (c[1] - 1) * (c[1] - 1) + 0.25 * (c[2] - 1) * (c[2] - 1), 1e-12);
}

TEST(random_walk_lattice_structure) {
    const int T = 4;
    AutoregressiveModel rw = random_walk(T);
    Lattice l = build_lattice(rw, T, options({1, 5, 5, 5}, 20000, 2, 7));
    l.validate();
    CHECK(l.T == T && l.dim == 1 && l.names[0] == "x");
    CHECK(l.K[0] == 1);
    CHECK(l.node(0, 0)[0] == 0.0);
    for (int t = 1; t < T; ++t) CHECK(l.K[t] == 5);
    CHECK(l.num_nodes() == 16);
    for (int t = 0; t < T; ++t) {
        CHECK_CLOSE(std::accumulate(l.prob[t].begin(), l.prob[t].end(), 0.0), 1.0, 1e-12);
        for (int i = 0; i < l.K[t]; ++i) {
            if (t + 1 < T) {
                double s = 0.0;
                for (int e = l.fwd[t].begin(i); e < l.fwd[t].end(i); ++e) s += l.fwd[t].val[e];
                CHECK_CLOSE(s, 1.0, 1e-12);
            }
            if (t > 0) {
                // Bayes: P(pred | node) P(node) = P(pred) p(pred -> node).
                double s = 0.0;
                for (int e = l.bwd[t].begin(i); e < l.bwd[t].end(i); ++e) {
                    const int j = l.bwd[t].idx[e];
                    s += l.bwd[t].val[e];
                    CHECK_CLOSE(l.bwd[t].val[e] * l.prob[t][i], l.prob[t - 1][j] * fwd_prob(l, t - 1, j, i), 1e-12);
                }
                CHECK_CLOSE(s, 1.0, 1e-12);
            }
        }
    }
    // Nodes approximate the optimal 5-point quantizer of N(0, t) (values +-1.724, +-0.765, 0 and
    // distortion 0.0799 t). The 1/(k+1) streaming update converges slowly (early assignments are
    // never revised), so the check is on the distortion rather than on the node values.
    for (int t = 1; t < T; ++t) {
        const double s = std::sqrt(static_cast<double>(t));
        std::vector<double> v(l.x[t]);
        std::sort(v.begin(), v.end());
        CHECK(v[0] < -1.2 * s && v[4] > 1.2 * s);
        for (int i = 0; i + 1 < 5; ++i) CHECK(v[i + 1] - v[i] > 0.5 * s);
        double distortion = 0.0;
        const int steps = 20000;
        const double h = 16.0 * s / steps;
        for (int k = 0; k < steps; ++k) {
            const double y = -8.0 * s + (k + 0.5) * h;
            const double c = l.node(t, l.nearest(t, &y))[0];
            distortion += (y - c) * (y - c) * std::exp(-0.5 * y * y / t) / (s * std::sqrt(2.0 * M_PI)) * h;
        }
        CHECK(distortion < 1.4 * 0.0799 * t);
        double mean = 0.0;
        for (int i = 0; i < 5; ++i) mean += l.prob[t][i] * l.node(t, i)[0];
        CHECK_CLOSE(mean, 0.0, 0.05 * s);
    }
    // Unconditional node probabilities match the Gaussian cell masses.
    for (int t = 1; t < T; ++t)
        for (int i = 0; i < 5; ++i) {
            double lo, hi;
            cell(l, t, i, lo, hi);
            const double s = std::sqrt(static_cast<double>(t));
            CHECK_CLOSE(l.prob[t][i], normal_cdf(hi / s) - normal_cdf(lo / s), 0.02);
        }
    // nearest() against brute force on this lattice.
    Rng rng = make_rng(3, 0, 0);
    for (int q = 0; q < 1000; ++q) {
        const double v = 3.0 * standard_normal(rng);
        for (int t = 0; t < T; ++t) {
            int best = 0;
            for (int i = 1; i < l.K[t]; ++i)
                if (std::fabs(l.node(t, i)[0] - v) < std::fabs(l.node(t, best)[0] - v)) best = i;
            CHECK(l.nearest(t, &v) == best);
        }
    }
}

TEST(transition_probabilities_match_gaussian_cells) {
    // Stage 1 -> 2 of the random walk: P(x2 in cell j | x1 in cell i), computed by quadrature.
    AutoregressiveModel rw = random_walk(3);
    Lattice l = build_lattice(rw, 3, options({1, 3, 5}, 100000, 4, 11));
    l.validate();
    CHECK(l.K[1] == 3 && l.K[2] == 5);
    for (int i = 0; i < 3; ++i) {
        double lo1, hi1;
        cell(l, 1, i, lo1, hi1);
        lo1 = std::max(lo1, -8.0);
        hi1 = std::min(hi1, 8.0);
        const int steps = 4000;
        const double h = (hi1 - lo1) / steps;
        std::vector<double> mass(5, 0.0);
        double total = 0.0;
        for (int s = 0; s < steps; ++s) {
            const double x1 = lo1 + (s + 0.5) * h;
            const double w = std::exp(-0.5 * x1 * x1) * h;
            total += w;
            for (int j = 0; j < 5; ++j) {
                double lo2, hi2;
                cell(l, 2, j, lo2, hi2);
                mass[j] += w * (normal_cdf(hi2 - x1) - normal_cdf(lo2 - x1));
            }
        }
        for (int j = 0; j < 5; ++j) CHECK_CLOSE(fwd_prob(l, 1, i, j), mass[j] / total, 0.03);
    }
}

TEST(thread_count_independence) {
    AutoregressiveModel rw = random_walk(5);
    LatticeBuilderOptions o = options({1, 8, 8, 8, 8}, 5000, 1, 99);
    o.chunk_paths = 300;
    Lattice a = build_lattice(rw, 5, o);
    o.num_threads = 4;
    Lattice b = build_lattice(rw, 5, o);
    CHECK(a.K == b.K);
    CHECK(a.x == b.x);
    CHECK(a.prob == b.prob);
    for (int t = 0; t < 5; ++t) {
        CHECK(a.fwd[t].ptr == b.fwd[t].ptr && a.fwd[t].idx == b.fwd[t].idx && a.fwd[t].val == b.fwd[t].val);
        CHECK(a.bwd[t].ptr == b.bwd[t].ptr && a.bwd[t].idx == b.bwd[t].idx && a.bwd[t].val == b.bwd[t].val);
    }
    o.seed = 100;
    Lattice c = build_lattice(rw, 5, o);
    CHECK(a.x != c.x);
}

// A geometric model whose errors can be negative (normal with mean 1 and standard deviation 1)
// makes a state negative and the next stage's logarithm NaN; the builder stops with an error that
// names the variable and the stage instead of placing NaN nodes. Valid models are unaffected.
TEST(non_finite_samples_are_an_error) {
    auto eps = std::make_shared<NormalDist>(NormalDist::diagonal({1.0}, {1.0}));
    AutoregressiveModel geo(4, {"price"}, AutoregressiveModel::Kind::Geometric, {{{0.0}, {1.0}, eps}}, 0, {1.0});
    bool thrown = false;
    try {
        build_lattice(geo, 4, options({1, 5, 5, 5}, 2000, 2, 3));
    } catch (const std::runtime_error& e) {
        thrown = true;
        const std::string msg = e.what();
        CHECK(msg.find("non-finite") != std::string::npos);
        CHECK(msg.find("'price'") != std::string::npos);
    }
    CHECK(thrown);
    auto pos = std::make_shared<NormalDist>(NormalDist::diagonal({1.0}, {0.01}));
    AutoregressiveModel ok(4, {"price"}, AutoregressiveModel::Kind::Geometric, {{{0.0}, {1.0}, pos}}, 0, {1.0});
    Lattice l = build_lattice(ok, 4, options({1, 5, 5, 5}, 2000, 2, 3));
    for (int t = 0; t < 4; ++t)
        for (double v : l.x[t]) CHECK(std::isfinite(v));
}

TEST(fourth_distance_and_multidim) {
    // Two-dimensional log AR with default node counts (K_0 = 1) and the Fourth distance.
    auto eps = std::make_shared<NormalDist>(std::vector<double>{0.0, 0.0}, std::vector<double>{0.04, 0.02, 0.02, 0.09});
    AutoregressiveModel ar(4, {"a", "b"}, AutoregressiveModel::Kind::Log, {{{0.1, 0.0}, {0.8, 0.0, 0.1, 0.7}, eps}}, 0, {1.0, 2.0});
    LatticeBuilderOptions o;
    o.default_nodes = 10;
    o.placement_sample_size = 5000;
    o.transition_sample_size = 5000;
    o.distance_measure = Distance::Fourth;
    o.num_threads = 2;
    o.seed = 5;
    Lattice l = build_lattice(ar, 3, o);
    l.validate();
    CHECK(l.T == 3 && l.K[0] == 1);
    CHECK(l.node(0, 0)[0] == 1.0 && l.node(0, 0)[1] == 2.0);
    CHECK(l.K[1] <= 10 && l.K[1] >= 8);
    for (int t = 1; t < 3; ++t)
        for (int i = 0; i < l.K[t]; ++i) CHECK(l.node(t, i)[0] > 0.0 && l.node(t, i)[1] > 0.0);
    // E[x_1 | root] from the lattice is close to the model's conditional mean.
    double e[2], m[2];
    l.expected(0, 0, 1, e);
    CHECK(ar.expected_next(0, l.node(0, 0), m));
    CHECK_CLOSE(e[0], m[0], 0.03 * m[0]);
    CHECK_CLOSE(e[1], m[1], 0.03 * m[1]);
}

// Every row of fwd[t] is the same (bit for bit) and equals prob[t+1]; fwd and bwd store their
// row once (shared), the posterior of every node is prob[t-1].
static void check_identical_rows(const Lattice& l) {
    for (int t = 0; t + 1 < l.T; ++t) {
        const Csr& f = l.fwd[t];
        CHECK(f.shared() && f.rows() == l.K[t] && f.ptr.size() == 2 && f.stored() == l.K[t + 1]);
        const Csr& b = l.bwd[t + 1];
        CHECK(b.shared() && b.rows() == l.K[t + 1] && b.stored() == l.K[t]);
        for (int j = 0; j < l.K[t]; ++j) {
            CHECK(b.idx[j] == j);
            CHECK_CLOSE(b.val[j], l.prob[t][j], 1e-15);
        }
        for (int i = 0; i < l.K[t]; ++i) {
            CHECK(f.nnz(i) == l.K[t + 1]);
            for (int e = f.begin(i), k = 0; e < f.end(i); ++e, ++k) {
                CHECK(f.idx[e] == k);
                CHECK(f.val[e] == f.val[f.begin(0) + k]);
                CHECK_CLOSE(f.val[e], l.prob[t + 1][k], 1e-12);
            }
        }
    }
}

TEST(independent_process_identical_rows) {
    // Normal draws with a random initial state (three roots): every node of a stage has the same
    // row, the shares of the transition-phase draws nearest to the next stage's nodes.
    auto d = std::make_shared<NormalDist>(NormalDist::diagonal({5.0}, {2.0}));
    IndependentProcess ind(5, {"x"}, {d}, 0, {}, d);
    CHECK(ind.is_stagewise_independent());
    LatticeBuilderOptions o = options({3, 6, 6, 6, 6}, 7000, 1, 21);
    o.chunk_paths = 500;
    Lattice a = build_lattice(ind, 5, o);
    a.validate();
    check_identical_rows(a);
    for (int t = 0; t < 5; ++t)
        for (double p : a.prob[t]) {
            CHECK(p > 0.0);
            CHECK_CLOSE(p * 7000.0, std::round(p * 7000.0), 1e-6);   // visit counts / 7000
        }
    o.num_threads = 4;
    Lattice b = build_lattice(ind, 5, o);
    CHECK(a.x == b.x && a.prob == b.prob);
    for (int t = 0; t < 5; ++t)
        CHECK(a.fwd[t].ptr == b.fwd[t].ptr && a.fwd[t].idx == b.fwd[t].idx && a.fwd[t].val == b.fwd[t].val);
    // A node without draws in the transition phase is dropped (zero weight in the shared row), as
    // for counted rows: 40 nodes for a two-point distribution leave two nodes per stage.
    auto two = std::make_shared<EmpiricalDist>(std::vector<double>{1.0, 3.0}, 1);
    IndependentProcess coin(4, {"x"}, {two}, 0, {2.0});
    Lattice c = build_lattice(coin, 4, options({1, 40, 40, 40}, 1000, 2, 5));
    CHECK(c.K == (std::vector<int>{1, 2, 2, 2}));
    check_identical_rows(c);
}

TEST(shared_rows_storage) {
    // A shared stage behaves like the general matrix it stands for: the same draws and expectations; finalize() (from raw weights) stores equal rows once; save and load keep
    // the storage.
    auto d = std::make_shared<NormalDist>(NormalDist::diagonal({5.0}, {2.0}));
    IndependentProcess ind(4, {"x"}, {d}, 0, {5.0});
    Lattice a = build_lattice(ind, 4, options({1, 8, 8, 8}, 6000, 2, 4));
    check_identical_rows(a);
    Lattice g = a;   // the same lattice with general matrices
    for (int t = 0; t < g.T; ++t) {
        g.fwd[t] = g.fwd[t].expanded();
        g.bwd[t] = g.bwd[t].expanded();
        CHECK(!g.fwd[t].shared() && g.fwd[t].rows() == g.K[t]);
    }
    g.validate();
    Rng ra(11), rg(11);
    for (int k = 0; k < 2000; ++k) {
        const int t = k % 3, i = k % a.K[t];
        CHECK(a.sample_next(t, i, ra) == g.sample_next(t, i, rg));
    }
    for (int i = 0; i < a.K[1]; ++i) {
        double ea[2], eg[2];
        a.expected(1, i, 2, ea);
        g.expected(1, i, 2, eg);
        CHECK(ea[0] == eg[0]);
    }
    // share_equal_rows needs equal rows bit for bit.
    Csr c = g.fwd[1];
    CHECK(c.share_equal_rows() && c.shared() && c.idx == a.fwd[1].idx && c.val == a.fwd[1].val);
    Csr u = g.fwd[1];
    u.val[u.ptr[3]] = std::nextafter(u.val[u.ptr[3]], 1.0);
    CHECK(!u.share_equal_rows() && !u.shared());
    // finalize() of raw weights with equal rows (as Lattice.from_arrays) stores them once.
    Lattice r = g;
    r.prob.assign(r.T, {});
    r.prob[0] = {1.0};
    for (int t = 0; t + 1 < r.T; ++t)
        for (double& v : r.fwd[t].val) v *= 3.0;
    r.finalize();
    r.validate();
    for (int t = 0; t + 1 < r.T; ++t) CHECK(r.fwd[t].shared() && r.bwd[t + 1].shared());
}

TEST(combined_independence) {
    auto d = std::make_shared<NormalDist>(NormalDist::diagonal({0.0, 1.0}, {1.0, 0.5}));
    auto ind = std::make_shared<IndependentProcess>(4, std::vector<std::string>{"a", "b"},
                                                    std::vector<std::shared_ptr<Distribution>>{d}, 0,
                                                    std::vector<double>{0.0, 1.0});
    auto u = std::make_shared<UniformDist>(std::vector<double>{0.0}, std::vector<double>{1.0});
    auto ind2 = std::make_shared<IndependentProcess>(4, std::vector<std::string>{"c"},
                                                     std::vector<std::shared_ptr<Distribution>>{u}, 0,
                                                     std::vector<double>{0.5});
    auto rw = std::make_shared<AutoregressiveModel>(random_walk(4));
    CHECK(!rw->is_stagewise_independent());
    CombinedProcess both({ind, ind2});
    CHECK(both.is_stagewise_independent());
    Lattice l = build_lattice(both, 4, options({1, 7, 7, 7}, 4000, 2, 8));
    check_identical_rows(l);
    // With a component that has memory the rows are counted per node and differ.
    CombinedProcess mixed({ind2, rw});
    CHECK(!mixed.is_stagewise_independent());
    Lattice m = build_lattice(mixed, 4, options({1, 7, 7, 7}, 4000, 2, 8));
    m.validate();
    const Csr& f = m.fwd[1];
    bool differ = false;
    for (int i = 1; i < m.K[1]; ++i)
        differ = differ || f.nnz(i) != f.nnz(0) ||
                 !std::equal(f.val.begin() + f.begin(i), f.val.begin() + f.end(i), f.val.begin() + f.begin(0));
    CHECK(differ);
}

TEST(expected_matches_brute_force) {
    // A Markov lattice, one with shared stages next to Markov stages, and one of a stagewise
    // independent process (every stage shared). Queries in random order, so that entries are made
    // from partial diagonals; the values equal the recursion bit for bit.
    std::vector<Lattice> lattices;
    lattices.push_back(random_lattice(3, {1, 4, 7, 5, 6, 3, 8, 2, 5}, {}, 1));
    lattices.push_back(random_lattice(2, {2, 5, 4, 6, 3, 7, 3, 4, 6, 2}, {1, 2, 5, 8}, 8));
    auto d = std::make_shared<NormalDist>(NormalDist::diagonal({5.0, 1.0}, {2.0, 0.5}));
    IndependentProcess ind(6, {"a", "b"}, {d}, 0, {5.0, 1.0});
    lattices.push_back(build_lattice(ind, 6, options({1, 9, 9, 9, 9, 9}, 3000, 1, 17)));
    for (int t = 1; t < 8; ++t) CHECK(!lattices[0].fwd[t].shared());
    for (int t : {1, 2, 5, 8}) CHECK(lattices[1].fwd[t].shared());
    for (int t : {0, 3, 4, 6, 7}) CHECK(!lattices[1].fwd[t].shared());
    check_identical_rows(lattices[2]);
    int checked = 0;
    for (std::size_t n = 0; n < lattices.size(); ++n) {
        const Lattice& l = lattices[n];
        const auto ref = recursion_reference(l);
        std::vector<double> e(l.dim);
        for (int pass = 0; pass < 2; ++pass)   // the second pass reads the cache
            for (const Query& q : all_queries(l, 10 * n + pass)) {
                l.expected(q.t, q.i, q.k, e.data());
                const std::vector<double> m = forward_expectation(l, q.t, q.i, q.k);
                for (int c = 0; c < l.dim; ++c) {
                    CHECK(e[c] == ref[q.t][q.k - 1][static_cast<std::size_t>(q.i) * l.dim + c]);
                    CHECK_CLOSE(e[c], m[c], 1e-12 * std::max(1.0, std::fabs(m[c])));
                }
                ++checked;
            }
    }
    CHECK(checked > 500);
}

TEST(expected_concurrent_calls) {
    // Four threads query every (t, i, k) of one lattice in different orders, starting from an empty
    // cache; every value equals the single-threaded one.
    const Lattice l0 = random_lattice(2, {1, 6, 8, 5, 7, 8, 6, 8, 7, 5, 8, 4}, {2, 6, 7}, 5);
    const std::vector<Query> queries = all_queries(l0, 0);
    Lattice single = l0;
    std::vector<double> want(queries.size() * l0.dim);
    for (std::size_t q = 0; q < queries.size(); ++q)
        single.expected(queries[q].t, queries[q].i, queries[q].k, want.data() + q * l0.dim);
    for (int round = 0; round < 10; ++round) {
        const Lattice l = l0;
        CHECK(l.expected_cache_size() == 0);
        const int threads = 4;
        std::vector<std::vector<double>> got(threads, std::vector<double>(want.size()));
        std::vector<std::thread> pool;
        for (int w = 0; w < threads; ++w)
            pool.emplace_back([&, w] {
                std::vector<std::size_t> order(queries.size());
                std::iota(order.begin(), order.end(), 0);
                Rng rng = make_rng(round, 1, w);
                fisher_yates_shuffle(order.begin(), order.end(), rng);
                for (std::size_t q : order)
                    l.expected(queries[q].t, queries[q].i, queries[q].k, got[w].data() + q * l.dim);
            });
        for (std::thread& th : pool) th.join();
        for (int w = 0; w < threads; ++w) CHECK(got[w] == want);
        CHECK(l.expected_cache_size() == single.expected_cache_size());
    }
}

TEST(expected_cache_holds_requested_entries) {
    // Entry (t, k) holds K_t * dim doubles, dim on a stage with shared rows; a request makes the
    // missing entries (t+1, k-1), ..., (t+k-1, 1) of its diagonal and nothing else.
    Lattice l = random_lattice(2, {3, 4, 5, 3, 6, 4, 5}, {2, 4}, 8);
    CHECK(l.fwd[2].shared() && l.fwd[4].shared() && !l.fwd[1].shared() && !l.fwd[3].shared());
    auto entry = [&](int t) { return static_cast<std::size_t>(l.fwd[t].shared() ? 1 : l.K[t]) * l.dim; };
    double e[2];
    CHECK(l.expected_cache_size() == 0);
    l.expected(1, 0, 3, e);   // (1, 3), (2, 2), (3, 1)
    std::size_t n = entry(1) + entry(2) + entry(3);
    CHECK(l.expected_cache_size() == n);
    l.expected(1, l.K[1] - 1, 3, e);
    l.expected(2, 0, 2, e);
    l.expected(3, l.K[3] - 1, 1, e);
    CHECK(l.expected_cache_size() == n);
    l.expected(0, 1, 4, e);   // (0, 4) from (1, 3)
    n += entry(0);
    CHECK(l.expected_cache_size() == n);
    l.expected(2, 0, 1, e);   // (2, 1)
    n += entry(2);
    CHECK(l.expected_cache_size() == n);
    l.expected(0, 2, 3, e);   // (0, 3) and (1, 2) from (2, 1)
    n += entry(0) + entry(1);
    CHECK(l.expected_cache_size() == n);
    // Copies start empty; the original keeps its entries.
    Lattice c = l;
    CHECK(c.expected_cache_size() == 0 && l.expected_cache_size() == n);
    c.expected(5, 0, 1, e);
    CHECK(c.expected_cache_size() == entry(5));
    c = l;
    CHECK(c.expected_cache_size() == 0);
    // A request to the last stage makes its whole diagonal, (0, T-1), ..., (T-2, 1); the other
    // requests of that diagonal are then lookups.
    c.expected(0, 0, c.T - 1, e);
    std::size_t diagonal = 0;
    for (int t = 0; t + 1 < c.T; ++t) diagonal += entry(t);
    CHECK(c.expected_cache_size() == diagonal);
    for (int t = c.T - 2; t > 0; --t) c.expected(t, c.K[t] - 1, c.T - 1 - t, e);
    CHECK(c.expected_cache_size() == diagonal);
    // All entries: dim doubles per entry of a shared stage, where the full table of all nodes and
    // horizons held K_t * dim.
    std::size_t all = 0, full = 0;
    for (int t = 0; t + 1 < l.T; ++t)
        for (int k = 1; t + k <= l.T - 1; ++k) {
            l.expected(t, 0, k, e);
            all += entry(t);
            full += static_cast<std::size_t>(l.K[t]) * l.dim;
        }
    CHECK(l.expected_cache_size() == all && all < full);
    // A change of the lattice clears the cache.
    l.derive_probabilities();
    CHECK(l.expected_cache_size() == 0);
}

TEST(lattice_process_paths) {
    AutoregressiveModel rw = random_walk(4);
    auto l = std::make_shared<Lattice>(build_lattice(rw, 4, options({1, 5, 5, 5}, 5000, 2, 3)));
    LatticeProcess p(l);
    CHECK(p.num_stages() == 4 && p.dim() == 1 && p.names()[0] == "x");
    Rng r1 = make_rng(4, 0, 0), r2 = make_rng(4, 0, 0);
    std::vector<int> nodes(4);
    std::vector<double> path(4);
    for (int k = 0; k < 100; ++k) {
        l->sample_path(nodes.data(), r1);
        p.sample_path(path.data(), r2);
        for (int t = 0; t < 4; ++t) CHECK(path[t] == l->node(t, nodes[t])[0]);
    }
    double e, e2;
    const double v = l->node(1, 2)[0] + 1e-6;
    CHECK(p.expected_next(1, &v, &e));
    l->expected(1, 2, 1, &e2);
    CHECK(e == e2);
    CHECK(!p.expected_next(3, &v, &e));
}

TEST_MAIN()
