// Tests for distributions and Markov processes.
#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <atomic>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "fsddp/process.hpp"
#include "testing.hpp"

using namespace fsddp;

namespace {

// Sample mean and covariance (row-major) of n draws.
void moments(const Distribution& d, int n, Rng& rng, std::vector<double>& mean, std::vector<double>& cov) {
    const int k = d.dim();
    mean.assign(k, 0.0);
    cov.assign(k * k, 0.0);
    std::vector<double> draws(static_cast<std::size_t>(n) * k);
    for (int s = 0; s < n; ++s) d.sample(draws.data() + static_cast<std::size_t>(s) * k, rng);
    for (int s = 0; s < n; ++s)
        for (int i = 0; i < k; ++i) mean[i] += draws[s * k + i] / n;
    for (int s = 0; s < n; ++s)
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j)
                cov[i * k + j] += (draws[s * k + i] - mean[i]) * (draws[s * k + j] - mean[j]) / (n - 1);
}

std::shared_ptr<Distribution> normal1(double mu, double sd) {
    return std::make_shared<NormalDist>(NormalDist::diagonal({mu}, {sd}));
}

}  // namespace

TEST(constant_and_uniform) {
    Rng rng = make_rng(1, 0, 0);
    ConstantDist c({1.5, -2.0});
    double v[2];
    c.sample(v, rng);
    CHECK(v[0] == 1.5 && v[1] == -2.0);
    UniformDist u({0.0, -1.0}, {2.0, 3.0});
    std::vector<double> m, cov;
    moments(u, 100000, rng, m, cov);
    CHECK_CLOSE(m[0], 1.0, 0.01);
    CHECK_CLOSE(m[1], 1.0, 0.02);
    CHECK_CLOSE(cov[0], 4.0 / 12.0, 0.01);
    CHECK_CLOSE(cov[3], 16.0 / 12.0, 0.02);
    u.mean(v);
    CHECK_CLOSE(v[0], 1.0, 1e-15);
    CHECK_CLOSE(v[1], 1.0, 1e-15);
}

TEST(normal_moments) {
    Rng rng = make_rng(2, 0, 0);
    NormalDist n({1.0, -1.0, 0.5}, {4.0, 1.2, 0.0, 1.2, 1.0, 0.3, 0.0, 0.3, 0.25});
    std::vector<double> m, cov;
    moments(n, 100000, rng, m, cov);
    CHECK_CLOSE(m[0], 1.0, 0.03);
    CHECK_CLOSE(m[1], -1.0, 0.015);
    CHECK_CLOSE(m[2], 0.5, 0.01);
    const double expect[9] = {4.0, 1.2, 0.0, 1.2, 1.0, 0.3, 0.0, 0.3, 0.25};
    for (int i = 0; i < 9; ++i) CHECK_CLOSE(cov[i], expect[i], 0.05);
}

TEST(normal_rejects_indefinite) {
    bool threw = false;
    try {
        NormalDist n({0.0, 0.0}, {1.0, 2.0, 2.0, 1.0});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    // Zero trace with a negative variance is not a point mass.
    threw = false;
    try {
        NormalDist n({0.0, 0.0}, {1.0, 0.0, 0.0, -1.0});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    NormalDist point({3.0}, {0.0});
    Rng rng = make_rng(1, 0, 0);
    double v;
    point.sample(&v, rng);
    CHECK(v == 3.0);
    // Singular but PSD covariance passes with the jitter.
    NormalDist ok({0.0, 0.0}, {1.0, 1.0, 1.0, 1.0});
    CHECK(ok.dim() == 2);
}

TEST(normal_zero_variance_component_is_exact) {
    // A component of zero variance in a singular covariance is its mean in every draw (no jitter),
    // and the other component is drawn as before (sqrt(4 + 1e-12 * 4) z).
    NormalDist d({1.0, 2.5}, {4.0, 0.0, 0.0, 0.0});
    Rng rng = make_rng(3, 0, 0), check = make_rng(3, 0, 0);
    for (int s = 0; s < 1000; ++s) {
        double v[2];
        d.sample(v, rng);
        const double z0 = standard_normal(check);
        standard_normal(check);
        CHECK(v[1] == 2.5);
        CHECK_CLOSE(v[0], 1.0 + std::sqrt(4.0 + 1e-12 * 4.0) * z0, 1e-12);
    }
}

TEST(lognormal_moments) {
    Rng rng = make_rng(3, 0, 0);
    LognormalDist d({0.1, -0.2}, {0.04, 0.01, 0.01, 0.09});
    std::vector<double> m, cov;
    moments(d, 100000, rng, m, cov);
    double mean[2];
    d.mean(mean);
    CHECK_CLOSE(mean[0], std::exp(0.1 + 0.02), 1e-12);
    CHECK_CLOSE(mean[1], std::exp(-0.2 + 0.045), 1e-12);
    CHECK_CLOSE(m[0], mean[0], 0.005);
    CHECK_CLOSE(m[1], mean[1], 0.005);
    // Var = exp(2mu + s2)(exp(s2) - 1).
    CHECK_CLOSE(cov[0], std::exp(0.2 + 0.04) * (std::exp(0.04) - 1.0), 0.002);
}

TEST(empirical_with_and_without_replacement) {
    Rng rng = make_rng(4, 0, 0);
    std::vector<double> rows = {1, 10, 2, 20, 3, 30, 4, 40};
    EmpiricalDist with(rows, 2, true);
    std::vector<double> m, cov;
    moments(with, 100000, rng, m, cov);
    CHECK_CLOSE(m[0], 2.5, 0.02);
    CHECK_CLOSE(m[1], 25.0, 0.2);
    double v[2];
    with.mean(v);
    CHECK_CLOSE(v[0], 2.5, 1e-15);

    EmpiricalDist without(rows, 2, false);
    for (int cycle = 0; cycle < 3; ++cycle) {
        std::vector<int> seen(4, 0);
        for (int s = 0; s < 4; ++s) {
            without.sample(v, rng);
            CHECK(v[1] == 10.0 * v[0]);
            ++seen[static_cast<int>(v[0]) - 1];
        }
        for (int c : seen) CHECK(c == 1);
    }

    // Concurrent draws without replacement still complete whole cycles: 4 x 300 draws of 4 rows.
    EmpiricalDist shared(rows, 2, false);
    std::vector<std::vector<int>> counts(4, std::vector<int>(4, 0));
    std::vector<std::thread> threads;
    for (int k = 0; k < 4; ++k)
        threads.emplace_back([&, k]() {
            Rng r = make_rng(12, 0, k);
            double w[2];
            for (int s = 0; s < 300; ++s) {
                shared.sample(w, r);
                ++counts[k][static_cast<int>(w[0]) - 1];
            }
        });
    for (auto& t : threads) t.join();
    for (int i = 0; i < 4; ++i) CHECK(counts[0][i] + counts[1][i] + counts[2][i] + counts[3][i] == 300);
}

TEST(ar_linear_stationary_mean) {
    // x' = 1 + 0.5 x + eps, eps ~ N(0, 0.1^2): stationary mean 2, variance 0.01 / 0.75.
    const int T = 30, N = 100000;
    AutoregressiveModel ar(T, {"x"}, AutoregressiveModel::Kind::Linear, {{{1.0}, {0.5}, normal1(0.0, 0.1)}}, 0, {0.0});
    Rng rng = make_rng(5, 0, 0);
    std::vector<double> path(T);
    double s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (int n = 0; n < N; ++n) {
        ar.sample_path(path.data(), rng);
        CHECK(path[0] == 0.0);
        s1 += path[1];
        s2 += path[T - 1];
        s3 += path[T - 1] * path[T - 1];
    }
    CHECK_CLOSE(s1 / N, 1.0, 0.002);
    CHECK_CLOSE(s2 / N, 2.0, 0.002);
    CHECK_CLOSE(s3 / N - (s2 / N) * (s2 / N), 0.01 / 0.75, 0.0005);
    double x = 3.0, e;
    CHECK(ar.expected_next(0, &x, &e));
    CHECK_CLOSE(e, 2.5, 1e-15);
}

TEST(ar_log_conditional_mean) {
    // ln x' = 0.2 + 0.7 ln x + eps, eps ~ N(0, 0.3^2): E[x'|x] = exp(0.2 + 0.7 ln x + 0.045).
    AutoregressiveModel ar(2, {"x"}, AutoregressiveModel::Kind::Log, {{{0.2}, {0.7}, normal1(0.0, 0.3)}}, 0, {1.5});
    Rng rng = make_rng(6, 0, 0);
    const int N = 100000;
    double path[2], sum = 0.0;
    for (int n = 0; n < N; ++n) {
        ar.sample_path(path, rng);
        sum += path[1];
    }
    const double analytical = std::exp(0.2 + 0.7 * std::log(1.5) + 0.045);
    CHECK_CLOSE(sum / N, analytical, 0.005 * analytical);
    double x = 1.5, e;
    CHECK(ar.expected_next(0, &x, &e));
    CHECK_CLOSE(e, analytical, 1e-12);
}

TEST(ar_geometric_normal_error) {
    // x' = exp(0.1 + 0.9 ln x) * e, e ~ N(1.08, 0.25^2) (a multiplicative error that is not lognormal):
    // E[x'|x] = exp(0.1 + 0.9 ln x) * 1.08.
    AutoregressiveModel ar(2, {"x"}, AutoregressiveModel::Kind::Geometric, {{{0.1}, {0.9}, normal1(1.08, 0.25)}}, 0, {2.0});
    Rng rng = make_rng(8, 0, 0);
    const int N = 200000;
    double path[2], sum = 0.0;
    for (int n = 0; n < N; ++n) {
        ar.sample_path(path, rng);
        sum += path[1];
    }
    const double analytical = std::exp(0.1 + 0.9 * std::log(2.0)) * 1.08;
    CHECK_CLOSE(sum / N, analytical, 0.005 * analytical);
    double x = 2.0, e;
    CHECK(ar.expected_next(0, &x, &e));
    CHECK_CLOSE(e, analytical, 1e-12);
}

TEST(ar_multiplicative_and_periodic) {
    // Two seasons, stage 0 in season 0: stage t is in season t % 2, and the transition t -> t+1
    // uses the set of season (t + 1) % 2.
    auto eps = normal1(0.0, 0.2);
    std::vector<AutoregressiveModel::Params> params = {{{1.0}, {0.0}, eps}, {{2.0}, {0.0}, eps}};
    AutoregressiveModel ar(3, {"x"}, AutoregressiveModel::Kind::Multiplicative, params, 0, {1.0});
    CHECK(ar.period() == 2);
    CHECK(ar.season(0) == 0 && ar.season(1) == 1 && ar.season(2) == 0);
    CHECK(ar.params(0).a[0] == 2.0);
    CHECK(ar.params(1).a[0] == 1.0);
    Rng rng = make_rng(7, 0, 0);
    const int N = 100000;
    double path[3], s1 = 0.0, s2 = 0.0;
    for (int n = 0; n < N; ++n) {
        ar.sample_path(path, rng);
        s1 += path[1];
        s2 += path[2];
    }
    const double f = std::exp(0.02);
    CHECK_CLOSE(s1 / N, 2.0 * f, 0.01);
    CHECK_CLOSE(s2 / N, 1.0 * f, 0.005);
    double x = 5.0, e;
    CHECK(ar.expected_next(0, &x, &e));
    CHECK_CLOSE(e, 2.0 * f, 1e-12);
    // Non-normal errors give no closed form for the multiplicative kind.
    AutoregressiveModel ar2(3, {"x"}, AutoregressiveModel::Kind::Multiplicative,
                            {{{1.0}, {0.0}, std::make_shared<UniformDist>(std::vector<double>{0.0}, std::vector<double>{1.0})}}, 0, {1.0});
    CHECK(!ar2.expected_next(0, &x, &e));
}

TEST(ar_vector_and_random_initial) {
    // Two-dimensional linear VAR with a random initial state.
    auto eps = std::make_shared<NormalDist>(std::vector<double>{0.0, 0.0}, std::vector<double>{0.04, 0.01, 0.01, 0.04});
    auto init = std::make_shared<NormalDist>(NormalDist::diagonal({1.0, 2.0}, {0.5, 0.5}));
    AutoregressiveModel ar(2, {"a", "b"}, AutoregressiveModel::Kind::Linear,
                           {{{0.5, -0.5}, {0.5, 0.2, 0.1, 0.3}, eps}}, 0, {}, init);
    Rng rng = make_rng(8, 0, 0);
    const int N = 100000;
    double path[4], m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
    for (int n = 0; n < N; ++n) {
        ar.sample_path(path, rng);
        m0 += path[0] / N;
        m1 += path[1] / N;
        m2 += path[2] / N;
        m3 += path[3] / N;
    }
    CHECK_CLOSE(m0, 1.0, 0.01);
    CHECK_CLOSE(m1, 2.0, 0.01);
    CHECK_CLOSE(m2, 0.5 + 0.5 * 1.0 + 0.2 * 2.0, 0.01);
    CHECK_CLOSE(m3, -0.5 + 0.1 * 1.0 + 0.3 * 2.0, 0.01);
}

TEST(ar_lag_copies_are_exact) {
    // AR(2) in companion form, x' = 1 + 0.5 x + 0.3 x:1 + e and x:1' = x, with the padded error
    // N((mu, 0), diag(s^2, 0)) (mean 1 for the Geometric factor): the lag is an exact copy of the
    // previous value in every kind, also through exp(ln x) for Log and Geometric.
    using Kind = AutoregressiveModel::Kind;
    for (Kind kind : {Kind::Linear, Kind::Log, Kind::Multiplicative, Kind::Geometric}) {
        const double fill = kind == Kind::Geometric ? 1.0 : 0.0;
        const double sd = kind == Kind::Geometric ? 0.01 : 0.2;
        auto eps = std::make_shared<NormalDist>(std::vector<double>{fill, fill},
                                                std::vector<double>{sd * sd, 0.0, 0.0, 0.0});
        const double a0 = kind == Kind::Linear || kind == Kind::Multiplicative ? 1.0 : 0.1;
        AutoregressiveModel ar(30, {"x", "x:1"}, kind, {{{a0, 0.0}, {0.5, 0.3, 1.0, 0.0}, eps}}, 0, {20.0, 19.0});
        Rng rng = make_rng(5, 0, 0);
        std::vector<double> path(60);
        for (int s = 0; s < 50; ++s) {
            ar.sample_path(path.data(), rng);
            for (int t = 0; t + 1 < 30; ++t) CHECK(path[(t + 1) * 2 + 1] == path[t * 2]);
        }
        double x[2] = {20.0, 19.0}, e[2];
        CHECK(ar.expected_next(0, x, e));
        CHECK(e[1] == 20.0);
    }
}

TEST(seasons_and_initial_season) {
    // The same convention in every process: stage t is in season (t + initial_season) % p, and the
    // parameters of season s produce the values of the stages in season s. Point masses 0, 1, 2
    // reveal the season of every stage.
    std::vector<std::shared_ptr<Distribution>> c;
    for (double v : {0.0, 1.0, 2.0}) c.push_back(std::make_shared<ConstantDist>(std::vector<double>{v}));
    Rng rng = make_rng(1, 0, 0);
    double path[6];
    IndependentProcess ind(6, {"x"}, c, 2, {-1.0});
    ind.sample_path(path, rng);
    const double expect[6] = {-1.0, 0.0, 1.0, 2.0, 0.0, 1.0};
    for (int t = 0; t < 6; ++t) CHECK(path[t] == expect[t]);
    CHECK(ind.season(0) == 2 && ind.season(1) == 0);
    double e;
    CHECK(ind.expected_next(0, path, &e) && e == 0.0);
    // AR with zero coefficient: x_t = intercept of the season of stage t + error 0.
    std::vector<AutoregressiveModel::Params> ps;
    for (int s = 0; s < 3; ++s) ps.push_back({{static_cast<double>(s)}, {0.0}, c[0]});
    AutoregressiveModel ar(6, {"x"}, AutoregressiveModel::Kind::Linear, ps, 2, {-1.0});
    ar.sample_path(path, rng);
    for (int t = 0; t < 6; ++t) CHECK(path[t] == expect[t]);
    // State space model with C = 0: y_t = c of the season of stage t.
    auto hidden = std::make_shared<IndependentProcess>(6, std::vector<std::string>{"h"},
                                                       std::vector<std::shared_ptr<Distribution>>{c[0]}, 0,
                                                       std::vector<double>{0.0});
    std::vector<StateSpaceModel::Params> sp;
    for (int s = 0; s < 3; ++s) sp.push_back({{static_cast<double>(s)}, {0.0}, c[0]});
    StateSpaceModel ssm(hidden, {"y"}, sp, {}, false, 2, {-1.0});
    ssm.sample_path(path, rng);
    for (int t = 0; t < 6; ++t) CHECK(path[t] == expect[t]);
    // initial_season must lie in [0, period - 1].
    for (int bad : {-1, 3}) {
        bool threw = false;
        try {
            IndependentProcess p(6, {"x"}, c, bad, {0.0});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        threw = false;
        try {
            AutoregressiveModel a(6, {"x"}, AutoregressiveModel::Kind::Linear, ps, bad, {0.0});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        threw = false;
        try {
            StateSpaceModel m(hidden, {"y"}, sp, {}, false, bad, {0.0});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
}

TEST(sample_determinism) {
    AutoregressiveModel ar(10, {"x"}, AutoregressiveModel::Kind::Log, {{{0.1}, {0.8}, normal1(0.0, 0.2)}}, 0, {1.0});
    std::vector<double> a(10), b(10), c(10);
    Rng r1 = make_rng(42, 1, 0), r2 = make_rng(42, 1, 0), r3 = make_rng(43, 1, 0);
    ar.sample_path(a.data(), r1);
    ar.sample_path(b.data(), r2);
    ar.sample_path(c.data(), r3);
    CHECK(a == b);
    CHECK(a != c);
}

TEST(independent_process) {
    std::vector<std::shared_ptr<Distribution>> d = {normal1(10.0, 1.0), normal1(20.0, 1.0)};
    IndependentProcess p(4, {"x"}, d, 0, {5.0});
    Rng rng = make_rng(9, 0, 0);
    const int N = 20000;
    double path[4], m[4] = {0, 0, 0, 0};
    for (int n = 0; n < N; ++n) {
        p.sample_path(path, rng);
        for (int t = 0; t < 4; ++t) m[t] += path[t] / N;
    }
    CHECK_CLOSE(m[0], 5.0, 1e-9);
    CHECK_CLOSE(m[1], 20.0, 0.05);
    CHECK_CLOSE(m[2], 10.0, 0.05);
    CHECK_CLOSE(m[3], 20.0, 0.05);
    double e;
    CHECK(p.expected_next(1, path, &e));
    CHECK_CLOSE(e, 10.0, 1e-15);
}

TEST(time_series_sample_round_robin_and_bootstrap) {
    // 3 paths, 2 stages, dim 1: path i has values (i, 10 i).
    TimeSeriesSample s({0, 0, 1, 10, 2, 20}, 3, 2, {"x"});
    CHECK(s.num_paths() == 3 && s.dim() == 1 && s.num_stages() == 2);
    CHECK(s.path(2)[1] == 20.0);
    Rng rng = make_rng(10, 0, 0);
    double path[2];
    for (int k = 0; k < 7; ++k) {
        s.sample_path(path, rng);
        CHECK(path[0] == static_cast<double>(k % 3));
        CHECK(path[1] == 10.0 * (k % 3));
    }
    // Concurrent round robin hands out every path equally often.
    TimeSeriesSample c({0, 0, 1, 10, 2, 20}, 3, 2, {"x"});
    std::vector<std::vector<int>> seen(4, std::vector<int>(3, 0));
    std::vector<std::thread> threads;
    for (int k = 0; k < 4; ++k)
        threads.emplace_back([&, k]() {
            Rng r = make_rng(11, 0, k);
            double p[2];
            for (int n = 0; n < 300; ++n) {
                c.sample_path(p, r);
                ++seen[k][static_cast<int>(p[0])];
            }
        });
    for (auto& t : threads) t.join();
    for (int i = 0; i < 3; ++i) CHECK(seen[0][i] + seen[1][i] + seen[2][i] + seen[3][i] == 400);

    s.set_bootstrap(true);
    std::vector<int> count(3, 0);
    for (int k = 0; k < 30000; ++k) {
        s.sample_path(path, rng);
        ++count[static_cast<int>(path[0])];
    }
    for (int i = 0; i < 3; ++i) CHECK_CLOSE(count[i] / 30000.0, 1.0 / 3.0, 0.015);
}

// ---------------------------------------------------------------- Student t, copula, combinations

namespace {

// Ranks 1..n of the values (ties get their average rank).
std::vector<double> ranks(const std::vector<double>& v) {
    const std::size_t n = v.size();
    std::vector<std::size_t> idx(n);
    for (std::size_t i = 0; i < n; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return v[a] < v[b]; });
    std::vector<double> r(n);
    for (std::size_t i = 0; i < n;) {
        std::size_t j = i;
        while (j + 1 < n && v[idx[j + 1]] == v[idx[i]]) ++j;
        const double avg = 0.5 * static_cast<double>(i + j) + 1.0;
        for (std::size_t k = i; k <= j; ++k) r[idx[k]] = avg;
        i = j + 1;
    }
    return r;
}

double pearson(const std::vector<double>& a, const std::vector<double>& b) {
    const double n = static_cast<double>(a.size());
    double ma = 0.0, mb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ma += a[i] / n;
        mb += b[i] / n;
    }
    double sab = 0.0, saa = 0.0, sbb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma) * (a[i] - ma);
        sbb += (b[i] - mb) * (b[i] - mb);
    }
    return sab / std::sqrt(saa * sbb);
}

double spearman(const std::vector<double>& a, const std::vector<double>& b) { return pearson(ranks(a), ranks(b)); }

}  // namespace

TEST(tdist_moments) {
    // create: x = mu + diag(scale) L t; with nu = 8 for both components Cov = 8/6 * S, S = D R D.
    StudentTDist t = StudentTDist::multivariate({50.0, 30.0}, {20.0, 10.0}, {1.0, -0.5, -0.5, 1.0}, {8.0, 8.0});
    CHECK(t.dim() == 2);
    double mu[2];
    t.mean(mu);
    CHECK(mu[0] == 50.0 && mu[1] == 30.0);
    Rng rng = make_rng(21, 0, 0);
    std::vector<double> m, cov;
    moments(t, 400000, rng, m, cov);
    const double f = 8.0 / 6.0;
    const double S[4] = {400.0, -100.0, -100.0, 100.0};
    CHECK_CLOSE(m[0], 50.0, 0.15);
    CHECK_CLOSE(m[1], 30.0, 0.08);
    for (int i = 0; i < 4; ++i) CHECK_CLOSE(cov[i], f * S[i], 0.03 * f * 400.0);
    CHECK_CLOSE(cov[1] / std::sqrt(cov[0] * cov[3]), -0.5, 0.01);

    // diagonal with different degrees of freedom: Var_i = scale_i^2 nu_i / (nu_i - 2), no correlation.
    StudentTDist d = StudentTDist::diagonal({1.0, -2.0}, {2.0, 0.5}, {6.0, 12.0});
    moments(d, 400000, rng, m, cov);
    CHECK_CLOSE(m[0], 1.0, 0.02);
    CHECK_CLOSE(m[1], -2.0, 0.005);
    CHECK_CLOSE(cov[0], 4.0 * 6.0 / 4.0, 0.03 * 6.0);
    CHECK_CLOSE(cov[3], 0.25 * 12.0 / 10.0, 0.03 * 0.3);
    CHECK_CLOSE(cov[1], 0.0, 0.02);

    // reduced: one common factor (1, 2) with scale 3 and nu = 10 -> Cov = 9 * 10/8 * v v^T.
    StudentTDist r = StudentTDist::reduced({0.0, 0.0}, {3.0}, {10.0}, {1.0, 2.0});
    CHECK(r.num_factors() == 1);
    moments(r, 400000, rng, m, cov);
    const double g = 9.0 * 10.0 / 8.0;
    CHECK_CLOSE(cov[0], g, 0.03 * g);
    CHECK_CLOSE(cov[1], 2.0 * g, 0.06 * g);
    CHECK_CLOSE(cov[3], 4.0 * g, 0.12 * g);

    bool threw = false;
    try {
        StudentTDist::diagonal({0.0}, {1.0}, {0.0});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

TEST(gaussian_copula_marginals_and_rank_correlation) {
    // A sample of 300 rows with exponential and uniform marginals.
    const int n = 300;
    Rng gen = make_rng(31, 0, 0);
    std::vector<double> rows(2 * n);
    for (int r = 0; r < n; ++r) {
        rows[2 * r] = -2.0 * std::log(1.0 - uniform01(gen));   // exponential, rate 0.5
        rows[2 * r + 1] = -1.0 + 5.0 * uniform01(gen);          // uniform on [-1, 4)
    }
    const double rho_s = 0.6;
    GaussianCopula c(rows, 2, {1.0, rho_s, rho_s, 1.0});
    CHECK(c.dim() == 2);
    CHECK_CLOSE(c.normal_correlation()[1], 2.0 * std::sin(3.14159265358979323846 * rho_s / 6.0), 1e-15);
    double mean[2];
    c.mean(mean);
    double m0 = 0.0, m1 = 0.0;
    for (int r = 0; r < n; ++r) {
        m0 += rows[2 * r] / n;
        m1 += rows[2 * r + 1] / n;
    }
    CHECK_CLOSE(mean[0], m0, 1e-12);
    CHECK_CLOSE(mean[1], m1, 1e-12);

    const int N = 200000;
    Rng rng = make_rng(32, 0, 0);
    std::vector<double> a(N), b(N), x(2);
    for (int s = 0; s < N; ++s) {
        c.sample(x.data(), rng);
        a[s] = x[0];
        b[s] = x[1];
    }
    // Marginals: every draw is a sample value, and the draw quantiles are the sample's quantiles
    // (within two ranks of the sorted sample).
    for (int col = 0; col < 2; ++col) {
        std::vector<double> sample(n), draws = col == 0 ? a : b;
        for (int r = 0; r < n; ++r) sample[r] = rows[2 * r + col];
        std::sort(sample.begin(), sample.end());
        std::sort(draws.begin(), draws.end());
        CHECK(std::binary_search(sample.begin(), sample.end(), draws.front()));
        CHECK(std::binary_search(sample.begin(), sample.end(), draws[N / 2]));
        CHECK(std::binary_search(sample.begin(), sample.end(), draws.back()));
        for (double q : {0.05, 0.25, 0.5, 0.75, 0.95}) {
            const double dq = draws[static_cast<std::size_t>(q * (N - 1))];
            const int expect = static_cast<int>(q * n);
            const int rank = static_cast<int>(std::lower_bound(sample.begin(), sample.end(), dq) - sample.begin());
            CHECK(std::abs(rank - expect) <= 2);
        }
        // Every sample value has probability 1/n, the extremes included, so the mean of the draws
        // is the sample mean (standard error of a frequency: sqrt(p (1 - p) / N) = 1.3e-4; the rank
        // round(u (n - 1)) would give the extremes 1 / (2 (n - 1)) = 1.7e-3).
        const double lo = std::count(draws.begin(), draws.end(), sample.front()) / double(N);
        const double hi = std::count(draws.begin(), draws.end(), sample.back()) / double(N);
        CHECK_CLOSE(lo, 1.0 / n, 6e-4);
        CHECK_CLOSE(hi, 1.0 / n, 6e-4);
        double dm = 0.0;
        for (double v : draws) dm += v / N;
        CHECK_CLOSE(dm, mean[col], col == 0 ? 0.03 : 0.02);
    }
    CHECK_CLOSE(spearman(a, b), rho_s, 0.01);
}

TEST(combined_dist) {
    auto n = normal1(1.0, 2.0);
    auto u = std::make_shared<UniformDist>(std::vector<double>{0.0, 10.0}, std::vector<double>{1.0, 20.0});
    CombinedDist c({n, u});
    CHECK(c.dim() == 3);
    double mean[3];
    c.mean(mean);
    CHECK(mean[0] == 1.0 && mean[1] == 0.5 && mean[2] == 15.0);
    Rng rng = make_rng(33, 0, 0);
    std::vector<double> m, cov;
    moments(c, 100000, rng, m, cov);
    CHECK_CLOSE(m[0], 1.0, 0.03);
    CHECK_CLOSE(m[2], 15.0, 0.05);
    CHECK_CLOSE(cov[0], 4.0, 0.08);
    CHECK_CLOSE(cov[1], 0.0, 0.02);
}

// ---------------------------------------------------------------- state space model

TEST(state_space_linear_mean_recursion) {
    // Hidden h' = 1 + 0.5 h + N(0, 0.1^2) from h_0 = 0, so E[h_t] = 2 (1 - 0.5^t).
    // Outputs y = c + C h + e with c = (1, 0), C = (2, -1)^T, e ~ N((0.5, 0), 0.1^2 I); y_0 = (7, 8).
    const int T = 6;
    auto hidden = std::make_shared<AutoregressiveModel>(T, std::vector<std::string>{"h"},
                                                        AutoregressiveModel::Kind::Linear,
                                                        std::vector<AutoregressiveModel::Params>{{{1.0}, {0.5}, normal1(0.0, 0.1)}},
                                                        0, std::vector<double>{0.0});
    auto eps = std::make_shared<NormalDist>(NormalDist::diagonal({0.5, 0.0}, {0.1, 0.1}));
    StateSpaceModel::Params p{{1.0, 0.0}, {2.0, -1.0}, eps};
    StateSpaceModel hidden_only(hidden, {"y1", "y2"}, {p}, {}, false, 0, {7.0, 8.0});
    StateSpaceModel exposed(hidden, {"y1", "y2"}, {p}, {}, true, 0, {7.0, 8.0});
    CHECK(hidden_only.dim() == 2 && exposed.dim() == 3);
    CHECK(hidden_only.names() == (std::vector<std::string>{"y1", "y2"}));
    CHECK(exposed.names() == (std::vector<std::string>{"h", "y1", "y2"}));
    CHECK(exposed.num_stages() == T);

    Rng rng = make_rng(41, 0, 0);
    const int N = 100000;
    std::vector<double> path(T * 3), sum(T * 3, 0.0);
    for (int s = 0; s < N; ++s) {
        exposed.sample_path(path.data(), rng);
        for (int i = 0; i < T * 3; ++i) sum[i] += path[i] / N;
    }
    CHECK(path[1] == 7.0 && path[2] == 8.0);
    for (int t = 1; t < T; ++t) {
        const double eh = 2.0 * (1.0 - std::pow(0.5, t));
        CHECK_CLOSE(sum[t * 3 + 0], eh, 0.003);
        CHECK_CLOSE(sum[t * 3 + 1], 1.0 + 2.0 * eh + 0.5, 0.006);
        CHECK_CLOSE(sum[t * 3 + 2], -eh, 0.003);
    }

    // The exposed hidden part is the hidden process's own path (it draws first from the same stream).
    Rng r1 = make_rng(42, 0, 0), r2 = make_rng(42, 0, 0);
    std::vector<double> hp(T);
    exposed.sample_path(path.data(), r1);
    hidden->sample_path(hp.data(), r2);
    for (int t = 0; t < T; ++t) CHECK(path[t * 3] == hp[t]);

    // expected_next: E[h'] = 1 + 0.5 * 3 = 2.5, E[y'] = (1 + 5 + 0.5, -2.5); not available when hidden.
    const double x[3] = {3.0, 0.0, 0.0};
    double e[3];
    CHECK(exposed.expected_next(0, x, e));
    CHECK_CLOSE(e[0], 2.5, 1e-15);
    CHECK_CLOSE(e[1], 6.5, 1e-15);
    CHECK_CLOSE(e[2], -2.5, 1e-15);
    CHECK(!hidden_only.expected_next(0, x + 1, e));

    bool threw = false;
    try {
        StateSpaceModel dup(hidden, {"h"}, {StateSpaceModel::Params{{}, {1.0}, normal1(0.0, 1.0)}}, {}, true, 0, {0.0});
    } catch (const std::runtime_error& ex) {
        threw = std::string(ex.what()).find("duplicate state variable h") != std::string::npos;
    }
    CHECK(threw);
}

TEST(state_space_geometric_two_factor) {
    // Two-factor model as in the gas storage example: hidden (s0, s1) linear AR with a normal error,
    // price = exp(s0 + s1) (error one). E[price' | s] = exp(E[s0' + s1'] + Var(s0' + s1') / 2).
    const double beta = 0.5;
    auto herr = std::make_shared<NormalDist>(std::vector<double>{0.0, 0.01}, std::vector<double>{0.02, 0.0, 0.0, 0.005});
    auto hidden = std::make_shared<AutoregressiveModel>(
        3, std::vector<std::string>{"s0", "s1"}, AutoregressiveModel::Kind::Linear,
        std::vector<AutoregressiveModel::Params>{{{0.0, 0.0}, {std::exp(-beta), 0.0, 0.0, 1.0}, herr}}, 0,
        std::vector<double>{0.1, 3.0});
    StateSpaceModel ssm(hidden, {"price"}, {StateSpaceModel::Params{{}, {1.0, 1.0}, std::make_shared<ConstantDist>(std::vector<double>{1.0})}},
                        {true}, true, 0, {27.0});
    const double x[3] = {0.1, 3.0, 27.0};
    double e[3];
    CHECK(ssm.expected_next(0, x, e));
    const double analytical = std::exp(0.1 * std::exp(-beta) + 3.0 + 0.01 + 0.5 * 0.025);
    CHECK_CLOSE(e[2], analytical, 1e-12);
    Rng rng = make_rng(43, 0, 0);
    const int N = 200000;
    double path[9], sum = 0.0;
    for (int s = 0; s < N; ++s) {
        ssm.sample_path(path, rng);
        CHECK(path[2] == 27.0);
        sum += path[5] / N;
    }
    CHECK_CLOSE(sum, analytical, 0.003 * analytical);
    // A hidden process without a normal innovation has no closed form for geometric rows.
    auto ind = std::make_shared<IndependentProcess>(3, std::vector<std::string>{"z"},
                                                    std::vector<std::shared_ptr<Distribution>>{normal1(0.0, 1.0)}, 0,
                                                    std::vector<double>{0.0});
    StateSpaceModel g(ind, {"p"}, {StateSpaceModel::Params{{}, {1.0}, std::make_shared<ConstantDist>(std::vector<double>{1.0})}},
                      {true}, true, 0, {1.0});
    const double z[2] = {0.0, 1.0};
    CHECK(!g.expected_next(0, z, e));
}

TEST(state_space_periodic_and_random_initial) {
    // Two seasons with constants 0 and 10 (C = 0), stage 0 in season 1: stage t >= 1 uses the set of
    // its season (t + 1) % 2.
    auto hidden = std::make_shared<IndependentProcess>(4, std::vector<std::string>{"z"},
                                                       std::vector<std::shared_ptr<Distribution>>{normal1(0.0, 1.0)}, 0,
                                                       std::vector<double>{0.0});
    auto zero = std::make_shared<ConstantDist>(std::vector<double>{0.0});
    StateSpaceModel ssm(hidden, {"y"}, {StateSpaceModel::Params{{0.0}, {0.0}, zero}, StateSpaceModel::Params{{10.0}, {0.0}, zero}},
                        {}, false, 1, {}, normal1(5.0, 1.0));
    Rng rng = make_rng(44, 0, 0);
    double path[4], m0 = 0.0;
    const int N = 20000;
    for (int s = 0; s < N; ++s) {
        ssm.sample_path(path, rng);
        m0 += path[0] / N;
        CHECK(path[1] == 0.0 && path[2] == 10.0 && path[3] == 0.0);
    }
    CHECK_CLOSE(m0, 5.0, 0.03);
}

// ---------------------------------------------------------------- combined process

TEST(combined_process) {
    const int T = 5;
    auto a = std::make_shared<AutoregressiveModel>(T, std::vector<std::string>{"a"}, AutoregressiveModel::Kind::Linear,
                                                   std::vector<AutoregressiveModel::Params>{{{1.0}, {0.5}, normal1(0.0, 0.1)}},
                                                   0, std::vector<double>{0.0});
    auto b = std::make_shared<IndependentProcess>(T, std::vector<std::string>{"b", "c"},
                                                  std::vector<std::shared_ptr<Distribution>>{std::make_shared<NormalDist>(
                                                      NormalDist::diagonal({10.0, 20.0}, {1.0, 1.0}))},
                                                  0, std::vector<double>{1.0, 2.0});
    CombinedProcess c({a, b});
    CHECK(c.dim() == 3 && c.num_stages() == T);
    CHECK(c.names() == (std::vector<std::string>{"a", "b", "c"}));

    // Determinism: the same stream gives the same path, another stream a different one.
    std::vector<double> p1(T * 3), p2(T * 3), p3(T * 3);
    Rng r1 = make_rng(51, 0, 0), r2 = make_rng(51, 0, 0), r3 = make_rng(52, 0, 0);
    c.sample_path(p1.data(), r1);
    c.sample_path(p2.data(), r2);
    c.sample_path(p3.data(), r3);
    CHECK(p1 == p2);
    CHECK(p1 != p3);
    CHECK(p1[0] == 0.0 && p1[1] == 1.0 && p1[2] == 2.0);

    // Means of the components at the last stage, and independence of the components.
    Rng rng = make_rng(53, 0, 0);
    const int N = 50000;
    double ma = 0.0, mb = 0.0, mab = 0.0;
    for (int s = 0; s < N; ++s) {
        c.sample_path(p1.data(), rng);
        ma += p1[(T - 1) * 3] / N;
        mb += p1[(T - 1) * 3 + 1] / N;
        mab += p1[(T - 1) * 3] * p1[(T - 1) * 3 + 1] / N;
    }
    CHECK_CLOSE(ma, 2.0 * (1.0 - std::pow(0.5, T - 1)), 0.003);
    CHECK_CLOSE(mb, 10.0, 0.02);
    CHECK_CLOSE(mab - ma * mb, 0.0, 0.01);

    // expected_next concatenates the components' expectations.
    const double x[3] = {3.0, 0.0, 0.0};
    double e[3];
    CHECK(c.expected_next(0, x, e));
    CHECK(e[0] == 2.5 && e[1] == 10.0 && e[2] == 20.0);
    auto tss = std::make_shared<TimeSeriesSample>(std::vector<double>(T, 1.0), 1, T, std::vector<std::string>{"d"});
    CombinedProcess without({a, tss});
    CHECK(!without.expected_next(0, x, e));

    bool threw = false;
    try {
        CombinedProcess dup({a, a});
    } catch (const std::runtime_error& ex) {
        threw = std::string(ex.what()).find("duplicate state variable a") != std::string::npos;
    }
    CHECK(threw);
    threw = false;
    try {
        auto short_b = std::make_shared<IndependentProcess>(T - 1, std::vector<std::string>{"z"},
                                                            std::vector<std::shared_ptr<Distribution>>{normal1(0.0, 1.0)}, 0,
                                                            std::vector<double>{0.0});
        CombinedProcess bad({a, short_b});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

// parallel_for (common.hpp) runs on persistent workers: every index is visited once per call for
// any thread count, calls can follow each other with different thread counts, nested and
// concurrent calls fall back to fresh threads, and an exception in a chunk reaches the caller.
TEST(parallel_for_worker_pool) {
    for (int round = 0; round < 50; ++round) {
        const int threads = 1 + round % 6, n = 1 + (round * 7) % 40;
        std::vector<int> hits(n, 0);
        std::vector<int> chunk_of(n, -1);
        fsddp::parallel_for(n, threads, [&](int b, int e, int k) {
            for (int i = b; i < e; ++i) {
                ++hits[i];
                chunk_of[i] = k;
            }
        });
        for (int i = 0; i < n; ++i) CHECK(hits[i] == 1);
        for (int i = 1; i < n; ++i) CHECK(chunk_of[i] >= chunk_of[i - 1]);   // contiguous chunks in order
    }
    // Nested call inside a chunk.
    std::vector<int> inner(4 * 10, 0);
    fsddp::parallel_for(4, 4, [&](int begin, int end, int) {
        for (int o = begin; o < end; ++o)
            fsddp::parallel_for(10, 3, [&](int ib, int ie, int) {
                for (int i = ib; i < ie; ++i) ++inner[o * 10 + i];
            });
    });
    for (int v : inner) CHECK(v == 1);
    // Concurrent calls from two threads.
    std::vector<int> a(1000, 0), b(1000, 0);
    std::thread other([&] {
        for (int r = 0; r < 20; ++r)
            fsddp::parallel_for(1000, 4, [&](int s, int e, int) {
                for (int i = s; i < e; ++i) ++a[i];
            });
    });
    for (int r = 0; r < 20; ++r)
        fsddp::parallel_for(1000, 4, [&](int s, int e, int) {
            for (int i = s; i < e; ++i) ++b[i];
        });
    other.join();
    for (int i = 0; i < 1000; ++i) CHECK(a[i] == 20 && b[i] == 20);
    // Exceptions are rethrown on the caller, and the workers stay usable.
    bool threw = false;
    try {
        fsddp::parallel_for(8, 4, [&](int begin, int, int k) {
            if (k == 2) throw std::runtime_error("chunk " + std::to_string(begin));
        });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    int sum = 0;
    std::vector<int> part(4, 0);
    fsddp::parallel_for(4, 4, [&](int begin, int, int k) { part[k] = begin + 1; });
    for (int v : part) sum += v;
    CHECK(sum == 1 + 2 + 3 + 4);
}

// A child created by fork() has none of the parent's pool workers: parallel_for there starts its
// own. The fork happens while another thread of the parent keeps the pool busy, so the parent's
// pool state (busy flag, mutex, round in progress) at the fork must not matter in the child.
TEST(parallel_for_after_fork) {
#if !defined(_WIN32)
    std::vector<int> warm(64, 0);
    fsddp::parallel_for(64, 4, [&](int b, int e, int) {
        for (int i = b; i < e; ++i) ++warm[i];
    });
    std::atomic<bool> stop{false};
    std::vector<long> sink(4, 0);
    std::thread busy([&] {
        while (!stop.load())
            fsddp::parallel_for(4, 4, [&](int b, int e, int) {
                for (int i = b; i < e; ++i) ++sink[i];
            });
    });
    for (int trial = 0; trial < 5; ++trial) {
        const pid_t pid = ::fork();
        if (pid == 0) {
            std::vector<int> hits(1000, 0);
            fsddp::parallel_for(1000, 4, [&](int b, int e, int) {
                for (int i = b; i < e; ++i) ++hits[i];
            });
            for (int v : hits)
                if (v != 1) ::_exit(1);
            ::_exit(0);
        }
        CHECK(pid > 0);
        int status = 0;
        CHECK(::waitpid(pid, &status, 0) == pid);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    stop = true;
    busy.join();
#endif
}

TEST_MAIN()
