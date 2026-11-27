// Tests for the random streams (random.hpp): the first values of every sampler for fixed seeds,
// pinned so that the same test on Linux, macOS and Windows checks that the streams are the same
// everywhere (exact for engine words, integers, uniforms, shuffles and lattice paths; relative
// 1e-13 for variates computed with floating-point arithmetic, which may differ in the last bits
// between math libraries and with fused multiply-add), plus the properties that do not depend on
// the stream (ranges, edge cases, unbiasedness of the integer method). Statistical tests on large
// samples and a subset of these pins are in tests/python/test_random_streams.py, which also runs
// against every wheel; these tests run in CI on Linux x86_64.
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "fsddp/lattice.hpp"
#include "fsddp/process.hpp"
#include "testing.hpp"

using namespace fsddp;

namespace {

void check_rel(double a, double b, double rel = 1e-13) {
    CHECK_CLOSE(a, b, rel * std::fabs(b));
}

// The first draws of a two-dimensional distribution, row by row.
std::vector<double> draws(const Distribution& d, std::uint64_t seed, int n) {
    Rng r = make_rng(seed, 0, 0);
    std::vector<double> out(static_cast<std::size_t>(n) * d.dim());
    for (int k = 0; k < n; ++k) d.sample(out.data() + static_cast<std::size_t>(k) * d.dim(), r);
    return out;
}

}  // namespace

// make_rng: std::seed_seq and std::mt19937_64 are fixed by the standard.
TEST(engine_words) {
    Rng r = make_rng(2026, 7, 3);
    const std::uint64_t expected[4] = {0xdbc6a9a11d3e945full, 0x67f3a869dccf4f02ull, 0x157327d439854111ull,
                                       0xfe2c282b3234168aull};
    for (std::uint64_t e : expected) CHECK(r() == e);
}

TEST(uniform01_values) {
    Rng r = make_rng(2026, 1, 0);
    const double expected[6] = {0x1.42d673aeb99dep-1, 0x1.76329b36c3e8cp-3, 0x1.8f993a393fdbcp-3,
                                0x1.f507e21dda054p-3, 0x1.bc00363c401bep-2, 0x1.a25397ffb648fp-1};
    for (double e : expected) CHECK(uniform01(r) == e);
    // The top 53 bits of one engine word, so values lie in [0, 1 - 2^-53].
    Rng a(0);
    const std::uint64_t first = Rng(0)();
    CHECK(uniform01(a) == static_cast<double>(first >> 11) * 0x1.0p-53);
    CHECK(static_cast<double>(~0ull >> 11) * 0x1.0p-53 == 1.0 - 0x1.0p-53);
}

TEST(uniform_below_values) {
    Rng r = make_rng(2026, 2, 0);
    const std::uint64_t small[12] = {3, 3, 7, 1, 8, 2, 0, 2, 4, 8, 9, 7};
    for (std::uint64_t e : small) CHECK(uniform_below(r, 10) == e);
    const std::uint64_t big[4] = {7566732667026374886ull, 6304754691685412131ull, 9174928634605099948ull,
                                  9130115490067013669ull};
    for (std::uint64_t e : big) CHECK(uniform_below(r, (1ull << 63) + 5) == e);
    const std::uint64_t mid[4] = {369019, 878171, 427894, 274468};
    for (std::uint64_t e : mid) CHECK(uniform_below(r, 1000003) == e);
    // n = 1 consumes one word and gives 0; every value lies in [0, n).
    Rng a = make_rng(1, 1, 1), b = make_rng(1, 1, 1);
    CHECK(uniform_below(a, 1) == 0);
    b();
    CHECK(a() == b());
    for (int k = 0; k < 10000; ++k) CHECK(uniform_below(a, 3) < 3);
}

// Unbiased for an n near 2^64, where taking the word modulo n would favour the low values twice
// as often: n = 3 * 2^62, the three thirds [0, 2^62), [2^62, 2^63), [2^63, n) equally likely.
TEST(uniform_below_unbiased_for_large_n) {
    const std::uint64_t n = 3ull << 62;
    Rng r = make_rng(77, 1, 0);
    const int draws_n = 300000;
    int count[3] = {0, 0, 0};
    for (int k = 0; k < draws_n; ++k) ++count[uniform_below(r, n) >> 62];
    for (int c : count) CHECK_CLOSE(c / static_cast<double>(draws_n), 1.0 / 3.0, 0.005);   // 6 standard errors
}

TEST(fisher_yates_shuffle_values) {
    Rng r = make_rng(2026, 3, 0);
    std::vector<int> v(12);
    std::iota(v.begin(), v.end(), 0);
    fisher_yates_shuffle(v.begin(), v.end(), r);
    CHECK((v == std::vector<int>{1, 9, 2, 7, 11, 8, 5, 3, 6, 0, 10, 4}));
    // Empty and single-element ranges consume nothing.
    Rng a = make_rng(3, 3, 3), b = make_rng(3, 3, 3);
    std::vector<int> e, one{5};
    fisher_yates_shuffle(e.begin(), e.end(), a);
    fisher_yates_shuffle(one.begin(), one.end(), a);
    CHECK(one[0] == 5 && a() == b());
}

TEST(standard_normal_values) {
    Rng r = make_rng(2026, 4, 0);
    const double expected[8] = {1.0828637367853273, 0.73877666225155714, 0.27251554850635212,
                                -0.33721929066885381, 0.95091631620818307, -0.605111995640645,
                                1.6798275386930028, 0.095296145003982813};
    for (double e : expected) check_rel(standard_normal(r), e);
    // The tail beyond r = 3.654...: the number of tail draws among the first million (expected
    // 258) and the first of them.
    Rng q = make_rng(2026, 5, 0);
    long tails = 0, first = -1;
    double first_value = 0.0;
    for (long k = 0; k < 1000000; ++k) {
        const double z = standard_normal(q);
        if (std::fabs(z) > 3.6541528853610088) {
            if (first < 0) {
                first = k;
                first_value = z;
            }
            ++tails;
        }
    }
    CHECK(tails == 257);
    CHECK(first == 11266);
    check_rel(first_value, -4.0079767773615034);
}

TEST(gamma_chi_square_student_t_values) {
    const double shapes[4] = {0.3, 1.0, 2.5, 30.0};
    const double gamma[4][4] = {
        {0.39011150322429561, 2.4166771973375107, 0.00037647778892588741, 0.00084885487634002216},
        {0.22401547930302371, 0.23008146042288638, 0.49149903852704091, 0.99262288912927721},
        {1.6112101943951598, 2.9459306053034262, 1.7664093383446731, 2.9775275254861158},
        {32.755577634881817, 20.647628407833032, 38.109525634872803, 32.957931489641389}};
    for (int s = 0; s < 4; ++s) {
        Rng r = make_rng(2026, 6, static_cast<std::uint64_t>(shapes[s] * 10));
        for (double e : gamma[s]) check_rel(standard_gamma(r, shapes[s]), e);
    }
    Rng c = make_rng(2026, 7, 0);
    for (double e : {2.9192309162165788, 1.4750219630651153, 0.93300564309452205, 7.0003719231004444})
        check_rel(chi_squared(c, 3.0), e);
    Rng t1 = make_rng(2026, 8, 7);
    for (double e : {-1.4242555587418537, 10.896932228266961, -1.6683778515589687, 1.8933238536188064})
        check_rel(student_t(t1, 0.7), e);
    Rng t5 = make_rng(2026, 8, 50);
    for (double e : {-0.82759579539580397, 1.1988278833076855, -0.0072653786803461842, -1.3456945244617231})
        check_rel(student_t(t5, 5.0), e);
    // Infinite degrees of freedom: the normal itself, one normal per draw.
    Rng a = make_rng(5, 5, 5), b = make_rng(5, 5, 5);
    for (int k = 0; k < 100; ++k) CHECK(student_t(a, kInf) == standard_normal(b));
    CHECK(std::isnan(standard_gamma(a, 0.0)) && std::isnan(standard_gamma(a, -1.0)));
}

// The distributions, processes and lattice paths built on the samplers.
TEST(distribution_and_path_values) {
    const std::vector<double> normal = draws(NormalDist({1.0, -2.0}, {4.0, 1.2, 1.2, 1.0}), 11, 3);
    const double en[6] = {-0.19832536751805629, -1.7141239089729077, -0.88434062521548107,
                          -2.6573542546436002, 3.3085855341274666, -1.1134463131609842};
    for (int k = 0; k < 6; ++k) check_rel(normal[k], en[k]);
    const std::vector<double> uniform = draws(UniformDist({-1.0, 10.0}, {1.0, 20.0}), 12, 3);
    const double eu[6] = {-0.21172824671086898, 10.518257826914484, -0.022751237587487871,
                          10.146886043335156, -0.39618529761149945, 10.63825010743084};
    for (int k = 0; k < 6; ++k) check_rel(uniform[k], eu[k]);
    const std::vector<double> t = draws(StudentTDist::diagonal({0.0, 5.0}, {1.0, 2.0}, {4.0, 1.5}), 13, 3);
    const double et[6] = {0.897705063314433, 4.5162997276144194, 1.2600676682475935,
                          5.2337843233868231, -0.28120671111949691, 6.3082930025791377};
    for (int k = 0; k < 6; ++k) check_rel(t[k], et[k]);

    std::vector<double> rows(7);
    std::iota(rows.begin(), rows.end(), 0.0);
    CHECK((draws(EmpiricalDist(rows, 1, true), 14, 10) == std::vector<double>{5, 4, 6, 2, 5, 3, 3, 3, 5, 1}));
    CHECK((draws(EmpiricalDist(rows, 1, false), 15, 14) ==
           std::vector<double>{0, 5, 1, 3, 2, 6, 4, 6, 3, 1, 2, 0, 4, 5}));

    auto eps = std::make_shared<NormalDist>(NormalDist::diagonal({0.0, 0.0}, {1.0, 0.8}));
    AutoregressiveModel ar(4, {"a", "b"}, AutoregressiveModel::Kind::Linear, {{{1.5, 1.0}, {0.5, 0.0, 0.0, 0.5}, eps}},
                           0, {3.0, 2.0});
    Rng r = make_rng(16, 0, 0);
    std::vector<double> p(8);
    ar.sample_path(p.data(), r);
    const double ep[8] = {3, 2, 2.7711791019248864, 2.9068084600507254, 4.1868747451461008, 2.8773875407155414,
                          1.8260460857244796, 2.0536362037599218};
    for (int k = 0; k < 8; ++k) check_rel(p[k], ep[k]);
    auto leps = std::make_shared<NormalDist>(NormalDist::diagonal({0.0}, {0.3}));
    AutoregressiveModel lg(5, {"x"}, AutoregressiveModel::Kind::Log, {{{0.2}, {0.8}, leps}}, 0, {2.0});
    std::vector<double> q(5);
    lg.sample_path(q.data(), r);
    const double eq[5] = {2, 2.6164729604092911, 2.1043184522147516, 2.2808107810819727, 2.2914669176271936};
    for (int k = 0; k < 5; ++k) check_rel(q[k], eq[k]);
    Rng r19 = make_rng(19, 0, 0);
    lg.sample_path(q.data(), r19);
    const double eq19[5] = {2, 3.126037259361849, 4.664883941240537, 5.315383120607949, 4.86788704429697};
    for (int k = 0; k < 5; ++k) check_rel(q[k], eq19[k]);

    // Lattice paths: uniform01 against cumulative probabilities, exact.
    Lattice l;
    l.T = 3;
    l.dim = 1;
    l.K = {1, 3, 2};
    l.x = {{0.0}, {1.0, 2.0, 3.0}, {4.0, 5.0}};
    l.prob = {{1.0}, {0.2, 0.5, 0.3}, {0.5, 0.5}};
    l.fwd.resize(2);
    l.fwd[0].ptr = {0, 3};
    l.fwd[0].idx = {0, 1, 2};
    l.fwd[0].val = {0.2, 0.5, 0.3};
    l.fwd[1].ptr = {0, 2, 4, 6};
    l.fwd[1].idx = {0, 1, 0, 1, 0, 1};
    l.fwd[1].val = {0.9, 0.1, 0.5, 0.5, 0.25, 0.75};
    l.finalize();
    Rng lr = make_rng(17, 0, 0);
    const int expected_paths[8][3] = {{0, 2, 1}, {0, 1, 0}, {0, 1, 1}, {0, 1, 0},
                                      {0, 2, 1}, {0, 1, 1}, {0, 0, 0}, {0, 0, 0}};
    for (const auto& e : expected_paths) {
        int nodes[3];
        l.sample_path(nodes, lr);
        CHECK(nodes[0] == e[0] && nodes[1] == e[1] && nodes[2] == e[2]);
    }

}

// The standard normal quantile of the convergence check (AS 241): the values of Python's
// statistics.NormalDist.inv_cdf, which implements the same algorithm, in the centre and in both
// tail branches, the symmetry and the ends of the range.
TEST(normal_quantile_values) {
    const double p[8] = {0.75, 0.9, 0.95, 0.975, 0.99, 0.999, 1e-10, 1e-20};
    const double e[8] = {0.6744897501960817, 1.2815515655446006, 1.6448536269514715, 1.9599639845400534,
                         2.3263478740408408, 3.090232306167813, -6.361340902404057, -9.262340089798407};
    for (int k = 0; k < 8; ++k) check_rel(normal_quantile(p[k]), e[k], 1e-15);
    // 1 - p is exact enough for the symmetry only away from the tails (1 - 1e-20 rounds to 1)
    for (int k = 0; k < 6; ++k) check_rel(normal_quantile(1.0 - p[k]), -normal_quantile(p[k]), 1e-12);
    CHECK(normal_quantile(0.5) == 0.0);
    CHECK(normal_quantile(0.0) == -kInf && normal_quantile(1.0) == kInf);
    CHECK(std::isnan(normal_quantile(-0.1)) && std::isnan(normal_quantile(1.5)) && std::isnan(normal_quantile(kNaN)));
}

TEST_MAIN()
