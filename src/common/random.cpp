// Implementation of random.hpp: stream derivation and the samplers that are not inline (normal,
// gamma, chi-square, Student t). The algorithms and the order of the engine calls are part of the
// library's results (every seeded path, lattice and training run depends on them); see the head of
// random.hpp before changing anything here.
#include "fsddp/random.hpp"

#include <cmath>
#include <limits>

#include "ziggurat_tables.hpp"

// No fused multiply-add contraction in the functions of this file, so that the variates are rounded
// alike with and without FMA instructions (every arm64; x86-64-v3 or -march=native on x86-64). By
// default clang contracts a * b + c within an expression and GCC, for C++ under every -std, also
// across statements; MSVC's /fp:precise does not contract (Visual Studio 2022 and later). For GCC
// the setting is a per-function optimize attribute, which also keeps link-time optimization from
// inlining these functions into callers compiled with contraction.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace fsddp {

namespace {

// One step of the splitmix64 generator: advances the state s and returns a well-mixed 64-bit word.
std::uint64_t splitmix64(std::uint64_t& s) {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// A normal variate beyond r = kZigguratR (Marsaglia 1964): x = -ln(u1) / r and y = -ln(u2) with
// u1, u2 uniform on (0, 1], accepted when 2 y >= x^2; the variate is r + x with the given sign.
double normal_tail(Rng& rng, bool negative) {
    double x, y;
    do {
        x = -std::log(1.0 - uniform01(rng)) / detail::kZigguratR;
        y = -std::log(1.0 - uniform01(rng));
    } while (y + y < x * x);
    const double z = detail::kZigguratR + x;
    return negative ? -z : z;
}

}  // namespace

Rng make_rng(std::uint64_t seed, std::uint64_t purpose, std::uint64_t index) {
    // Combine the three inputs with odd multipliers, then expand them into a seed sequence of four
    // splitmix64 words (std::seed_seq spreads them over the Mersenne twister's state).
    std::uint64_t s = seed * 0x2545F4914F6CDD1DULL + purpose * 0x9E3779B97F4A7C15ULL + index * 0xD1342543DE82EF95ULL + 1;
    std::seed_seq seq{splitmix64(s), splitmix64(s), splitmix64(s), splitmix64(s)};
    return Rng(seq);
}

// Ziggurat over f(x) = exp(-x^2 / 2): layer i (bits 0-7 of the engine output) and a uniform
// u in [-1, 1) (bits 11-63, k * 2^-52 - 1, exact) give x = u X[i]. |x| < X[i+1] lies under the
// density in the whole height of the layer: accepted (the common case, no further arithmetic).
// Layer 0 beyond r is the tail; otherwise a uniform height in [F[i], F[i+1]) is compared with f(x)
// (the wedge), and a rejected point starts over with a new engine output.
double standard_normal(Rng& rng) {
    using detail::kZigguratF;
    using detail::kZigguratX;
    for (;;) {
        const std::uint64_t bits = rng();
        const int i = static_cast<int>(bits & 0xff);
        const double u = static_cast<double>(bits >> 11) * 0x1.0p-52 - 1.0;
        const double x = u * kZigguratX[i];
        if (std::fabs(x) < kZigguratX[i + 1]) return x;
        if (i == 0) return normal_tail(rng, u < 0.0);
        const double y = kZigguratF[i + 1] + (kZigguratF[i] - kZigguratF[i + 1]) * uniform01(rng);
        if (y < std::exp(-0.5 * x * x)) return x;
    }
}

// Marsaglia and Tsang, "A simple method for generating gamma variables" (2000). Shape a >= 1:
// d = a - 1/3, c = 1 / sqrt(9 d); draw a normal x until v = (1 + c x)^3 > 0, then a uniform u;
// accept d v if u < 1 - 0.0331 x^4 (squeeze, no logarithm) or ln u < x^2 / 2 + d (1 - v + ln v).
// Shape a < 1: Gamma(a + 1) U^(1/a) with U uniform on (0, 1].
double standard_gamma(Rng& rng, double shape) {
    if (!(shape > 0.0)) return std::numeric_limits<double>::quiet_NaN();
    if (shape < 1.0) {
        const double g = standard_gamma(rng, shape + 1.0);
        return g * std::pow(1.0 - uniform01(rng), 1.0 / shape);
    }
    const double d = shape - 1.0 / 3.0;
    const double c = 1.0 / std::sqrt(9.0 * d);
    for (;;) {
        double x, v;
        do {
            x = standard_normal(rng);
            v = 1.0 + c * x;
        } while (v <= 0.0);
        v = v * v * v;
        const double u = uniform01(rng);
        const double x2 = x * x;
        if (u < 1.0 - 0.0331 * (x2 * x2)) return d * v;
        if (std::log(u) < 0.5 * x2 + d * (1.0 - v + std::log(v))) return d * v;
    }
}

double chi_squared(Rng& rng, double df) { return 2.0 * standard_gamma(rng, 0.5 * df); }

double student_t(Rng& rng, double df) {
    const double z = standard_normal(rng);
    if (std::isinf(df) && df > 0.0) return z;
    const double c = chi_squared(rng, df);
    return z / std::sqrt(c / df);
}

}  // namespace fsddp
