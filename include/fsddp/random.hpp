// Random number streams and the random variates drawn from them, the same on every platform.
//
// The engine is std::mt19937_64 and make_rng seeds it through std::seed_seq; the C++ standard
// fixes the output of both. The standard library's distributions (std::uniform_int_distribution,
// std::uniform_real_distribution, std::normal_distribution, std::student_t_distribution,
// std::shuffle, ...) are not fixed: libstdc++, libc++ and the Microsoft STL use different
// algorithms, so one seed would give different paths and lattices on Linux, macOS and Windows.
// The samplers below are written out on top of the engine's 64-bit output instead, each with a
// fixed algorithm and a fixed order of the engine calls:
//
//   uniform01        one engine call; its top 53 bits k give k * 2^-53 in [0, 1)
//   uniform_below    Lemire's multiply-and-reject method: one engine call, another one with
//                    probability below n / 2^64
//   fisher_yates_shuffle
//                    from the back: position i (n-1 down to 1) swaps with uniform_below(i + 1)
//   standard_normal  ziggurat with 256 layers (Marsaglia and Tsang 2000; tables in
//                    src/common/ziggurat_tables.hpp): one engine call for the layer (bits 0-7)
//                    and the abscissa (bits 11-63); the wedge test draws one uniform01 and the
//                    tail (Marsaglia's method) two per attempt
//   standard_gamma   Marsaglia and Tsang (2000): a standard normal (drawn again while
//                    1 + c x <= 0), then a uniform01 per attempt;
//                    a shape below 1 draws Gamma(shape + 1) first, then one uniform01 for the
//                    factor U^(1 / shape)
//   chi_squared      2 * standard_gamma(df / 2)
//   student_t        a standard normal z first, then chi_squared(df) c: z / sqrt(c / df)
//
// Integers, uniforms and shuffles are bit-identical on every platform. The other variates are
// identical up to floating-point rounding: about 99.2 % of the normal variates (98.5 % of the
// ziggurat's attempts) end in a rectangle and are a single product of exact numbers
// (bit-identical); the wedge and tail draws, the gamma acceptance test in the rare cases the
// squeeze does not decide and the shape-below-1 factor call exp, log or pow, whose results may
// differ in the last bit between math libraries; and where the target has fused multiply-add
// (arm64, x86-64 with -march=native), compilers contract a * b + c into one rounding by default
// (clang within an expression, GCC for C++ also across statements) in the code that combines
// variates. random.cpp switches contraction off for its own functions with clang and GCC. A
// rounding difference can in principle flip an accept/reject decision (two values within an ulp
// of each other), after which the streams would part; that has probability of the order of 1e-16
// per decision. sqrt and the basic operations are correctly rounded everywhere.
//
// None of these functions keeps state outside the engine, so any draw can be reproduced from the
// engine's state alone.
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>

namespace fsddp {

/// Random number engine used everywhere in the library (64-bit Mersenne twister).
using Rng = std::mt19937_64;

/// Derives an independent random stream from a user seed, a purpose code and an index.
///
/// Multi-threaded phases draw one stream per (seed, purpose, index), e.g. one per sampled path, so
/// that results do not depend on the number of threads or on the thread schedule. Identical inputs
/// give identical streams; different purposes or indices give statistically independent ones (the
/// three values are mixed with splitmix64 into a seed sequence).
Rng make_rng(std::uint64_t seed, std::uint64_t purpose, std::uint64_t index);

/// Uniform double in [0, 1): the top 53 bits of one engine call times 2^-53 (exact).
inline double uniform01(Rng& rng) { return static_cast<double>(rng() >> 11) * 0x1.0p-53; }

namespace detail {
// High and low 64 bits of the 128-bit product a * b.
inline std::uint64_t mul_hi_lo(std::uint64_t a, std::uint64_t b, std::uint64_t& lo) {
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 p = static_cast<unsigned __int128>(a) * b;
    lo = static_cast<std::uint64_t>(p);
    return static_cast<std::uint64_t>(p >> 64);
#else
    const std::uint64_t a0 = a & 0xffffffffu, a1 = a >> 32, b0 = b & 0xffffffffu, b1 = b >> 32;
    const std::uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const std::uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);
    lo = (mid << 32) | (p00 & 0xffffffffu);
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}
}  // namespace detail

/// Uniform integer in [0, n), n >= 1, by Lemire's method ("Fast random integer generation in an
/// interval", 2019): the high word of x * n for an engine output x, rejecting the x whose low word
/// falls below 2^64 mod n. Unbiased.
inline std::uint64_t uniform_below(Rng& rng, std::uint64_t n) {
    std::uint64_t lo;
    std::uint64_t hi = detail::mul_hi_lo(rng(), n, lo);
    if (lo < n) {
        const std::uint64_t threshold = (0 - n) % n;   // 2^64 mod n
        while (lo < threshold) hi = detail::mul_hi_lo(rng(), n, lo);
    }
    return hi;
}

/// Shuffles [first, last) uniformly (Fisher-Yates: for i = n-1 down to 1, swap element i with
/// element uniform_below(i + 1)). Named apart from std::shuffle, which argument-dependent lookup
/// would otherwise find for standard iterators.
template <class RandomIt>
void fisher_yates_shuffle(RandomIt first, RandomIt last, Rng& rng) {
    const auto n = last - first;
    for (auto i = n - 1; i > 0; --i) {
        const std::uint64_t bound = static_cast<std::uint64_t>(i) + 1;
        const auto j = static_cast<decltype(i)>(uniform_below(rng, bound));
        using std::swap;
        swap(first[i], first[j]);
    }
}

/// Standard normal variate (ziggurat; see the head of this file).
double standard_normal(Rng& rng);

/// Gamma variate with the given shape (> 0) and scale 1 (Marsaglia and Tsang).
double standard_gamma(Rng& rng, double shape);

/// Chi-square variate with df > 0 degrees of freedom: 2 * standard_gamma(df / 2).
double chi_squared(Rng& rng, double df);

/// Student-t variate with df > 0 degrees of freedom: z / sqrt(c / df) with z standard normal
/// (drawn first) and c chi-square with df degrees of freedom; the normal z itself for df = +inf.
double student_t(Rng& rng, double df);

}  // namespace fsddp
