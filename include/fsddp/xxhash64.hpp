// XXH64, the 64-bit hash of the xxHash family (Yann Collet, BSD-2-Clause algorithm description at
// https://github.com/Cyan4973/xxHash/blob/dev/doc/xxhash_spec.md), implemented here from the
// specification so that the binary files need no extra dependency.
//
// The binary value-function and lattice files (persist.hpp) store the XXH64 (seed 0) of their
// content as a checksum. XXH64 processes 32-byte stripes in four independent 64-bit lanes and runs
// at several GB/s; it detects accidental corruption (it is not a cryptographic hash). Input bytes
// are read as little-endian words on every host, so a file has the same checksum everywhere.
//
// Two interfaces with identical results:
//   std::uint64_t h = xxh64(data, size, seed);             // one buffer
//   Xxh64 s(seed); s.update(p, n); s.update(q, m); s.digest();   // streamed in pieces
// tests/cpp/test_persist.cpp checks both against the reference test vectors of the xxHash project.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace fsddp {

namespace xxh64_detail {

constexpr std::uint64_t kP1 = 0x9E3779B185EBCA87ULL;
constexpr std::uint64_t kP2 = 0xC2B2AE3D27D4EB4FULL;
constexpr std::uint64_t kP3 = 0x165667B19E3779F9ULL;
constexpr std::uint64_t kP4 = 0x85EBCA77C2B2AE63ULL;
constexpr std::uint64_t kP5 = 0x27D4EB2F165667C5ULL;

inline std::uint64_t rotl(std::uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

inline bool little_endian_host() {
    const std::uint16_t one = 1;
    unsigned char first;
    std::memcpy(&first, &one, 1);
    return first == 1;
}

// Little-endian 64- and 32-bit loads from unaligned memory.
inline std::uint64_t read64(const unsigned char* p) {
    std::uint64_t v;
    std::memcpy(&v, p, 8);
    if (!little_endian_host()) {
        std::uint64_t s = 0;
        for (int k = 7; k >= 0; --k) s = (s << 8) | p[k];
        v = s;
    }
    return v;
}
inline std::uint32_t read32(const unsigned char* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    if (!little_endian_host()) v = std::uint32_t(p[0]) | std::uint32_t(p[1]) << 8 | std::uint32_t(p[2]) << 16 | std::uint32_t(p[3]) << 24;
    return v;
}

// One lane step: accumulate an 8-byte input word.
inline std::uint64_t round(std::uint64_t acc, std::uint64_t input) {
    acc += input * kP2;
    acc = rotl(acc, 31);
    return acc * kP1;
}

// Folds one lane into the hash after the stripes.
inline std::uint64_t merge_round(std::uint64_t h, std::uint64_t lane) {
    h ^= round(0, lane);
    return h * kP1 + kP4;
}

// The four lanes over n / 32 stripes starting at p; returns the number of bytes consumed.
inline std::size_t stripes(std::uint64_t v[4], const unsigned char* p, std::size_t n) {
    const unsigned char* const begin = p;
    const unsigned char* const limit = p + (n & ~static_cast<std::size_t>(31));
    std::uint64_t v1 = v[0], v2 = v[1], v3 = v[2], v4 = v[3];
    for (; p < limit; p += 32) {
        v1 = round(v1, read64(p));
        v2 = round(v2, read64(p + 8));
        v3 = round(v3, read64(p + 16));
        v4 = round(v4, read64(p + 24));
    }
    v[0] = v1;
    v[1] = v2;
    v[2] = v3;
    v[3] = v4;
    return static_cast<std::size_t>(p - begin);
}

// Hash of the final state: lanes (or the seed for inputs shorter than 32 bytes), the total length,
// the trailing tail (< 32 bytes) and the avalanche.
inline std::uint64_t finish(const std::uint64_t v[4], std::uint64_t seed, std::uint64_t total, const unsigned char* tail,
                            std::size_t n) {
    std::uint64_t h;
    if (total >= 32) {
        h = rotl(v[0], 1) + rotl(v[1], 7) + rotl(v[2], 12) + rotl(v[3], 18);
        for (int k = 0; k < 4; ++k) h = merge_round(h, v[k]);
    } else {
        h = seed + kP5;
    }
    h += total;
    for (; n >= 8; n -= 8, tail += 8) {
        h ^= round(0, read64(tail));
        h = rotl(h, 27) * kP1 + kP4;
    }
    if (n >= 4) {
        h ^= static_cast<std::uint64_t>(read32(tail)) * kP1;
        h = rotl(h, 23) * kP2 + kP3;
        tail += 4;
        n -= 4;
    }
    for (; n > 0; --n, ++tail) {
        h ^= *tail * kP5;
        h = rotl(h, 11) * kP1;
    }
    h ^= h >> 33;
    h *= kP2;
    h ^= h >> 29;
    h *= kP3;
    h ^= h >> 32;
    return h;
}

}  // namespace xxh64_detail

/// Streaming XXH64: update() with the input in any number of pieces, digest() for the hash of
/// everything so far (the state stays usable).
class Xxh64 {
public:
    explicit Xxh64(std::uint64_t seed = 0) : seed_(seed) {
        using namespace xxh64_detail;
        v_[0] = seed + kP1 + kP2;
        v_[1] = seed + kP2;
        v_[2] = seed;
        v_[3] = seed - kP1;
    }

    void update(const void* data, std::size_t n) {
        const unsigned char* p = static_cast<const unsigned char*>(data);
        total_ += n;
        // Complete a partly filled stripe first.
        if (fill_ > 0) {
            const std::size_t take = n < 32 - fill_ ? n : 32 - fill_;
            std::memcpy(buf_ + fill_, p, take);
            fill_ += take;
            p += take;
            n -= take;
            if (fill_ < 32) return;
            xxh64_detail::stripes(v_, buf_, 32);
            fill_ = 0;
        }
        const std::size_t done = xxh64_detail::stripes(v_, p, n);
        p += done;
        n -= done;
        if (n > 0) {
            std::memcpy(buf_, p, n);
            fill_ = n;
        }
    }

    std::uint64_t digest() const { return xxh64_detail::finish(v_, seed_, total_, buf_, fill_); }

private:
    std::uint64_t seed_;
    std::uint64_t v_[4];
    std::uint64_t total_ = 0;
    unsigned char buf_[32] = {};
    std::size_t fill_ = 0;   // bytes of an incomplete stripe in buf_
};

/// XXH64 of n bytes at `data`.
inline std::uint64_t xxh64(const void* data, std::size_t n, std::uint64_t seed = 0) {
    using namespace xxh64_detail;
    const unsigned char* p = static_cast<const unsigned char*>(data);
    std::uint64_t v[4] = {seed + kP1 + kP2, seed + kP2, seed, seed - kP1};
    const std::size_t done = stripes(v, p, n);
    return finish(v, seed, n, p + done, n - done);
}

}  // namespace fsddp
