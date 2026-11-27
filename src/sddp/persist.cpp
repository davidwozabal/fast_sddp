// Binary value-function and lattice files (persist.hpp).
//
// Layout rules shared by both formats:
// * header (32 bytes): 8-byte magic, format version (u64, kBinaryFormatVersion), byte-order
//   marker (u64 0x0102030405060708), checksum (u64): XXH64 with seed 0 of the version field (bytes
//   [8, 16)) followed by bytes [32, file size), that is of every record after the header
//   including the end marker. Hashing the version makes a damaged version field detectable;

// * every count or scalar is a u64 / i64; every array follows its count and is zero-padded to a
//   multiple of 8 bytes, so that each record starts 8-byte aligned;
// * all values are little-endian (written and read as raw memory on little-endian hosts, swapped
//   element by element on big-endian hosts);
// * the file ends with the marker "FSDDPEND".
// Only files of kBinaryFormatVersion are read; a file of another version is rejected.
// The writer hashes the bytes as it writes them and stores the checksum in the header when the file
// is complete. The reader loads the whole file into one 8-byte aligned buffer, verifies the checksum
// before it parses anything and hands out pointers into the buffer, so arrays are not copied before
// they reach the pools.
//
// Record sequence of a value-function file ("FSDDPVF1"; u64/i64 scalars, typed arrays, str = u64
// length + bytes; an array of length 0 occupies no bytes):
//   header
//   model fingerprint:   u64 T, u64 maximize, per stage t < T: u64 R_t, R_t x (str name, i64 stage)
//   lattice fingerprint: u64 lattice T, u64 K_t per lattice stage, u64 lattice_fingerprint()
//   u64 cut selection code (rule_code), u64 include_archive, u64 with_best (Level1)
//   per stage t < T-1:
//     u64 dim, u64 n, f64[n * dim] point table (omitted when dim is 0)
//     u64 P_t pool records (1: the nodes of the stage share one pool, Sddp::shared_pool; else K_t)
//     u64 m, i32[m] shared point list
//     per pool record i < P_t:
//       i64 m_i (-1: the shared list), i32[m_i] the pool's stored point ids
//       u64 c, f64[c * dim] slopes, f64[c] intercepts, i32[c] anchor ids, u8[c] flags
//       (with_best) i32[m_i] best cut per stored point (index into the node's cuts, -1: none)
//       u64 slot count of the pool, i32[c] LP slot of each cut (-1: archived)
//   per stage t < T: u64 cut-slot count of the stage's LPs; per node i < K_t: u64 n_i,
//     u8[n_i] the node's basis snapshot (Clp status codes 0 .. 5, n_i = 0: none)
//   end marker
// Record sequence of a lattice file ("FSDDPLT1"):
//   header, u64 T, u64 dim, u64 #names, #names x str, i64[T] K, u64 #weights, f64[#weights],
//   per stage f64[K_t * dim] node values, f64[K_0] root probabilities,
//   per stage t < T-1: u64 nnz, u64 shared (1: one row, the row of all K_t rows; 0: K_t rows),
//     i32[shared ? 2 : K_t + 1] row pointers, i32[nnz] columns, f64[nnz] probabilities,
//   end marker
#include "fsddp/persist.hpp"

#include "fsddp/xxhash64.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace fsddp {

namespace {

constexpr char kVfMagic[8] = {'F', 'S', 'D', 'D', 'P', 'V', 'F', '1'};
constexpr char kLtMagic[8] = {'F', 'S', 'D', 'D', 'P', 'L', 'T', '1'};
constexpr char kEndMagic[8] = {'F', 'S', 'D', 'D', 'P', 'E', 'N', 'D'};
constexpr std::uint64_t kByteOrderMarker = 0x0102030405060708ULL;
// Header: magic, version, byte-order marker, checksum.
constexpr std::size_t kHeaderSize = 32;
constexpr std::size_t kChecksumOffset = 24;

bool host_little_endian() {
    const std::uint16_t one = 1;
    unsigned char first;
    std::memcpy(&first, &one, 1);
    return first == 1;
}

// Reverses the bytes of each of n elements of size `size` in place.
void swap_elements(unsigned char* p, std::size_t n, std::size_t size) {
    if (size == 1) return;
    for (std::size_t k = 0; k < n; ++k, p += size) std::reverse(p, p + size);
}

std::size_t padded(std::size_t bytes) { return (bytes + 7) & ~static_cast<std::size_t>(7); }

// Stable codes of the cut selection rules in files.
std::uint64_t rule_code(CutSelection s) {
    switch (s) {
        case CutSelection::Off: return 0;
        case CutSelection::Dominance: return 1;
        case CutSelection::Level1: return 2;
        case CutSelection::Activity: return 3;
    }
    return 0;
}

// ------------------------------------------------------------------------------ writer

// Buffered writer to "<path>.part"; commit() stores the checksum in the header and renames the
// finished file to `path`. Without commit (an exception) the partial file is removed. Every byte
// written after the header goes through the checksum.
class Writer {
public:
    Writer(const std::string& path, const char* what) : path_(path), tmp_(path + ".part"), what_(what) {
        f_ = std::fopen(tmp_.c_str(), "wb");
        if (!f_) throw std::runtime_error(format("%s '%s': cannot open for writing (%s)", what_, path_.c_str(), std::strerror(errno)));
        std::setvbuf(f_, nullptr, _IOFBF, 1 << 20);
    }
    ~Writer() {
        if (f_) {
            std::fclose(f_);
            std::remove(tmp_.c_str());
        }
    }
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    void bytes(const void* p, std::size_t n) {
        if (n > 0 && std::fwrite(p, 1, n, f_) != n)
            throw std::runtime_error(format("%s '%s': write failed (%s)", what_, path_.c_str(), std::strerror(errno)));
        if (hashing_) hash_.update(p, n);
        pos_ += n;
    }
    // Zero bytes up to the next multiple of 8.
    void pad() {
        static const unsigned char zeros[8] = {};
        const std::size_t r = pos_ % 8;
        if (r) bytes(zeros, 8 - r);
    }
    // n elements as little-endian values, then padding.
    template <class T>
    void array(const T* p, std::size_t n) {
        static_assert(std::is_arithmetic<T>::value, "array of numbers");
        if (n == 0) return;
        if (host_little_endian()) {
            bytes(p, n * sizeof(T));
        } else {
            std::vector<unsigned char> buf(n * sizeof(T));
            std::memcpy(buf.data(), p, buf.size());
            swap_elements(buf.data(), n, sizeof(T));
            bytes(buf.data(), buf.size());
        }
        pad();
    }
    void u64(std::uint64_t v) { array(&v, 1); }
    void i64(std::int64_t v) { array(&v, 1); }
    void str(const std::string& s) {
        u64(s.size());
        bytes(s.data(), s.size());
        pad();
    }
    // Magic, version, byte-order marker and a placeholder for the checksum; hashing starts after it,
    // with the version field in front.
    void header(const char* magic) {
        bytes(magic, 8);
        u64(kBinaryFormatVersion);
        u64(kByteOrderMarker);
        u64(0);
        unsigned char v[8];
        for (int k = 0; k < 8; ++k) v[k] = static_cast<unsigned char>(kBinaryFormatVersion >> (8 * k));   // little-endian
        hash_.update(v, 8);
        hashing_ = true;
    }
    // End marker, checksum into the header, close and rename.
    void commit() {
        bytes(kEndMagic, 8);
        unsigned char sum[8];
        const std::uint64_t h = hash_.digest();
        for (int k = 0; k < 8; ++k) sum[k] = static_cast<unsigned char>(h >> (8 * k));   // little-endian
        bool ok = std::fflush(f_) == 0 && std::fseek(f_, static_cast<long>(kChecksumOffset), SEEK_SET) == 0 &&
                  std::fwrite(sum, 1, 8, f_) == 8;
        ok = std::fflush(f_) == 0 && ok;
        const bool closed = std::fclose(f_) == 0;
        f_ = nullptr;
        if (!ok || !closed) {
            std::remove(tmp_.c_str());
            throw std::runtime_error(format("%s '%s': write failed (%s)", what_, path_.c_str(), std::strerror(errno)));
        }
        if (std::rename(tmp_.c_str(), path_.c_str()) != 0) {
            const int err = errno;
            std::remove(tmp_.c_str());
            throw std::runtime_error(format("%s '%s': cannot replace the file (%s)", what_, path_.c_str(), std::strerror(err)));
        }
    }

private:
    std::FILE* f_ = nullptr;
    std::string path_, tmp_;
    const char* what_;
    std::size_t pos_ = 0;
    bool hashing_ = false;
    Xxh64 hash_;
};

// ------------------------------------------------------------------------------ reader

// The whole file in one buffer (8-byte aligned); array<T>(n) returns a pointer to the next n
// elements (byte-swapped in place on big-endian hosts) and skips the padding.
class Reader {
public:
    Reader(const std::string& path, const char* what) : path_(path), what_(what) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) fail(format("cannot open (%s)", std::strerror(errno)));
        long size = -1;
        if (std::fseek(f, 0, SEEK_END) == 0) size = std::ftell(f);
        if (size < 0 || std::fseek(f, 0, SEEK_SET) != 0) {
            std::fclose(f);
            fail("cannot determine the file size");
        }
        size_ = static_cast<std::size_t>(size);
        // operator new returns storage aligned for any fundamental type; the array views below
        // point into it at 8-byte aligned offsets.
        buf_.reset(static_cast<unsigned char*>(::operator new(std::max<std::size_t>(size_, 8))));
        const std::size_t got = size_ > 0 ? std::fread(buf_.get(), 1, size_, f) : 0;
        std::fclose(f);
        if (got != size_) fail("read failed");
    }

    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error(format("%s '%s': %s", what_, path_.c_str(), msg.c_str()));
    }

    template <class T>
    const T* array(std::size_t n) {
        static_assert(std::is_arithmetic<T>::value, "array of numbers");
        if (n == 0) return nullptr;
        if (n > (size_ - pos_) / sizeof(T)) truncated(n * sizeof(T));
        unsigned char* p = buf_.get() + pos_;
        if (!host_little_endian()) swap_elements(p, n, sizeof(T));
        pos_ = std::min(size_, pos_ + padded(n * sizeof(T)));
        return reinterpret_cast<const T*>(p);
    }
    std::uint64_t u64() { return *array<std::uint64_t>(1); }
    std::int64_t i64() { return *array<std::int64_t>(1); }
    // A count of elements of `size` bytes that must fit in the rest of the file.
    std::size_t count(std::size_t size, const char* what) {
        const std::uint64_t n = u64();
        if (n > (size_ - pos_) / std::max<std::size_t>(size, 1))
            fail(format("truncated or corrupt: %s %llu at byte %zu exceeds the file size %zu", what,
                        static_cast<unsigned long long>(n), pos_, size_));
        return static_cast<std::size_t>(n);
    }
    std::string str() {
        const std::size_t n = count(1, "string length");
        std::string s(reinterpret_cast<const char*>(buf_.get() + pos_), n);
        pos_ = std::min(size_, pos_ + padded(n));
        return s;
    }
    // Magic, format version, byte order and the checksum, which is verified here, before anything
    // else is read. `other` is the other format's magic (better message). A header whose magic or
    // version is wrong while the checksum field matches the rest of the file is a damaged header
    // and reported as corrupt.
    void header(const char* magic, const char* other, const char* other_name) {
        if (size_ < 8) fail(format("not a fast-sddp binary file (%zu bytes)", size_));
        if (std::memcmp(buf_.get(), magic, 8) != 0) {
            if (std::memcmp(buf_.get(), other, 8) == 0) fail(format("is a %s, not a %s", other_name, what_));
            if (body_matches_checksum()) fail("corrupt: the magic number in the header is damaged");
            fail(format("not a %s (wrong magic number)", what_));
        }
        if (size_ < kHeaderSize) fail(format("truncated or corrupt: %zu bytes, shorter than the header", size_));
        const std::uint64_t version = stored_u64(8);
        if (version != kBinaryFormatVersion) {
            if (body_matches_checksum()) fail("corrupt: the format version in the header is damaged");
            fail(format("format version %llu, this library reads version %llu", static_cast<unsigned long long>(version),
                        static_cast<unsigned long long>(kBinaryFormatVersion)));
        }
        if (stored_u64(16) != kByteOrderMarker) fail("corrupt: wrong byte-order marker in the header");
        const std::uint64_t stored = stored_u64(kChecksumOffset);
        const std::uint64_t computed = checksum();
        if (stored != computed)
            fail(format("corrupt or truncated: checksum mismatch (stored %016llx, computed %016llx over %zu bytes); "
                        "the file was damaged or cut short after it was written",
                        static_cast<unsigned long long>(stored), static_cast<unsigned long long>(computed), size_));
        pos_ = kHeaderSize;
    }
    void end() {
        if (size_ - pos_ < 8 || std::memcmp(buf_.get() + pos_, kEndMagic, 8) != 0)
            fail(format("truncated or corrupt: end marker missing at byte %zu", pos_));
        if (pos_ + 8 != size_) fail(format("corrupt: %zu bytes after the end marker", size_ - pos_ - 8));
    }

private:
    // The little-endian u64 at byte `offset` of the file (without changing the buffer).
    std::uint64_t stored_u64(std::size_t offset) const {
        std::uint64_t v = 0;
        for (int k = 7; k >= 0; --k) v = (v << 8) | buf_.get()[offset + k];
        return v;
    }
    // Checksum of the file: XXH64 of the version this library writes, then the records after the
    // header.
    std::uint64_t checksum() const {
        Xxh64 h;
        unsigned char v[8];
        for (int k = 0; k < 8; ++k) v[k] = static_cast<unsigned char>(kBinaryFormatVersion >> (8 * k));
        h.update(v, 8);
        h.update(buf_.get() + kHeaderSize, size_ - kHeaderSize);
        return h.digest();
    }
    // Whether the file is long enough for the header and its checksum field matches the rest of the
    // file (the header itself may be damaged).
    bool body_matches_checksum() const {
        return size_ >= kHeaderSize && stored_u64(kChecksumOffset) == checksum();
    }

    [[noreturn]] void truncated(std::size_t need) const {
        fail(format("truncated or corrupt: a record at byte %zu needs %zu bytes, the file has %zu", pos_, need, size_));
    }

    struct Delete {
        void operator()(unsigned char* p) const { ::operator delete(p); }
    };
    std::string path_;
    const char* what_;
    std::unique_ptr<unsigned char, Delete> buf_;
    std::size_t size_ = 0;
    std::size_t pos_ = 0;
};

// ------------------------------------------------------------------------------ hashing

// Word-wise FNV-1a over splitmix64-mixed 64-bit words.
struct Hasher {
    std::uint64_t h = 1469598103934665603ULL;
    static std::uint64_t mix(std::uint64_t z) {
        z += 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    void add(std::uint64_t v) {
        h ^= mix(v);
        h *= 1099511628211ULL;
    }
    void add(const double* p, std::size_t n) {
        for (std::size_t k = 0; k < n; ++k) {
            std::uint64_t bits;
            std::memcpy(&bits, p + k, 8);
            add(bits);
        }
    }
    void add(const int* p, std::size_t n) {
        for (std::size_t k = 0; k < n; ++k) add(static_cast<std::uint64_t>(static_cast<std::int64_t>(p[k])));
    }
};

// Most frequent list among `lists` (the first one on ties); empty when there are none.
const std::vector<int>& most_common(const std::vector<std::vector<int>>& lists) {
    static const std::vector<int> none;
    if (lists.empty()) return none;
    std::map<const std::vector<int>*, int, bool (*)(const std::vector<int>*, const std::vector<int>*)> counts(
        [](const std::vector<int>* a, const std::vector<int>* b) { return *a < *b; });
    const std::vector<int>* best = &lists[0];
    int best_count = 0;
    for (const auto& l : lists) {
        const int c = ++counts[&l];
        if (c > best_count) {
            best_count = c;
            best = &l;
        }
    }
    return *best;
}

}  // namespace

std::uint64_t lattice_fingerprint(const Lattice& l) {
    Hasher h;
    h.add(static_cast<std::uint64_t>(l.T));
    h.add(static_cast<std::uint64_t>(l.dim));
    for (int t = 0; t < l.T; ++t) h.add(static_cast<std::uint64_t>(l.K[t]));
    for (int t = 0; t < l.T; ++t) h.add(l.x[t].data(), l.x[t].size());
    if (!l.prob.empty()) h.add(l.prob[0].data(), l.prob[0].size());
    // Equal rows are always stored once (Lattice::derive_probabilities), so the stored arrays and
    // the shared flag identify the transitions.
    for (int t = 0; t + 1 < l.T; ++t) {
        const Csr& f = l.fwd[t];
        h.add(static_cast<std::uint64_t>(static_cast<std::int64_t>(f.shared_rows)));
        h.add(f.ptr.data(), f.ptr.size());
        h.add(f.idx.data(), f.idx.size());
        h.add(f.val.data(), f.val.size());
    }
    return h.h;
}

// ------------------------------------------------------------------------------ value functions

// Writes the records in the order listed at the top of this file.
void save_value_function(const Sddp& sddp, const std::string& path, bool include_archive) {
    const Model& model = sddp.model();
    const Lattice& lattice = sddp.lattice();
    const std::vector<StageTemplate>& tpl = sddp.templates();
    const int T = static_cast<int>(tpl.size());
    const CutSelection rule = sddp.options().cut_selection;
    const bool pools_keep_points = rule == CutSelection::Level1 || rule == CutSelection::Activity;

    Writer w(path, "value function file");
    w.header(kVfMagic);
    // Model fingerprint.
    w.u64(static_cast<std::uint64_t>(T));
    w.u64(model.maximize() ? 1 : 0);
    for (int t = 0; t < T; ++t) {
        w.u64(tpl[t].final_res.size());
        for (int id : tpl[t].final_res) {
            w.str(model.var(id).name);
            w.i64(model.var(id).stage);
        }
    }
    // Lattice fingerprint.
    w.u64(static_cast<std::uint64_t>(lattice.T));
    for (int t = 0; t < lattice.T; ++t) w.u64(static_cast<std::uint64_t>(lattice.K[t]));
    w.u64(lattice_fingerprint(lattice));
    w.u64(rule_code(rule));
    w.u64(include_archive ? 1 : 0);
    // Level1 pools also store the best cut at each stored point, so that loading needs no replay.
    const bool with_best = rule == CutSelection::Level1;
    w.u64(with_best ? 1 : 0);

    std::vector<int> ids;
    std::vector<double> slopes, intercepts;
    std::vector<int> anchors;
    std::vector<std::uint8_t> flags;
    std::vector<int> position, best;   // pool id -> index in the written cut list; best cut per point
    std::vector<int> cut_slots;        // LP slot of each written cut (-1: archived)
    for (int t = 0; t + 1 < T; ++t) {
        const PointTable& table = sddp.points(t);
        const int dim = table.dim(), n = table.size();
        w.u64(static_cast<std::uint64_t>(dim));
        w.u64(static_cast<std::uint64_t>(n));
        if (n > 0 && dim > 0) w.array(table.point(0), static_cast<std::size_t>(n) * dim);
        // Stored point lists; pools under Off and Dominance keep none and get the whole table. A
        // shared pool is written once.
        const int K = sddp.shared_pool(t) ? 1 : lattice.K[t];
        w.u64(static_cast<std::uint64_t>(K));
        std::vector<std::vector<int>> lists(K);
        for (int i = 0; i < K; ++i) {
            const CutPool& pool = sddp.pool(t, i);
            if (pools_keep_points) {
                lists[i].resize(pool.num_points());
                for (int k = 0; k < pool.num_points(); ++k) lists[i][k] = pool.point_id(k);
            } else {
                lists[i].resize(n);
                std::iota(lists[i].begin(), lists[i].end(), 0);
            }
        }
        const std::vector<int> shared = most_common(lists);
        w.u64(shared.size());
        w.array(shared.data(), shared.size());
        for (int i = 0; i < K; ++i) {
            if (lists[i] == shared) {
                w.i64(-1);
            } else {
                w.i64(static_cast<std::int64_t>(lists[i].size()));
                w.array(lists[i].data(), lists[i].size());
            }
            // Cuts in serial order (oldest first).
            const CutPool& pool = sddp.pool(t, i);
            ids.clear();
            for (int id = 0; id < pool.size(); ++id)
                if (pool.active(id) || (include_archive && pool.archived(id))) ids.push_back(id);
            std::sort(ids.begin(), ids.end(), [&](int a, int b) { return pool.serial(a) < pool.serial(b); });
            slopes.clear();
            intercepts.clear();
            anchors.clear();
            flags.clear();
            for (int id : ids) {
                slopes.insert(slopes.end(), pool.slope(id), pool.slope(id) + dim);
                intercepts.push_back(pool.intercept(id));
                anchors.push_back(pool.anchor_point(id));
                flags.push_back(static_cast<std::uint8_t>((pool.archived(id) ? CutPool::kRestoreArchived : 0) |
                                                          (pool.kept(id) ? CutPool::kRestoreKept : 0)));
            }
            w.u64(ids.size());
            w.array(slopes.data(), slopes.size());
            w.array(intercepts.data(), intercepts.size());
            w.array(anchors.data(), anchors.size());
            w.array(flags.data(), flags.size());
            if (with_best) {
                position.assign(pool.size(), -1);
                for (std::size_t r = 0; r < ids.size(); ++r) position[ids[r]] = static_cast<int>(r);
                best.resize(pool.num_points());
                for (int k = 0; k < pool.num_points(); ++k) best[k] = pool.best_cut(k) < 0 ? -1 : position[pool.best_cut(k)];
                w.array(best.data(), best.size());
            }
            // The slot of every cut decides its row in the stage LPs.
            cut_slots.clear();
            for (int id : ids) cut_slots.push_back(pool.active(id) ? pool.slot(id) : -1);
            w.u64(static_cast<std::uint64_t>(pool.slot_count()));
            w.array(cut_slots.data(), cut_slots.size());
        }
    }
    // Slot counts and node bases: with the slots above they make the stage LPs of a loading
    // optimizer identical to this one's, so that the simplex returns the same solutions.
    for (int t = 0; t < T; ++t) {
        w.u64(static_cast<std::uint64_t>(sddp.num_slots(t)));
        for (int i = 0; i < lattice.K[t]; ++i) {
            const std::vector<std::uint8_t>& b = sddp.node_basis(t, i);
            w.u64(b.size());
            w.array(b.data(), b.size());
        }
    }
    w.commit();
}

// Phase 1 reads and validates the whole file (fingerprints, sizes, ids, flags, end marker) into
// views of the file buffer; phase 2 replaces the point tables and restores the pools in parallel.
// A failure in phase 1 leaves the optimizer unchanged.
ValueFunctionFileInfo load_value_function(Sddp& sddp, const std::string& path) {
    const Model& model = sddp.model();
    const Lattice& lattice = sddp.lattice();
    const std::vector<StageTemplate>& tpl = sddp.templates();
    const int T = static_cast<int>(tpl.size());

    Reader r(path, "value function file");
    r.header(kVfMagic, kLtMagic, "lattice file");

    // Model fingerprint.
    const std::uint64_t file_T = r.u64();
    if (file_T != static_cast<std::uint64_t>(T))
        r.fail(format("saved for a model with %llu stages, this model has %d", static_cast<unsigned long long>(file_T), T));
    const bool file_max = r.u64() != 0;
    if (file_max != model.maximize())
        r.fail(format("saved for a %s problem, this model is a %s problem", file_max ? "maximisation" : "minimisation",
                      model.maximize() ? "maximisation" : "minimisation"));
    auto join = [](const std::vector<std::string>& v) {
        std::string s = "[";
        for (std::size_t k = 0; k < v.size(); ++k) s += (k ? ", " : "") + v[k];
        return s + "]";
    };
    for (int t = 0; t < T; ++t) {
        const std::size_t n = r.count(16, "resource count");
        const std::vector<int>& res = tpl[t].final_res;
        std::vector<std::string> theirs(n), mine;
        bool same = n == res.size();
        for (std::size_t k = 0; k < n; ++k) {
            const std::string name = r.str();
            const std::int64_t stage = r.i64();
            theirs[k] = name + format("(t=%lld)", static_cast<long long>(stage));
            same = same && model.var(res[k]).name == name && model.var(res[k]).stage == stage;
        }
        if (!same) {
            for (int id : res) mine.push_back(model.var(id).name + format("(t=%d)", model.var(id).stage));
            r.fail(format("stage %d has the resources %s in the file, the model has %s", t, join(theirs).c_str(),
                          join(mine).c_str()));
        }
    }
    // Lattice fingerprint.
    const std::uint64_t file_LT = r.u64();
    if (file_LT != static_cast<std::uint64_t>(lattice.T))
        r.fail(format("saved with a lattice of %llu stages, this lattice has %d", static_cast<unsigned long long>(file_LT),
                      lattice.T));
    for (int t = 0; t < lattice.T; ++t) {
        const std::uint64_t k = r.u64();
        if (k != static_cast<std::uint64_t>(lattice.K[t]))
            r.fail(format("saved with a lattice of %llu nodes at stage %d, this lattice has %d",
                          static_cast<unsigned long long>(k), t, lattice.K[t]));
    }
    if (r.u64() != lattice_fingerprint(lattice))
        r.fail("saved with a different lattice (same node counts, but other node values or transition probabilities; a "
               "lattice read back from JSON or CSV can differ in the last bits, save lattices with save_lattice)");

    ValueFunctionFileInfo info;
    const std::uint64_t code = r.u64();
    if (code > 3) r.fail(format("unknown cut selection code %llu", static_cast<unsigned long long>(code)));
    const CutSelection rules[] = {CutSelection::Off, CutSelection::Dominance, CutSelection::Level1, CutSelection::Activity};
    info.cut_selection = rules[code];
    info.has_archive = r.u64() != 0;
    const bool with_best = r.u64() != 0;

    // Parse and validate everything before any pool changes; arrays stay in the file buffer.
    struct NodeData {
        const int* points = nullptr;
        std::size_t num_points = 0;
        const double* slopes = nullptr;
        const double* intercepts = nullptr;
        const int* anchors = nullptr;
        const std::uint8_t* flags = nullptr;
        const int* best = nullptr;   // best cut per stored point (Level1 files), index into the cuts
        std::size_t num_cuts = 0;
        const int* slots = nullptr;  // LP slot per cut
        int slot_count = 0;
    };
    struct StageData {
        const double* x = nullptr;
        std::size_t n = 0;
        std::vector<NodeData> nodes;
        int num_slots = 0;                               // cut-slot count of the stage
        std::vector<std::vector<std::uint8_t>> bases;    // node bases
    };
    std::vector<StageData> stages(T);
    auto check_ids = [&](const int* ids, std::size_t m, std::size_t n, int t, int i, const char* what) {
        for (std::size_t k = 0; k < m; ++k)
            if (ids[k] < 0 || static_cast<std::size_t>(ids[k]) >= n)
                r.fail(format("stage %d%s: %s %d is not in the stage's %zu trial points", t,
                              i < 0 ? "" : format(" node %d", i).c_str(), what, ids[k], n));
    };
    for (int t = 0; t + 1 < T; ++t) {
        StageData& sd = stages[t];
        const std::size_t dim = static_cast<std::size_t>(r.u64());
        if (dim != static_cast<std::size_t>(sddp.points(t).dim()))
            r.fail(format("stage %d: points of dimension %zu, the model's value function has %d", t, dim,
                          sddp.points(t).dim()));
        sd.n = r.count(dim * 8, "point count");
        if (dim > 0) sd.x = r.array<double>(sd.n * dim);
        if (sd.x && !std::all_of(sd.x, sd.x + sd.n * dim, [](double v) { return std::isfinite(v); }))
            r.fail(format("stage %d: a trial point is not finite", t));
        // One pool record per node, or one for a stage whose nodes shared a pool; either fills the
        // pools of this optimizer (Sddp::restore_pool: a shared pool takes record 0, separate pools
        // of a stage saved with one record all take it).
        const std::uint64_t P = r.u64();
        if (P != 1 && P != static_cast<std::uint64_t>(lattice.K[t]))
            r.fail(format("stage %d: %llu pool records for %d nodes", t, static_cast<unsigned long long>(P), lattice.K[t]));
        const int K = static_cast<int>(P);
        const std::size_t n_shared = r.count(4, "point list length");
        const int* shared = r.array<int>(n_shared);
        check_ids(shared, n_shared, sd.n, t, -1, "shared point");
        sd.nodes.resize(K);
        for (int i = 0; i < K; ++i) {
            NodeData& nd = sd.nodes[i];
            const std::int64_t m = r.i64();
            if (m < 0) {
                nd.points = shared;
                nd.num_points = n_shared;
            } else {
                if (static_cast<std::uint64_t>(m) > (std::uint64_t(1) << 40)) r.fail(format("stage %d node %d: corrupt point list", t, i));
                nd.num_points = static_cast<std::size_t>(m);
                nd.points = r.array<int>(nd.num_points);
                check_ids(nd.points, nd.num_points, sd.n, t, i, "stored point");
            }
            // A cut takes dim * 8 + 8 + 4 + 1 bytes (slope, intercept, anchor, flags).
            nd.num_cuts = r.count(dim * 8 + 13, "cut count");
            nd.slopes = r.array<double>(nd.num_cuts * dim);
            nd.intercepts = r.array<double>(nd.num_cuts);
            const auto finite = [](double v) { return std::isfinite(v); };
            if (!std::all_of(nd.slopes, nd.slopes + nd.num_cuts * dim, finite) ||
                !std::all_of(nd.intercepts, nd.intercepts + nd.num_cuts, finite))
                r.fail(format("stage %d node %d: a cut coefficient is not finite", t, i));
            nd.anchors = r.array<int>(nd.num_cuts);
            nd.flags = r.array<std::uint8_t>(nd.num_cuts);
            check_ids(nd.anchors, nd.num_cuts, sd.n, t, i, "anchor point");
            for (std::size_t c = 0; c < nd.num_cuts; ++c) {
                const std::uint8_t f = nd.flags[c];
                if ((f & ~(CutPool::kRestoreArchived | CutPool::kRestoreKept)) != 0 ||
                    f == (CutPool::kRestoreArchived | CutPool::kRestoreKept))
                    r.fail(format("stage %d node %d: invalid flags %d of cut %zu", t, i, f, c));
                if (f & CutPool::kRestoreArchived) ++info.num_archived;
            }
            if (with_best) {
                nd.best = r.array<int>(nd.num_points);
                for (std::size_t k = 0; k < nd.num_points; ++k)
                    if (nd.best[k] < -1 || (nd.best[k] >= 0 && (static_cast<std::size_t>(nd.best[k]) >= nd.num_cuts ||
                                                                (nd.flags[nd.best[k]] & CutPool::kRestoreArchived))))
                        r.fail(format("stage %d node %d: best cut %d of stored point %zu is not an active cut", t, i,
                                      nd.best[k], k));
            }
            const std::uint64_t sc = r.u64();
            if (sc > (std::uint64_t(1) << 30)) r.fail(format("stage %d node %d: corrupt slot count", t, i));
            nd.slot_count = static_cast<int>(sc);
            static const int no_cut = -1;   // a pool without cuts still restores its slot count
            nd.slots = nd.num_cuts > 0 ? r.array<int>(nd.num_cuts) : &no_cut;
            // The slots are checked against the stage's cut-slot count below.
            info.num_cuts += static_cast<long>(nd.num_cuts);
        }
        info.num_points += static_cast<long>(sd.n);
    }
    // Stage slot counts and node bases, validated as Sddp::restore_lp_state does. A saving optimizer
    // grows a stage's count only to fit its pools (StageLp::slot_growth: at most twice the largest
    // pool's slot count plus the two slots of an update) or keeps its initial count (bounded here
    // by 2^16 or the loading optimizer's count), so a larger count is corrupt; every pool's slots
    // lie below the count.
    for (int t = 0; t < T; ++t) {
        StageData& sd = stages[t];
        const std::uint64_t ns = r.u64();
        int max_pool = 0;
        for (const NodeData& nd : sd.nodes) max_pool = std::max(max_pool, nd.slot_count);
        const std::uint64_t cap = std::max<std::uint64_t>({static_cast<std::uint64_t>(sddp.num_slots(t)),
                                                          2 * (static_cast<std::uint64_t>(max_pool) + 2),
                                                          std::uint64_t(1) << 16});
        if (ns < 1 || ns > cap)
            r.fail(format("stage %d: corrupt cut-slot count %llu (pools of at most %d slots)", t,
                          static_cast<unsigned long long>(ns), max_pool));
        sd.num_slots = static_cast<int>(ns);
        for (std::size_t i = 0; i < sd.nodes.size(); ++i) {
            const NodeData& nd = sd.nodes[i];
            if (nd.slot_count > sd.num_slots)
                r.fail(format("stage %d node %zu: %d cut slots, the stage has %d", t, i, nd.slot_count, sd.num_slots));
            std::vector<char> used(nd.slot_count, 0);
            for (std::size_t c = 0; c < nd.num_cuts; ++c) {
                const int s = nd.slots[c];
                const bool archived = nd.flags[c] & CutPool::kRestoreArchived;
                if (archived ? s != -1 : (s < 0 || s >= nd.slot_count || used[s]))
                    r.fail(format("stage %d node %zu: invalid LP slot %d of cut %zu", t, i, s, c));
                if (!archived) used[s] = 1;
            }
        }
        const std::size_t lo = static_cast<std::size_t>(tpl[t].num_cols()) + tpl[t].row_lb.size();
        const std::size_t hi = lo + static_cast<std::size_t>(std::max(sd.num_slots, sddp.num_slots(t)));
        sd.bases.resize(lattice.K[t]);
        for (int i = 0; i < lattice.K[t]; ++i) {
            const std::size_t n = r.count(1, "basis size");
            if (n != 0 && (n < lo || n > hi))
                r.fail(format("stage %d node %d: basis of %zu entries, the stage LP has %zu to %zu", t, i, n, lo, hi));
            const std::uint8_t* b = r.array<std::uint8_t>(n);
            for (std::size_t k = 0; k < n; ++k)
                if (b[k] > 5) r.fail(format("stage %d node %d: invalid basis status %d", t, i, b[k]));
            sd.bases[i].assign(b, b + n);
        }
    }
    r.end();

    // Apply: point tables first (clears the pools), then the pools in parallel.
    std::vector<std::pair<int, int>> nodes;
    for (int t = 0; t + 1 < T; ++t) {
        static const double none = 0.0;
        sddp.set_points(t, stages[t].x ? stages[t].x : &none, static_cast<int>(stages[t].n));
        for (int i = 0; i < lattice.K[t]; ++i) nodes.emplace_back(t, i);
    }
    std::vector<int> idle(nodes.size(), 0);
    parallel_for(static_cast<int>(nodes.size()), sddp.num_threads(), [&](int b, int e, int) {
        for (int k = b; k < e; ++k) {
            const auto [t, i] = nodes[k];
            const NodeData& nd = stages[t].nodes[stages[t].nodes.size() == 1 ? 0 : i];
            idle[k] = sddp.restore_pool(t, i, nd.points, static_cast<int>(nd.num_points), nd.slopes, nd.intercepts,
                                        nd.anchors, static_cast<int>(nd.num_cuts), nd.flags, nd.best, nd.slots,
                                        nd.slot_count);
        }
    });
    for (int v : idle) info.num_idle += v;
    for (int t = 0; t < T; ++t) sddp.restore_lp_state(t, stages[t].num_slots, stages[t].bases);
    Log::info(format("value function loaded from %s: %ld cuts (%ld archived), %ld trial points, saved under %s; "
                     "%ld cuts are the best at no stored point (kept active until demoted)",
                     path.c_str(), info.num_cuts, info.num_archived, info.num_points, to_string(info.cut_selection),
                     info.num_idle));
    return info;
}

// ------------------------------------------------------------------------------ lattices

void save_lattice(const Lattice& l, const std::string& path) {
    Writer w(path, "lattice file");
    w.header(kLtMagic);
    w.u64(static_cast<std::uint64_t>(l.T));
    w.u64(static_cast<std::uint64_t>(l.dim));
    w.u64(l.names.size());
    for (const std::string& n : l.names) w.str(n);
    const std::vector<std::int64_t> K(l.K.begin(), l.K.end());
    w.array(K.data(), K.size());
    w.u64(l.distance_weights.size());
    w.array(l.distance_weights.data(), l.distance_weights.size());
    for (int t = 0; t < l.T; ++t) w.array(l.x[t].data(), l.x[t].size());
    w.array(l.prob[0].data(), l.prob[0].size());
    for (int t = 0; t + 1 < l.T; ++t) {
        const Csr& f = l.fwd[t];
        w.u64(f.idx.size());
        w.u64(f.shared() ? 1 : 0);
        w.array(f.ptr.data(), f.ptr.size());
        w.array(f.idx.data(), f.idx.size());
        w.array(f.val.data(), f.val.size());
    }
    w.commit();
}

// Reads the stored arrays, derives the unconditional probabilities and posteriors, validates.
Lattice load_lattice(const std::string& path) {
    Reader r(path, "lattice file");
    r.header(kLtMagic, kVfMagic, "value function file");
    Lattice l;
    const std::size_t T = r.count(8, "stage count");
    const std::uint64_t dim = r.u64();
    if (T < 1 || dim < 1 || dim > (1u << 20)) r.fail(format("corrupt: %zu stages of dimension %llu", T, static_cast<unsigned long long>(dim)));
    l.T = static_cast<int>(T);
    l.dim = static_cast<int>(dim);
    const std::size_t n_names = r.count(8, "name count");
    if (n_names != 0 && n_names != dim) r.fail(format("corrupt: %zu names for dimension %d", n_names, l.dim));
    for (std::size_t k = 0; k < n_names; ++k) l.names.push_back(r.str());
    const std::int64_t* K = r.array<std::int64_t>(T);
    for (std::size_t t = 0; t < T; ++t) {
        if (K[t] < 1 || K[t] > (std::int64_t(1) << 30)) r.fail(format("corrupt: %lld nodes at stage %zu", static_cast<long long>(K[t]), t));
        l.K.push_back(static_cast<int>(K[t]));
    }
    const std::size_t n_weights = r.count(8, "weight count");
    if (n_weights != 0 && n_weights != dim) r.fail(format("corrupt: %zu weights for dimension %d", n_weights, l.dim));
    const double* wts = r.array<double>(n_weights);
    l.distance_weights.assign(wts, wts + n_weights);
    l.x.resize(T);
    for (std::size_t t = 0; t < T; ++t) {
        const std::size_t n = static_cast<std::size_t>(l.K[t]) * l.dim;
        const double* v = r.array<double>(n);
        l.x[t].assign(v, v + n);
    }
    const double* root = r.array<double>(l.K[0]);
    l.prob.assign(T, {});
    l.prob[0].assign(root, root + l.K[0]);
    l.fwd.resize(T);
    for (std::size_t t = 0; t + 1 < T; ++t) {
        Csr& f = l.fwd[t];
        const std::size_t nnz = r.count(12, "transition count");
        const std::uint64_t shared = r.u64();
        if (shared > 1) r.fail(format("corrupt transitions at stage %zu (shared flag %llu)", t, static_cast<unsigned long long>(shared)));
        const int rows = shared ? 1 : l.K[t];
        const int* ptr = r.array<int>(static_cast<std::size_t>(rows) + 1);
        const int* idx = r.array<int>(nnz);
        const double* val = r.array<double>(nnz);
        // Structure checks before derive_probabilities indexes with these arrays.
        if (ptr[0] != 0 || static_cast<std::size_t>(ptr[rows]) != nnz)
            r.fail(format("corrupt transitions at stage %zu (row pointers)", t));
        for (int i = 0; i < rows; ++i)
            if (ptr[i] > ptr[i + 1]) r.fail(format("corrupt transitions at stage %zu (row pointers)", t));
        for (std::size_t e = 0; e < nnz; ++e)
            if (idx[e] < 0 || idx[e] >= l.K[t + 1]) r.fail(format("corrupt transitions at stage %zu (column index)", t));
        f.ptr.assign(ptr, ptr + rows + 1);
        if (shared) f.shared_rows = l.K[t];
        f.idx.assign(idx, idx + nnz);
        f.val.assign(val, val + nnz);
    }
    l.fwd[T - 1].ptr.assign(static_cast<std::size_t>(l.K[T - 1]) + 1, 0);
    r.end();
    l.derive_probabilities();
    try {
        l.validate();
    } catch (const std::exception& e) {
        r.fail(e.what());
    }
    return l;
}

}  // namespace fsddp
