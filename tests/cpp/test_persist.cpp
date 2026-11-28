// Tests for the binary value-function and lattice files (persist.hpp): exact round trips under every
// cut selection rule, the archive and keep flags, fingerprint and format errors, the checksum
// (XXH64 reference vectors, every single-byte change detected, truncated files), other versions.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "fsddp/persist.hpp"
#include "fsddp/sddp.hpp"
#include "fsddp/xxhash64.hpp"
#include "testing.hpp"

using namespace fsddp;

namespace {

// Message of the exception thrown by f ("" when nothing is thrown).
std::string error_of(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

bool contains(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// A file in the system's temporary directory, removed at the end of the test.
struct TempFile {
    std::string path;
    explicit TempFile(const char* name)
        : path((std::filesystem::temp_directory_path() / (std::string("fsddp_test_") + std::to_string(::getpid()) + "_" + name))
                   .string()) {}
    ~TempFile() { std::remove(path.c_str()); }
};

std::vector<char> read_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

void write_bytes(const std::string& path, const std::vector<char>& b) {
    std::ofstream f(path, std::ios::binary);
    f.write(b.data(), static_cast<std::streamsize>(b.size()));
}

// The file with its checksum field (bytes 24..31) recomputed for its content, so that changed
// records reach the parser.
std::vector<char> with_checksum(std::vector<char> v) {
    Xxh64 h;
    h.update(v.data() + 8, 8);
    h.update(v.data() + 32, v.size() - 32);
    const std::uint64_t c = h.digest();
    for (int k = 0; k < 8; ++k) v[24 + k] = static_cast<char>((c >> (8 * k)) & 0xff);
    return v;
}

// Two-reservoir cascade (as in test_sddp.cpp): storages s1, s2 in [0, 10] are the resources.
std::shared_ptr<Model> reservoir_model(int T, const char* storage1 = "s1") {
    auto m = std::make_shared<Model>("reservoirs");
    const int a = m->state_id("a");
    const int b = m->state_id("b");
    int s1p = -1, s2p = -1;
    for (int t = 0; t < T; ++t) {
        const int s1 = m->add_var(t, storage1, 0.0), s2 = m->add_var(t, "s2", 0.0);
        const int h1 = m->add_var(t, "h1", 0.0), h2 = m->add_var(t, "h2", 0.0);
        const int p1 = m->add_var(t, "p1", 0.0), p2 = m->add_var(t, "p2", 0.0);
        const int g = m->add_var(t, "g", 0.0);
        for (int v : {s1, s2}) m->var(v).ub = Coef::constant(10.0);
        for (int v : {h1, h2}) m->var(v).ub = Coef::constant(5.0);
        m->var(g).obj = Coef::constant(5.0);
        m->var(p1).obj = Coef::constant(0.01);
        m->var(p2).obj = Coef::constant(0.01);
        m->var(h1).obj = Coef::constant(0.02);
        const Coef one = Coef::constant(1.0), minus = Coef::constant(-1.0);
        const Coef in_a = Coef::var(a).max(Coef::constant(0.0));
        const Coef in_b = Coef::var(b).max(Coef::constant(0.0));
        std::vector<std::pair<int, Coef>> r1{{s1, one}, {h1, one}, {p1, one}};
        std::vector<std::pair<int, Coef>> r2{{s2, one}, {h2, one}, {p2, one}, {h1, minus}};
        if (t > 0) {
            r1.push_back({s1p, minus});
            r2.push_back({s2p, minus});
        }
        m->add_row(t, "bal1", Sense::Eq, r1, t == 0 ? in_a.add(4.0) : in_a);
        m->add_row(t, "bal2", Sense::Eq, r2, t == 0 ? in_b.add(3.0) : in_b);
        m->add_row(t, "demand", Sense::Eq, {{h1, one}, {h2, one}, {g, one}}, Coef::constant(6.0 + (t % 4)));
        s1p = s1;
        s2p = s2;
    }
    return m;
}

std::shared_ptr<Lattice> reservoir_lattice(int T, int K, std::uint64_t seed) {
    auto eps = std::make_shared<NormalDist>(NormalDist::diagonal({0.0, 0.0}, {1.0, 0.8}));
    AutoregressiveModel ar(T, {"a", "b"}, AutoregressiveModel::Kind::Linear, {{{1.5, 1.0}, {0.5, 0.0, 0.0, 0.5}, eps}}, 0,
                           {3.0, 2.0});
    LatticeBuilderOptions o;
    o.nodes_per_stage.assign(T, K);
    o.nodes_per_stage[0] = 1;
    o.placement_sample_size = 20000;
    o.transition_sample_size = 20000;
    o.num_threads = 4;
    o.seed = seed;
    return std::make_shared<Lattice>(build_lattice(ar, T, o));
}

SddpOptions options(CutSelection rule, int max_archived) {
    SddpOptions o;
    o.seed = 13;
    o.num_threads = 3;
    o.cut_selection = rule;
    o.max_archived_cuts = max_archived;
    o.activity_window = 4;
    return o;
}

// Ids of the cuts of a pool (active, and archived when asked), oldest first.
std::vector<int> cut_ids(const CutPool& p, bool archived) {
    std::vector<int> ids;
    for (int id = 0; id < p.size(); ++id)
        if (p.active(id) || (archived && p.archived(id))) ids.push_back(id);
    std::sort(ids.begin(), ids.end(), [&](int u, int v) { return p.serial(u) < p.serial(v); });
    return ids;
}

// b's pools equal a's: point tables, stored points, the cuts in serial order with their status and
// keep flags (archived ones only when `archived`), and the exact values at every stored point; with
// `best` (Level1) also the best cut at every stored point and its value.
void check_same_pools(const Sddp& a, const Sddp& b, bool archived, bool best = false) {
    const Lattice& l = a.lattice();
    const int T = static_cast<int>(a.templates().size());
    for (int t = 0; t + 1 < T; ++t) {
        const PointTable& pa = a.points(t);
        const PointTable& pb = b.points(t);
        CHECK(pa.size() == pb.size());
        for (int k = 0; k < pa.size(); ++k)
            for (int d = 0; d < pa.dim(); ++d) CHECK(pa.point(k)[d] == pb.point(k)[d]);
        for (int i = 0; i < l.K[t]; ++i) {
            const CutPool& x = a.pool(t, i);
            const CutPool& y = b.pool(t, i);
            const std::vector<int> ix = cut_ids(x, archived), iy = cut_ids(y, archived);
            CHECK(ix.size() == iy.size());
            CHECK(x.num_active() == y.num_active());
            if (archived) CHECK(x.num_archived() == y.num_archived());
            for (std::size_t r = 0; r < ix.size(); ++r) {
                CHECK(x.status(ix[r]) == y.status(iy[r]));
                CHECK(x.kept(ix[r]) == y.kept(iy[r]));
                CHECK(x.intercept(ix[r]) == y.intercept(iy[r]));
                CHECK(x.anchor_point(ix[r]) == y.anchor_point(iy[r]));
                for (int d = 0; d < x.dim(); ++d) CHECK(x.slope(ix[r])[d] == y.slope(iy[r])[d]);
            }
            const bool keeps = a.options().cut_selection == CutSelection::Level1 ||
                               a.options().cut_selection == CutSelection::Activity;
            if (keeps) {
                CHECK(x.num_points() == y.num_points());
                for (int k = 0; k < x.num_points(); ++k) {
                    CHECK(x.point_id(k) == y.point_id(k));
                    const double* p = pa.point(x.point_id(k));
                    CHECK(x.value_at(p) == y.value_at(p));
                    if (!best) continue;
                    CHECK(x.best_value(k) == y.best_value(k));
                    const auto rank = [](const std::vector<int>& v, int id) { return std::find(v.begin(), v.end(), id) - v.begin(); };
                    CHECK((x.best_cut(k) < 0) == (y.best_cut(k) < 0));
                    if (x.best_cut(k) >= 0) CHECK(rank(ix, x.best_cut(k)) == rank(iy, y.best_cut(k)));
                }
                if (best)
                    for (std::size_t r = 0; r < ix.size(); ++r) CHECK(x.num_best(ix[r]) == y.num_best(iy[r]));
            }
        }
    }
}

}  // namespace

// Save and load under every rule (with and without archive, single-path and all-nodes forward passes):
// the loaded pools equal the saved ones exactly, the bound is identical, training continues.
TEST(value_function_round_trip) {
    Log::level = 0;
    const int T = 5;
    auto lattice = reservoir_lattice(T, 4, 41);
    TempFile file("vf.bin");
    struct Config {
        CutSelection rule;
        int max_archived;
        bool all_nodes;
        bool archive;
    };
    const Config configs[] = {{CutSelection::Level1, 0, false, false},   {CutSelection::Level1, -1, true, true},
                              {CutSelection::Level1, 2, true, true},     {CutSelection::Activity, -1, false, true},
                              {CutSelection::Activity, 0, true, false},  {CutSelection::Dominance, 0, false, false},
                              {CutSelection::Off, 0, false, false}};
    for (const Config& c : configs) {
        SddpOptions o = options(c.rule, c.max_archived);
        if (c.all_nodes) o.forward_pass = ForwardPassType::AllNodes;   // nodes with different point lists
        Sddp a(reservoir_model(T), lattice, o);
        a.iterate(40);
        save_value_function(a, file.path, c.archive);
        SddpOptions o2 = o;
        o2.seed = 99;
        Sddp b(reservoir_model(T), lattice, o2);
        b.iterate(3);   // the load replaces whatever b holds
        const ValueFunctionFileInfo info = load_value_function(b, file.path);
        CHECK(info.cut_selection == c.rule);
        CHECK(info.has_archive == c.archive);
        long active = 0, archived = 0;
        for (int t = 0; t + 1 < T; ++t)
            for (int i = 0; i < lattice->K[t]; ++i) {
                active += a.pool(t, i).num_active();
                archived += a.pool(t, i).num_archived();
            }
        CHECK(info.num_cuts == active + (c.archive ? archived : 0));
        if (c.archive && c.max_archived != 0) CHECK(archived > 0);
        check_same_pools(a, b, c.archive, c.rule == CutSelection::Level1);
        CHECK(b.optimistic_bound() == a.optimistic_bound());
        const double before = b.optimistic_bound();
        const double after = b.iterate(10).optimistic_bound;
        CHECK(after >= before - 1e-9 * std::max(1.0, std::fabs(before)));
    }
}

// A binary load gives the same pools as the restore from the same data through Sddp::restore_pool
// (what the JSON import with trial points does), and a file saved under one rule loads under every
// rule with the same bound.
TEST(value_function_across_rules) {
    Log::level = 0;
    const int T = 5;
    auto lattice = reservoir_lattice(T, 4, 42);
    TempFile file("vf_rules.bin");
    const CutSelection rules[] = {CutSelection::Off, CutSelection::Dominance, CutSelection::Level1, CutSelection::Activity};
    for (CutSelection from : rules) {
        Sddp a(reservoir_model(T), lattice, options(from, 0));
        a.iterate(30);
        save_value_function(a, file.path);
        const double bound = a.optimistic_bound();
        for (CutSelection to : rules) {
            Sddp b(reservoir_model(T), lattice, options(to, 0));
            load_value_function(b, file.path);
            CHECK(b.optimistic_bound() == bound);
            // Same as a manual restore of the active cuts with the stage's point lists.
            Sddp c(reservoir_model(T), lattice, options(to, 0));
            for (int t = 0; t + 1 < T; ++t) {
                const PointTable& table = a.points(t);
                std::vector<double> x;
                for (int k = 0; k < table.size(); ++k) x.insert(x.end(), table.point(k), table.point(k) + table.dim());
                c.set_points(t, x.data(), table.size());
                for (int i = 0; i < lattice->K[t]; ++i) {
                    const CutPool& p = a.pool(t, i);
                    std::vector<int> pts;
                    if (from == CutSelection::Level1 || from == CutSelection::Activity) {
                        for (int k = 0; k < p.num_points(); ++k) pts.push_back(p.point_id(k));
                    } else {
                        for (int k = 0; k < table.size(); ++k) pts.push_back(k);
                    }
                    std::vector<double> g, ic;
                    std::vector<int> an;
                    for (int id : cut_ids(p, false)) {
                        g.insert(g.end(), p.slope(id), p.slope(id) + p.dim());
                        ic.push_back(p.intercept(id));
                        an.push_back(p.anchor_point(id));
                    }
                    c.restore_pool(t, i, pts.data(), static_cast<int>(pts.size()), g.data(), ic.data(), an.data(),
                                   static_cast<int>(ic.size()));
                }
            }
            check_same_pools(c, b, true);
            b.iterate(3);
        }
    }
}

// Kept cuts (imported without trial points) stay kept through a save and load.
TEST(value_function_keep_flags) {
    Log::level = 0;
    const int T = 4;
    auto lattice = reservoir_lattice(T, 3, 43);
    TempFile file("vf_keep.bin");
    Sddp a(reservoir_model(T), lattice, options(CutSelection::Level1, 0));
    const double anchor[2] = {5.0, 5.0}, slope[2] = {-2.0, -1.5};
    a.add_cut(1, 0, anchor, slope, 40.0);
    a.iterate(10);
    save_value_function(a, file.path);
    Sddp b(reservoir_model(T), lattice, options(CutSelection::Level1, 0));
    load_value_function(b, file.path);
    check_same_pools(a, b, false);
    int kept = 0;
    for (int id = 0; id < b.pool(1, 0).size(); ++id) kept += b.pool(1, 0).active(id) && b.pool(1, 0).kept(id);
    CHECK(kept == 1);
}

// Fingerprint, format and truncation errors leave the target unchanged and say what is wrong.
// "Unchanged" is checked on the target's whole state as the binary file stores it (cuts, points,
// LP state): its file after the failed loads equals its file before them. The target holds a kept
// cut that the source does not have, so its file differs from the source's by construction and a
// load that went through, even in part, would show.
TEST(value_function_errors) {
    Log::level = 0;
    const int T = 4;
    auto lattice = reservoir_lattice(T, 3, 44);
    TempFile file("vf_err.bin"), bad("vf_bad.bin"), lat("lt_err.bin"), before("vf_err_before.bin"),
        after("vf_err_after.bin");
    Sddp a(reservoir_model(T), lattice, options(CutSelection::Level1, 0));
    a.iterate(10);
    save_value_function(a, file.path);
    Sddp b(reservoir_model(T), lattice, options(CutSelection::Level1, 0));
    const double anchor[2] = {5.0, 5.0}, slope[2] = {-2.0, -1.5};
    b.add_cut(1, 0, anchor, slope, 40.0);
    b.iterate(4);
    const double bound = b.optimistic_bound();
    save_value_function(b, before.path);
    CHECK(read_bytes(before.path) != read_bytes(file.path));

    // Other model: different stage count, different resource names, different objective sense.
    {
        Sddp c(reservoir_model(T + 1), reservoir_lattice(T + 1, 3, 44), options(CutSelection::Level1, 0));
        CHECK(contains(error_of([&] { load_value_function(c, file.path); }), "model with 4 stages, this model has 5"));
        Sddp d(reservoir_model(T, "storage"), lattice, options(CutSelection::Level1, 0));
        const std::string e = error_of([&] { load_value_function(d, file.path); });
        CHECK(contains(e, "stage 0 has the resources [s1(t=0), s2(t=0)] in the file, the model has [storage(t=0), s2(t=0)]"));
        auto m = std::make_shared<Model>(*reservoir_model(T));
        m->set_maximize(true);
        Sddp f(m, lattice, options(CutSelection::Level1, 0));
        CHECK(contains(error_of([&] { load_value_function(f, file.path); }), "minimization problem, this model is a maximization"));
    }
    // Other lattice: same node counts with other values, other node counts.
    {
        Sddp c(reservoir_model(T), reservoir_lattice(T, 3, 45), options(CutSelection::Level1, 0));
        CHECK(contains(error_of([&] { load_value_function(c, file.path); }), "different lattice"));
        Sddp d(reservoir_model(T), reservoir_lattice(T, 4, 44), options(CutSelection::Level1, 0));
        CHECK(contains(error_of([&] { load_value_function(d, file.path); }), "lattice of 3 nodes at stage 1, this lattice has 4"));
    }
    // Truncated at every 7th byte (inside records and at record boundaries) and without the end marker.
    const std::vector<char> bytes = read_bytes(file.path);
    for (std::size_t cut = 0; cut < bytes.size(); cut += 7) {
        write_bytes(bad.path, std::vector<char>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(cut)));
        const std::string e = error_of([&] { load_value_function(b, bad.path); });
        CHECK(!e.empty());
        CHECK(contains(e, "truncated") || contains(e, "not a fast-sddp binary file") || contains(e, "corrupt"));
    }
    write_bytes(bad.path, std::vector<char>(bytes.begin(), bytes.end() - 8));
    CHECK(contains(error_of([&] { load_value_function(b, bad.path); }), "checksum mismatch"));
    // Without the end marker (and a checksum that matches), the end-marker check fails.
    write_bytes(bad.path, with_checksum(std::vector<char>(bytes.begin(), bytes.end() - 8)));
    CHECK(contains(error_of([&] { load_value_function(b, bad.path); }), "end marker missing"));
    // A damaged version field (the checksum still matches the records) and another version (the
    // checksum field does not match either), wrong magic, a lattice file, a missing file.
    std::vector<char> v = bytes;
    for (char version : {1, 3, 4, 6}) {
        v[8] = version;
        write_bytes(bad.path, v);
        CHECK(contains(error_of([&] { load_value_function(b, bad.path); }), "corrupt: the format version in the header is damaged"));
    }
    v[24] ^= 1;
    write_bytes(bad.path, v);
    CHECK(contains(error_of([&] { load_value_function(b, bad.path); }), "format version 6, this library reads version 5"));
    v = bytes;
    v[0] = 'X';
    write_bytes(bad.path, v);
    CHECK(contains(error_of([&] { load_value_function(b, bad.path); }), "corrupt: the magic number in the header is damaged"));
    v[24] ^= 1;
    write_bytes(bad.path, v);
    CHECK(contains(error_of([&] { load_value_function(b, bad.path); }), "not a value function file (wrong magic number)"));
    save_lattice(*lattice, lat.path);
    CHECK(contains(error_of([&] { load_value_function(b, lat.path); }), "is a lattice file"));
    CHECK(contains(error_of([&] { load_lattice(file.path); }), "is a value function file"));
    CHECK(contains(error_of([&] { load_value_function(b, file.path + ".missing"); }), "cannot open"));
    // None of the failed loads changed b.
    CHECK(b.optimistic_bound() == bound);
    save_value_function(b, after.path);
    CHECK(read_bytes(after.path) == read_bytes(before.path));
}

// The parser behind the checksum: corrupt files whose checksum was recomputed (random bytes changed
// anywhere after the header, including counts, ids, flags, best-cut indices, slot counts and bases)
// either load or are rejected with an exception; they never crash the reader or the training that
// follows. A loaded file may hold absurd but finite numbers (a slope of 1e305 after an exponent
// flip), so training on it may end with an LP error, as an exception.
TEST(corrupt_records_are_rejected_or_loaded_safely) {
    Log::level = 0;
    const int T = 4;
    auto lattice = reservoir_lattice(T, 3, 47);
    TempFile file("vf_fuzz.bin"), bad("vf_fuzz_bad.bin"), lat("lt_fuzz.bin");
    for (CutSelection rule : {CutSelection::Level1, CutSelection::Activity}) {
        Sddp a(reservoir_model(T), lattice, options(rule, -1));
        a.iterate(12);
        save_value_function(a, file.path, true);
        const std::vector<char> bytes = read_bytes(file.path);
        Rng rng = make_rng(5, 1, static_cast<std::uint64_t>(rule));
        int loaded = 0;
        for (int trial = 0; trial < 400; ++trial) {
            std::vector<char> v = bytes;
            const int flips = 1 + trial % 3;
            for (int f = 0; f < flips; ++f) {
                const std::size_t pos = 32 + uniform_below(rng, bytes.size() - 32);
                v[pos] ^= static_cast<char>(1 << uniform_below(rng, 8));
            }
            write_bytes(bad.path, with_checksum(v));
            Sddp b(reservoir_model(T), lattice, options(rule, -1));
            if (error_of([&] { load_value_function(b, bad.path); }).empty()) {
                ++loaded;
                error_of([&] { b.iterate(1); });   // trains on, or fails with an exception
            }
        }
        CHECK(loaded > 0);   // flips in slopes or point coordinates pass the record checks
    }
    Lattice l = *reservoir_lattice(4, 5, 48);
    save_lattice(l, lat.path);
    const std::vector<char> bytes = read_bytes(lat.path);
    Rng rng = make_rng(6, 1, 0);
    for (int trial = 0; trial < 2000; ++trial) {
        std::vector<char> v = bytes;
        v[32 + uniform_below(rng, bytes.size() - 32)] ^= static_cast<char>(1 + trial % 255);
        write_bytes(lat.path, with_checksum(v));
        Lattice back;
        if (error_of([&] { back = load_lattice(lat.path); }).empty()) back.validate();
    }
}


// A value-function file restores the LP state (cut slots, slot counts, node bases): a fresh
// optimizer that loads the file simulates bit for bit like the saving one, under every rule and with
// all-nodes forward passes (scattered slots after deletions).
TEST(value_function_restores_lp_state) {
    Log::level = 0;
    const int T = 6;
    auto lattice = reservoir_lattice(T, 6, 61);
    TempFile file("vf_lpstate.bin");
    for (CutSelection rule : {CutSelection::Off, CutSelection::Dominance, CutSelection::Level1, CutSelection::Activity}) {
        for (bool all_nodes : {false, true}) {
            SddpOptions o = options(rule, 0);
            if (all_nodes) o.forward_pass = ForwardPassType::AllNodes;
            Sddp a(reservoir_model(T), lattice, o);
            a.iterate(40);
            a.optimistic_bound();
            save_value_function(a, file.path);
            Sddp b(reservoir_model(T), lattice, o);
            load_value_function(b, file.path);
            check_same_pools(a, b, false);
            for (int t = 0; t < T; ++t) {
                CHECK(a.num_slots(t) == b.num_slots(t));
                for (int i = 0; i < lattice->K[t]; ++i) {
                    CHECK(a.node_basis(t, i) == b.node_basis(t, i));
                    if (t + 1 == T) continue;
                    const CutPool& x = a.pool(t, i);
                    const CutPool& y = b.pool(t, i);
                    CHECK(x.slot_count() == y.slot_count());
                    for (int sl = 0; sl < x.slot_count(); ++sl) {
                        CHECK((x.slot_owner(sl) < 0) == (y.slot_owner(sl) < 0));
                        if (x.slot_owner(sl) >= 0) CHECK(x.intercept(x.slot_owner(sl)) == y.intercept(y.slot_owner(sl)));
                    }
                }
            }
            const Simulation sa = a.policy().simulate(300, 0, 3, 17);
            const Simulation sb = b.policy().simulate(300, 0, 3, 17);
            CHECK(sa.data.size() == sb.data.size());
            for (std::size_t k = 0; k < sa.data.size(); ++k)
                CHECK(sa.data[k] == sb.data[k] || (std::isnan(sa.data[k]) && std::isnan(sb.data[k])));
            CHECK(a.optimistic_bound() == b.optimistic_bound());
            b.iterate(3);   // the restored optimizer trains on
        }
    }
}

// Lattice files reproduce the lattice bit for bit (also several roots and distance weights).
TEST(lattice_round_trip) {
    TempFile file("lattice.bin");
    auto check_same = [](const Lattice& a, const Lattice& b) {
        CHECK(a.T == b.T && a.dim == b.dim && a.names == b.names && a.K == b.K && a.distance_weights == b.distance_weights);
        for (int t = 0; t < a.T; ++t) {
            CHECK(a.x[t] == b.x[t]);
            CHECK(a.prob[t] == b.prob[t]);
            CHECK(a.fwd[t].ptr == b.fwd[t].ptr && a.fwd[t].idx == b.fwd[t].idx && a.fwd[t].val == b.fwd[t].val);
            CHECK(a.bwd[t].ptr == b.bwd[t].ptr && a.bwd[t].idx == b.bwd[t].idx && a.bwd[t].val == b.bwd[t].val);
        }
        CHECK(lattice_fingerprint(a) == lattice_fingerprint(b));
    };
    Lattice a = *reservoir_lattice(6, 7, 46);
    a.distance_weights = {1.0, 0.25};
    save_lattice(a, file.path);
    check_same(a, load_lattice(file.path));

    // Two roots with unequal probabilities, one dimension without names.
    Lattice m;
    m.T = 3;
    m.dim = 1;
    m.K = {2, 3, 2};
    m.x = {{0.0, 1.0}, {1.0, 2.0, 3.0}, {0.5, 1.5}};
    m.prob = {{0.3, 0.7}};
    m.fwd.resize(3);
    m.fwd[0] = Csr{{0, 2, 5}, {0, 2, 0, 1, 2}, {1.0, 3.0, 1.0, 1.0, 2.0}};
    m.fwd[1] = Csr{{0, 1, 3, 4}, {1, 0, 1, 0}, {1.0, 1.0, 1.0, 1.0}};
    m.finalize();
    save_lattice(m, file.path);
    const Lattice back = load_lattice(file.path);
    check_same(m, back);
    CHECK(back.prob[0][1] == 0.7);
    back.validate();

    // Truncation and corruption are reported.
    TempFile bad("lattice_bad.bin");
    save_lattice(a, file.path);
    const std::vector<char> bytes = read_bytes(file.path);
    for (std::size_t cut = 0; cut < bytes.size(); cut += 61) {
        write_bytes(bad.path, std::vector<char>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(cut)));
        CHECK(!error_of([&] { load_lattice(bad.path); }).empty());
    }
}

// XXH64 against the reference test vectors of the xxHash project (its sanity buffer: byte k is the
// top byte of 2654435761 * 11400714785074694797^k mod 2^64, seeds 0 and 2654435761), the one-shot
// and the streaming interface on every prefix of that buffer, fed in pieces of varying sizes.
TEST(lattice_shared_rows_round_trip) {
    // A stagewise independent process: shared stages are written once and stay shared, the lattice
    // is read back bit for bit.
    auto d = std::make_shared<NormalDist>(NormalDist::diagonal({5.0}, {2.0}));
    IndependentProcess ind(4, {"x"}, {d}, 0, {5.0});
    LatticeBuilderOptions o;
    o.nodes_per_stage = {1, 30, 30, 30};
    o.placement_sample_size = 3000;
    o.transition_sample_size = 3000;
    o.seed = 4;
    const Lattice a = build_lattice(ind, 4, o);
    for (int t = 0; t + 1 < a.T; ++t) CHECK(a.fwd[t].shared() && a.bwd[t + 1].shared());
    TempFile file("shared.fsddplt");
    save_lattice(a, file.path);
    const std::vector<char> bytes = read_bytes(file.path);
    CHECK(bytes[8] == static_cast<char>(kBinaryFormatVersion));
    const Lattice back = load_lattice(file.path);
    CHECK(back.x == a.x && back.prob == a.prob);
    for (int t = 0; t < a.T; ++t) {
        CHECK(back.fwd[t].shared() == a.fwd[t].shared() && back.fwd[t].rows() == a.fwd[t].rows());
        CHECK(back.fwd[t].ptr == a.fwd[t].ptr && back.fwd[t].idx == a.fwd[t].idx && back.fwd[t].val == a.fwd[t].val);
        CHECK(back.bwd[t].shared() == a.bwd[t].shared() && back.bwd[t].val == a.bwd[t].val);
    }
    CHECK(lattice_fingerprint(back) == lattice_fingerprint(a));
    // The general form is written with K_t + 1 row pointers per stage and stored once again when
    // it is read back (equal rows), so its file is larger but loads to the same lattice.
    Lattice general = a;
    for (Csr& f : general.fwd) f = f.expanded();
    TempFile big("general.fsddplt");
    save_lattice(general, big.path);
    CHECK(read_bytes(big.path).size() > bytes.size() + 30 * 30 * 12);
    const Lattice again = load_lattice(big.path);
    for (int t = 0; t + 1 < a.T; ++t) CHECK(again.fwd[t].shared() && again.fwd[t].val == a.fwd[t].val);
    CHECK(lattice_fingerprint(again) == lattice_fingerprint(a));
}

TEST(xxh64_reference_vectors) {
    const std::uint64_t prime32 = 2654435761ULL, prime64 = 11400714785074694797ULL;
    std::vector<unsigned char> buf(2367);
    std::uint64_t gen = prime32;
    for (unsigned char& b : buf) {
        b = static_cast<unsigned char>(gen >> 56);
        gen *= prime64;
    }
    struct Vector {
        std::size_t len;
        std::uint64_t seed, hash;
    };
    const Vector vectors[] = {{0, 0, 0xEF46DB3751D8E999ULL},       {0, prime32, 0xAC75FDA2929B17EFULL},
                              {1, 0, 0xE934A84ADB052768ULL},       {1, prime32, 0x5014607643A9B4C3ULL},
                              {4, 0, 0x9136A0DCA57457EEULL},       {14, 0, 0x8282DCC4994E35C8ULL},
                              {14, prime32, 0xC3BD6BF63DEB6DF0ULL}, {222, 0, 0xB641AE8CB691C174ULL},
                              {222, prime32, 0x20CB8AB7AE10C14AULL}};
    for (const Vector& v : vectors) {
        CHECK(xxh64(buf.data(), v.len, v.seed) == v.hash);
        Xxh64 s(v.seed);
        for (std::size_t k = 0; k < v.len; ++k) s.update(&buf[k], 1);
        CHECK(s.digest() == v.hash);
    }
    CHECK(xxh64("abc", 3) == 0x44BC2CF5AD770999ULL);
    // Streaming in pieces of 1..70 bytes (across stripe boundaries) equals the one-shot hash.
    Rng rng = make_rng(9, 0, 0);
    for (std::size_t len = 0; len <= buf.size(); len += 1 + len / 16) {
        Xxh64 s(len);
        for (std::size_t k = 0; k < len;) {
            const std::size_t n = std::min<std::size_t>(1 + uniform_below(rng, 70), len - k);
            s.update(buf.data() + k, n);
            k += n;
        }
        CHECK(s.digest() == xxh64(buf.data(), len, len));
    }
}

// Every change of a single byte (each position, several values) of a small value-function file
// and of a small lattice file, and random single-byte changes of a larger value-function file, are
// rejected with a message that names the file and says it is corrupt; the target stays unchanged.
TEST(single_byte_changes_are_detected) {
    Log::level = 0;
    TempFile file("vf_byte.bin"), bad("vf_byte_bad.bin"), lat("lt_byte.bin");
    auto check_all_rejected = [&](const std::vector<char>& bytes, const std::vector<std::size_t>& positions,
                                  const std::function<void()>& load) {
        Rng rng = make_rng(10, bytes.size(), 0);
        for (std::size_t p : positions)
            for (int x : {0x01, 0x80, 0xFF, 1 + static_cast<int>(uniform_below(rng, 255))}) {
                std::vector<char> v = bytes;
                v[p] = static_cast<char>(v[p] ^ x);
                write_bytes(bad.path, v);
                const std::string e = error_of(load);
                if (!contains(e, "corrupt") || !contains(e, bad.path.c_str()))
                    throw testing::Failure(format("byte %zu ^ %d: '%s'", p, x, e.c_str()));
            }
    };
    // Small value function: every byte.
    {
        const int T = 4;
        auto lattice = reservoir_lattice(T, 3, 50);
        Sddp a(reservoir_model(T), lattice, options(CutSelection::Level1, -1));
        a.iterate(8);
        save_value_function(a, file.path, true);
        const std::vector<char> bytes = read_bytes(file.path);
        Sddp b(reservoir_model(T), lattice, options(CutSelection::Level1, -1));
        b.iterate(2);
        const double bound = b.optimistic_bound();
        std::vector<std::size_t> all(bytes.size());
        std::iota(all.begin(), all.end(), 0);
        check_all_rejected(bytes, all, [&] { load_value_function(b, bad.path); });
        CHECK(b.optimistic_bound() == bound);
        load_value_function(b, file.path);   // the intact file loads
        CHECK(b.optimistic_bound() == a.optimistic_bound());
    }
    // Small lattice: every byte.
    {
        Lattice l = *reservoir_lattice(3, 3, 51);
        save_lattice(l, lat.path);
        const std::vector<char> bytes = read_bytes(lat.path);
        std::vector<std::size_t> all(bytes.size());
        std::iota(all.begin(), all.end(), 0);
        check_all_rejected(bytes, all, [&] { load_lattice(bad.path); });
    }
    // Larger value function: random positions.
    {
        const int T = 10;
        auto lattice = reservoir_lattice(T, 12, 52);
        Sddp a(reservoir_model(T), lattice, options(CutSelection::Level1, -1));
        a.iterate(150);
        save_value_function(a, file.path, true);
        const std::vector<char> bytes = read_bytes(file.path);
        CHECK(bytes.size() > 200000);
        Rng rng = make_rng(11, 0, 0);
        std::vector<std::size_t> some(500);
        for (std::size_t& p : some) p = uniform_below(rng, bytes.size());
        Sddp b(reservoir_model(T), lattice, options(CutSelection::Level1, -1));
        check_all_rejected(bytes, some, [&] { load_value_function(b, bad.path); });
    }
}

// Files cut short at every length are rejected (value function and lattice).
TEST(truncated_files_are_rejected) {
    Log::level = 0;
    const int T = 3;
    auto lattice = reservoir_lattice(T, 2, 53);
    TempFile file("vf_trunc.bin"), bad("vf_trunc_bad.bin");
    Sddp a(reservoir_model(T), lattice, options(CutSelection::Level1, 0));
    a.iterate(4);
    Sddp b(reservoir_model(T), lattice, options(CutSelection::Level1, 0));
    for (int kind = 0; kind < 2; ++kind) {
        if (kind == 0) save_value_function(a, file.path);
        else save_lattice(*lattice, file.path);
        const std::vector<char> bytes = read_bytes(file.path);
        for (std::size_t len = 0; len < bytes.size(); ++len) {
            write_bytes(bad.path, std::vector<char>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(len)));
            const std::string e = error_of([&] {
                if (kind == 0) load_value_function(b, bad.path);
                else load_lattice(bad.path);
            });
            const bool ok = len < 8 ? contains(e, "not a fast-sddp binary file") : contains(e, "truncated");
            if (!ok || !contains(e, bad.path.c_str())) throw testing::Failure(format("length %zu: '%s'", len, e.c_str()));
        }
    }
    CHECK(b.pool(1, 0).num_active() == 0);   // no failed load changed b
}

TEST_MAIN()
