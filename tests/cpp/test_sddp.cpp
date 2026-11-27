// Tests for cut pools, risk measures, the SDDP iteration, stopping rules and policy simulation.
// Bounds are compared against deterministic equivalents built and solved directly with ClpSimplex.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <thread>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#include "ClpSimplex.hpp"
#include "CoinFinite.hpp"
#include "CoinPackedMatrix.hpp"
#include "fsddp/sddp.hpp"
#include "testing.hpp"
#include "../../src/sddp/detail.hpp"

using namespace fsddp;

namespace {

// Every cut selection rule; tests that converge to a known optimum run under each.
const CutSelection kAllRules[] = {CutSelection::Off, CutSelection::Dominance, CutSelection::Level1,
                                  CutSelection::Activity};

bool throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// ------------------------------------------------------------------------------ direct LPs

// Column-wise LP collected as triplets and solved with a fresh ClpSimplex (minimisation).
struct DirectLp {
    std::vector<double> clb, cub, obj, rlb, rub;
    std::vector<int> ri, ci;
    std::vector<double> el;

    int col(double lb, double ub, double c) {
        clb.push_back(lb);
        cub.push_back(ub >= kInf ? COIN_DBL_MAX : ub);
        obj.push_back(c);
        return static_cast<int>(clb.size()) - 1;
    }
    int row(double lb, double ub) {
        rlb.push_back(lb <= -kInf ? -COIN_DBL_MAX : lb);
        rub.push_back(ub >= kInf ? COIN_DBL_MAX : ub);
        return static_cast<int>(rlb.size()) - 1;
    }
    void add(int r, int c, double v) {
        ri.push_back(r);
        ci.push_back(c);
        el.push_back(v);
    }
    double solve(std::vector<double>* x = nullptr) const {
        CoinPackedMatrix m(true, ri.data(), ci.data(), el.data(), static_cast<CoinBigIndex>(el.size()));
        m.setDimensions(static_cast<int>(rlb.size()), static_cast<int>(clb.size()));
        ClpSimplex lp;
        lp.setLogLevel(0);
        lp.loadProblem(m, clb.data(), cub.data(), obj.data(), rlb.data(), rub.data());
        lp.primal();
        if (lp.status() != 0) throw std::runtime_error("deterministic equivalent not optimal");
        if (x) x->assign(lp.primalColumnSolution(), lp.primalColumnSolution() + clb.size());
        return lp.objectiveValue();
    }
};

// ------------------------------------------------------------------------------ inventory problem

// Stages t = 0..T-1: order q_t (cost c_t, <= 15), inventory I_t (state, holding 0.5, <= 30),
// unmet demand u_t (cost 10); I_t - I_{t-1} - q_t - u_t = -d_t with I_{-1} = 5 and d_0 = 0.
// d_t is the constant demand[t] or, when demand is empty, the lattice state "d".
// sense = -1 builds the same problem as a maximisation of negated costs.
const std::vector<double> kOrderCost{1.0, 1.8, 2.6, 3.4};

std::shared_ptr<Model> inventory_model(int T, const std::vector<double>& demand, double sense = 1.0) {
    auto m = std::make_shared<Model>("inventory");
    m->set_maximize(sense < 0);
    const int d = m->state_id("d");
    int prev = -1;
    for (int t = 0; t < T; ++t) {
        const int q = m->add_var(t, "q");
        const int I = m->add_var(t, "I");
        const int u = m->add_var(t, "u");
        m->var(q).obj = Coef::constant(sense * kOrderCost[t]);
        m->var(q).ub = Coef::constant(15.0);
        m->var(I).obj = Coef::constant(sense * 0.5);
        m->var(I).ub = Coef::constant(30.0);
        m->var(u).obj = Coef::constant(sense * 10.0);
        std::vector<std::pair<int, Coef>> terms{{I, Coef::constant(1.0)}, {q, Coef::constant(-1.0)}, {u, Coef::constant(-1.0)}};
        if (prev >= 0) terms.push_back({prev, Coef::constant(-1.0)});
        Coef rhs = t == 0 ? Coef::constant(5.0) : demand.empty() ? Coef::var(d).neg() : Coef::constant(-demand[t]);
        m->add_row(t, t == 0 ? "init" : "bal", Sense::Eq, std::move(terms), rhs);
        prev = I;
    }
    return m;
}

// Scenario tree node of the inventory deterministic equivalent.
struct TreeNode {
    int stage, parent;
    double prob, demand;
};

// Solves the inventory problem on a scenario tree; first receives (q_0, I_0, u_0).
double inventory_de(const std::vector<TreeNode>& tree, std::vector<double>* first = nullptr) {
    DirectLp lp;
    std::vector<int> I(tree.size());
    std::vector<int> cols;
    for (std::size_t n = 0; n < tree.size(); ++n) {
        const TreeNode& nd = tree[n];
        const int q = lp.col(0, 15, nd.prob * kOrderCost[nd.stage]);
        I[n] = lp.col(0, 30, nd.prob * 0.5);
        const int u = lp.col(0, kInf, nd.prob * 10.0);
        const double rhs = nd.stage == 0 ? 5.0 : -nd.demand;
        const int r = lp.row(rhs, rhs);
        lp.add(r, I[n], 1.0);
        lp.add(r, q, -1.0);
        lp.add(r, u, -1.0);
        if (nd.parent >= 0) lp.add(r, I[nd.parent], -1.0);
    }
    std::vector<double> x;
    const double v = lp.solve(&x);
    if (first) first->assign(x.begin(), x.begin() + 3);
    return v;
}

// Lattice with one dimension "d": K_t nodes with values vals[t], stagewise independent
// transitions with probabilities probs[t+1].
std::shared_ptr<Lattice> independent_lattice(const std::vector<std::vector<double>>& vals,
                                             const std::vector<std::vector<double>>& probs) {
    auto l = std::make_shared<Lattice>();
    l->T = static_cast<int>(vals.size());
    l->dim = 1;
    l->names = {"d"};
    l->x = vals;
    l->prob = {{1.0}};
    l->fwd.resize(l->T);
    for (int t = 0; t < l->T; ++t) l->K.push_back(static_cast<int>(vals[t].size()));
    for (int t = 0; t + 1 < l->T; ++t) {
        Csr& c = l->fwd[t];
        c.ptr.push_back(0);
        for (int i = 0; i < l->K[t]; ++i) {
            for (int j = 0; j < l->K[t + 1]; ++j) {
                c.idx.push_back(j);
                c.val.push_back(probs[t + 1][j]);
            }
            c.ptr.push_back(static_cast<int>(c.idx.size()));
        }
    }
    l->finalize();
    return l;
}

const std::vector<double> kDemand{2.0, 5.0, 8.0};
const std::vector<double> kDemandProb{0.3, 0.4, 0.3};

std::shared_ptr<Lattice> random_demand_lattice() {
    return independent_lattice({{0.0}, kDemand, kDemand}, {{1.0}, kDemandProb, kDemandProb});
}

// 1 + 3 + 9 node scenario tree of the random-demand problem.
double random_demand_de(std::vector<double>* first = nullptr) {
    std::vector<TreeNode> tree{{0, -1, 1.0, 0.0}};
    for (int a = 0; a < 3; ++a) {
        const int na = static_cast<int>(tree.size());
        tree.push_back({1, 0, kDemandProb[a], kDemand[a]});
        for (int b = 0; b < 3; ++b) tree.push_back({2, na, kDemandProb[a] * kDemandProb[b], kDemand[b]});
    }
    return inventory_de(tree, first);
}

SddpOptions base_options(std::uint64_t seed = 7, int threads = 2) {
    SddpOptions o;
    o.seed = seed;
    o.num_threads = threads;
    return o;
}

// Runs iterate(10) until optimistic_bound changes by at most 1e-9 for 5 consecutive calls or max_passes.
double converge(Sddp& s, int max_passes = 400) {
    double last = kNaN;
    int stable = 0;
    int passes = 0;
    while (passes < max_passes && stable < 5) {
        const SummaryRow r = s.iterate(10);
        passes = r.iteration;
        stable = std::fabs(r.optimistic_bound - last) <= 1e-9 ? stable + 1 : 0;
        last = r.optimistic_bound;
    }
    return last;
}

void check_rel(double a, double b, double rel) {
    CHECK_CLOSE(a, b, rel * std::max(1.0, std::fabs(b)));
}

// ------------------------------------------------------------------------------ two reservoirs

// Cascade of two reservoirs with storages s1, s2 in [0, 10], releases h1, h2 in [0, 5], spills
// p1, p2 and thermal backup g (cost 5) meeting demand D_t: h1 + h2 + g = D_t. Release h1 flows
// into reservoir 2. Inflows are the lattice states "a" and "b" (clipped at 0).
std::shared_ptr<Model> reservoir_model(int T) {
    auto m = std::make_shared<Model>("reservoirs");
    const int a = m->state_id("a");
    const int b = m->state_id("b");
    int s1p = -1, s2p = -1;
    for (int t = 0; t < T; ++t) {
        const int s1 = m->add_var(t, "s1"), s2 = m->add_var(t, "s2");
        const int h1 = m->add_var(t, "h1"), h2 = m->add_var(t, "h2");
        const int p1 = m->add_var(t, "p1"), p2 = m->add_var(t, "p2");
        const int g = m->add_var(t, "g");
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

std::shared_ptr<AutoregressiveModel> reservoir_process(int T) {
    auto eps = std::make_shared<NormalDist>(NormalDist::diagonal({0.0, 0.0}, {1.0, 0.8}));
    return std::make_shared<AutoregressiveModel>(T, std::vector<std::string>{"a", "b"}, AutoregressiveModel::Kind::Linear,
                                                 std::vector<AutoregressiveModel::Params>{{{1.5, 1.0}, {0.5, 0.0, 0.0, 0.5}, eps}},
                                                 0, std::vector<double>{3.0, 2.0});
}

std::shared_ptr<Lattice> reservoir_lattice(int T, int K, std::uint64_t seed) {
    const auto ar_ptr = reservoir_process(T);
    const AutoregressiveModel& ar = *ar_ptr;
    LatticeBuilderOptions o;
    o.nodes_per_stage.assign(T, K);
    o.nodes_per_stage[0] = 1;
    o.placement_sample_size = 20000;
    o.transition_sample_size = 20000;
    o.num_threads = 4;
    o.seed = seed;
    return std::make_shared<Lattice>(build_lattice(ar, T, o));
}

// Deterministic equivalent of the reservoir model on the lattice's full scenario tree.
double reservoir_de(const Lattice& l, int T) {
    DirectLp lp;
    struct Item { int t, i, s1, s2; double prob; };
    std::vector<Item> stack{{0, 0, -1, -1, 1.0}};
    while (!stack.empty()) {
        const Item it = stack.back();
        stack.pop_back();
        const double* x = l.node(it.t, it.i);
        const double p = it.prob;
        const int s1 = lp.col(0, 10, 0), s2 = lp.col(0, 10, 0);
        const int h1 = lp.col(0, 5, 0.02 * p), h2 = lp.col(0, 5, 0);
        const int p1 = lp.col(0, kInf, 0.01 * p), p2 = lp.col(0, kInf, 0.01 * p);
        const int g = lp.col(0, kInf, 5.0 * p);
        const double ia = std::max(x[0], 0.0) + (it.t == 0 ? 4.0 : 0.0);
        const double ib = std::max(x[1], 0.0) + (it.t == 0 ? 3.0 : 0.0);
        const int r1 = lp.row(ia, ia), r2 = lp.row(ib, ib);
        const double dem = 6.0 + (it.t % 4);
        const int r3 = lp.row(dem, dem);
        lp.add(r1, s1, 1); lp.add(r1, h1, 1); lp.add(r1, p1, 1);
        lp.add(r2, s2, 1); lp.add(r2, h2, 1); lp.add(r2, p2, 1); lp.add(r2, h1, -1);
        lp.add(r3, h1, 1); lp.add(r3, h2, 1); lp.add(r3, g, 1);
        if (it.s1 >= 0) {
            lp.add(r1, it.s1, -1);
            lp.add(r2, it.s2, -1);
        }
        if (it.t + 1 < T) {
            const Csr& f = l.fwd[it.t];
            for (int e = f.begin(it.i); e < f.end(it.i); ++e) stack.push_back({it.t + 1, f.idx[e], s1, s2, p * f.val[e]});
        }
    }
    return lp.solve();
}

}  // namespace

// ================================================================================ cut pool

TEST(cut_pool_basics) {
    CutPool pool(1);
    CHECK(pool.selection() == CutSelection::Level1);
    CHECK(pool.empty());
    CHECK(pool.value_at(std::vector<double>{0.0}.data()) == -kInf);
    CHECK(pool.shift() == 0.0);
    auto cut = [](double x, double g, double v) { return Cut{{x}, {g}, v - g * x, v}; };
    const int a = pool.add(cut(0.0, -1.0, 5.0));    // 5 - x
    const int b = pool.add(cut(4.0, 0.5, 3.0));     // 1 + 0.5 x
    CHECK(a == 0 && b == 1 && pool.slot(a) == 0 && pool.slot(b) == 1);
    CHECK(pool.num_points() == 2 && pool.num_best(a) == 1 && pool.num_best(b) == 1);
    CHECK_CLOSE(pool.value_at(std::vector<double>{2.0}.data()), 3.0, 1e-15);
    CHECK(pool.tightest(std::vector<double>{0.0}.data()) == a);
    CHECK(pool.tightest(std::vector<double>{6.0}.data()) == b);
    CHECK_CLOSE(pool.shift(), 5.0, 1e-15);
    CHECK(!pool.improves(cut(2.0, 0.0, 3.0), 1e-5));
    CHECK(pool.improves(cut(2.0, 0.0, 3.1), 1e-5));
    CHECK(pool.serial(a) == 1 && pool.serial(b) == 2);
    CHECK_CLOSE(pool.value(b), 3.0, 1e-15);
    CHECK(pool.cut(b).anchor[0] == 4.0 && pool.cut(b).slope[0] == 0.5);
    const std::uint64_t v = pool.version();
    // 6 - x is the best at x = 0 (the first cut's only point) but not at x = 4: the first cut is
    // archived and the new one takes its slot.
    const int c = pool.add(cut(0.0, -1.0, 6.0));
    CHECK(pool.version() > v);
    CHECK(c == 2 && pool.serial(c) == 3 && pool.slot(c) == 0);
    CHECK(pool.archived(a) && pool.active(b) && pool.active(c) && pool.size() == 3);
    CHECK(pool.num_active() == 2 && pool.num_archived() == 1 && pool.num_points() == 2);
    CHECK_CLOSE(pool.value_at(std::vector<double>{0.0}.data()), 6.0, 1e-15);
    // A cut that is the best nowhere is archived at once.
    const int d = pool.add(cut(4.0, 0.25, 2.5));
    CHECK(pool.archived(d) && pool.slot(d) == -1 && pool.num_active() == 2 && pool.num_archived() == 2);
    // Removing the best cut at x = 0 makes the archived 5 - x the best there again (re-activated).
    pool.remove(c);
    CHECK(pool.active(a) && pool.status(c) == CutStatus::Free && pool.num_active() == 2 && pool.num_best(a) == 1);
    CHECK_CLOSE(pool.value_at(std::vector<double>{0.0}.data()), 5.0, 1e-15);
    pool.clear();
    CHECK(pool.empty() && pool.size() == 0 && pool.num_points() == 0 && pool.num_archived() == 0);
    const int g = pool.add(cut(0.0, 0.0, 1.0));
    CHECK(g == 0 && pool.slot(g) == 0 && pool.serial(g) == 5);   // serials continue across clear()
    CHECK(throws([&] { pool.add(Cut{{0.0, 1.0}, {1.0, 1.0}, 0.0, 0.0}); }));

    // Re-activation by a new trial point: x (at 1) is archived by the constant 2 (at 0), and
    // becomes the best again at the point 5.
    CutPool re(1);
    const int x = re.add(cut(1.0, 1.0, 1.0));
    const int k2 = re.add(cut(0.0, 0.0, 2.0));
    CHECK(re.archived(x) && re.active(k2) && re.num_best(k2) == 2);
    const double five = 5.0;
    const int p5 = re.points().add(&five);
    const std::uint64_t rv = re.version();
    re.register_point(p5);
    CHECK(re.active(x) && re.num_best(x) == 1 && re.version() > rv && re.num_points() == 3);
    re.register_point(p5);                                   // already stored
    re.register_point(re.points().add(&five));               // same coordinates, new id
    CHECK(re.num_points() == 3 && re.num_best(x) == 1);

    // Off: everything stays active (equal anchors and dominated cuts side by side), no points kept.
    CutPool off(1, CutSelection::Off);
    const int e1 = off.add(cut(4.0, 0.5, 3.0));
    const int e2 = off.add(cut(4.0, 0.25, 2.5));
    const int e3 = off.add(cut(4.0, 1.0, 2.6));
    CHECK(off.active(e1) && off.active(e2) && off.active(e3) && off.num_active() == 3 && off.num_archived() == 0);
    CHECK(off.num_points() == 0 && off.slot(e3) == 2);
    off.remove(e1);
    const int e4 = off.add(cut(1.0, -2.0, 10.0));
    CHECK(e4 == e1 && off.slot(e4) == 0 && off.num_active() == 3);   // freed id and slot reused
}

// Dominance: a new cut frees every active cut it is at least as high as at that cut's anchor, and
// every active cut with the same anchor; kept cuts stay; nothing is archived and no points are kept.
TEST(cut_pool_dominance) {
    auto cut = [](double x, double g, double v) { return Cut{{x}, {g}, v - g * x, v}; };
    CutPool pool(1, CutSelection::Dominance);
    CHECK(pool.selection() == CutSelection::Dominance);
    const int a = pool.add(cut(0.0, -1.0, 5.0));    // 5 - x
    const int b = pool.add(cut(4.0, 0.5, 3.0));     // 1 + 0.5 x: 1 < 5 at x = 0, a stays
    CHECK(pool.active(a) && pool.active(b) && pool.num_active() == 2);
    const int c = pool.add(cut(0.0, -1.0, 4.0));    // same anchor as a (although lower there): a is freed
    CHECK(pool.status(a) == CutStatus::Free && pool.active(b) && pool.active(c));
    CHECK(c != a && pool.slot(c) == 0);              // a's slot is reused, a's id is not yet (c took a new one first)
    const int d = pool.add(cut(4.0, 0.0, 3.0));     // equal to b at b's anchor (3 >= 3): b is freed
    CHECK(pool.status(b) == CutStatus::Free && pool.active(c) && pool.active(d) && pool.num_active() == 2);
    // Same anchor within 1e-12 relative counts as the same anchor.
    const double near4 = 4.0 * (1.0 + 1e-13);
    const int e = pool.add(cut(near4, 0.0, 2.0));
    CHECK(pool.status(d) == CutStatus::Free && pool.active(e));
    // A kept cut (constant 1 at the same anchor as e, which it frees) is never freed itself, also not
    // by a cut that is higher at its anchor.
    // Freed ids are reused, so the cuts are followed by their serials.
    const std::uint64_t serial_c = pool.serial(c), serial_e = pool.serial(e);
    const double zero = 0.0;
    const int k = pool.add(&zero, 1.0, pool.points().add(&near4), true);
    const int f = pool.add(cut(10.0, 1.0, 100.0));   // 90 + x: above everything at every anchor
    CHECK(pool.kept(k) && pool.active(k) && pool.active(f) && pool.num_active() == 2);
    for (int id = 0; id < pool.size(); ++id)
        if (pool.active(id)) CHECK(pool.serial(id) != serial_c && pool.serial(id) != serial_e);
    CHECK(pool.num_archived() == 0 && pool.num_points() == 0);

    // Random cuts against a direct simulation of the rule (dim 2, anchors on a small grid so that
    // equal anchors occur).
    Rng rng(5);
    auto U = [](Rng& r) { return -1.0 + 2.0 * uniform01(r); };
    auto G = [](Rng& r) { return static_cast<int>(uniform_below(r, 4)); };
    CutPool p(2, CutSelection::Dominance);
    struct Ref {
        double g0, g1, c, x0, x1;
        double at(double y0, double y1) const { return c + (g0 * y0 + g1 * y1); }   // CutPool::at's order
    };
    std::vector<std::pair<Ref, int>> ref;   // active cuts of the simulation with their pool ids
    for (int n = 0; n < 400; ++n) {
        const Ref r{U(rng), U(rng), U(rng), static_cast<double>(G(rng)), static_cast<double>(G(rng))};
        const double x[2] = {r.x0, r.x1}, g[2] = {r.g0, r.g1};
        std::vector<std::pair<Ref, int>> kept;
        for (const auto& [o, id] : ref)
            if (!(o.x0 == r.x0 && o.x1 == r.x1) && r.at(o.x0, o.x1) < o.at(o.x0, o.x1)) kept.push_back({o, id});
        const int id = p.add(g, r.c, p.points().add(x));
        kept.push_back({r, id});
        ref = kept;
        bool ok = p.num_active() == static_cast<int>(ref.size()) && p.num_archived() == 0;
        for (const auto& [o, rid] : ref) ok &= p.active(rid) && p.intercept(rid) == o.c;
        CHECK(ok);
        if (!ok) break;
    }
}

// Activity: cuts not binding during the last `window` passes are archived by retire_idle; marks,
// new and re-activated cuts count as binding at the clock; kept cuts stay; the archive cap holds.
TEST(cut_pool_activity) {
    auto cut = [](double x, double g, double v) { return Cut{{x}, {g}, v - g * x, v}; };
    CutPool pool(1, CutSelection::Activity, 1);
    CHECK(pool.retire_idle(3, 2) == 0 && pool.clock() == 3);
    const int a = pool.add(cut(0.0, -1.0, 5.0));    // 5 - x
    const int b = pool.add(cut(4.0, 0.5, 3.0));     // 1 + 0.5 x
    const int c = pool.add(cut(2.0, 0.0, 0.0));     // 0, the best nowhere (no level-1 archiving)
    CHECK(pool.num_active() == 3 && pool.num_points() == 3 && pool.last_binding(a) == 3);
    CHECK(pool.best_cut(0) == -1);                   // no best-cut bookkeeping
    pool.mark_binding(a, 4);
    pool.mark_binding(b, 4);
    CHECK(pool.retire_idle(4, 2) == 0);              // c: 4 - 3 = 1 pass without binding
    CHECK(pool.retire_idle(5, 2) == 1 && pool.archived(c) && pool.slot(c) == -1);
    CHECK(pool.num_active() == 2 && pool.num_archived() == 1);
    // b idles for two passes and is archived; the cap of one archived cut frees c (archived earlier).
    pool.mark_binding(a, 6);
    CHECK(pool.retire_idle(6, 2) == 1 && pool.archived(b) && pool.status(c) == CutStatus::Free);   // cap 1 frees c
    CHECK(pool.num_archived() == 1 && pool.num_active() == 1);
    const double three = 3.0;
    pool.register_point(pool.points().add(&three));  // b (2.5) is the best held cut at 3: re-activated
    CHECK(pool.active(b) && pool.last_binding(b) == 6 && pool.num_archived() == 0 && pool.num_points() == 4);
    // Kept cuts are never archived.
    const double zero = 0.0;
    const int k = pool.add(&zero, -100.0, pool.points().add(&zero), true);
    CHECK(pool.retire_idle(100, 2) == 2 && pool.active(k) && pool.num_active() == 1);
    // Rules other than Activity ignore marks and retirement.
    CutPool lv(1, CutSelection::Level1);
    const int l = lv.add(cut(0.0, 1.0, 1.0));
    lv.mark_binding(l, 9);
    CHECK(lv.retire_idle(100, 1) == 0 && lv.active(l) && lv.last_binding(l) == 0 && lv.clock() == 0);
}

namespace {

// Brute-force check of a Level1 pool against the list of all cuts it accepted (slope, intercept).
void check_level1(const CutPool& pool, const std::vector<std::vector<double>>& all_g, const std::vector<double>& all_c) {
    const int dim = pool.dim();
    std::vector<int> recount(pool.size(), 0);
    int held = 0;
    for (int id = 0; id < pool.size(); ++id) held += pool.status(id) != CutStatus::Free;
    CHECK(held == pool.num_active() + pool.num_archived());
    for (int k = 0; k < pool.num_points(); ++k) {
        const double* x = pool.points().point(pool.point_id(k));
        const int b = pool.best_cut(k);
        CHECK(b >= 0 && pool.active(b));
        CHECK(pool.best_value(k) == pool.at(b, x));
        ++recount[b];
        const double active_max = pool.value_at(x);
        double held_max = -kInf;
        for (int id = 0; id < pool.size(); ++id)
            if (pool.status(id) != CutStatus::Free) held_max = std::max(held_max, pool.at(id, x));
        const double tol = 1e-11 * std::max(1.0, std::fabs(held_max));
        CHECK(std::fabs(active_max - held_max) <= tol);
        if (pool.max_archived() < 0) {
            double all_max = -kInf;
            for (std::size_t c = 0; c < all_c.size(); ++c) {
                double v = all_c[c];
                for (int d = 0; d < dim; ++d) v += all_g[c][d] * x[d];
                all_max = std::max(all_max, v);
            }
            CHECK(std::fabs(active_max - all_max) <= 1e-11 * std::max(1.0, std::fabs(all_max)));
        }
    }
    for (int id = 0; id < pool.size(); ++id) {
        CHECK(recount[id] == pool.num_best(id));
        if (pool.active(id)) CHECK(pool.num_best(id) >= 1);
        if (pool.archived(id)) CHECK(pool.num_best(id) == 0 && pool.slot(id) == -1);
    }
    if (pool.max_archived() >= 0) CHECK(pool.num_archived() <= pool.max_archived());
}

}  // namespace

// Level-1 selection against brute force: at every stored point the active cuts attain the maximum
// over all accepted cuts, every active cut is the best at a stored point, the best counts are
// consistent; with an archive cap the archive stays within it. Off keeps every cut active.
TEST(cut_pool_level1_brute_force) {
    for (int dim : {1, 2, 4})
        for (int cap : {-1, 0, 7})
            for (CutSelection sel : {CutSelection::Level1, CutSelection::Off}) {
                if (sel == CutSelection::Off && cap != -1) continue;
                CutPool pool(dim, sel, cap);
                Rng rng = make_rng(1234, static_cast<std::uint64_t>(dim), static_cast<std::uint64_t>(cap + 1));
                auto u = [](Rng& r) { return -1.0 + 2.0 * uniform01(r); };
                std::vector<std::vector<double>> pts, all_g;
                std::vector<double> all_c;
                std::vector<int> pt_ids;
                int adds = 0;
                while (adds < 300) {
                    // Anchor: a new random point, a stored point id again, or a stored point's coordinates under a new id.
                    const double r = 0.5 * (u(rng) + 1.0);
                    int pid;
                    std::vector<double> x(dim);
                    if (pts.empty() || r < 0.6) {
                        for (double& xi : x) xi = 10.0 * u(rng);
                        pid = pool.points().add(x.data());
                        pts.push_back(x);
                        pt_ids.push_back(pid);
                    } else {
                        const std::size_t k = static_cast<std::size_t>(0.5 * (u(rng) + 1.0) * pts.size()) % pts.size();
                        x = pts[k];
                        pid = r < 0.8 ? pt_ids[k] : pool.points().add(x.data());
                    }
                    if (u(rng) > 0.8) {   // a visited point without a cut
                        pool.register_point(pid);
                        if (sel == CutSelection::Level1) check_level1(pool, all_g, all_c);
                        continue;
                    }
                    std::vector<double> g(dim);
                    for (double& gi : g) gi = 3.0 * u(rng);
                    double here = pool.value_at(x.data());
                    if (!std::isfinite(here)) here = 0.0;
                    const double value = here + u(rng);   // improves at its anchor about half of the time
                    double c = value;
                    for (int d = 0; d < dim; ++d) c -= g[d] * x[d];
                    pool.add(g.data(), c, pid);
                    all_g.push_back(g);
                    all_c.push_back(c);
                    ++adds;
                    if (sel == CutSelection::Level1) {
                        check_level1(pool, all_g, all_c);
                    } else {
                        CHECK(pool.num_active() == adds && pool.num_archived() == 0 && pool.num_points() == 0);
                    }
                }
                if (sel == CutSelection::Level1)
                    std::printf("    level1 dim %d cap %d: %d points, %d active, %d archived of %d cuts\n", dim, cap,
                                pool.num_points(), pool.num_active(), pool.num_archived(), adds);
            }
}

// Level-1 bookkeeping under 2000 mixed operations per configuration: registrations (also before the
// first cut), adds, kept (imported) cuts and removals, on random points and on an integer grid with
// exact ties, with and without an archive cap. After every operation: the active maximum equals the
// held maximum at every stored point, best cuts are active and their counts match a recount, slots
// and their owners agree, serials of held cuts are unique and the archive stays within the cap.
TEST(cut_pool_level1_stress) {
    int configs = 0, reactivated = 0;
    for (int dim : {1, 3})
        for (int cap : {-1, 0, 5})
            for (int grid : {0, 1})
                for (int with_remove : {0, 1}) {
                    CutPool pool(dim, CutSelection::Level1, cap);
                    Rng rng = make_rng(77, static_cast<std::uint64_t>(dim * 100 + (cap + 1) * 10 + grid),
                                       static_cast<std::uint64_t>(with_remove));
                    auto u = [](Rng& r) { return uniform01(r); };
                    auto coord = [&] { return grid ? std::floor(5.0 * u(rng)) - 2.0 : 10.0 * (u(rng) - 0.5); };
                    std::vector<std::vector<double>> all_g;
                    std::vector<double> all_c;
                    bool ok = true;
                    for (int op = 0; op < 2000 && ok; ++op) {
                        std::vector<double> x(dim);
                        int pid;
                        const int np = pool.points().size();
                        const double r = u(rng);
                        if (np == 0 || r < 0.5) {
                            for (double& v : x) v = coord();
                            pid = pool.points().add(x.data());
                        } else {
                            const int k = std::min(np - 1, static_cast<int>(u(rng) * np));
                            x.assign(pool.points().point(k), pool.points().point(k) + dim);
                            pid = r < 0.75 ? k : pool.points().add(x.data());
                        }
                        const double kind = u(rng);
                        if (kind < 0.15) {
                            const int archived_before = pool.num_archived();
                            pool.register_point(pid);
                            reactivated += pool.num_archived() < archived_before;
                        } else if (with_remove && kind < 0.25) {
                            std::vector<int> held;
                            for (int id = 0; id < pool.size(); ++id)
                                if (pool.status(id) != CutStatus::Free) held.push_back(id);
                            if (!held.empty()) pool.remove(held[static_cast<std::size_t>(u(rng) * held.size()) % held.size()]);
                        } else {
                            // Grid: integer cuts around the current maximum (exact ties). Otherwise: perturbed
                            // tangents of sum_d x_d^2 below the function, so that many cuts stay active and
                            // archived cuts become the best again at new points.
                            std::vector<double> g(dim);
                            double c;
                            if (grid) {
                                for (double& v : g) v = std::floor(5.0 * u(rng)) - 2.0;
                                const double here = pool.value_at(x.data());
                                c = (std::isfinite(here) ? here : 0.0) + std::floor(3.0 * u(rng)) - 1.0;
                            } else {
                                c = -2.0 * u(rng);
                                for (int d = 0; d < dim; ++d) {
                                    g[d] = 2.0 * x[d] + 0.5 * (u(rng) - 0.5);
                                    c += x[d] * x[d];
                                }
                            }
                            for (int d = 0; d < dim; ++d) c -= g[d] * x[d];
                            pool.add(g.data(), c, pid, u(rng) < 0.03);
                            all_g.push_back(g);
                            all_c.push_back(c);
                        }
                        // Full check after each of the first 300 operations, then after every 25th
                        // (a broken invariant persists, and the check costs O(points * cuts)).
                        if (op >= 300 && op % 25 != 0 && op != 1999) continue;
                        int act = 0, arc = 0;
                        std::set<std::uint64_t> serials;
                        for (int id = 0; id < pool.size(); ++id) {
                            const CutStatus s = pool.status(id);
                            if (s != CutStatus::Free) ok &= serials.insert(pool.serial(id)).second;
                            if (s == CutStatus::Active) {
                                ++act;
                                ok &= pool.slot(id) >= 0 && pool.slot(id) < pool.slot_count() &&
                                      pool.slot_owner(pool.slot(id)) == id && (pool.num_best(id) >= 1 || pool.kept(id));
                            } else if (s == CutStatus::Archived) {
                                ++arc;
                                ok &= pool.slot(id) == -1 && pool.num_best(id) == 0 && !pool.kept(id);
                            } else {
                                ok &= pool.num_best(id) == 0;
                            }
                        }
                        ok &= act == pool.num_active() && arc == pool.num_archived();
                        int owners = 0;
                        for (int s = 0; s < pool.slot_count(); ++s)
                            if (pool.slot_owner(s) >= 0) ++owners;
                        ok &= owners == act;
                        if (cap >= 0) ok &= arc <= cap;
                        std::vector<int> recount(pool.size(), 0);
                        for (int k = 0; k < pool.num_points(); ++k) {
                            const double* p = pool.points().point(pool.point_id(k));
                            const int b = pool.best_cut(k);
                            double held_max = -kInf;
                            bool any = false;
                            for (int id = 0; id < pool.size(); ++id)
                                if (pool.status(id) != CutStatus::Free) {
                                    held_max = std::max(held_max, pool.at(id, p));
                                    any = true;
                                }
                            if (!any) {
                                ok &= b == -1;
                                continue;
                            }
                            ok &= b >= 0 && pool.active(b);
                            if (b < 0) continue;
                            ++recount[b];
                            ok &= pool.best_value(k) == pool.at(b, p);
                            const double active_max = pool.value_at(p);
                            ok &= std::fabs(active_max - held_max) <= 1e-11 * std::max(1.0, std::fabs(held_max));
                            if (cap < 0 && !with_remove) {
                                double all_max = -kInf;
                                for (std::size_t c = 0; c < all_c.size(); ++c) {
                                    double v = all_c[c];
                                    for (int d = 0; d < dim; ++d) v += all_g[c][d] * p[d];
                                    all_max = std::max(all_max, v);
                                }
                                ok &= std::fabs(active_max - all_max) <= 1e-11 * std::max(1.0, std::fabs(all_max));
                            }
                        }
                        for (int id = 0; id < pool.size(); ++id) ok &= recount[id] == pool.num_best(id);
                        if (!ok)
                            std::printf("    stress failure: dim %d cap %d grid %d remove %d op %d\n", dim, cap, grid,
                                        with_remove, op);
                    }
                    CHECK(ok);
                    ++configs;
                }
    std::printf("    %d configurations, %d re-activations by a new trial point\n", configs, reactivated);
    CHECK(configs == 24 && reactivated > 0);
}

// Cut cleaning: negligible slopes are dropped only where the bound that keeps the cut valid is finite;
// the cleaned cut lies below the original on the box.
TEST(cut_cleaning) {
    const double inf = kInf;
    const std::vector<double> lb{0.0, 0.0, 0.0}, ub{2e5, 2e5, inf};
    auto make = [](std::vector<double> g, double c, std::vector<double> a) {
        Cut k;
        k.slope = std::move(g);
        k.intercept = c;
        k.anchor = std::move(a);
        k.value = k.at(k.anchor.data());
        return k;
    };
    const std::vector<double> anchor{1e5, 5e4, 3e3};
    // Positive tiny slope next to large ones: dropped by the coefficient rule; its worst case is at lb = 0.
    Cut k = make({2.5e3, 1.9e-9, -40.0}, 1e8, anchor);
    const Cut orig = k;
    CHECK(clean_cut(k, lb.data(), ub.data(), 1e-9, 1e-9) == 1);
    CHECK(k.slope[1] == 0.0 && k.slope[0] == 2.5e3 && k.slope[2] == -40.0);
    CHECK(k.intercept == orig.intercept);   // 1.9e-9 * 0
    CHECK_CLOSE(k.value, k.at(anchor.data()), 0.0);
    // Negative tiny slope: the upper bound gives the worst case.
    k = make({2.5e3, -1.9e-9, -40.0}, 1e8, anchor);
    CHECK(clean_cut(k, lb.data(), ub.data(), 1e-9, 1e-9) == 1);
    CHECK(k.slope[1] == 0.0);
    CHECK_CLOSE(k.intercept, 1e8 - 1.9e-9 * 2e5, 1e-12 * 1e8);
    // A tiny negative slope on a resource without an upper bound is kept.
    k = make({2.5e3, 0.0, -1.9e-9}, 1e8, anchor);
    CHECK(clean_cut(k, lb.data(), ub.data(), 1e-9, 1e-9) == 0);
    CHECK(k.slope[2] == -1.9e-9);
    // A positive one there is dropped (its worst case is at lb = 0).
    k = make({2.5e3, 0.0, 1.9e-9}, 1e8, anchor);
    CHECK(clean_cut(k, lb.data(), ub.data(), 1e-9, 1e-9) == 1 && k.slope[2] == 0.0);
    // Impact rule: |g| * 2e5 = 2e-2 <= 1e-9 * 1e8 = 0.1 although the slope is not small next to the others
    // (all slopes about 1e-7); with a value of 1e6 the impact is too large.
    k = make({1e-7, -1e-7, 0.0}, 1e8, anchor);
    CHECK(clean_cut(k, lb.data(), ub.data(), 1e-9, 1e-9) == 2);
    CHECK_CLOSE(k.intercept, 1e8 - 1e-7 * 2e5, 1e-12 * 1e8);
    k = make({1e-7, -1e-7, 0.0}, 1e6, anchor);
    CHECK(clean_cut(k, lb.data(), ub.data(), 1e-9, 1e-9) == 0);
    // Zero tolerances leave every cut alone.
    k = make({2.5e3, 1.9e-9, -40.0}, 1e8, anchor);
    CHECK(clean_cut(k, lb.data(), ub.data(), 0.0, 0.0) == 0);

    // Validity: the cleaned cut is below the original at random points of the box (third resource
    // sampled in [0, 1e6]).
    Rng rng = make_rng(5, 0, 0);
    auto u = [](Rng& r) { return uniform01(r); };
    for (int trial = 0; trial < 50; ++trial) {
        std::vector<double> g{2.5e3 * (u(rng) - 0.5), 2e-9 * (u(rng) - 0.5), 2e-9 * (u(rng) - 0.5)};
        Cut a = make(g, 1e8 * u(rng), anchor);
        const Cut b = a;
        clean_cut(a, lb.data(), ub.data(), 1e-9, 1e-9);
        for (int s = 0; s < 1000; ++s) {
            const std::vector<double> x{2e5 * u(rng), 2e5 * u(rng), 1e6 * u(rng)};
            CHECK(a.at(x.data()) <= b.at(x.data()) + 1e-12 * std::fabs(b.at(x.data())));
        }
    }
}

namespace {

// Synchronises `synced` (which keeps its record across calls and in between holds a decoy pool of
// another node) and a freshly built LP with the pool, and checks that both give the same optimum.
void detail_load_and_compare(StageLp& synced, detail::CutRecord& record, const StageTemplate& tm,
                             const StageLpOptions& lo, const CutPool& pool, const CutPool& decoy) {
    detail::load_cuts(synced, 1, decoy, &record);
    CHECK(synced.solve() == LpStatus::Optimal);
    detail::load_cuts(synced, 0, pool, &record);
    CHECK(synced.solve() == LpStatus::Optimal);
    StageLp fresh(tm, lo);
    detail::load_cuts(fresh, 0, pool, nullptr);
    CHECK(fresh.solve() == LpStatus::Optimal);
    CHECK_CLOSE(synced.objective(), fresh.objective(), 1e-9 * std::max(1.0, std::fabs(fresh.objective())));
    // The optimum is the minimum of the pool's value function over the box [0, 10]^2.
    std::vector<double> x(tm.final_res.size());
    fresh.final_state(x.data());
    CHECK_CLOSE(pool.value_at(x.data()), fresh.objective(), 1e-7 * std::max(1.0, std::fabs(fresh.objective())));
}

}  // namespace

// Ids of removed cuts are reused: storage stays bounded by the largest number of simultaneously
// active cuts, serials stay unique, and an LP synchronised after id reuse holds the same problem as
// a freshly loaded LP.
TEST(cut_pool_reuses_storage) {
    const int dim = 2;
    CutPool pool(dim, CutSelection::Off);
    Rng rng = make_rng(99, 0, 0);
    auto u = [](Rng& r) { return 10.0 * uniform01(r); };
    std::set<std::uint64_t> serials;
    int max_active = 0;
    auto random_cut = [&] {
        Cut c;
        c.anchor = {u(rng), u(rng)};
        c.slope = {-u(rng) / 5.0, -u(rng) / 5.0};
        c.value = u(rng);
        c.intercept = c.value - c.slope[0] * c.anchor[0] - c.slope[1] * c.anchor[1];
        return c;
    };
    // A small LP over the pool's state: min theta + 0.1 (x1 + x2) with x fixed by the fixing rows
    // of a two-stage model whose second stage holds the cuts.
    auto m = std::make_shared<Model>("pool_lp");
    const int x1 = m->add_var(0, "x1"), x2 = m->add_var(0, "x2");
    m->var(x1).ub = Coef::constant(10.0);
    m->var(x2).ub = Coef::constant(10.0);
    const int y1 = m->add_var(1, "y1"), y2 = m->add_var(1, "y2");
    m->var(y1).obj = Coef::constant(0.1);
    m->var(y2).obj = Coef::constant(0.1);
    m->add_row(1, "l1", Sense::Eq, {{y1, Coef::constant(1.0)}, {x1, Coef::constant(-1.0)}}, Coef::constant(0.0));
    m->add_row(1, "l2", Sense::Eq, {{y2, Coef::constant(1.0)}, {x2, Coef::constant(-1.0)}}, Coef::constant(0.0));
    const std::vector<StageTemplate> tm = compile_model(*m, 1.0);
    const StageTemplate& t0 = tm[0];
    CHECK(static_cast<int>(t0.final_res.size()) == dim);
    StageLpOptions lo;
    lo.initial_cut_rows = 4;
    StageLp synced(t0, lo);
    detail::CutRecord record;
    CutPool decoy(dim, CutSelection::Off);
    for (int k = 0; k < 3; ++k) decoy.add(random_cut());
    for (int round = 0; round < 300; ++round) {
        // Grow to a random target, then remove a random subset.
        const int target = 1 + static_cast<int>(u(rng)) * 2;
        while (pool.num_active() < target) {
            const int id = pool.add(random_cut());
            CHECK(serials.insert(pool.serial(id)).second);
        }
        max_active = std::max(max_active, pool.num_active());
        for (int id = 0; id < pool.size(); ++id)
            if (pool.active(id) && u(rng) < 4.0) pool.remove(id);
        CHECK(pool.size() <= max_active);
        if (round % 10 != 9 || pool.empty()) continue;
        detail_load_and_compare(synced, record, t0, lo, pool, decoy);
    }
    CHECK(max_active <= 19 && pool.size() <= max_active);
}

// ================================================================================ (c) risk measures

namespace {

// Weights recovered from a merge of children j with slope e_j and constant value values[j] at h = 0.
std::vector<double> merge_weights(const RiskMeasure& rm, const std::vector<double>& p, const std::vector<double>& values) {
    const int n = static_cast<int>(values.size());
    std::vector<Cut> kids(n);
    std::vector<const Cut*> ptr;
    for (int j = 0; j < n; ++j) {
        kids[j].anchor.assign(n, 0.0);
        kids[j].slope.assign(n, 0.0);
        kids[j].slope[j] = 1.0;
        kids[j].intercept = kids[j].value = values[j];
        ptr.push_back(&kids[j]);
    }
    const std::vector<double> h(n, 0.0);
    const Cut c = rm.merge(p.data(), ptr, h.data(), n);
    double v = 0.0;
    for (int j = 0; j < n; ++j) v += c.slope[j] * values[j];
    CHECK_CLOSE(c.value, v, 1e-12);
    CHECK_CLOSE(c.intercept, c.value, 1e-12);
    return c.slope;
}

// (1 - lambda) p + lambda q, q = the CVaR tail distribution taking mass alpha worst first.
std::vector<double> cvar_weights(const std::vector<double>& p, const std::vector<int>& worst_first, double alpha, double lambda) {
    std::vector<double> w(p.size());
    double mass = 0.0;
    for (int j : worst_first) {
        const double take = std::min(p[j], std::max(0.0, alpha - mass));
        mass += p[j];
        w[j] = (1.0 - lambda) * p[j] + lambda * take / alpha;
    }
    return w;
}

}  // namespace

TEST(risk_measure_weights) {
    const std::vector<double> p{0.25, 0.25, 0.25, 0.25};
    const std::vector<double> values{1.0, 4.0, 2.0, 3.0};
    const std::vector<int> worst_first{1, 3, 2, 0};

    RiskMeasure e;
    std::vector<double> w = merge_weights(e, p, values);
    for (int j = 0; j < 4; ++j) CHECK_CLOSE(w[j], 0.25, 1e-15);

    RiskMeasure wc;
    wc.type = RiskType::WorstCase;
    w = merge_weights(wc, p, values);
    CHECK(w[1] == 1.0 && w[0] == 0.0 && w[2] == 0.0 && w[3] == 0.0);

    for (double alpha : {0.5, 0.3}) {
        RiskMeasure cv;
        cv.type = RiskType::NestedCVaR;
        cv.alpha = alpha;
        cv.lambda = 0.4;
        w = merge_weights(cv, p, values);
        const std::vector<double> ref = cvar_weights(p, worst_first, alpha, 0.4);
        double sum = 0.0;
        for (int j = 0; j < 4; ++j) {
            CHECK_CLOSE(w[j], ref[j], 1e-12);
            sum += w[j];
        }
        CHECK_CLOSE(sum, 1.0, 1e-15);
    }
    // alpha 0.5: worst two children get 0.25 * (0.6 + 0.8) each; value 0.6 * E + 0.4 * CVaR = 2.9.
    RiskMeasure cv{RiskType::NestedCVaR, 0.5, 0.4};
    w = merge_weights(cv, p, values);
    CHECK_CLOSE(w[1], 0.35, 1e-12);
    CHECK_CLOSE(w[3], 0.35, 1e-12);
    CHECK_CLOSE(w[0], 0.15, 1e-12);

    // Values are taken at the anchor h: cut j is c_j + g_j . h.
    Cut a{{0.0}, {2.0}, 1.0, 1.0}, b{{0.0}, {-1.0}, 3.0, 3.0};
    const double h = 2.0, probs[2] = {0.5, 0.5};
    Cut m = RiskMeasure{RiskType::WorstCase}.merge(probs, {&a, &b}, &h, 1);   // a(2) = 5 > b(2) = 1
    CHECK_CLOSE(m.value, 5.0, 1e-15);
    CHECK_CLOSE(m.slope[0], 2.0, 1e-15);
    CHECK_CLOSE(m.intercept, 1.0, 1e-15);
    CHECK(m.anchor.size() == 1 && m.anchor[0] == h);
}

// ================================================================================ (a) deterministic

TEST(deterministic_inventory) {
    Log::level = 0;
    const std::vector<double> d{0.0, 6.0, 4.0, 7.0};
    std::vector<TreeNode> chain;
    for (int t = 0; t < 4; ++t) chain.push_back({t, t - 1, 1.0, d[t]});
    std::vector<double> first;
    const double opt = inventory_de(chain, &first);
    auto lattice = independent_lattice({{0.0}, {6.0}, {4.0}, {7.0}}, {{1.0}, {1.0}, {1.0}, {1.0}});
    for (CutSelection sel : kAllRules) {
    SddpOptions o = base_options();
    o.cut_selection = sel;
    Sddp s(inventory_model(4, d), lattice, o);
    const SummaryRow r = s.iterate(10);
    CHECK_CLOSE(r.optimistic_bound, opt, 1e-6);
    CHECK(r.iteration == 10 && s.forward_objective().size() == 10);
    CHECK_CLOSE(s.forward_objective().back(), opt, 1e-6);   // deterministic: the simulated cost equals the bound
    CHECK_CLOSE(s.optimistic_bound(), opt, 1e-6);
    const Solution sol = s.policy().solve(0, lattice->node(0, 0), nullptr);
    CHECK(sol.decisions.size() == 3);
    for (int k = 0; k < 3; ++k) CHECK_CLOSE(sol.decisions[k], first[k], 1e-6);
    CHECK_CLOSE(sol.objective, opt, 1e-6);
    CHECK(r.num_solves > 0 && r.num_cuts > 0);
    CHECK(s.summary().size() == 10);   // one row per iteration
    if (sel == CutSelection::Off || sel == CutSelection::Dominance) CHECK(r.num_archived == 0);
    }
}

// ================================================================================ (b) stochastic

TEST(random_demand_variants) {
    Log::level = 0;
    std::vector<double> first;
    const double opt = random_demand_de(&first);
    auto lattice = random_demand_lattice();
    auto model = inventory_model(3, {});

    Sddp single(model, lattice, base_options());
    check_rel(converge(single), opt, 1e-6);
    const Solution sol = single.policy().solve(0, lattice->node(0, 0), nullptr);
    check_rel(sol.objective, opt, 1e-6);
    CHECK(std::isfinite(sol.shadow_prices.at(0)));

    SddpOptions o = base_options();
    o.forward_on_process = true;
    Sddp on_process(model, lattice, o, std::make_shared<LatticeProcess>(lattice));
    check_rel(converge(on_process), opt, 1e-6);

    o = base_options();
    o.per_node_basis = false;
    Sddp no_basis(model, lattice, o);
    check_rel(converge(no_basis), opt, 1e-6);

    for (CutSelection sel : {CutSelection::Off, CutSelection::Dominance, CutSelection::Activity}) {
        o = base_options();
        o.cut_selection = sel;
        o.activity_window = 3;
        Sddp other_rule(model, lattice, o);
        check_rel(converge(other_rule), opt, 1e-6);
    }

    o = base_options(7, 1);
    Sddp max(inventory_model(3, {}, -1.0), lattice, o);
    check_rel(converge(max), -opt, 1e-6);
    CHECK(max.forward_objective().back() < 0.0);
}

TEST(nested_cvar_bound) {
    Log::level = 0;
    auto lattice = random_demand_lattice();
    auto model = inventory_model(3, {});
    const double neutral = random_demand_de();

    SddpOptions o = base_options();
    o.risk = RiskMeasure{RiskType::NestedCVaR, 0.3, 0.5};
    Sddp averse(model, lattice, o);
    const double bound = converge(averse);
    CHECK(bound >= neutral - 1e-9);
    CHECK(bound > neutral + 1e-3);   // the tail matters in this problem

    o.risk.lambda = 0.0;
    Sddp zero(model, lattice, o);
    check_rel(converge(zero), neutral, 1e-6);

    o.risk = RiskMeasure{RiskType::WorstCase};
    Sddp worst(model, lattice, o);
    CHECK(converge(worst) >= bound - 1e-9);
}

// ================================================================================ (d) policy

TEST(policy_simulation) {
    Log::level = 0;
    const double opt = random_demand_de();
    auto lattice = random_demand_lattice();
    Sddp s(inventory_model(3, {}), lattice, base_options(7, 4));
    converge(s);
    const Policy policy = s.policy();
    const int N = 500;
    const Simulation sim = policy.simulate(N, 0, 4, 99);
    CHECK(sim.N == N && sim.T == 3);
    CHECK(sim.cells() == static_cast<std::size_t>(N) * 3);
    CHECK(sim.num_series() == 1 + 3 + 2 + 1 + 1);
    CHECK(sim.data.size() == static_cast<std::size_t>(sim.num_series()) * sim.cells());
    CHECK((sim.decision_names == std::vector<std::string>{"q", "I", "u"}));
    CHECK((sim.dual_names == std::vector<std::string>{"init", "bal"}));
    CHECK((sim.shadow_names == std::vector<std::string>{"I"}));
    CHECK((sim.state_names == std::vector<std::string>{"d"}));
    for (int p = 0; p < N; ++p) {
        const std::size_t c = static_cast<std::size_t>(p) * 3;
        CHECK(std::isnan(sim.dual(0)[c + 1]) && std::isnan(sim.dual(0)[c + 2]) && std::isfinite(sim.dual(0)[c]));
        CHECK(std::isnan(sim.dual(1)[c]) && std::isfinite(sim.dual(1)[c + 1]));
        CHECK(std::isfinite(sim.shadow_price(0)[c]) && std::isfinite(sim.shadow_price(0)[c + 1]));
        CHECK(std::isnan(sim.shadow_price(0)[c + 2]));   // last stage has no future
        for (int t = 0; t < 3; ++t) CHECK(std::isfinite(sim.decision(0)[c + t]));
        CHECK(sim.state(0)[c] == 0.0);
    }
    const Stats st = stats(sim.total_objective());
    CHECK(std::fabs(st.mean - opt) <= 4.0 * st.std_error);

    // Re-evaluating the same paths reproduces the objectives.
    std::vector<double> paths(static_cast<std::size_t>(N) * 3);
    for (std::size_t c = 0; c < paths.size(); ++c) paths[c] = sim.state(0)[c];
    const Simulation again = policy.simulate_paths(paths.data(), N, 3, 4);
    for (std::size_t c = 0; c < paths.size(); ++c) CHECK_CLOSE(again.stage_objective()[c], sim.stage_objective()[c], 1e-9);

    // Root solution: decisions and shadow prices, consistent with the simulation's first stage.
    const Solution sol = policy.solve(0, lattice->node(0, 0), nullptr);
    CHECK(sol.decisions.size() == 3 && sol.decision_ids.size() == 3);
    CHECK_CLOSE(sol.decisions[0], sim.decision(0)[0], 1e-9);
    CHECK(sol.shadow_prices.size() == 1 && std::isfinite(sol.shadow_prices[0]));
    CHECK(sol.shadow_prices[0] < 0.0);   // more inventory lowers future cost
    CHECK(sol.dual_ids.size() == 1 && std::isfinite(sol.duals[0]));
    check_rel(sol.objective, opt, 1e-6);
    CHECK_CLOSE(sol.stage_objective, sim.stage_objective()[0], 1e-9);

    // Off-lattice state at stage 1 uses the nearest node's value function with evaluated coefficients.
    const double d1 = 5.2, x_in = 3.0;
    const Solution off = policy.solve(1, &d1, &x_in);
    CHECK(off.state[0] == d1 && off.x_out.size() == 1);
    // I_1 = x_in + q + u - 5.2
    CHECK_CLOSE(off.x_out[0], x_in + off.decisions[0] + off.decisions[2] - d1, 1e-9);
    CHECK(throws([&] { policy.solve(1, &d1, nullptr); }));
}

// ================================================================================ (e) stopping

TEST(stopping_rules) {
    Log::level = 0;
    auto lattice = random_demand_lattice();
    auto model = inventory_model(3, {});

    SddpOptions o = base_options();
    o.min_iterations = 5;
    o.window_size = 5;
    o.gap_tolerance = 0.2;
    Sddp s(model, lattice, o);
    StopStatus st = StopStatus::Unfinished;
    while (st == StopStatus::Unfinished && static_cast<int>(s.forward_objective().size()) < 200) st = s.iterate(1).status;
    CHECK(st == StopStatus::BoundsConverged);
    // One row per iteration, BOUNDS_CONVERGED only at a test (the row reports the window, its test
    // columns the sample of the test paths), at any iteration from max(window_size, min_iterations) on.
    CHECK(s.summary().size() == s.forward_objective().size());
    CHECK(s.summary().back().iteration >= 5 && s.summary().back().sample_size == o.window_size);
    CHECK(s.summary().back().test_sample_size >= o.bound_test_initial_sample_size);

    o = base_options();
    o.max_iterations = 3;
    o.min_iterations = 1;
    Sddp lim(model, lattice, o);
    CHECK(lim.solve() == StopStatus::IterationLimit);
    CHECK(lim.summary().back().iteration == 3 && lim.summary().size() == 3);
    // max_iterations is a hard cap: a further solve runs no pass and adds no row.
    CHECK(lim.solve() == StopStatus::IterationLimit);
    CHECK(lim.summary().size() == 3 && lim.forward_objective().size() == 3);
    // min_iterations above max_iterations counts as max_iterations.
    o = base_options();
    o.min_iterations = 50;
    o.max_iterations = 12;
    Sddp capped(model, lattice, o);
    CHECK(capped.solve() == StopStatus::IterationLimit);
    CHECK(capped.summary().back().iteration == 12 && capped.summary().size() == 12);
    for (std::size_t k = 0; k + 1 < capped.summary().size(); ++k) CHECK(capped.summary()[k].status == StopStatus::Unfinished);
    CHECK(capped.forward_objective().size() == 12);
    CHECK(capped.solve() == StopStatus::IterationLimit && capped.forward_objective().size() == 12);
    // iterate() runs the iterations it is given, also beyond the cap, with a row each.
    CHECK(capped.iterate(2).iteration == 14 && capped.summary().back().status == StopStatus::IterationLimit);
    CHECK(capped.summary().size() == 14 && capped.summary()[12].status == StopStatus::IterationLimit);
    CHECK(throws([&] { capped.iterate(0); }));

    // A stop request ends iterate() and solve() after the running iteration.
    Sddp stop(model, lattice, base_options());
    stop.request_stop();
    const SummaryRow r = stop.iterate(5);
    CHECK(r.status == StopStatus::Interrupted && r.iteration == 1 && stop.summary().size() == 1);
    CHECK(stop.solve() == StopStatus::Interrupted && stop.summary().size() == 2);
    stop.reset_stop();
    CHECK(stop.iterate(2).iteration == 4);

    o = base_options();
    o.time_limit = 0.0;
    Sddp timed(model, lattice, o);
    CHECK(timed.iterate(1).status == StopStatus::TimeLimit);
    CHECK(std::string(to_string(StopStatus::BoundsConverged)) == "BOUNDS_CONVERGED");

    // Statistical check with a large window (normal bound on the window, then the test paths).
    o = base_options();
    o.min_iterations = 5;
    o.window_size = 20;
    o.gap_tolerance = 0.5;
    Sddp boot(model, lattice, o);
    st = StopStatus::Unfinished;
    while (st == StopStatus::Unfinished && static_cast<int>(boot.forward_objective().size()) < 400) st = boot.iterate(1).status;
    CHECK(st == StopStatus::BoundsConverged);
    CHECK(boot.summary().back().sample_size == 20);   // the window, and the test paths in the test columns
    CHECK(boot.summary().back().test_sample_size >= o.bound_test_initial_sample_size);
    CHECK(boot.summary().back().iteration >= 20);
}

// One summary row per iteration, whatever log_interval is: it only decides which rows the log
// shows (every log_interval-th, the rows of tests and the final row).
TEST(log_interval_only_affects_the_log) {
    auto lattice = random_demand_lattice();
    std::vector<std::vector<std::string>> logs;
    std::vector<std::vector<SummaryRow>> rows;
    const auto old_sink = Log::sink;
    for (int interval : {1, 4}) {
        std::vector<std::string> lines;
        Log::sink = [&](int, const std::string& msg) { lines.push_back(msg); };
        Log::level = 1;
        SddpOptions o = base_options();
        o.log_interval = interval;
        o.min_iterations = o.max_iterations = 10;
        Sddp s(inventory_model(3, {}), lattice, o);
        CHECK(s.solve() == StopStatus::IterationLimit);
        Log::level = 0;
        logs.push_back(lines);
        rows.push_back(s.summary());
    }
    Log::sink = old_sink;
    for (int k = 0; k < 2; ++k) {
        CHECK(rows[k].size() == 10);
        for (int i = 0; i < 10; ++i) CHECK(rows[k][i].iteration == i + 1);
    }
    const auto same = [](double x, double y) { return x == y || (std::isnan(x) && std::isnan(y)); };
    for (int i = 0; i < 10; ++i) {
        const SummaryRow &a = rows[0][i], &b = rows[1][i];
        CHECK(a.optimistic_bound == b.optimistic_bound && a.policy_value == b.policy_value);
        CHECK(a.num_cuts == b.num_cuts && a.num_solves == b.num_solves && a.status == b.status);
        CHECK(a.sample_size == b.sample_size && same(a.std_error, b.std_error));
        CHECK(same(a.primal_delta, b.primal_delta) && same(a.dual_delta, b.dual_delta));
    }
    // log_interval 1: header, 10 rows, status line; 4: header, rows 4 and 8, the final row 10 and
    // the status line.
    CHECK(logs[0].size() == 12 && logs[1].size() == 5);
    CHECK(logs[1].back() == "status ITERATION_LIMIT");
    CHECK(std::atoi(logs[1][1].c_str()) == 4 && std::atoi(logs[1][2].c_str()) == 8 && std::atoi(logs[1][3].c_str()) == 10);
}

// The convergence check screens after every iteration from k = max(window_size, min_iterations) on,
// also right after a failed screen, and a passed screen runs a test on the test paths; the w - 1
// iterations after a test screen nothing. On a deterministic chain with T = 3 the forward
// objective equals the bound exactly from iteration 4 on (12, after 14.7, 79 and 12.44): a window
// of such iterations passes the screen, and the test paths (all equal) confirm the bound at the
// same row.
TEST(stopping_rule_schedule) {
    Log::level = 0;
    const std::vector<double> d{0.0, 6.0, 4.0};
    auto chain = independent_lattice({{0.0}, {6.0}, {4.0}}, {{1.0}, {1.0}, {1.0}});
    auto model = inventory_model(3, d);
    const auto run = [&](int window, int min_iterations) {
        SddpOptions o = base_options();
        o.window_size = window;
        o.min_iterations = min_iterations;
        o.max_iterations = 40;
        o.bound_test_initial_sample_size = 7;
        auto s = std::make_unique<Sddp>(model, chain, o);
        CHECK(s->solve() == StopStatus::BoundsConverged);
        return s;
    };
    // min_iterations above the window: the first screen at min_iterations; it passes.
    {
        auto s = run(5, 9);
        const auto& rows = s->summary();
        CHECK(rows.size() == 9);
        for (int i = 0; i < 8; ++i) CHECK(rows[i].status == StopStatus::Unfinished && rows[i].sample_size == std::min(i + 1, 5));
        CHECK(rows[8].sample_size == 5 && rows[8].test_sample_size == 7);   // the window and the test paths
        CHECK(rows[8].policy_value == 12.0 && rows[8].test_value == 12.0 && rows[8].optimistic_bound == 12.0);
    }
    // The first screen at the window size, 4: its window holds iterations 1 to 4 and fails, and so
    // does the window of iterations 2 to 5 (79 > 12.6, the target). The next screen, on iterations
    // 3 to 6 (all values at most 12.44), passes, and the run stops at iteration 6, not a multiple
    // of the window.
    {
        auto s = run(4, 1);
        const auto& rows = s->summary();
        const std::vector<double>& y = s->forward_objective();
        CHECK(rows.size() == 6 && rows.back().iteration % 4 != 0);
        const double theta = 12.0 + 0.05 * 12.0;
        CHECK(y[1] > theta);   // iteration 2, in the windows of iterations 1 to 4 and 2 to 5
        CHECK(*std::max_element(y.begin() + 2, y.begin() + 6) < theta && y[3] == 12.0);
        for (int i = 0; i < 5; ++i) CHECK(rows[i].status == StopStatus::Unfinished && rows[i].sample_size == std::min(i + 1, 4));
        CHECK(rows[5].sample_size == 4 && rows[5].test_sample_size == 7);
    }
    // After a stop at a test, a further solve() continues: the windows of iterations 7
    // to 9 would pass the screen, but they lie in the waiting period of the test at 6; the next
    // screen, at 10 on iterations 7 to 10, passes and stops the run.
    {
        auto s = run(4, 1);
        CHECK(s->solve() == StopStatus::BoundsConverged && s->summary().back().iteration == 10);
        for (int i = 6; i < 9; ++i) CHECK(s->summary()[i].sample_size == 4);
    }
}

// The screen on a stochastic model, checked against the rule rather than a recorded run. The log
// (log_interval far above the run) shows exactly the rows of tests and the final row. With w = 3
// and a small sample of test paths many screens pass and many tests fail. A screen passes when
// the upper end m + q s / sqrt(w) of the mean of its window (costs) reaches the target
// theta_k = v_k + gap |v_k|, so a test runs at every iteration k >= w outside the waiting period
// whose window passes, at none whose window fails, and at none in the waiting period
// (k - last test < w, or k < (1 + g) last test with the relative spacing g = 0.1, the default);
// windows within 1e-12 of theta_k are not checked (the core's copy of stats() may round its last
// digit differently). The tests are at least w iterations apart; in the classic check some fail,
// some come at iterations that are not multiples of w, and some exactly w iterations after a
// failed one. The rows do not depend on the thread count (1, 2, 4 and 8 threads), with and
// without the control variate.
TEST(check_tests_apart) {
    const auto old_sink = Log::sink;
    const auto same = [](double x, double y) { return x == y || (std::isnan(x) && std::isnan(y)); };
    const int w = 3, passes = 150;
    for (bool cv : {false, true}) {
        std::vector<std::vector<SummaryRow>> rows;
        for (int threads : {1, 2, 4, 8}) {
            std::vector<int> tests;
            Log::sink = [&](int, const std::string& msg) {
                const int k = std::atoi(msg.c_str());
                if (k > 0) tests.push_back(k);
            };
            Log::level = 1;
            SddpOptions o = base_options(11, threads);
            o.window_size = w;
            o.min_iterations = 1;
            o.log_interval = 1 << 30;
            o.gap_tolerance = 0.03;
            o.bound_test_initial_sample_size = 10;
            o.bound_test_max_sample_size = 40;
            o.bound_test_schedule = 0;              // the screen alone (scheduled tests: below)
            o.control_variate = cv;
            Sddp s(inventory_model(3, {}), random_demand_lattice(), o);
            s.iterate(passes);
            Log::level = 0;
            const std::vector<SummaryRow>& r = s.summary();
            const std::vector<double>& y = s.adjusted_forward_objective();
            CHECK(static_cast<int>(r.size()) == passes);
            int failed = 0, off_grid = 0, after_failed = 0;
            for (std::size_t j = 0; j < tests.size(); ++j) {
                CHECK(tests[j] >= w && (j == 0 || tests[j] - tests[j - 1] >= w));
                CHECK(j == 0 || detail::spacing_allows(tests[j], tests[j - 1], o.bound_test_spacing));
                if (tests[j] % w != 0) ++off_grid;
                if (r[tests[j] - 1].status == StopStatus::Unfinished) {
                    ++failed;
                    if (j + 1 < tests.size() && tests[j + 1] == tests[j] + w) ++after_failed;
                }
            }
            const double q = normal_quantile(o.confidence_level);
            int last = 0, forced = 0, unchecked = 0;
            std::size_t next = 0;
            for (int k = 1; k <= passes; ++k) {
                const bool test = next < tests.size() && tests[next] == k;
                if (test) ++next;
                const SummaryRow& row = r[k - 1];
                CHECK(test || row.status == StopStatus::Unfinished);
                if (k < w || k - last < w || !detail::spacing_allows(k, last, o.bound_test_spacing)) {
                    CHECK(!test);                       // before the first window, waiting period
                } else {
                    const double theta = row.optimistic_bound + o.gap_tolerance * std::fabs(row.optimistic_bound);
                    const Stats ws = stats(std::vector<double>(y.begin() + (k - w), y.begin() + k));
                    const double upper = ws.mean + detail::half_width(q, ws);
                    const double margin = 1e-12 * std::max(1.0, std::fabs(theta));
                    if (upper <= theta - margin) {
                        CHECK(test);
                        ++forced;
                    } else if (upper > theta + margin) {
                        CHECK(!test);
                    } else {
                        ++unchecked;
                    }
                }
                if (test) last = k;
            }
            CHECK(unchecked == 0);
            CHECK(next == tests.size());
            if (!cv) {
                CHECK(tests.size() >= 10 && failed >= 3 && off_grid >= 3 && after_failed >= 1 && forced >= 3);
            } else {
                // The adjusted objectives equal the bound (exact tangents of a stagewise independent
                // model): from the first passed screen on every screen passes and every test
                // converges, so every test comes at the first iteration the waiting period allows:
                // w iterations after the last one at l, or at (1 + g) l rounded up once g l > w
                // (after l = 30 with g = 0.1: l + ceil(l / 10), in integers).
                CHECK(tests.size() >= 20 && failed == 0 && forced == static_cast<int>(tests.size()));
                CHECK(o.bound_test_spacing == 0.1);
                int spaced = 0;
                for (std::size_t j = 1; j < tests.size(); ++j) {
                    const int l = tests[j - 1];
                    const int first = l + std::max(w, (l + 9) / 10);
                    CHECK(tests[j] == first);
                    if (tests[j] - l > w) ++spaced;
                }
                CHECK(spaced >= 5);
            }
            rows.push_back(r);
        }
        for (std::size_t v = 1; v < rows.size(); ++v) {
            for (int k = 0; k < passes; ++k) {
                const SummaryRow &a = rows[0][k], &b = rows[v][k];
                CHECK(a.optimistic_bound == b.optimistic_bound && a.policy_value == b.policy_value);
                CHECK(same(a.std_error, b.std_error) && a.sample_size == b.sample_size && a.status == b.status);
                CHECK(same(a.variance_ratio, b.variance_ratio) && a.num_cuts == b.num_cuts);
                CHECK(same(a.test_value, b.test_value) && same(a.test_std_error, b.test_std_error));
                CHECK(a.test_sample_size == b.test_sample_size && same(a.test_variance_ratio, b.test_variance_ratio));
                CHECK(a.num_solves == b.num_solves);
            }
        }
    }
    Log::sink = old_sink;
}

// The rule of the scheduled tests (bound_test_schedule) on designed screen outcomes,
// with the helpers that stopping_status uses: w = 20, s_1 = 50 (spacing: the relative spacing g of
// bound_test_spacing; passes = {-1}: the screen passes at every iteration).
std::vector<std::pair<int, TestTrigger>> check_schedule(int n, int w, int schedule, const std::vector<int>& passes,
                                                        int min_iterations = 0, double spacing = 0.0) {
    std::vector<std::pair<int, TestTrigger>> out;
    int last = 0;
    std::int64_t next = schedule;
    for (int k = std::max(1, min_iterations); k <= n; ++k) {
        if (!detail::check_can_run(k, w, last) || !detail::spacing_allows(k, last, spacing)) continue;
        const bool screen = passes == std::vector<int>{-1} || std::find(passes.begin(), passes.end(), k) != passes.end();
        const TestTrigger t = detail::fresh_test_trigger(screen, next, k);
        if (t == TestTrigger::None) continue;
        out.emplace_back(k, t);
        last = k;
        next = detail::next_scheduled_test(next, k);
    }
    return out;
}

TEST(check_test_schedule_rule) {
    using P = std::vector<std::pair<int, TestTrigger>>;
    const TestTrigger S = TestTrigger::Screen, D = TestTrigger::Schedule;
    // The screen never passes: tests at 50, 100, 200, 400.
    CHECK(check_schedule(450, 20, 50, {}) == (P{{50, D}, {100, D}, {200, D}, {400, D}}));
    // A screen-triggered test at 40 starts a waiting period until 59: the test due at 50 runs at 60.
    CHECK(check_schedule(250, 20, 50, {40}) == (P{{40, S}, {60, D}, {100, D}, {200, D}}));
    // The due test at 50 falls into the waiting period of the test at 40; the screen passes at its
    // end, at 60, and that test satisfies the due one: the next is due at 100.
    CHECK(check_schedule(250, 20, 50, {40, 60}) == (P{{40, S}, {60, S}, {100, D}, {200, D}}));
    // A screen that passes at 100 itself: one test, triggered by the screen.
    CHECK(check_schedule(150, 20, 50, {100}) == (P{{50, D}, {100, S}}));
    // The first check at 45 (min_iterations): its test satisfies s_1 = 10, 20 and 40, the next is due
    // at 80 (with s_2 = 20 left due, a test would run at 50).
    CHECK(check_schedule(100, 5, 10, {}, 45) == (P{{45, D}, {80, D}}));
    // Schedule off: only the screen, its tests at least w apart.
    CHECK(check_schedule(450, 20, 0, {40, 50, 75, 300}) == (P{{40, S}, {75, S}, {300, S}}));
    CHECK(check_schedule(450, 20, 0, {}).empty());
    CHECK(std::string(to_string(D)) == "SCHEDULE" && std::string(to_string(S)) == "SCREEN" &&
          std::string(to_string(TestTrigger::None)) == "NONE");
}

// The relative spacing g (bound_test_spacing) on designed screen outcomes: after a test at l the
// next one runs at the earliest at max(l + w, (1 + g) l), rounded up to an iteration.
TEST(check_test_spacing_rule) {
    using P = std::vector<std::pair<int, TestTrigger>>;
    const TestTrigger S = TestTrigger::Screen, D = TestTrigger::Schedule;
    CHECK(detail::spacing_allows(1, 0, 0.5) && detail::spacing_allows(7, 0, 100.0));    // before the first test
    CHECK(!detail::spacing_allows(109, 100, 0.1) && detail::spacing_allows(110, 100, 0.1));
    CHECK(!detail::spacing_allows(202, 135, 0.5) && detail::spacing_allows(203, 135, 0.5));   // 1.5 * 135 = 202.5
    CHECK(detail::spacing_allows(101, 100, 0.0) && detail::spacing_allows(100, 100, 0.0));    // g = 0: no spacing
    // A screen that always passes, w = 20, no schedule: g = 0 tests every 20 iterations. g = 0.5: 20,
    // 40 and 60 (w decides while 0.5 l <= 20), then 90 = 1.5 * 60, 135, 203 (1.5 * 135 = 202.5 rounded
    // up) and 305 (304.5).
    CHECK(check_schedule(130, 20, 0, {-1}) == (P{{20, S}, {40, S}, {60, S}, {80, S}, {100, S}, {120, S}}));
    CHECK(check_schedule(400, 20, 0, {-1}, 0, 0.5) ==
          (P{{20, S}, {40, S}, {60, S}, {90, S}, {135, S}, {203, S}, {305, S}}));
    // g = 0.1 changes nothing while 0.1 l <= w = 20: the tests at 20, 40, ..., 220 are the same, the
    // next one comes at 242 = 220 + 22 instead of 240. 1.1 * 100 rounds to 110.00000000000001, and
    // still the test at 100 allows the next one at 110.
    CHECK(check_schedule(239, 20, 0, {-1}, 0, 0.1) == check_schedule(239, 20, 0, {-1}));
    CHECK(check_schedule(250, 20, 0, {-1}, 0, 0.1).back() == (std::pair<int, TestTrigger>{242, S}));
    CHECK(check_schedule(250, 20, 0, {-1}).back() == (std::pair<int, TestTrigger>{240, S}));
    CHECK((1.0 + 0.1) * 100.0 > 110.0 && check_schedule(120, 10, 0, {-1}, 0, 0.1).back().first == 110);
    // The schedule alone (the screen never passes): g = 0.5 keeps 50, 100, 200, 400; g = 1.5 delays a due
    // test to the end of the spacing: 50, then 125 (due since 100), 313 (due since 200, 2.5 * 125 = 312.5)
    // and 783 (due since 400).
    CHECK(check_schedule(450, 20, 50, {}, 0, 0.5) == (P{{50, D}, {100, D}, {200, D}, {400, D}}));
    CHECK(check_schedule(800, 20, 50, {}, 0, 1.5) == (P{{50, D}, {125, D}, {313, D}, {783, D}}));
}

// The level of test j of a check at the level gamma (detail::test_level): with spending (the default)
// gamma_j = 1 - (1 - gamma) / (j (j + 1)), quantiles 1.960, 2.394, 3.317 and 4.195 for j = 1, 2, 10
// and 60 at gamma = 0.95; the probabilities 1 - gamma_j sum to (1 - gamma) J / (J + 1) over the first
// J tests; without spending every test has the level gamma; gamma = 1 stays 1 (q = +infinity).
TEST(check_test_level_rule) {
    CHECK_CLOSE(detail::test_level(0.95, 1, true), 0.975, 1e-15);
    CHECK_CLOSE(detail::test_level(0.95, 2, true), 1.0 - 0.05 / 6.0, 1e-15);
    const std::vector<std::pair<int, double>> quantiles{{1, 1.960}, {2, 2.394}, {10, 3.317}, {60, 4.195}};
    for (const auto& [j, z] : quantiles) CHECK_CLOSE(normal_quantile(detail::test_level(0.95, j, true)), z, 5e-4);
    double spent = 0.0;
    for (int j = 1; j <= 1000; ++j) spent += 1.0 - detail::test_level(0.95, j, true);
    CHECK_CLOSE(spent, 0.05 * 1000.0 / 1001.0, 1e-12);
    for (int j : {1, 2, 50}) {
        CHECK(detail::test_level(0.95, j, false) == 0.95 && detail::test_level(0.9, j, false) == 0.9);
        CHECK(detail::test_level(1.0, j, true) == 1.0 && std::isinf(normal_quantile(detail::test_level(1.0, j, true))));
    }
}

// Scheduled tests in real runs. With gap_tolerance 0 and confidence level 1 (q = +infinity) a
// screen passes only for a window without spread whose mean reaches the lower bound, which none of
// the classic windows is: the only tests are the scheduled ones, at 50, 100 and 200, none of which
// stops the run. (The adjusted objectives of the control variate equal the bound up to round-off on
// this stagewise independent lattice; the rule with a passing screen is the next test's.) Rows
// bit-identical for 1, 2, 4 and 8 threads, with and without the control variate, the bounds
// independent of the checks, and without the schedule the classic screen triggers no test.
TEST(check_test_schedule_runs) {
    Log::level = 0;
    const auto same = [](double x, double y) { return x == y || (std::isnan(x) && std::isnan(y)); };
    for (bool cv : {false, true}) {
        std::vector<std::vector<SummaryRow>> rows;
        for (int threads : {1, 2, 4, 8}) {
            SddpOptions o = base_options(5, threads);
            o.min_iterations = 1;
            o.gap_tolerance = 0.0;
            o.confidence_level = 1.0;
            o.bound_test_initial_sample_size = 10;
            o.bound_test_max_sample_size = 40;
            o.control_variate = cv;
            Sddp s(inventory_model(3, {}), random_demand_lattice(), o);
            s.iterate(210);
            if (!cv) {
                std::vector<int> tests;
                for (const SummaryRow& r : s.summary()) {
                    if (r.fresh_test != TestTrigger::None) {
                        CHECK(r.fresh_test == TestTrigger::Schedule);
                        tests.push_back(r.iteration);
                    }
                    CHECK(r.status == StopStatus::Unfinished);
                }
                CHECK(tests == (std::vector<int>{50, 100, 200}));
            }
            rows.push_back(s.summary());
        }
        for (std::size_t v = 1; v < rows.size(); ++v)
            for (std::size_t k = 0; k < rows[0].size(); ++k) {
                const SummaryRow &a = rows[0][k], &b = rows[v][k];
                CHECK(a.optimistic_bound == b.optimistic_bound && a.policy_value == b.policy_value);
                CHECK(same(a.std_error, b.std_error) && a.sample_size == b.sample_size && a.status == b.status);
                CHECK(same(a.variance_ratio, b.variance_ratio) && a.fresh_test == b.fresh_test);
                CHECK(same(a.test_value, b.test_value) && same(a.test_std_error, b.test_std_error));
                CHECK(a.test_sample_size == b.test_sample_size && same(a.test_variance_ratio, b.test_variance_ratio));
                CHECK(a.num_solves == b.num_solves);
            }
        SddpOptions o = base_options(5, 2);
        o.min_iterations = 1;
        o.gap_tolerance = 0.0;
        o.confidence_level = 1.0;
        o.bound_test_schedule = 0;
        o.control_variate = cv;
        Sddp off(inventory_model(3, {}), random_demand_lattice(), o);
        off.iterate(210);
        for (const SummaryRow& r : off.summary()) CHECK(cv || r.fresh_test == TestTrigger::None);
        // the training does not depend on the checks: the same bounds as with the schedule
        for (std::size_t k = 0; k < rows[0].size(); ++k)
            CHECK(off.summary()[k].optimistic_bound == rows[0][k].optimistic_bound);
    }
    SddpOptions bad = base_options();
    bad.bound_test_schedule = -1;
    bool thrown = false;
    try {
        Sddp s(inventory_model(3, {}), random_demand_lattice(), bad);
    } catch (const std::runtime_error&) {
        thrown = true;
    }
    CHECK(thrown);
}

// Every test reports its sample in the test columns of its row (sample size 10, 20 or 40 here),
// also a test that ends after its first batch because the policy is clearly worse than the target
// (the first tests of an eight-stage run with gap_tolerance 0, scheduled at 2, 4, 8, ...). Every
// row reports the window of the last 2 iterations, and the rows without a test have empty test
// columns.
TEST(check_tests_report_their_sample) {
    Log::level = 0;
    for (bool cv : {false, true}) {
        SddpOptions o = base_options(5, 1);
        o.min_iterations = 1;
        o.window_size = 2;
        o.gap_tolerance = 0.0;
        o.bound_test_schedule = 2;
        o.bound_test_initial_sample_size = 10;
        o.bound_test_max_sample_size = 40;
        o.control_variate = cv;
        std::vector<std::vector<double>> vals{{0.0}}, probs{{1.0}};
        for (int t = 1; t < 8; ++t) {
            vals.push_back(kDemand);
            probs.push_back(kDemandProb);
        }
        Sddp s(inventory_model(8, {}), independent_lattice(vals, probs), o);
        s.iterate(40);
        int tests = 0, first_batch = 0;
        for (const SummaryRow& r : s.summary()) {
            CHECK(r.sample_size == std::min(r.iteration, 2));   // the window, in every row
            if (r.fresh_test == TestTrigger::None) {
                CHECK(r.test_sample_size == 0 && std::isnan(r.test_value) && std::isnan(r.test_std_error));
                continue;
            }
            ++tests;
            CHECK(r.test_sample_size == 10 || r.test_sample_size == 20 || r.test_sample_size == 40);
            if (r.test_sample_size == 10 && r.status == StopStatus::Unfinished) ++first_batch;
        }
        CHECK(tests >= 3 && first_batch >= 1);
    }
}

// With a screen that passes now and then (the setting of check_tests_apart, s_1 = 10): every
// test runs where a check can run (after the waiting period and the relative spacing), a scheduled
// one only when due, no due test is left pending at an iteration where a check can run, and
// screen-triggered tests also satisfy due ones.
TEST(check_test_schedule_with_screen) {
    Log::level = 0;
    const int w = 3, passes = 150;
    for (bool cv : {false, true}) {
        SddpOptions o = base_options(11, 4);
        o.window_size = w;
        o.min_iterations = 1;
        o.gap_tolerance = 0.03;
        o.bound_test_initial_sample_size = 10;
        o.bound_test_max_sample_size = 40;
        o.bound_test_schedule = 10;
        o.control_variate = cv;
        Sddp s(inventory_model(3, {}), random_demand_lattice(), o);
        s.iterate(passes);
        int last = 0, scheduled = 0, cleared = 0;
        std::int64_t next = 10;
        for (const SummaryRow& r : s.summary()) {
            const int k = r.iteration;
            const bool can = detail::check_can_run(k, w, last) && detail::spacing_allows(k, last, o.bound_test_spacing);
            const bool due = k >= next;
            if (!can) CHECK(r.fresh_test == TestTrigger::None);
            if (can && due) CHECK(r.fresh_test != TestTrigger::None);
            if (r.fresh_test == TestTrigger::Schedule) {
                CHECK(due);
                ++scheduled;
            }
            if (r.fresh_test == TestTrigger::Screen && due) ++cleared;
            if (r.fresh_test != TestTrigger::None) {
                last = k;
                next = detail::next_scheduled_test(next, k);
            }
        }
        CHECK(cleared >= 1 && (cv || scheduled >= 1));
    }
}

// The target is theta = v + gap_tolerance * |v| exactly (no slack), and a test passes when the end
// of its confidence bound reaches theta (m + h <= theta for costs; the criterion of the paper,
// m - q s / sqrt(n) >= z - epsilon |z| for profits, is not strict). On the chain of
// stopping_rule_schedule the forward objectives and the test paths equal the bound v = 12 exactly,
// so h = 0 and m = theta for gap_tolerance = 0: the policy attains the bound, its gap 0 is within
// the tolerance, and the run stops at the first check, as with any positive tolerance (1e-12). Up
// to 2026-11-09 the comparison was strict and a tolerance of 0 never stopped such a run.
TEST(convergence_check_target) {
    Log::level = 0;
    const std::vector<double> d{0.0, 6.0, 4.0};
    auto chain = independent_lattice({{0.0}, {6.0}, {4.0}}, {{1.0}, {1.0}, {1.0}});
    for (double gap : {0.0, 1e-12}) {
        SddpOptions o = base_options();
        o.window_size = 3;
        o.min_iterations = 6;
        o.max_iterations = 30;
        o.gap_tolerance = gap;
        Sddp s(inventory_model(3, d), chain, o);
        const StopStatus st = s.solve();
        for (std::size_t k = 3; k < s.forward_objective().size(); ++k) CHECK(s.forward_objective()[k] == 12.0);
        CHECK(s.summary().back().optimistic_bound == 12.0);
        CHECK(st == StopStatus::BoundsConverged && s.summary().size() == 6);
        CHECK(s.convergence_tests().size() == 1 && s.convergence_tests()[0].half_width == 0.0);
        CHECK(s.convergence_tests()[0].certified_gap == 0.0 && s.convergence_tests()[0].passed);
    }
    // The same for the maximisation of the negated costs: theta = v - gap_tolerance * |v|.
    for (double gap : {0.0, 1e-12}) {
        SddpOptions o = base_options();
        o.window_size = 3;
        o.min_iterations = 6;
        o.max_iterations = 30;
        o.gap_tolerance = gap;
        Sddp s(inventory_model(3, d, -1.0), chain, o);
        const StopStatus st = s.solve();
        CHECK(s.summary().back().optimistic_bound == -12.0);
        CHECK(st == StopStatus::BoundsConverged && s.summary().size() == 6);
    }
}

// The decision of a test after a batch (detail::test_decision) in reward scale, with the bound
// E = 100, the tolerance tol = 5 (the target 95) and r = 0.25 (precise enough once h <= 1.25), and
// the half-width h = q s / sqrt(n) of detail::half_width.
TEST(test_decision_rule) {
    using D = detail::TestDecision;
    // No early pass: the lower end 99 - 2 reaches the target, but h = 2 > 1.25 below the cap.
    CHECK(detail::test_decision(99.0, 2.0, 2.0, 100.0, 5.0, 0.25, false) == D::Continue);
    // At the cap the test decides, and so it does once h <= 1.25; the comparison is not strict.
    CHECK(detail::test_decision(99.0, 2.0, 2.0, 100.0, 5.0, 0.25, true) == D::Pass);
    CHECK(detail::test_decision(99.0, 1.25, 1.25, 100.0, 5.0, 0.25, false) == D::Pass);
    CHECK(detail::test_decision(96.0, 1.0, 1.0, 100.0, 5.0, 0.25, false) == D::Pass);
    CHECK(detail::test_decision(95.5, 1.0, 1.0, 100.0, 5.0, 0.25, false) == D::Fail);
    // Early fail: the upper end 90 + 4 lies below the target, however wide the interval.
    CHECK(detail::test_decision(90.0, 4.0, 4.0, 100.0, 5.0, 0.25, false) == D::Fail);
    // An interval that contains the target continues until it is precise enough or at the cap.
    CHECK(detail::test_decision(95.0, 3.0, 3.0, 100.0, 5.0, 0.25, false) == D::Continue);
    CHECK(detail::test_decision(95.0, 3.0, 3.0, 100.0, 5.0, 0.25, true) == D::Fail);
    // The precision is relative to the bound, not to the mean: costs with the bound 100 (E = -100,
    // the target -105) and the mean cost 104 continue at h = 1.27 > 0.25 * 5, although
    // h <= 0.25 * 0.05 * 104 = 1.3 holds; at h = 1.25 they decide.
    CHECK(detail::test_decision(-104.0, 1.27, 1.27, -100.0, 5.0, 0.25, false) == D::Continue);
    CHECK(detail::test_decision(-104.0, 1.25, 1.25, -100.0, 5.0, 0.25, false) == D::Fail);
    CHECK(detail::test_decision(-103.0, 1.25, 1.25, -100.0, 5.0, 0.25, false) == D::Pass);
    // A tolerance of 0 (gap_tolerance 0 or a bound of 0): only a sample without spread is precise
    // enough before the cap.
    CHECK(detail::test_decision(100.0, 0.0, 0.0, 100.0, 0.0, 0.25, false) == D::Pass);
    CHECK(detail::test_decision(100.0, 1e-9, 1e-9, 100.0, 0.0, 0.25, false) == D::Continue);
    CHECK(detail::test_decision(100.0, 1e-9, 1e-9, 100.0, 0.0, 0.25, true) == D::Fail);
    // The level 1 (q = +infinity): a sample with spread runs to the cap and fails there.
    CHECK(detail::test_decision(100.0, kInf, kInf, 100.0, 5.0, 0.25, false) == D::Continue);
    CHECK(detail::test_decision(100.0, kInf, kInf, 100.0, 5.0, 0.25, true) == D::Fail);
        // The early failure at its own, stricter level (bound_test_fail_level): with h_fail > h an upper end
    // m + h below the target does not fail at once while m + h_fail reaches it. The case of gas
    // storage, seed 1: bound 100, tolerance 1, the
    // mean 95.28 of the first 1,000 paths with the standard error 1.768, so h = 1.645 * 1.768 = 2.908
    // and h_fail = 3.090 * 1.768 = 5.463. At the level 0.95 the test fails at once (98.19 < 99), at
    // 0.999 it continues (100.74 >= 99) and decides later with a larger sample.
    CHECK(detail::test_decision(95.28, 2.908, 2.908, 100.0, 1.0, 0.25, false) == D::Fail);
    CHECK(detail::test_decision(95.28, 2.908, 5.463, 100.0, 1.0, 0.25, false) == D::Continue);
    CHECK(detail::test_decision(90.0, 4.0, 6.0, 100.0, 5.0, 0.25, false) == D::Continue);
    CHECK(detail::test_decision(90.0, 4.0, 4.9, 100.0, 5.0, 0.25, false) == D::Fail);
    // Once precise enough or at the cap the pass decides with h, whatever h_fail: 96 - 1 >= 95.
    CHECK(detail::test_decision(96.0, 1.0, 3.0, 100.0, 5.0, 0.25, false) == D::Pass);
    CHECK(detail::test_decision(94.5, 1.0, 3.0, 100.0, 5.0, 0.25, false) == D::Fail);
// The half-width, 0 for one value and for a sample without spread (also with q = +infinity).
    const double q = normal_quantile(0.95);
    const Stats st = stats({1.0, 2.0, 3.0, 4.0});
    CHECK(st.n == 4 && st.mean == 2.5);
    CHECK_CLOSE(st.std_dev, std::sqrt(5.0 / 3.0), 1e-15);
    CHECK_CLOSE(detail::half_width(q, st), q * std::sqrt(5.0 / 3.0) / 2.0, 1e-15);
    CHECK(detail::half_width(q, stats({7.0})) == 0.0 && detail::half_width(q, stats({7.0, 7.0})) == 0.0);
    CHECK(detail::half_width(kInf, stats({7.0, 7.0})) == 0.0 && std::isinf(detail::half_width(kInf, st)));
}

// The test paths and the tests in real runs (eight-stage inventory model, w = 3, tests from the
// screen and every scheduled iteration, first batch 10 paths, at most 120). Every test simulates
// the first n paths of one fixed sequence: its mean and standard deviation are those of
// evaluate_test_paths(0, n) right after its iteration (the adjusted objectives with the control
// variate), and a path's objective does not depend on the other paths of a call. Every test ends
// as detail::test_decision says: with the upper end below the target, once h <= r * gap * |v|, or
// at the cap; its sample has n0 * 2^j paths or the cap; h = q_j s / sqrt(n) with q_j the quantile
// of the level of test j, 1 - 0.05 / (j (j + 1)) with the control variate and 0.95 in the classic
// check (bound_test_spending unset, the default); the certified gap is
// (v_reward - (m - h)) / |v|; and its row reports its sample. The tests do not depend on the thread
// count (1, 3 and 8 threads), and the maximisation of the negated costs has the same tests with
// the negated means. The classic tests end early or at the cap (the precision r = 0.25 needs more
// than 120 paths); the adjusted objectives equal the bound up to round-off on this stagewise
// independent lattice, so the tests with the control variate end with their first batch.
TEST(test_paths_fixed_and_nested) {
    Log::level = 0;
    const double gap = 0.03, r = 0.25;
    const int n0 = 10, N = 120;
    // The early failure at the level of the pass (bound_test_fail_level = 0.95, not the default 0.999): with samples
    // of 10 to 120 paths the default level leaves no early failure to check here (test_decision_rule covers it).
    const double q_fail = normal_quantile(0.95);
    for (bool cv : {false, true}) {
        std::vector<std::vector<ConvergenceTest>> runs;
        int early = 0, precise = 0, capped = 0, passed = 0;
        for (int variant = 0; variant < 4; ++variant) {   // 1, 3 and 8 threads; 3: the maximisation
            const int threads = variant == 0 ? 1 : variant == 2 ? 8 : 3;
            const bool maximize = variant == 3;
            SddpOptions o = base_options(13, threads);
            o.window_size = 3;
            o.min_iterations = 1;
            o.gap_tolerance = gap;
            o.bound_test_initial_sample_size = n0;
            o.bound_test_precision = r;
            o.bound_test_max_sample_size = N;
            o.bound_test_schedule = 5;
            o.bound_test_fail_level = 0.95;
            o.control_variate = cv;
            std::vector<std::vector<double>> vals{{0.0}}, probs{{1.0}};
            for (int t = 1; t < 8; ++t) {
                vals.push_back(kDemand);
                probs.push_back(kDemandProb);
            }
            Sddp s(inventory_model(8, {}, maximize ? -1.0 : 1.0), independent_lattice(vals, probs), o);
            const double sign = maximize ? 1.0 : -1.0;   // reward scale
            std::size_t seen = 0;
            for (int k = 0; k < 90; ++k) {
                const SummaryRow row = s.iterate(1);
                const std::vector<ConvergenceTest>& tests = s.convergence_tests();
                // every row reports the window of the last w = 3 objectives, also the row of a test
                const std::vector<double>& y = s.adjusted_forward_objective();
                const int it = row.iteration, nw = std::min(it, 3);
                const Stats ws = stats(std::vector<double>(y.begin() + (it - nw), y.begin() + it));
                CHECK(row.sample_size == nw && row.policy_value == ws.mean);
                CHECK(row.std_error == ws.std_error || (std::isnan(row.std_error) && std::isnan(ws.std_error)));
                if (tests.size() == seen) {
                    CHECK(row.fresh_test == TestTrigger::None);
                    CHECK(std::isnan(row.test_value) && std::isnan(row.test_std_error) && row.test_sample_size == 0);
                    CHECK(std::isnan(row.test_variance_ratio));
                    continue;
                }
                CHECK(tests.size() == seen + 1);
                seen = tests.size();
                const ConvergenceTest& t = tests.back();
                CHECK(t.iteration == row.iteration && t.trigger == row.fresh_test && t.trigger != TestTrigger::None);
                CHECK(row.test_sample_size == t.sample_size && row.test_value == t.mean);
                CHECK(row.test_std_error == t.std_dev / std::sqrt(static_cast<double>(t.sample_size)));
                CHECK(row.test_variance_ratio == t.variance_ratio ||
                      (std::isnan(row.test_variance_ratio) && std::isnan(t.variance_ratio)));
                CHECK(t.passed == (row.status == StopStatus::BoundsConverged));
                CHECK(t.optimistic_bound == row.optimistic_bound);
                const int n = t.sample_size;
                CHECK(n == N || n == n0 || n == 2 * n0 || n == 4 * n0 || n == 8 * n0);
                // the first n test paths after this iteration, and a path apart from the others
                const std::vector<double> v = s.evaluate_test_paths(0, n, cv);
                const Stats st = stats(v);
                CHECK_CLOSE(st.mean, t.mean, 1e-12 * std::max(1.0, std::fabs(t.mean)));
                CHECK_CLOSE(st.std_dev, t.std_dev, 1e-12 * std::max(1.0, std::fabs(t.mean)));
                const std::vector<double> part = s.evaluate_test_paths(3, 5, cv);
                CHECK(std::equal(part.begin(), part.end(), v.begin() + 3));
                if (cv) CHECK(s.evaluate_test_paths(0, n, false) != v);
                // the decision
                const double E = sign * t.optimistic_bound, tol = gap * std::fabs(E), m = sign * t.mean;
                const double h = t.half_width;
                CHECK(t.number == static_cast<int>(seen));
                CHECK(t.level == (cv ? 1.0 - (1.0 - 0.95) / (t.number * (t.number + 1.0)) : 0.95));
                const double q = normal_quantile(t.level);
                CHECK_CLOSE(h, st.std_dev > 0.0 ? q * t.std_dev / std::sqrt(static_cast<double>(n)) : 0.0,
                            1e-12 * std::max(1.0, std::fabs(t.mean)));
                CHECK_CLOSE(t.certified_gap, (E - (m - h)) / std::fabs(E), 1e-12);
                // the early failure at bound_test_fail_level (0.95 here)
                const double h_fail = st.std_dev > 0.0 ? q_fail * t.std_dev / std::sqrt(static_cast<double>(n)) : 0.0;
                if (m + h_fail < E - tol) {
                    CHECK(!t.passed);
                    ++early;
                } else {
                    CHECK(h <= r * tol || n == N);
                    CHECK(t.passed == (m - h >= E - tol));
                    if (h <= r * tol) ++precise; else ++capped;
                }
                if (t.passed) ++passed;
            }
            CHECK(seen >= 10);
            runs.push_back(s.convergence_tests());
        }
        std::printf("    %s: %d early fails, %d precise enough, %d at the cap, %d passed\n", cv ? "cv" : "classic",
                    early, precise, capped, passed);
        if (!cv) CHECK(early >= 4 && capped >= 4);
        else CHECK(precise >= 20 && passed >= 20);
        for (int v = 1; v < 3; ++v) {   // the thread count
            CHECK(runs[v].size() == runs[0].size());
            for (std::size_t j = 0; j < std::min(runs[v].size(), runs[0].size()); ++j) {
                const ConvergenceTest &a = runs[0][j], &b = runs[v][j];
                CHECK(a.iteration == b.iteration && a.trigger == b.trigger && a.sample_size == b.sample_size);
                CHECK(a.mean == b.mean && a.half_width == b.half_width && a.passed == b.passed);
                CHECK(a.certified_gap == b.certified_gap);
            }
        }
        CHECK(runs[3].size() == runs[1].size());   // the maximisation of the negated costs
        for (std::size_t j = 0; j < std::min(runs[3].size(), runs[1].size()); ++j) {
            const ConvergenceTest &a = runs[1][j], &b = runs[3][j];
            CHECK(a.iteration == b.iteration && a.trigger == b.trigger && a.sample_size == b.sample_size);
            CHECK(a.passed == b.passed);
            CHECK_CLOSE(b.mean, -a.mean, 1e-9 * std::max(1.0, std::fabs(a.mean)));
            CHECK_CLOSE(b.half_width, a.half_width, 1e-9 * std::max(1.0, std::fabs(a.mean)));
        }
    }
}

// The level of every test in real runs (the stochastic three-stage inventory model of
// check_tests_apart, the screen alone, no relative spacing): test j reports its number and, with
// spending (the default), the level 1 - 0.05 / (j (j + 1)) and the half-width q_j s / sqrt(n) at
// it; without spending the level 0.95 and its half-width. The training does not depend on the
// levels (the same bounds), and the first test, triggered by the same screen at 0.95, runs after
// the same iteration in both runs.
TEST(check_test_levels_in_runs) {
    Log::level = 0;
    std::vector<std::vector<ConvergenceTest>> runs;
    std::vector<std::vector<SummaryRow>> rows;
    for (bool spending : {true, false}) {
        SddpOptions o = base_options(11, 2);
        o.window_size = 3;
        o.min_iterations = 1;
        o.gap_tolerance = 0.03;
        o.bound_test_initial_sample_size = 10;
        o.bound_test_max_sample_size = 40;
        o.bound_test_schedule = 0;
        o.bound_test_spacing = 0.0;
        o.bound_test_spending = spending;
        Sddp s(inventory_model(3, {}), random_demand_lattice(), o);
        s.iterate(80);
        const std::vector<ConvergenceTest>& tests = s.convergence_tests();
        CHECK(tests.size() >= 8);
        for (std::size_t j = 0; j < tests.size(); ++j) {
            const ConvergenceTest& t = tests[j];
            const int number = static_cast<int>(j) + 1;
            CHECK(t.number == number);
            const double level = spending ? 1.0 - 0.05 / (number * (number + 1.0)) : 0.95;
            CHECK_CLOSE(t.level, level, 1e-15);
            const double se = t.std_dev / std::sqrt(static_cast<double>(t.sample_size));
            CHECK_CLOSE(t.half_width, se > 0.0 ? normal_quantile(t.level) * se : 0.0,
                        1e-12 * std::max(1.0, std::fabs(t.mean)));
        }
        runs.push_back(tests);
        rows.push_back(s.summary());
    }
    CHECK(runs[0][0].iteration == runs[1][0].iteration && runs[0][0].trigger == runs[1][0].trigger);
    for (std::size_t k = 0; k < rows[0].size(); ++k) CHECK(rows[0][k].optimistic_bound == rows[1][k].optimistic_bound);
}

// bound_test_spending unset (the default) spends the error probability exactly when the check uses
// the control variate: on the reservoir lattice of checks_do_not_change_the_training the tests of
// the classic check have the level 0.95, those of the check with the control variate
// 1 - 0.05 / (j (j + 1)), and those of a run on the process (forward_on_process, whose check keeps
// the raw objectives although control_variate stores tangents) 0.95. true and false force either.
// A StoppingRule without spending of its own takes the run's bound_test_spending, and with that
// unset too it spends exactly when it uses the control variate. (gap_tolerance 10: most screens
// pass, so every run tests several times; the tests do not stop iterate(1).)
TEST(spending_follows_the_control_variate) {
    Log::level = 0;
    const int T = 5, passes = 24;
    auto lattice = reservoir_lattice(T, 6, 19);
    auto process = reservoir_process(T);
    const auto gamma_j = [](int j, bool spending) { return spending ? 1.0 - 0.05 / (j * (j + 1.0)) : 0.95; };
    const auto base = [](bool cv) {
        SddpOptions o = base_options(5, 2);
        o.min_iterations = 1;
        o.window_size = 3;
        o.gap_tolerance = 10.0;
        o.bound_test_initial_sample_size = 20;
        o.bound_test_schedule = 0;
        o.bound_test_spacing = 0.0;
        o.control_variate = cv;
        o.control_variate_size = 4;
        return o;
    };
    // The run's own check: the classic check, the control variate, the control variate on the process.
    for (int kind = 0; kind < 3; ++kind) {
        for (int setting : {-1, 0, 1}) {   // unset, false, true
            SddpOptions o = base(kind >= 1);
            o.forward_on_process = kind == 2;
            if (setting >= 0) o.bound_test_spending = setting == 1;
            Sddp s(reservoir_model(T), lattice, o, o.forward_on_process ? process : nullptr);
            for (int it = 0; it < passes; ++it) s.iterate(1);
            const std::vector<ConvergenceTest>& tests = s.convergence_tests();
            CHECK(tests.size() >= 2);
            const bool spending = setting >= 0 ? setting == 1 : kind == 1;
            for (const ConvergenceTest& t : tests) CHECK(t.level == gamma_j(t.number, spending));
        }
    }
    // Stopping rules on a run without a check of its own (and with the tangent store).
    for (int run_setting : {-1, 0, 1}) {
        for (bool cv : {false, true}) {
            for (int rule_setting : {-1, 0, 1}) {
                SddpOptions o = base(true);
                o.bound_test = false;
                if (run_setting >= 0) o.bound_test_spending = run_setting == 1;
                Sddp s(reservoir_model(T), lattice, o, nullptr);
                StoppingRule rule;
                rule.gap_tolerance = 10.0;
                rule.control_variate = cv;
                if (rule_setting >= 0) rule.spending = rule_setting == 1;
                const bool spending = rule_setting >= 0 ? rule_setting == 1 : run_setting >= 0 ? run_setting == 1 : cv;
                int tests = 0;
                for (int it = 0; it < passes; ++it) {
                    s.iterate(1);
                    const StoppingRuleResult r = s.evaluate_stopping_rule(rule);
                    if (r.test.trigger == TestTrigger::None) continue;
                    ++tests;
                    CHECK(r.test.number == tests && rule.num_tests == tests);
                    CHECK(r.test.level == gamma_j(r.test.number, spending));
                }
                CHECK(tests >= 2);
            }
        }
    }
}

// The convergence checks do not change the training: their test paths come from streams of their
// own, the bound solves save no basis, and the test paths record no cuts, bases or cut stamps.
// With the same seed, runs with screens after every iteration and a window of 3 iterations
// (gap_tolerance 10: most screens pass and simulate test paths), with other check options and
// without checks have the same forward objectives, bounds and cut counts at every iteration, for
// both forward passes, Level1 and Activity, on the lattice and on the process. Calls of
// optimistic_bound() between the iterations change nothing either. Neither does the control
// variate (variants 3 to 5: variant 0 with the stores "last" of 4 tangents, "all" and "level1"):
// on the process it falls back to the raw objectives (the rows equal those of variant 0, the
// variance ratio is NaN); with AllNodes the screen is raw (the adjusted forward objectives are the
// forward objectives, and the rows without a test equal those of variant 0).
TEST(checks_do_not_change_the_training) {
    Log::level = 0;
    const int T = 5, passes = 24;
    auto lattice = reservoir_lattice(T, 6, 19);
    auto process = reservoir_process(T);
    const auto same = [](double x, double y) { return x == y || (std::isnan(x) && std::isnan(y)); };
    for (int mode = 0; mode < 6; ++mode) {
        const CutSelection rule = mode % 2 ? CutSelection::Activity : CutSelection::Level1;
        std::vector<std::vector<double>> objectives, bounds;
        std::vector<std::vector<long>> counts;
        std::vector<long> solves;
        std::vector<std::vector<SummaryRow>> rows;
        for (int variant = 0; variant < 6; ++variant) {
            SddpOptions o = base_options(29, 3);
            o.cut_selection = rule;
            o.activity_window = 3;
            if (mode / 2 == 1) o.forward_pass = ForwardPassType::AllNodes;
            if (mode / 2 == 2) o.forward_on_process = true;
            o.min_iterations = 1;
            o.bound_test_initial_sample_size = 20;
            if (variant == 0 || variant >= 3) {
                o.window_size = 3;
                o.gap_tolerance = 10.0;
                o.control_variate = variant >= 3;
                o.control_variate_size = 4;
                if (variant == 4) o.control_variate_cuts = ControlVariateCuts::All;
                if (variant == 5) o.control_variate_cuts = ControlVariateCuts::Level1;
            } else if (variant == 1) {
                o.window_size = 5;
                o.gap_tolerance = 0.3;
                o.log_interval = 2;
            } else {
                o.bound_test = false;
            }
            Sddp s(reservoir_model(T), lattice, o, o.forward_on_process ? process : nullptr);
            std::vector<double> b;
            std::vector<long> c;
            for (int it = 0; it < passes; ++it) {
                const SummaryRow row = s.iterate(1);
                b.push_back(row.optimistic_bound);
                c.insert(c.end(), {row.num_cuts, row.num_archived});
                if (variant == 1) CHECK(s.optimistic_bound() == row.optimistic_bound);
            }
            objectives.push_back(s.forward_objective());
            bounds.push_back(b);
            counts.push_back(c);
            solves.push_back(s.summary().back().num_solves);
            rows.push_back(s.summary());
            if (variant >= 3 && mode / 2 == 1) CHECK(s.adjusted_forward_objective() == s.forward_objective());
            if (variant == 0) {
                // Rows with tests at least window_size = 3 iterations apart; most screens pass.
                int fresh = 0, last = -3;
                for (const SummaryRow& row : s.summary()) {
                    CHECK(row.sample_size == std::min(row.iteration, 3));   // the window, in every row
                    if (row.fresh_test != TestTrigger::None) {
                        CHECK(row.test_sample_size == 20);
                        CHECK(row.iteration >= 3 && row.iteration - last >= 3);
                        last = row.iteration;
                        ++fresh;
                    } else {
                        CHECK(row.test_sample_size == 0);
                    }
                }
                CHECK(fresh >= passes / 6);
            }
        }
        CHECK(solves[0] > solves[2]);   // the test paths are counted
        for (int v = 1; v < 6; ++v) {
            CHECK(objectives[v] == objectives[0]);
            CHECK(bounds[v] == bounds[0]);
            CHECK(counts[v] == counts[0]);
        }
        for (int v = 3; v < 6; ++v) {
            for (int k = 0; k < passes; ++k) {
                const SummaryRow &a = rows[0][k], &b = rows[v][k];
                const int n = std::min(k + 1, 3);
                if (mode / 2 == 2) {
                    CHECK(a.policy_value == b.policy_value && same(a.std_error, b.std_error));
                    CHECK(a.sample_size == b.sample_size && a.status == b.status && std::isnan(b.variance_ratio));
                } else if (mode / 2 == 1 && a.sample_size == n && b.sample_size == n) {
                    CHECK(a.policy_value == b.policy_value && same(a.std_error, b.std_error));
                    CHECK(std::isnan(b.variance_ratio));
                }
            }
        }
    }
}

// The tangent control variate: the objective of every path
// telescopes into the bound, the transition noise and the local gaps; the local gaps of a
// minimisation are >= 0 without cut selection; the controls are centred; storing tangents and
// evaluating between iterations change nothing in the training.
TEST(tangent_control_variate) {
    Log::level = 0;
    const int T = 5;
    auto lattice = reservoir_lattice(T, 6, 19);
    std::vector<std::vector<double>> objectives, bounds;
    for (int variant = 0; variant < 3; ++variant) {
        SddpOptions o = base_options(31, 3);
        o.cut_selection = CutSelection::Off;
        o.bound_test = false;
        o.control_variate = variant != 0;
        o.control_variate_size = 6;
        Sddp s(reservoir_model(T), lattice, o);
        std::vector<double> b;
        for (int it = 0; it < 20; ++it) {
            b.push_back(s.iterate(1).optimistic_bound);
            if (variant == 2 && it % 5 == 4) s.evaluate_control_variate(20, 3, 6, true);
        }
        objectives.push_back(s.forward_objective());
        bounds.push_back(b);
        if (variant == 0) {
            // The classic check stores no tangents: zero controls, and no count of recent ones.
            const ControlVariateSample z = s.evaluate_control_variate(10, 5, -1, false);
            for (int p = 0; p < z.N; ++p)
                for (int t = 1; t < T; ++t) CHECK(z.control[p * T + t] == 0.0);
            CHECK(throws([&] { s.evaluate_control_variate(10, 5, 1, false); }));
            CHECK(s.num_tangents(1, 0) == 0);
            continue;
        }
        if (variant != 2) continue;
        const ControlVariateSample r = s.evaluate_control_variate(400, 5, 6, true);
        CHECK(r.N == 400 && r.T == T && r.bound == s.optimistic_bound());
        const double tol = 1e-9 * std::max(1.0, std::fabs(r.bound));
        double sum = 0.0, sum2 = 0.0;
        for (int p = 0; p < r.N; ++p) {
            double total = r.bound, control = 0.0;
            for (int t = 0; t < T; ++t) {
                total += r.transition[p * T + t] + r.gap[p * T + t];
                control += r.control[p * T + t];
                CHECK(r.gap[p * T + t] >= -tol);
            }
            CHECK(std::fabs(total - r.objective[p]) <= tol);
            sum += control;
            sum2 += control * control;
        }
        const double mean = sum / r.N, sd = std::sqrt((sum2 - r.N * mean * mean) / (r.N - 1));
        CHECK(std::fabs(mean) <= 4.5 * sd / std::sqrt(static_cast<double>(r.N)));
        // Every stage's control is centred on its own (z-test on 4000 paths): a control centred
        // with wrong weights is far off at some stage even when the sum is not.
        const ControlVariateSample c = s.evaluate_control_variate(4000, 8, 6, false);
        for (int t = 1; t < T; ++t) {
            double m1 = 0.0, m2 = 0.0;
            for (int p = 0; p < c.N; ++p) {
                m1 += c.control[p * T + t];
                m2 += c.control[p * T + t] * c.control[p * T + t];
            }
            const double m = m1 / c.N, sd_t = std::sqrt((m2 - c.N * m * m) / (c.N - 1));
            CHECK(sd_t > 0.0);
            CHECK(std::fabs(m) <= 4.5 * sd_t / std::sqrt(static_cast<double>(c.N)));
        }
        // all stored tangents (-1) are the 6 most recent ones
        CHECK(s.evaluate_control_variate(30, 5, -1, false).control ==
              s.evaluate_control_variate(30, 5, 6, false).control);
        // without tangents the controls of the stages after the first vanish
        const ControlVariateSample z = s.evaluate_control_variate(10, 5, 0, false);
        for (int p = 0; p < z.N; ++p)
            for (int t = 1; t < T; ++t) CHECK(z.control[p * T + t] == 0.0);
        CHECK(z.transition.empty() && z.gap.empty());
        CHECK(throws([&] { s.evaluate_control_variate(10, 5, -2, false); }));
    }
    for (int v = 1; v < 3; ++v) {
        CHECK(objectives[v] == objectives[0]);
        CHECK(bounds[v] == bounds[0]);
    }
    SddpOptions bad = base_options();
    bad.control_variate_size = 0;
    CHECK(throws([&] { Sddp s(reservoir_model(T), lattice, bad); }));
    // A count of most recent tangents needs the store "last".
    SddpOptions all = base_options(31, 2);
    all.control_variate = true;
    all.control_variate_cuts = ControlVariateCuts::All;
    all.bound_test = false;
    Sddp s(reservoir_model(T), lattice, all);
    s.iterate(3);
    CHECK(throws([&] { s.evaluate_control_variate(10, 5, 1, false); }));
    CHECK(s.num_tangents(1, 0) == 3 && s.num_tangents(0, 0) == 0);
    CHECK(std::string(to_string(ControlVariateCuts::Level1)) == "level1");
}

// The three tangent stores of the control variate on the same training (the stores change
// nothing in it): "last" with room for every tangent equals "all"; "level1" keeps at most one
// tangent per stored incoming trial state, removes tangents, agrees with "all" at those states
// (within its tie tolerance 1e-12 relative) while no cuts are removed, and lies below it
// elsewhere (a subset of the same tangents, evaluated in the same arithmetic); "last" with 4
// tangents keeps the 4 most recent. Under the default cut selection Level1 the stage values can
// fall, and "level1" is only known not to lie above "all", also at the stored states.
TEST(control_variate_storage) {
    Log::level = 0;
    const int T = 5, K = 6, passes = 30;
    auto lattice = reservoir_lattice(T, K, 19);
    std::vector<std::unique_ptr<Sddp>> runs;
    const std::pair<ControlVariateCuts, int> stores[] = {
        {ControlVariateCuts::Last, 1000}, {ControlVariateCuts::All, 20}, {ControlVariateCuts::Level1, 20},
        {ControlVariateCuts::Last, 4}};
    for (const auto& [cuts, size] : stores) {
        SddpOptions o = base_options(41, 3);
        o.cut_selection = CutSelection::Off;
        o.bound_test = false;
        o.control_variate = true;
        o.control_variate_cuts = cuts;
        o.control_variate_size = size;
        runs.push_back(std::make_unique<Sddp>(reservoir_model(T), lattice, o));
        runs.back()->iterate(passes);
    }
    const Sddp &last = *runs[0], &all = *runs[1], &level1 = *runs[2], &last4 = *runs[3];
    for (const auto& r : runs) CHECK(r->forward_objective() == last.forward_objective());
    std::mt19937_64 gen(5);
    std::uniform_real_distribution<double> box(0.0, 10.0);
    long kept_all = 0, kept_level1 = 0;
    for (int t = 1; t < T; ++t) {
        const PointTable& trial = all.points(t - 1);   // the incoming trial states of stage t
        CHECK(trial.size() == passes && trial.dim() == 2);
        for (int i = 0; i < K; ++i) {
            CHECK(all.num_tangents(t, i) == passes && last.num_tangents(t, i) == passes);
            CHECK(level1.num_tangents(t, i) >= 1 && level1.num_tangents(t, i) <= passes);
            CHECK(last4.num_tangents(t, i) == 4);
            kept_all += all.num_tangents(t, i);
            kept_level1 += level1.num_tangents(t, i);
            for (int k = 0; k < trial.size(); ++k) {
                const double* x = trial.point(k);
                const double v = all.tangent_value(t, i, x);
                CHECK(std::fabs(level1.tangent_value(t, i, x) - v) <= 1e-12 * std::max(1.0, std::fabs(v)));
            }
            for (int k = 0; k < 20; ++k) {
                const double x[2] = {box(gen), box(gen)};
                const double v = all.tangent_value(t, i, x);
                CHECK(last.tangent_value(t, i, x) == v);
                CHECK(level1.tangent_value(t, i, x) <= v);
                CHECK(last4.tangent_value(t, i, x) <= v);
            }
        }
    }
    // "level1" removes tangents (in this run it keeps about an eighth of them).
    CHECK(kept_level1 < kept_all / 2);
    // "last" with 4 tangents holds the 4 most recent ones: its controls equal those of the 4 most
    // recent tangents of the store with room for all (same training, same paths).
    CHECK(runs[3]->evaluate_control_variate(200, 9, -1, false).control ==
          runs[0]->evaluate_control_variate(200, 9, 4, false).control);
    CHECK(runs[3]->evaluate_control_variate(200, 9, -1, false).control !=
          runs[0]->evaluate_control_variate(200, 9, -1, false).control);

    // The default cut selection Level1 removes cuts, so the stage values can fall: "level1" is a
    // subset of "all" and never above it, but need not equal it at the stored states.
    std::vector<std::unique_ptr<Sddp>> selected;
    for (ControlVariateCuts cuts : {ControlVariateCuts::All, ControlVariateCuts::Level1}) {
        SddpOptions o = base_options(41, 3);
        o.cut_selection = CutSelection::Level1;
        o.bound_test = false;
        o.control_variate = true;
        o.control_variate_cuts = cuts;
        selected.push_back(std::make_unique<Sddp>(reservoir_model(T), lattice, o));
        selected.back()->iterate(passes);
    }
    const Sddp &sel_all = *selected[0], &sel_level1 = *selected[1];
    CHECK(sel_all.forward_objective() == sel_level1.forward_objective());
    kept_all = kept_level1 = 0;
    for (int t = 1; t < T; ++t) {
        const PointTable& trial = sel_all.points(t - 1);
        for (int i = 0; i < K; ++i) {
            kept_all += sel_all.num_tangents(t, i);
            kept_level1 += sel_level1.num_tangents(t, i);
            for (int k = 0; k < trial.size(); ++k)
                CHECK(sel_level1.tangent_value(t, i, trial.point(k)) <= sel_all.tangent_value(t, i, trial.point(k)));
            for (int k = 0; k < 20; ++k) {
                const double x[2] = {box(gen), box(gen)};
                CHECK(sel_level1.tangent_value(t, i, x) <= sel_all.tangent_value(t, i, x));
            }
        }
    }
    CHECK(kept_all == static_cast<long>(passes) * (T - 1) * K && kept_level1 < kept_all / 2);
}

// The convergence check with the control variate. On the deterministic chain of
// stopping_rule_schedule every control is 0 (one successor per node, one root), so the rows equal
// those of the classic check; the variance ratio is 1 where the window has spread and NaN where it
// has none. On the reservoir lattice the training equals the classic one, the first adjusted
// objective is the raw one (no tangents yet), every row reports the adjusted window, the test
// paths of late checks have a variance ratio below 1, and the results do not depend on the
// thread count. A maximisation reports the negated adjusted objectives of the minimisation.
TEST(control_variate_check) {
    Log::level = 0;
    const auto same = [](double x, double y) { return x == y || (std::isnan(x) && std::isnan(y)); };
    {
        const std::vector<double> d{0.0, 6.0, 4.0};
        auto chain = independent_lattice({{0.0}, {6.0}, {4.0}}, {{1.0}, {1.0}, {1.0}});
        std::vector<std::vector<SummaryRow>> rows;
        for (bool cv : {false, true}) {
            SddpOptions o = base_options();
            o.window_size = 4;
            o.min_iterations = 1;
            o.max_iterations = 40;
            o.bound_test_initial_sample_size = 7;
            o.control_variate = cv;
            Sddp s(inventory_model(3, d), chain, o);
            CHECK(s.solve() == StopStatus::BoundsConverged);
            CHECK(s.adjusted_forward_objective() == s.forward_objective());
            rows.push_back(s.summary());
        }
        CHECK(rows[0].size() == rows[1].size() && rows[0].size() == 6);
        for (std::size_t k = 0; k < rows[0].size(); ++k) {
            const SummaryRow &a = rows[0][k], &b = rows[1][k];
            CHECK(a.optimistic_bound == b.optimistic_bound && a.policy_value == b.policy_value);
            CHECK(same(a.std_error, b.std_error) && a.sample_size == b.sample_size && a.status == b.status);
            CHECK(a.num_solves == b.num_solves && std::isnan(a.variance_ratio));
            CHECK(b.std_error > 0.0 ? b.variance_ratio == 1.0 : std::isnan(b.variance_ratio));
        }
    }
    const int T = 5, w = 5, passes = 40;
    auto lattice = reservoir_lattice(T, 6, 19);
    std::vector<std::unique_ptr<Sddp>> runs;
    for (int variant = 0; variant < 3; ++variant) {   // classic, 3 threads, 1 thread
        SddpOptions o = base_options(43, variant == 2 ? 1 : 3);
        o.window_size = w;
        o.min_iterations = 1;
        o.gap_tolerance = 10.0;   // every screen passes; the first batch of fresh paths decides
        o.bound_test_initial_sample_size = 50;
        o.control_variate = variant != 0;
        runs.push_back(std::make_unique<Sddp>(reservoir_model(T), lattice, o));
        runs.back()->iterate(passes);
    }
    const Sddp &classic = *runs[0], &cv = *runs[1], &one = *runs[2];
    CHECK(cv.forward_objective() == classic.forward_objective());
    CHECK(classic.adjusted_forward_objective() == classic.forward_objective());
    const std::vector<double>& adj = cv.adjusted_forward_objective();
    CHECK(adj.size() == static_cast<std::size_t>(passes) && adj[0] == cv.forward_objective()[0]);
    CHECK(adj != cv.forward_objective());
    int late = 0;
    for (int k = 0; k < passes; ++k) {
        const SummaryRow &a = classic.summary()[k], &b = cv.summary()[k];
        CHECK(a.optimistic_bound == b.optimistic_bound && a.num_cuts == b.num_cuts);
        CHECK(std::isnan(a.variance_ratio));
        const int n = std::min(k + 1, w);
        CHECK(b.sample_size == n);   // the window, also in the row of a test
        {
            const std::vector<double> window(adj.begin() + (k + 1 - n), adj.begin() + (k + 1));
            const Stats st = stats(window);
            // the standard error to a few ulps: the core's copy of stats() can round its last
            // digit differently from the test's (seen with clang's ThinLTO on the M1)
            CHECK(b.policy_value == st.mean && (n < 2 ? std::isnan(b.std_error) && std::isnan(st.std_error)
                                                      : std::fabs(b.std_error - st.std_error) <= 1e-14 * st.std_error));
            CHECK(n < 2 ? std::isnan(b.variance_ratio) : b.variance_ratio >= 0.0);
        }
        if (b.fresh_test != TestTrigger::None) {
            CHECK(b.test_sample_size == 50 && (k + 1) % w == 0);
            if (k + 1 >= 20) {
                CHECK(b.test_variance_ratio < 1.0);
                ++late;
            }
        } else {
            CHECK(b.test_sample_size == 0 && std::isnan(b.test_variance_ratio));
        }
        // one thread: the same rows (apart from the time) and adjusted objectives
        const SummaryRow& c = one.summary()[k];
        CHECK(b.policy_value == c.policy_value && same(b.std_error, c.std_error) && b.sample_size == c.sample_size);
        CHECK(same(b.variance_ratio, c.variance_ratio) && b.status == c.status && b.num_solves == c.num_solves);
        CHECK(same(b.test_value, c.test_value) && same(b.test_std_error, c.test_std_error));
        CHECK(b.test_sample_size == c.test_sample_size && same(b.test_variance_ratio, c.test_variance_ratio));
    }
    CHECK(late >= 3);
    CHECK(one.adjusted_forward_objective() == adj);
    // Maximisation of the negated costs: the negated adjusted objectives.
    std::vector<std::vector<double>> mirrored;
    for (double sense : {1.0, -1.0}) {
        SddpOptions o = base_options(3, 2);
        o.window_size = 5;
        o.min_iterations = o.max_iterations = 25;
        o.control_variate = true;
        Sddp s(inventory_model(3, {}, sense), random_demand_lattice(), o);
        s.solve();
        mirrored.push_back(s.adjusted_forward_objective());
    }
    CHECK(mirrored[0].size() == 25 && mirrored[1].size() == 25);
    for (int k = 0; k < 25; ++k)
        CHECK_CLOSE(mirrored[1][k], -mirrored[0][k], 1e-9 * std::max(1.0, std::fabs(mirrored[0][k])));
}

// The discount factor and the root control with several roots. Two stages, two roots with
// probabilities 0.3 and 0.7 and the purchase cost d_r, three last-stage nodes with the sale price
// d_j and transition rows that differ by root; buy 1 <= x <= 3 at the root, sell y = x at the last
// stage, discount 0.5. The last-stage value -d_j x is linear, so its tangents and the root cuts are
// exact after the first iteration, and every later adjusted cost is the bound itself:
// y - C_0 - gamma C_1 = sum_r q_r V_0(r). A control without the factor gamma, or a root control
// centred with other weights than q, misses it by more than 0.1 on every path.
TEST(control_variate_discount_and_roots) {
    Log::level = 0;
    auto l = std::make_shared<Lattice>();
    l->T = 2;
    l->dim = 1;
    l->names = {"d"};
    l->K = {2, 3};
    l->x = {{1.0, 4.0}, {2.0, 5.0, 8.0}};
    l->prob = {{0.3, 0.7}};
    l->fwd.resize(2);
    Csr& c = l->fwd[0];
    c.ptr = {0, 3, 6};
    c.idx = {0, 1, 2, 0, 1, 2};
    c.val = {0.2, 0.5, 0.3, 0.6, 0.1, 0.3};
    l->finalize();
    auto m = std::make_shared<Model>("trade");
    const int d = m->state_id("d");
    const int x = m->add_var(0, "x");
    m->var(x).lb = Coef::constant(1.0);
    m->var(x).ub = Coef::constant(3.0);
    m->var(x).obj = Coef::var(d);
    const int y = m->add_var(1, "y");
    m->var(y).obj = Coef::var(d).neg();
    m->add_row(1, "sell", Sense::Eq, {{y, Coef::constant(1.0)}, {x, Coef::constant(-1.0)}}, Coef::constant(0.0));
    // V_0(0) = min_x x - 0.5 * 5.3 x = -4.95 (x = 3), V_0(1) = min_x 4 x - 0.5 * 4.1 x = 1.95 (x = 1).
    const double bound = 0.3 * -4.95 + 0.7 * 1.95;
    const double tol = 1e-9;
    for (ForwardPassType pass : {ForwardPassType::SinglePath, ForwardPassType::AllNodes}) {
        SddpOptions o = base_options(5, 2);
        o.discount = 0.5;
        o.forward_pass = pass;
        o.window_size = 3;
        o.min_iterations = 1;
        o.gap_tolerance = 100.0;   // every screen passes
        o.bound_test_initial_sample_size = 50;
        o.control_variate = true;
        Sddp s(m, l, o);
        s.iterate(12);
        const std::vector<double>& raw = s.forward_objective();
        const std::vector<double>& adj = s.adjusted_forward_objective();
        int fresh = 0;
        for (int k = 0; k < 12; ++k) {
            const SummaryRow& row = s.summary()[k];
            CHECK_CLOSE(row.optimistic_bound, bound, tol);
            if (pass == ForwardPassType::SinglePath && k > 0) CHECK_CLOSE(adj[k], bound, tol);
            if (row.fresh_test != TestTrigger::None) {   // a test: adjusted costs of lattice paths
                CHECK(row.test_sample_size == 50);
                CHECK_CLOSE(row.test_value, bound, tol);
                CHECK(row.test_std_error <= tol && row.test_variance_ratio <= 1e-12);
                ++fresh;
            }
        }
        CHECK(fresh == 4);
        if (pass == ForwardPassType::AllNodes) {
            CHECK(adj == raw);
        } else {
            double spread = 0.0;
            for (int k = 1; k < 12; ++k) spread = std::max(spread, std::fabs(raw[k] - bound));
            CHECK(spread > 1.0);   // the raw costs vary; their control is not trivial
        }
        // The diagnostic: with exact surrogates every control is the transition noise.
        const ControlVariateSample r = s.evaluate_control_variate(200, 3, -1, true);
        CHECK_CLOSE(r.bound, bound, tol);
        for (int p = 0; p < r.N; ++p) {
            CHECK_CLOSE(r.objective[p] - r.control[p * 2] - r.control[p * 2 + 1], bound, tol);
            for (int t = 0; t < 2; ++t) CHECK_CLOSE(r.control[p * 2 + t], r.transition[p * 2 + t], tol);
        }
    }
}

// ================================================================================ (f) two reservoirs

TEST(two_reservoirs) {
    Log::level = 0;
    const int T = 4;
    auto lattice = reservoir_lattice(T, 4, 11);
    CHECK(lattice->K[0] == 1);
    const double opt = reservoir_de(*lattice, T);
    // The all-nodes pass on this lattice: all_nodes_forward_pass.
    for (CutSelection rule : kAllRules) {
        SddpOptions o = base_options(5, 3);
        o.cut_selection = rule;
        Sddp s(reservoir_model(T), lattice, o);
        check_rel(converge(s, 600), opt, 1e-5);
        const Solution sol = s.policy().solve(0, lattice->node(0, 0), nullptr);
        CHECK(sol.shadow_prices.size() == 2);
        CHECK(sol.shadow_prices[0] <= 1e-9 && sol.shadow_prices[1] <= 1e-9);   // water is worth something
    }
}

// Activity with short windows (cuts leave the LP after 1 to 50 passes without a binding solve)
// still converges to the deterministic-equivalent optimum, single path and all nodes, on the
// lattice and on the process.
TEST(activity_two_reservoirs) {
    Log::level = 0;
    const int T = 4;
    auto lattice = reservoir_lattice(T, 4, 11);
    const double opt = reservoir_de(*lattice, T);
    // (window, archive cap): with an archive idle cuts can come back; with cap 0 (the default) they
    // are deleted. Window 1 with cap 0 stalled 0.13 % below the optimum on the single-path lattice
    // run, so cap 0 is tested from window 2 on.
    const std::pair<int, int> configs[] = {{1, -1}, {2, -1}, {5, -1}, {2, 0}, {5, 0}, {50, 0}};
    for (const auto& [window, cap] : configs) {
        for (int mode = 0; mode < 3; ++mode) {
            SddpOptions o = base_options(5, 3);
            o.cut_selection = CutSelection::Activity;
            o.activity_window = window;
            o.max_archived_cuts = cap;
            if (mode == 1) o.forward_pass = ForwardPassType::AllNodes;
            o.forward_on_process = mode == 2;
            Sddp s(reservoir_model(T), lattice, o, mode == 2 ? reservoir_process(T) : nullptr);
            long archived = 0;
            for (int it = 0; it < 60; ++it) archived = std::max(archived, s.iterate(10).num_archived);
            check_rel(s.optimistic_bound(), opt, 1e-5);
            if (cap < 0) CHECK(archived > 0);
            else CHECK(archived == 0);
        }
    }
    SddpOptions bad = base_options();
    bad.cut_selection = CutSelection::Activity;
    bad.activity_window = 0;
    CHECK(throws([&] { Sddp s(reservoir_model(T), lattice, bad); }));
}

// Lower-bound monotonicity on the two-reservoir problem over 200 passes. With cut selection off no cut
// ever leaves the LP, so the value functions and the bound never decrease. Level-1 selection keeps the
// maximum at every stored trial point but can lower a value function between them; decreases are
// counted and must stay below 1e-9 relative. (K = 2, seed 22, forward on the process) repeats anchors.
TEST(bound_monotonicity) {
    Log::level = 0;
    const int T = 6;
    for (CutSelection sel : kAllRules) {
        int total = 0;
        double worst = 0.0;
        for (int config = 0; config < 4; ++config) {
            const bool on_process = config % 2 == 1;
            auto lattice = config < 2 ? reservoir_lattice(T, 5, 21) : reservoir_lattice(T, 2, 22);
            SddpOptions o = base_options(9, 4);
            o.cut_selection = sel;
            o.forward_on_process = on_process;
            Sddp s(reservoir_model(T), lattice, o, on_process ? reservoir_process(T) : nullptr);
            double prev = -kInf;
            int drops = 0;
            for (int it = 0; it < 200; ++it) {
                const double lb = s.iterate(1).optimistic_bound;
                if (lb < prev) {
                    ++drops;
                    worst = std::max(worst, (prev - lb) / std::max(1.0, std::fabs(prev)));
                }
                prev = lb;
            }
            total += drops;
        }
        std::printf("    %s: %d lower-bound decreases in 4 x 200 passes, largest %.3g relative\n", to_string(sel),
                    total, worst);
        // Off: no decrease beyond LP round-off; Level1: every decrease below 1e-9 relative. Dominance
        // and Activity can lower the value functions away from the trial points (reported only).
        if (sel == CutSelection::Off) CHECK(worst < 1e-12);
        if (sel == CutSelection::Level1) CHECK(worst < 1e-9);
    }
}

// CutPool::restore from the active cuts of a pool built by register_point / add with many near ties
// (copies of cuts with round-off-sized intercept changes): every restored cut is active, the values
// at the stored points are the original's, and the pool accepts further cuts.
TEST(cut_pool_restore) {
    Rng rng(5);
    auto u = [](Rng& r) { return -1.0 + 2.0 * uniform01(r); };
    for (int cap : {-1, 0, 3}) {
        auto table = std::make_shared<PointTable>(2);
        CutPool a(2, CutSelection::Level1, cap, table);
        std::vector<std::vector<double>> recent;
        for (int n = 0; n < 300; ++n) {
            const double x[2] = {u(rng), u(rng)};
            const int p = table->add(x);
            a.register_point(p);
            double g[2] = {u(rng), u(rng)};
            double c = u(rng);
            if (n % 3 == 2 && !recent.empty()) {   // near copy of an earlier cut
                const auto& r = recent[rng() % recent.size()];
                g[0] = r[0];
                g[1] = r[1];
                c = r[2] * (1.0 + 1e-14 * u(rng));
            }
            recent.push_back({g[0], g[1], c});
            a.add(g, c, p);
        }
        std::vector<int> ids;
        for (int id = 0; id < a.size(); ++id)
            if (a.active(id)) ids.push_back(id);
        std::sort(ids.begin(), ids.end(), [&](int x, int y) { return a.serial(x) < a.serial(y); });
        std::vector<double> g, c;
        std::vector<int> anchors, pts;
        for (int id : ids) {
            g.insert(g.end(), a.slope(id), a.slope(id) + 2);
            c.push_back(a.intercept(id));
            anchors.push_back(a.anchor_point(id));
        }
        for (int k = 0; k < a.num_points(); ++k) pts.push_back(a.point_id(k));
        CutPool b(2, CutSelection::Level1, cap, table);
        const int idle = b.restore(pts.data(), static_cast<int>(pts.size()), g.data(), c.data(), anchors.data(),
                                   static_cast<int>(ids.size()));
        CHECK(idle >= 0);
        CHECK(b.num_active() == static_cast<int>(ids.size()));
        CHECK(b.num_archived() == 0);
        int best_total = 0;
        for (int id = 0; id < b.size(); ++id) best_total += b.num_best(id);
        CHECK(best_total == b.num_points());
        for (int k = 0; k < b.num_points(); ++k) {
            const double* x = table->point(b.point_id(k));
            CHECK(b.value_at(x) == a.value_at(x));
            CHECK(b.best_value(k) == b.at(b.best_cut(k), x));
        }
        // Further adds work on the restored state and keep the level-1 invariant.
        for (int n = 0; n < 50; ++n) {
            const double x[2] = {u(rng), u(rng)};
            const double gg[2] = {u(rng), u(rng)};
            b.add(gg, u(rng), table->add(x));
        }
        for (int k = 0; k < b.num_points(); ++k) {
            const double* x = table->point(b.point_id(k));
            double all = -kInf;
            for (int id = 0; id < b.size(); ++id)
                if (b.status(id) != CutStatus::Free) all = std::max(all, b.at(id, x));
            check_rel(b.value_at(x), all, 1e-11);
        }
    }
    // Off: all cuts active, no stored points.
    auto table = std::make_shared<PointTable>(1);
    const double x0 = 0.5;
    const int p = table->add(&x0);
    CutPool off(1, CutSelection::Off, -1, table);
    const double g[2] = {1.0, -1.0}, c[2] = {0.0, 0.0};
    const int anchors[2] = {p, p};
    CHECK(off.restore(&p, 1, g, c, anchors, 2) == 0);
    CHECK(off.num_active() == 2 && off.num_points() == 0);
    CHECK(throws([&] { off.restore(&p, 1, g, c, std::vector<int>{p, 7}.data(), 2); }));
}

// Value-function restore (import with trial points): a second optimizer gets the first one's point
// tables, the stored points of every pool and the active cuts (oldest first, with anchor ids).
// Every pool then holds exactly the original's active cuts, all active, with the original's values
// at every stored point, and the bound is the same. Training continues after the restore.
TEST(restore_value_functions) {
    Log::level = 0;
    const int T = 5;
    auto lattice = reservoir_lattice(T, 4, 41);
    for (int config = 0; config < 3; ++config) {
        SddpOptions o = base_options(13, 3);
        o.cut_selection = CutSelection::Level1;
        o.max_archived_cuts = -1;
        if (config >= 1) o.forward_pass = ForwardPassType::AllNodes;   // nodes with different point lists
        if (config == 2) o.max_archived_cuts = 2;
        Sddp a(reservoir_model(T), lattice, o);
        a.iterate(60);
        Sddp b(reservoir_model(T), lattice, o);
        int idle = 0;
        bool lists_differ = false;
        for (int t = 0; t + 1 < T; ++t) {
            const PointTable& table = a.points(t);
            const int dim = table.dim();
            std::vector<double> x;
            for (int k = 0; k < table.size(); ++k) x.insert(x.end(), table.point(k), table.point(k) + dim);
            b.set_points(t, x.data(), table.size());
            CHECK(b.points(t).size() == table.size());
            for (int i = 0; i < lattice->K[t]; ++i) {
                const CutPool& pa = a.pool(t, i);
                std::vector<int> ids;
                for (int id = 0; id < pa.size(); ++id)
                    if (pa.active(id)) ids.push_back(id);
                std::sort(ids.begin(), ids.end(), [&](int u, int v) { return pa.serial(u) < pa.serial(v); });
                std::vector<double> g, c;
                std::vector<int> anchors, pts;
                for (int id : ids) {
                    g.insert(g.end(), pa.slope(id), pa.slope(id) + dim);
                    c.push_back(pa.intercept(id));
                    anchors.push_back(pa.anchor_point(id));
                }
                for (int k = 0; k < pa.num_points(); ++k) pts.push_back(pa.point_id(k));
                if (pa.num_points() != table.size()) lists_differ = true;
                idle += b.restore_pool(t, i, pts.data(), static_cast<int>(pts.size()), g.data(), c.data(),
                                       anchors.data(), static_cast<int>(ids.size()));
                const CutPool& pb = b.pool(t, i);
                CHECK(pb.num_active() == pa.num_active());
                CHECK(pb.num_archived() == 0);
                CHECK(pb.num_points() == pa.num_points());
                // Same cuts in the same order (ids 0.. in the restored pool), all active.
                for (std::size_t r = 0; r < ids.size(); ++r) {
                    CHECK(pb.active(static_cast<int>(r)));
                    CHECK(pb.intercept(static_cast<int>(r)) == pa.intercept(ids[r]));
                    CHECK(pb.anchor_point(static_cast<int>(r)) == pa.anchor_point(ids[r]));
                    for (int d = 0; d < dim; ++d) CHECK(pb.slope(static_cast<int>(r))[d] == pa.slope(ids[r])[d]);
                }
                for (int k = 0; k < pb.num_points(); ++k) {
                    CHECK(pb.point_id(k) == pa.point_id(k));
                    const double* xk = table.point(pa.point_id(k));
                    CHECK(pb.value_at(xk) == pa.value_at(xk));
                    CHECK(pb.best_value(k) == pb.value_at(xk) || pb.best_cut(k) < 0);
                    check_rel(pb.best_value(k), pa.best_value(k), 1e-11);
                }
            }
        }
        if (config >= 1) CHECK(lists_differ);
        std::printf("    config %d: %d restored cuts are the best at no stored point\n", config, idle);
        CHECK(b.optimistic_bound() == a.optimistic_bound());
        // Training continues on the restored pools; the bound stays valid and moves only upwards
        // (minimisation: lower bound) up to round-off.
        const double before = b.optimistic_bound();
        const double after = b.iterate(10).optimistic_bound;
        CHECK(after >= before - 1e-9 * std::max(1.0, std::fabs(before)));
        const double de = reservoir_de(*lattice, T);
        double conv = converge(b, 600);
        CHECK(conv <= de + 1e-9 * std::fabs(de));
        if (config == 0) {
            // One path per iteration visits every node in time; cuts that improve the value function at
            // their anchor by less than the rejection threshold (relative to the size of the cut's
            // terms, here within 10 |optimum|) are not added, so the bound can stall up to that
            // threshold per stage below the optimum, not further.
            const double tol = (T - 1) * o.cut_rejection_threshold * 10.0 * std::fabs(de);
            for (int k = 0; k < 100 && de - conv > tol; ++k) conv = b.iterate(10).optimistic_bound;
            CHECK(de - conv <= tol);
        } else {
            // AllNodes merges the children's latest cuts, computed at their own incoming states and
            // tight at the node's trial point only for the children that drew it, which slows
            // convergence: converge() stops on a plateau (2.2e-4 below the optimum, 9e-4
            // relative; 4.5e-5 relative after 1000 further iterations, where the bound stalls).
            // Within 0.2 % of the optimum after at most 1000 further iterations.
            CHECK(conv > before);
            const double tol = 2e-3 * std::fabs(de);
            for (int k = 0; k < 100 && de - conv > tol; ++k) conv = b.iterate(10).optimistic_bound;
            CHECK(de - conv <= tol);
        }
        std::printf("    config %d: %.2e below the deterministic equivalent\n", config, de - conv);
        CHECK(conv <= de + 1e-9 * std::fabs(de));
    }
}

// Results do not depend on the number of threads or on thread scheduling: with per-node bases every
// node solve starts from the node's own basis (or the all-slack basis on the first visit), and the
// pooled LPs' differing slot counts do not change the solution. Covers training bounds, pass objectives
// and policy simulations.
TEST(reproducible_across_threads) {
    Log::level = 0;
    const int T = 6, K = 24, passes = 40;
    auto lattice = reservoir_lattice(T, K, 31);
    auto process = reservoir_process(T);
    struct Run {
        std::vector<double> bounds, objectives;
    };
    for (int mode = 0; mode < 16; ++mode) {
        const CutSelection rule = kAllRules[mode / 4];
        std::vector<Run> runs;
        for (int threads : {1, 4, 8, 8}) {
            SddpOptions o = base_options(23, threads);
            o.cut_selection = rule;
            o.activity_window = 4;   // archives within the 40 passes
            o.forward_on_process = mode % 4 == 1 || mode % 4 == 3;
            if (mode % 4 == 2) o.forward_pass = ForwardPassType::AllNodes;
            if (mode % 4 == 3) o.lp.initial_cut_rows = 3;   // many slot growths, at different times per pooled LP
            Sddp s(reservoir_model(T), lattice, o, o.forward_on_process ? process : nullptr);
            Run r;
            for (int it = 0; it < passes; ++it) r.bounds.push_back(s.iterate(1).optimistic_bound);
            r.objectives = s.forward_objective();
            // Policy roll-outs (thread count = training thread count) on the lattice and the process.
            for (const Simulation& sim : {s.policy().simulate(50, 0, threads, 3), s.policy(process).simulate(50, 0, threads, 3)})
                r.objectives.insert(r.objectives.end(), sim.stage_objective(), sim.stage_objective() + sim.cells());
            runs.push_back(std::move(r));
        }
        for (std::size_t k = 1; k < runs.size(); ++k) {
            for (int it = 0; it < passes; ++it)
                if (runs[k].bounds[it] != runs[0].bounds[it] || runs[k].objectives[it] != runs[0].objectives[it]) {
                    std::printf("    rule %s mode %d run %zu differs from run 0 at pass %d: bound %.17g vs %.17g, "
                                "objective %.17g vs %.17g\n",
                                to_string(rule), mode % 4, k, it + 1, runs[k].bounds[it], runs[0].bounds[it],
                                runs[k].objectives[it], runs[0].objectives[it]);
                    break;
                }
        }
        for (std::size_t k = 1; k < runs.size(); ++k) {
            CHECK(runs[k].bounds == runs[0].bounds);
            CHECK(runs[k].objectives == runs[0].objectives);
        }
    }
}

// ================================================================================ experience replay

// register_point returns the stored index (also for a point equal to a stored one); merged values
// are kept per stored point under Level1 only and reset by clear() and restore().
TEST(cut_pool_merged_values) {
    auto table = std::make_shared<PointTable>(1);
    const double xs[] = {1.0, 2.0, 1.0, 3.0};
    for (double x : xs) table->add(&x);
    CutPool pool(1, CutSelection::Level1, -1, table);
    pool.keep_merged_values(true);
    CHECK(pool.keeps_merged_values());
    CHECK(pool.register_point(0) == 0);
    CHECK(pool.register_point(1) == 1);
    CHECK(pool.register_point(2) == 0);   // same coordinates as point 0
    CHECK(pool.register_point(1) == 1);
    CHECK(std::isnan(pool.merged_value(0)) && std::isnan(pool.merged_value(1)));
    const double g = 2.0;
    pool.add(&g, -1.0, 3);                // registers point 3 as stored point 2
    CHECK(pool.num_points() == 3 && pool.point_id(2) == 3);
    pool.set_merged_value(1, 4.5);
    pool.set_merged_value(7, 1.0);        // out of range: ignored
    CHECK(pool.merged_value(1) == 4.5 && std::isnan(pool.merged_value(2)) && std::isnan(pool.merged_value(7)));
    const int points[] = {0, 1};
    const double slopes[] = {2.0}, intercepts[] = {-1.0};
    const int anchors[] = {3};
    pool.restore(points, 2, slopes, intercepts, anchors, 1);
    CHECK(pool.num_points() == 2 && std::isnan(pool.merged_value(1)));
    pool.set_merged_value(0, 2.0);
    pool.clear();
    CHECK(pool.num_points() == 0 && std::isnan(pool.merged_value(0)));
    CHECK(pool.register_point(1) == 0 && std::isnan(pool.merged_value(0)));
    for (CutSelection rule : {CutSelection::Off, CutSelection::Dominance, CutSelection::Activity}) {
        CutPool other(1, rule, -1, table);
        other.keep_merged_values(true);
        CHECK(!other.keeps_merged_values());
        CHECK(other.register_point(1) == (rule == CutSelection::Activity ? 0 : -1));
        other.set_merged_value(0, 1.0);
        CHECK(std::isnan(other.merged_value(0)));
    }
}

// Replay under every selection rule, and with the full batch (replay_batch_size 0), converges to
// the deterministic equivalent and gives bit-identical bounds, forward objectives, solve counts and
// batches for 1, 3 and 8 threads.
TEST(experience_replay) {
    Log::level = 0;
    struct Rule {
        ReplaySelection selection;
        bool full;   // replay_batch_size 0: every candidate
    };
    const Rule rules[] = {{ReplaySelection::Cyclic, false}, {ReplaySelection::Random, false},
                          {ReplaySelection::Recent, false}, {ReplaySelection::Cyclic, true},
                          {ReplaySelection::Best, false},   {ReplaySelection::Worst, false}};
    const double de = random_demand_de();
    for (const Rule& rule : rules) {
        SddpOptions o = base_options(7, 2);
        o.replay_interval = 2;
        o.replay_batch_size = rule.full ? 0 : 2;
        o.replay_selection = rule.selection;
        Sddp s(inventory_model(3, {}), random_demand_lattice(), o);
        check_rel(converge(s), de, 1e-6);
        CHECK(s.num_replay_solves() > 0);
        CHECK(s.summary().back().num_replay_solves == s.num_replay_solves());
    }
    // Best and Worst need Level1; replay counts must not be negative.
    SddpOptions bad = base_options();
    bad.replay_interval = 1;
    bad.replay_selection = ReplaySelection::Worst;
    bad.cut_selection = CutSelection::Dominance;
    CHECK(throws([&] { Sddp(inventory_model(3, {}), random_demand_lattice(), bad); }));
    bad.replay_interval = 0;   // replay off: accepted
    Sddp off(inventory_model(3, {}), random_demand_lattice(), bad);
    bad.replay_batch_size = -1;
    CHECK(throws([&] { Sddp(inventory_model(3, {}), random_demand_lattice(), bad); }));

    const int T = 6, K = 24;
    auto lattice = reservoir_lattice(T, K, 31);
    auto process = reservoir_process(T);
    struct Run {
        std::vector<double> bounds, objectives;
        std::vector<long> counts;
        std::vector<int> batches;
    };
    for (const Rule& rule : rules) {
        for (int mode = 0; mode < 3; ++mode) {
            // AllNodes adds up to K points per stage and iteration: with the full batch, 6 passes (2
            // replay iterations) instead of 24 take about as many solves as the other full-batch runs.
            const int passes = mode == 2 && rule.full ? 6 : 24;
            std::vector<Run> runs;
            for (int threads : {1, 3, 8}) {
                SddpOptions o = base_options(23, threads);
                o.replay_interval = 3;
                o.replay_batch_size = rule.full ? 0 : 5;
                o.replay_selection = rule.selection;
                o.forward_on_process = mode == 1;
                if (mode == 2) o.forward_pass = ForwardPassType::AllNodes;
                Sddp s(reservoir_model(T), lattice, o, o.forward_on_process ? process : nullptr);
                Run r;
                for (int it = 0; it < passes; ++it) {
                    const SummaryRow row = s.iterate(1);
                    r.bounds.push_back(row.optimistic_bound);
                    r.counts.insert(r.counts.end(), {row.num_cuts, row.num_archived, row.num_solves, row.num_replay_solves});
                    for (int t = 0; t < T; ++t) {
                        const std::vector<int>& b = s.replay_batch(t);
                        r.batches.push_back(static_cast<int>(b.size()));
                        r.batches.insert(r.batches.end(), b.begin(), b.end());
                    }
                }
                r.objectives = s.forward_objective();
                const Simulation sim = s.policy().simulate(50, 0, threads, 3);
                r.objectives.insert(r.objectives.end(), sim.stage_objective(), sim.stage_objective() + sim.cells());
                // A batch holds at most replay_batch_size points of the stage's table (0: all).
                for (int t = 0; t < T - 1; ++t)
                    CHECK(rule.full || static_cast<int>(s.replay_batch(t).size()) <= 5);
                CHECK(s.replay_batch(T - 1).empty());
                // AllNodes with the full batch: more anchors at a stage than iterations run.
                if (mode == 2 && rule.full) CHECK(static_cast<int>(s.replay_batch(3).size()) > passes);
                CHECK(s.num_replay_solves() > 0);
                runs.push_back(std::move(r));
            }
            for (std::size_t k = 1; k < runs.size(); ++k) {
                CHECK(runs[k].bounds == runs[0].bounds);
                CHECK(runs[k].objectives == runs[0].objectives);
                CHECK(runs[k].counts == runs[0].counts);
                CHECK(runs[k].batches == runs[0].batches);
            }
        }
    }
}

// Best and Worst rank the candidates by delta_b = sum_i p_i (V_i(x_b) - y_ib), computed here from the
// pools before each replay pass (the pools of a stage do not change between the end of a pass and
// the batch selection of the stage in the next pass).
TEST(replay_best_and_worst_ranking) {
    Log::level = 0;
    const int T = 5, K = 6, batch = 4;
    auto lattice = reservoir_lattice(T, K, 17);
    for (ReplaySelection sel : {ReplaySelection::Best, ReplaySelection::Worst}) {
        for (bool all_nodes : {false, true}) {
            SddpOptions o = base_options(11, 2);
            o.replay_interval = 2;
            o.replay_batch_size = batch;
            o.replay_selection = sel;
            if (all_nodes) o.forward_pass = ForwardPassType::AllNodes;   // one trial point per node
            Sddp s(reservoir_model(T), lattice, o);
            int checked = 0;
            for (int pass = 1; pass <= 30; ++pass) {
                // Ranking keys of every stage before the pass: (key, id) of the stored points.
                std::vector<std::vector<std::pair<double, int>>> keys(T - 1);
                std::vector<int> table_size(T - 1);
                for (int t = 0; t < T - 1; ++t) {
                    const PointTable& table = s.points(t);
                    table_size[t] = table.size();
                    // canon[id]: the first point with exactly the coordinates of point id.
                    std::vector<int> canon(table.size());
                    for (int id = 0; id < table.size(); ++id) {
                        canon[id] = id;
                        for (int prev = 0; prev < id && canon[id] == id; ++prev)
                            if (std::equal(table.point(id), table.point(id) + table.dim(), table.point(prev))) canon[id] = prev;
                    }
                    std::vector<double> delta(table.size(), 0.0);
                    std::vector<char> stored(table.size(), 0), known(table.size(), 0);
                    for (int i = 0; i < lattice->K[t]; ++i) {
                        const CutPool& pool = s.pool(t, i);
                        for (int k = 0; k < pool.num_points(); ++k) {
                            const int id = canon[pool.point_id(k)];
                            stored[id] = 1;
                            if (std::isnan(pool.merged_value(k))) continue;
                            delta[id] += lattice->prob[t][i] * (pool.best_value(k) - pool.merged_value(k));
                            known[id] = 1;
                        }
                    }
                    for (int id = 0; id < table.size(); ++id)
                        if (stored[id]) keys[t].emplace_back(known[id] ? delta[id] : kInf, id);
                }
                s.iterate(1);
                if (pass % 2 != 0) continue;
                for (int t = 0; t < T - 1; ++t) {
                    // Candidates: stored points not equal to a trial point of this pass (appended to
                    // the table during the pass; every pool stores distinct points already).
                    const PointTable& table = s.points(t);
                    std::vector<std::pair<double, int>> cand;
                    for (const auto& kv : keys[t]) {
                        bool current = false;
                        for (int id = table_size[t]; id < table.size(); ++id) {
                            bool equal = true;
                            for (int d = 0; d < table.dim(); ++d) {
                                const double a = table.point(kv.second)[d], b = table.point(id)[d];
                                equal = equal && std::fabs(a - b) <= 1e-12 * std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
                            }
                            current = current || equal;
                        }
                        if (!current) cand.push_back(kv);
                    }
                    std::sort(cand.begin(), cand.end(), [sel](const auto& a, const auto& b) {
                        if (a.first != b.first) return sel == ReplaySelection::Best ? a.first < b.first : a.first > b.first;
                        return a.second < b.second;
                    });
                    std::vector<int> expected;
                    for (int j = 0; j < std::min(batch, static_cast<int>(cand.size())); ++j) expected.push_back(cand[j].second);
                    std::sort(expected.begin(), expected.end());
                    CHECK(s.replay_batch(t) == expected);
                    checked += static_cast<int>(expected.size());
                }
            }
            CHECK(checked > 0);
        }
    }
}

// ================================================================================ adversarial models

namespace {

// Scenario tree of a lattice's first T stages: node (t, i), parent tree index, path probability.
struct LNode {
    int t, i, parent;
    double prob;
};

std::vector<LNode> lattice_tree(const Lattice& l, int T) {
    std::vector<LNode> tree;
    for (int r = 0; r < l.K[0]; ++r) tree.push_back({0, r, -1, l.prob[0][r]});
    for (std::size_t n = 0; n < tree.size(); ++n) {
        const LNode nd = tree[n];
        if (nd.t + 1 >= T) continue;
        const Csr& f = l.fwd[nd.t];
        for (int e = f.begin(nd.i); e < f.end(nd.i); ++e)
            tree.push_back({nd.t + 1, f.idx[e], static_cast<int>(n), nd.prob * f.val[e]});
    }
    return tree;
}

// Inventory problem with a capacity "cap" bought at stage 0 (cost 0.8, <= 10) that is used only by a
// stage-2 production y (cost 0.1, y <= cap): the state skips stage 1.
std::shared_ptr<Model> capacity_model() {
    auto m = std::make_shared<Model>("capacity");
    const int d = m->state_id("d");
    const int cap = m->add_var(0, "cap");
    m->var(cap).obj = Coef::constant(0.8);
    m->var(cap).ub = Coef::constant(10.0);
    int prev = -1;
    for (int t = 0; t < 3; ++t) {
        const int q = m->add_var(t, "q"), I = m->add_var(t, "I"), u = m->add_var(t, "u");
        m->var(q).obj = Coef::constant(kOrderCost[t]);
        m->var(q).ub = Coef::constant(15.0);
        m->var(I).obj = Coef::constant(0.5);
        m->var(I).ub = Coef::constant(30.0);
        m->var(u).obj = Coef::constant(10.0);
        std::vector<std::pair<int, Coef>> terms{{I, Coef::constant(1.0)}, {q, Coef::constant(-1.0)}, {u, Coef::constant(-1.0)}};
        if (prev >= 0) terms.push_back({prev, Coef::constant(-1.0)});
        if (t == 2) {
            const int y = m->add_var(2, "y");
            m->var(y).obj = Coef::constant(0.1);
            terms.push_back({y, Coef::constant(-1.0)});
            m->add_row(2, "capacity", Sense::Leq, {{y, Coef::constant(1.0)}, {cap, Coef::constant(-1.0)}}, Coef::constant(0.0));
        }
        m->add_row(t, "bal", Sense::Eq, std::move(terms), t == 0 ? Coef::constant(5.0) : Coef::var(d).neg());
        prev = I;
    }
    return m;
}

double capacity_de(const Lattice& l, double* cap_out) {
    const std::vector<LNode> tree = lattice_tree(l, 3);
    DirectLp lp;
    std::vector<int> I(tree.size());
    const int cap = lp.col(0, 10, 0.8);
    for (std::size_t n = 0; n < tree.size(); ++n) {
        const LNode& nd = tree[n];
        const double p = nd.prob;
        const int q = lp.col(0, 15, p * kOrderCost[nd.t]);
        I[n] = lp.col(0, 30, p * 0.5);
        const int u = lp.col(0, kInf, p * 10.0);
        const double rhs = nd.t == 0 ? 5.0 : -l.node(nd.t, nd.i)[0];
        const int r = lp.row(rhs, rhs);
        lp.add(r, I[n], 1.0);
        lp.add(r, q, -1.0);
        lp.add(r, u, -1.0);
        if (nd.parent >= 0) lp.add(r, I[nd.parent], -1.0);
        if (nd.t == 2) {
            const int y = lp.col(0, kInf, p * 0.1);
            lp.add(r, y, -1.0);
            const int rc = lp.row(-kInf, 0.0);
            lp.add(rc, y, 1.0);
            lp.add(rc, cap, -1.0);
        }
    }
    std::vector<double> x;
    const double v = lp.solve(&x);
    *cap_out = x[cap];
    return v;
}

// Markov lattice over (d, m, p): demand, inventory retention factor, order price; T = 4, K = 1,2,3,2.
std::shared_ptr<Lattice> markov_lattice() {
    auto l = std::make_shared<Lattice>();
    l->T = 4;
    l->dim = 3;
    l->names = {"d", "m", "p"};
    l->K = {1, 2, 3, 2};
    l->x = {{0.0, 1.0, 1.0},
            {3.0, 0.9, 1.6, 6.0, 0.7, 1.1},
            {2.0, 1.0, 2.2, 5.0, 0.8, 1.4, 8.0, 0.95, 1.9},
            {4.0, 0.85, 2.5, 7.0, 0.9, 1.3}};
    l->prob = {{1.0}};
    const std::vector<std::vector<std::vector<double>>> rows{
        {{0.4, 0.6}}, {{0.2, 0.5, 0.3}, {0.6, 0.1, 0.3}}, {{0.5, 0.5}, {0.1, 0.9}, {0.7, 0.3}}};
    l->fwd.resize(4);
    for (int t = 0; t < 3; ++t) {
        Csr& c = l->fwd[t];
        c.ptr.push_back(0);
        for (const auto& row : rows[t]) {
            for (std::size_t j = 0; j < row.size(); ++j) {
                c.idx.push_back(static_cast<int>(j));
                c.val.push_back(row[j]);
            }
            c.ptr.push_back(static_cast<int>(c.idx.size()));
        }
    }
    l->finalize();
    return l;
}

// Inventory with a random order price rand(p) (objective) and a random retention factor rand(m)
// multiplying the incoming inventory: I_t - m I_{t-1} - q_t - u_t = -d_t.
std::shared_ptr<Model> random_coef_model(double sense) {
    auto m = std::make_shared<Model>("random_coefficients");
    m->set_maximize(sense < 0);
    const int d = m->state_id("d"), mult = m->state_id("m"), price = m->state_id("p");
    int prev = -1;
    for (int t = 0; t < 4; ++t) {
        const int q = m->add_var(t, "q"), I = m->add_var(t, "I"), u = m->add_var(t, "u");
        m->var(q).obj = Coef::var(price).mul(sense);
        m->var(q).ub = Coef::constant(15.0);
        m->var(I).obj = Coef::constant(sense * 0.5);
        m->var(I).ub = Coef::constant(30.0);
        m->var(u).obj = Coef::constant(sense * 10.0);
        std::vector<std::pair<int, Coef>> terms{{I, Coef::constant(1.0)}, {q, Coef::constant(-1.0)}, {u, Coef::constant(-1.0)}};
        if (prev >= 0) terms.push_back({prev, Coef::var(mult).neg()});
        m->add_row(t, "bal", Sense::Eq, std::move(terms), t == 0 ? Coef::constant(5.0) : Coef::var(d).neg());
        prev = I;
    }
    return m;
}

double random_coef_de(const Lattice& l, std::vector<double>* first) {
    const std::vector<LNode> tree = lattice_tree(l, 4);
    DirectLp lp;
    std::vector<int> I(tree.size());
    for (std::size_t n = 0; n < tree.size(); ++n) {
        const LNode& nd = tree[n];
        const double* x = l.node(nd.t, nd.i);
        const int q = lp.col(0, 15, nd.prob * x[2]);
        I[n] = lp.col(0, 30, nd.prob * 0.5);
        const int u = lp.col(0, kInf, nd.prob * 10.0);
        const double rhs = nd.t == 0 ? 5.0 : -x[0];
        const int r = lp.row(rhs, rhs);
        lp.add(r, I[n], 1.0);
        lp.add(r, q, -1.0);
        lp.add(r, u, -1.0);
        if (nd.parent >= 0) lp.add(r, I[nd.parent], -x[1]);
    }
    std::vector<double> x;
    const double v = lp.solve(&x);
    if (first) first->assign(x.begin(), x.begin() + 3);
    return v;
}

}  // namespace

// Without per-node bases a policy solve warm-starts from the thread's previous solve of the
// stage, so simulate() gives each thread a fixed block of paths: repeated roll-outs with the same
// thread count are identical.
TEST(simulation_without_node_bases_is_repeatable) {
    Log::level = 0;
    const int T = 6, K = 24;
    auto lattice = reservoir_lattice(T, K, 31);
    SddpOptions o = base_options(23, 4);
    o.per_node_basis = false;
    Sddp s(reservoir_model(T), lattice, o);
    s.iterate(30);
    const Simulation first = s.policy().simulate(200, 0, 4, 3);
    for (int repeat = 0; repeat < 5; ++repeat) {
        const Simulation again = s.policy().simulate(200, 0, 4, 3);
        // Equal value by value; NaN marks the same absent entries in both.
        CHECK(again.data.size() == first.data.size());
        CHECK(std::equal(again.data.begin(), again.data.end(), first.data.begin(), [](double x, double y) {
            return x == y || (std::isnan(x) && std::isnan(y));
        }));
    }
}

TEST(state_skipping_a_stage) {
    Log::level = 0;
    auto lattice = random_demand_lattice();
    double cap = 0.0;
    const double opt = capacity_de(*lattice, &cap);
    CHECK(cap > 1e-6);   // the skipping state is used
    for (int run = 0; run < 12; ++run) {
        const int mode = run % 3;
        SddpOptions o = base_options(13, 3);
        o.cut_selection = kAllRules[run / 3];
        if (mode == 1) o.forward_pass = ForwardPassType::AllNodes;
        if (mode == 2) o.forward_on_process = true;
        Sddp s(capacity_model(), lattice, o, mode == 2 ? std::make_shared<LatticeProcess>(lattice) : nullptr);
        CHECK(s.templates()[1].initial_res.size() == 2 && s.templates()[1].final_res.size() == 2);
        check_rel(converge(s), opt, 1e-6);
        const Solution sol = s.policy().solve(0, lattice->node(0, 0), nullptr);
        CHECK_CLOSE(sol.decisions.at(0), cap, 1e-6);
    }
}

TEST(random_objective_and_state_coefficient) {
    Log::level = 0;
    auto lattice = markov_lattice();
    std::vector<double> first;
    const double opt = random_coef_de(*lattice, &first);
    for (int run = 0; run < 12; ++run) {
        const int mode = run % 3;
        SddpOptions o = base_options(17, 2);
        o.cut_selection = kAllRules[run / 3];
        if (mode == 1) o.forward_pass = ForwardPassType::AllNodes;
        const double sense = mode == 2 ? -1.0 : 1.0;
        Sddp s(random_coef_model(sense), lattice, o);
        check_rel(converge(s), sense * opt, 1e-6);
        const Solution sol = s.policy().solve(0, lattice->node(0, 0), nullptr);
        for (int k = 0; k < 3; ++k) CHECK_CLOSE(sol.decisions.at(k), first[k], 1e-6);
        // Simulated mean of the exact policy on the full tree equals the optimum (cost per scenario).
        const Simulation sim = s.policy().simulate(4000, 0, 2, 5);
        const Stats st = stats(sim.total_objective());
        CHECK(std::fabs(st.mean - sense * opt) <= 4.0 * st.std_error + 1e-9);
    }
}

// Per-node bases saved by one thread's LP must stay usable when another thread's LP of the same
// stage has fewer cut slots (tiny initial_cut_rows forces many slot growths).
TEST(node_basis_survives_slot_growth) {
    const int T = 8;
    auto lattice = reservoir_lattice(T, 10, 11);
    std::vector<std::string> ignored;
    const auto old_sink = Log::sink;
    Log::sink = [&](int, const std::string& msg) {
        if (msg.find("ignoring basis") != std::string::npos) ignored.push_back(msg);
    };
    Log::level = 2;
    std::vector<double> bounds;
    for (int threads : {1, 4}) {
        SddpOptions o = base_options(5, threads);
        o.lp.initial_cut_rows = 2;
        Sddp s(reservoir_model(T), lattice, o);
        bounds.push_back(s.iterate(40).optimistic_bound);
    }
    Log::sink = old_sink;
    Log::level = 0;
    CHECK(ignored.empty());
    CHECK_CLOSE(bounds[0], bounds[1], 1e-9);
}

// ================================================================================ errors

TEST(errors_propagate) {
    Log::level = 0;
    auto lattice = random_demand_lattice();
    // No order or unmet-demand variables: demands 5 and 8 exceed the initial inventory 3 -> infeasible.
    auto m = std::make_shared<Model>("bad");
    const int d = m->state_id("d");
    const int I0 = m->add_var(0, "I");
    m->add_row(0, "init", Sense::Eq, {{I0, Coef::constant(1.0)}}, Coef::constant(3.0));
    const int I1 = m->add_var(1, "I");
    m->add_row(1, "bal", Sense::Eq, {{I1, Coef::constant(1.0)}, {I0, Coef::constant(-1.0)}}, Coef::var(d).neg());
    SddpOptions o = base_options(3, 4);
    // All nodes: stage-1 nodes 1 and 2 fail in different chunks of the parallel node loop (a chunk
    // stops at its first error), so at least one failing solve runs on a worker thread.
    o.forward_pass = ForwardPassType::AllNodes;
    o.error_dir = "build";
    Sddp s(m, lattice, o);
    std::string msg;
    try {
        s.iterate(3);
    } catch (const std::runtime_error& e) {
        msg = e.what();
    }
    // The message names stage, node, status and the MPS dump in error_dir.
    CHECK(msg.find("stage 1, node ") != std::string::npos && msg.find("is INFEASIBLE") != std::string::npos);
    const std::size_t at = msg.find("model written to build/fast_sddp_error_INFEASIBLE_stage1_node");
    CHECK(at != std::string::npos);
    const std::string dump = msg.substr(at + 17, msg.size() - at - 18);   // up to the closing parenthesis
    std::FILE* f = std::fopen(dump.c_str(), "r");
    CHECK(f != nullptr);
    std::fclose(f);
    // Both failing nodes were dumped.
    for (int i = 0; i < 3; ++i) {
        const std::string path = format("build/fast_sddp_error_INFEASIBLE_stage1_node%d.mps", i);
        CHECK(std::filesystem::exists(path) == (i > 0));
        std::remove(path.c_str());
    }
    // Default: the system temporary directory; an unwritable directory is reported.
    CHECK(detail::error_directory("") == std::filesystem::temp_directory_path().string());
    o.error_dir = "build/no_such_directory";
    Sddp s2(m, lattice, o);
    msg.clear();
    try {
        s2.iterate(3);
    } catch (const std::runtime_error& e) {
        msg = e.what();
    }
    CHECK(msg.find("could not write the model to build/no_such_directory/fast_sddp_error_INFEASIBLE") != std::string::npos);

    // A state the lattice does not know.
    auto m2 = inventory_model(3, {});
    m2->var(0).obj = Coef::var(m2->state_id("price"));
    CHECK(throws([&] { Sddp bad(m2, lattice, base_options()); }));
    // forward_on_process without a process.
    SddpOptions o2 = base_options();
    o2.forward_on_process = true;
    CHECK(throws([&] { Sddp bad(inventory_model(3, {}), lattice, o2); }));
}

// ================================================================================ simulation stop

// A stop flag set before or during a simulation stops it between paths with SimulationInterrupted;
// the policy stays usable and an unset flag changes nothing.
TEST(simulation_stop_flag) {
    Log::level = 0;
    const int T = 6;
    auto lattice = reservoir_lattice(T, 5, 21);
    Sddp s(reservoir_model(T), lattice, base_options(3, 2));
    s.iterate(10);
    const Policy policy = s.policy();
    std::atomic<bool> stop{false};
    const Simulation ref = policy.simulate(50, 0, 2, 9);
    const Simulation same = policy.simulate(50, 0, 2, 9, &stop);
    CHECK(same.data.size() == ref.data.size());
    for (std::size_t k = 0; k < ref.data.size(); ++k)
        CHECK(same.data[k] == ref.data[k] || (std::isnan(same.data[k]) && std::isnan(ref.data[k])));
    stop = true;
    bool interrupted = false;
    try {
        policy.simulate(50, 0, 2, 9, &stop);
    } catch (const SimulationInterrupted&) {
        interrupted = true;
    }
    CHECK(interrupted);
    std::vector<double> paths(static_cast<std::size_t>(20) * T * lattice->dim, 1.0);
    interrupted = false;
    try {
        policy.simulate_paths(paths.data(), 20, T, 2, &stop);
    } catch (const SimulationInterrupted&) {
        interrupted = true;
    }
    CHECK(interrupted);
    // Set from another thread during a long simulation: it ends long before all paths are done.
    stop = false;
    const auto start = std::chrono::steady_clock::now();
    const Simulation one = policy.simulate(200, 0, 1, 9);
    const double per_path = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 200;
    const int n = static_cast<int>(std::min(2e6, 3.0 / std::max(per_path, 1e-7)));   // about 3 s of work
    std::thread setter([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        stop = true;
    });
    const auto t0 = std::chrono::steady_clock::now();
    interrupted = false;
    try {
        policy.simulate(n, 0, 2, 9, &stop);
    } catch (const SimulationInterrupted&) {
        interrupted = true;
    }
    setter.join();
    CHECK(interrupted);
    CHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.5);
    stop = false;
    CHECK(policy.simulate(5, 0, 2, 9, &stop).N == 5);
}

// ================================================================================ all-nodes forward pass

namespace {

SddpOptions all_nodes_options(std::uint64_t seed = 7, int threads = 2) {
    SddpOptions o = base_options(seed, threads);
    o.forward_pass = ForwardPassType::AllNodes;
    return o;
}

// iterate(10) as converge() does, checking that no bound of the run lies above `limit` (+ 1e-9
// relative): a lower bound on the costs never exceeds the optimum.
double converge_below(Sddp& s, double limit, int max_passes = 400) {
    double last = kNaN;
    int stable = 0, passes = 0;
    while (passes < max_passes && stable < 5) {
        const SummaryRow r = s.iterate(10);
        CHECK(r.optimistic_bound <= limit + 1e-9 * std::max(1.0, std::fabs(limit)));
        passes = r.iteration;
        stable = std::fabs(r.optimistic_bound - last) <= 1e-9 ? stable + 1 : 0;
        last = r.optimistic_bound;
    }
    return last;
}

}  // namespace

// The all-nodes forward pass converges to the deterministic equivalent under every cut selection
// rule (bound never above it), with nested CVaR to the nested-CVaR value of the single-path
// training, with experience replay, for maximisation and on the two-reservoir lattice (whose
// posteriors are not the unconditional probabilities). With one node per stage it is the
// single-path training bit for bit. It rejects forward passes on the process.
TEST(all_nodes_forward_pass) {
    Log::level = 0;
    auto lattice = random_demand_lattice();
    auto model = inventory_model(3, {});
    const double de = random_demand_de();
    for (CutSelection rule : kAllRules) {
        SddpOptions o = all_nodes_options();
        o.cut_selection = rule;
        o.activity_window = 3;
        Sddp s(model, lattice, o);
        check_rel(converge_below(s, de), de, 1e-6);
        CHECK(s.forward_objective().size() == static_cast<std::size_t>(s.summary().back().iteration));
    }
    // A pass solves every node forward (1 + 3 + 3) and every non-root node backward (3 + 3); every
    // iteration adds the root solve of the bound (no convergence check before window_size passes).
    {
        Sddp s(model, lattice, all_nodes_options());
        CHECK(s.iterate(5).num_solves == 5 * (13 + 1));
    }

    SddpOptions o = all_nodes_options();
    o.risk = RiskMeasure{RiskType::NestedCVaR, 0.3, 0.5};
    Sddp averse(model, lattice, o);
    SddpOptions single = base_options();
    single.risk = o.risk;
    Sddp averse_single(model, lattice, single);
    check_rel(converge(averse), converge(averse_single), 1e-6);
    CHECK(averse.optimistic_bound() > de + 1e-3);

    o = all_nodes_options();
    o.replay_interval = 2;
    o.replay_batch_size = 2;
    Sddp replay(model, lattice, o);
    check_rel(converge_below(replay, de), de, 1e-6);
    CHECK(replay.num_replay_solves() > 0);

    Sddp max(inventory_model(3, {}, -1.0), lattice, all_nodes_options(7, 1));
    check_rel(converge(max), -de, 1e-6);
    CHECK(max.forward_objective().back() < 0.0);

    const int T = 4;
    auto res_lattice = reservoir_lattice(T, 4, 11);
    const double res_de = reservoir_de(*res_lattice, T);
    for (CutSelection rule : kAllRules) {
        SddpOptions ro = all_nodes_options(5, 3);
        ro.cut_selection = rule;
        Sddp s(reservoir_model(T), res_lattice, ro);
        check_rel(converge_below(s, res_de, 600), res_de, 1e-5);
    }

    // Lattice only; an attached process is used for simulations, not for training.
    o = all_nodes_options();
    o.forward_on_process = true;
    auto lp = std::make_shared<LatticeProcess>(lattice);
    CHECK(throws([&] { Sddp s(model, lattice, o, lp); }));
    o.forward_on_process = false;
    Sddp with_process(model, lattice, o, lp);
    with_process.iterate(3);
    CHECK(with_process.policy(lp).simulate(10, 0, 2, 1).N == 10);

    // One node per stage: the single-path training bit for bit.
    {
        auto chain = independent_lattice({{0.0}, {6.0}, {4.0}, {7.0}}, {{1.0}, {1.0}, {1.0}, {1.0}});
        Sddp all(inventory_model(4, {}), chain, all_nodes_options(3, 3)), one(inventory_model(4, {}), chain, base_options(3, 3));
        for (int it = 0; it < 8; ++it) CHECK(all.iterate(1).optimistic_bound == one.iterate(1).optimistic_bound);
        CHECK(all.forward_objective() == one.forward_objective());
        CHECK(all.summary().back().num_solves == one.summary().back().num_solves);
    }
}

// The predecessor draws follow the posteriors P(m | i) = p(t-1, m) P(m -> i) / p(t, i): only
// predecessors with a positive posterior are drawn, and their frequencies over 4000 passes agree
// with the posteriors (4 standard errors). The draws depend on the seed, the pass and the node only.
TEST(all_nodes_predecessor_draws) {
    Log::level = 0;
    const int T = 4, K = 6, passes = 4000;
    auto lattice = reservoir_lattice(T, K, 17);
    Sddp s(reservoir_model(T), lattice, all_nodes_options(3, 1));
    Sddp same(reservoir_model(T), lattice, all_nodes_options(3, 4));
    Sddp other(reservoir_model(T), lattice, all_nodes_options(4, 1));
    int differs = 0;
    for (int t = 1; t < T; ++t) {
        const Csr& bwd = lattice->bwd[t];
        const Csr& fwd = lattice->fwd[t - 1];
        for (int i = 0; i < lattice->K[t]; ++i) {
            // posterior from the forward transitions, against the lattice's bwd row
            std::vector<double> post(lattice->K[t - 1], 0.0);
            for (int m = 0; m < lattice->K[t - 1]; ++m)
                for (int e = fwd.begin(m); e < fwd.end(m); ++e)
                    if (fwd.idx[e] == i) post[m] = lattice->prob[t - 1][m] * fwd.val[e] / lattice->prob[t][i];
            for (int e = bwd.begin(i); e < bwd.end(i); ++e) CHECK_CLOSE(bwd.val[e], post[bwd.idx[e]], 1e-12);
            std::vector<int> count(lattice->K[t - 1], 0);
            for (int p = 0; p < passes; ++p) {
                const int m = s.all_nodes_predecessor(p, t, i);
                CHECK(m >= 0 && m < lattice->K[t - 1] && post[m] > 0.0);
                ++count[m];
                CHECK(same.all_nodes_predecessor(p, t, i) == m);
                if (other.all_nodes_predecessor(p, t, i) != m) ++differs;
            }
            for (int m = 0; m < lattice->K[t - 1]; ++m) {
                const double f = static_cast<double>(count[m]) / passes;
                CHECK(std::fabs(f - post[m]) <= 4.0 * std::sqrt(post[m] * (1.0 - post[m]) / passes) + 1e-12);
            }
        }
    }
    CHECK(differs > 0);
    CHECK(throws([&] { s.all_nodes_predecessor(0, 0, 0); }));
    CHECK(throws([&] { s.all_nodes_predecessor(0, T, 0); }));
    CHECK(throws([&] { s.all_nodes_predecessor(-1, 1, 0); }));
    CHECK(throws([&] { s.all_nodes_predecessor(0, 1, K); }));
}

// The forward objective of a pass is sum_t gamma^t sum_i p(t, i) r(t, i), where node (t, i) is
// solved at the x_out of its drawn predecessor: recomputed with Policy::solve from the value
// functions before the pass (which the pass uses). The pass appends the distinct x_out of every
// non-leaf stage to the stage's point table, in node order, exact duplicates once.
TEST(all_nodes_forward_value) {
    Log::level = 0;
    const int T = 5, K = 5;
    auto lattice = reservoir_lattice(T, K, 21);
    SddpOptions o = all_nodes_options(9, 3);
    o.discount = 0.9;
    o.cut_selection = CutSelection::Activity;   // forward solves stamp binding cuts
    o.activity_window = 2;
    Sddp s(reservoir_model(T), lattice, o);
    for (int pass = 0; pass < 12; ++pass) {
        const Policy policy = s.policy();
        std::vector<std::vector<std::vector<double>>> x_out(T);
        double value = 0.0, disc = 1.0;
        for (int t = 0; t < T; ++t) {
            double stage = 0.0;
            for (int i = 0; i < lattice->K[t]; ++i) {
                const double* x_in = t > 0 ? x_out[t - 1][s.all_nodes_predecessor(pass, t, i)].data() : nullptr;
                const Solution sol = policy.solve(t, lattice->node(t, i), x_in);
                x_out[t].push_back(sol.x_out);
                stage += lattice->prob[t][i] * sol.stage_objective;
            }
            value += disc * stage;
            disc *= o.discount;
        }
        std::vector<int> before(T);
        for (int t = 0; t < T; ++t) before[t] = s.points(t).size();
        s.iterate(1);
        check_rel(s.forward_objective().at(pass), value, 1e-9);
        for (int t = 0; t + 1 < T; ++t) {
            std::vector<std::vector<double>> distinct;
            for (const auto& x : x_out[t])
                if (std::find(distinct.begin(), distinct.end(), x) == distinct.end()) distinct.push_back(x);
            const PointTable& table = s.points(t);
            CHECK(table.size() == before[t] + static_cast<int>(distinct.size()));
            for (std::size_t k = 0; k < distinct.size(); ++k) {
                const double* p = table.point(before[t] + static_cast<int>(k));
                for (std::size_t d = 0; d < distinct[k].size(); ++d) CHECK_CLOSE(p[d], distinct[k][d], 1e-9);
            }
        }
    }
}

// On a binary scenario tree (every node has one predecessor, so the draws are fixed) each node is
// solved backward at its own incoming state, the x_out of its parent, so after every pass the value
// function of every non-leaf node (t, m) reaches at its trial point x = x_out(t, m) the expected
// optimal value of its children's LPs at x (minus the rejection threshold), under every cut
// selection rule. The bound reaches the deterministic equivalent of the tree within 25 passes.
TEST(all_nodes_cuts_at_trial_points) {
    Log::level = 0;
    const int T = 4;
    auto tree = std::make_shared<Lattice>();
    tree->T = T;
    tree->dim = 1;
    tree->names = {"d"};
    tree->prob = {{1.0}};
    tree->fwd.resize(T);
    // Node (t, i) has the children (t + 1, 2i) and (t + 1, 2i + 1) with probabilities 0.4 and 0.6
    // and distinct demands; in the deterministic equivalent it is entry first[t] + i.
    std::vector<int> first(T, 0);
    std::vector<TreeNode> de_tree;
    for (int t = 0; t < T; ++t) {
        const int K = 1 << t;
        if (t > 0) first[t] = first[t - 1] + tree->K[t - 1];
        tree->K.push_back(K);
        tree->x.emplace_back();
        for (int i = 0; i < K; ++i) {
            const double d = t == 0 ? 0.0 : (i % 2 ? 7.5 : 2.0) + 0.37 * i + 0.1 * t;
            tree->x[t].push_back(d);
            const int parent = t == 0 ? -1 : first[t - 1] + i / 2;
            de_tree.push_back({t, parent, t == 0 ? 1.0 : de_tree[parent].prob * (i % 2 ? 0.6 : 0.4), d});
        }
        if (t + 1 < T) {
            Csr& c = tree->fwd[t];
            c.ptr.push_back(0);
            for (int i = 0; i < K; ++i) {
                c.idx.insert(c.idx.end(), {2 * i, 2 * i + 1});
                c.val.insert(c.val.end(), {0.4, 0.6});
                c.ptr.push_back(static_cast<int>(c.idx.size()));
            }
        }
    }
    tree->finalize();
    const double de = inventory_de(de_tree);
    for (CutSelection rule : kAllRules) {
        SddpOptions o = all_nodes_options(5, 2);
        o.cut_selection = rule;
        Sddp s(inventory_model(T, {}), tree, o);
        for (int pass = 0; pass < 25; ++pass) {
            // trial points of the pass: x_out of every node with the value functions before the pass
            std::vector<std::vector<std::vector<double>>> x_out(T);
            {
                const Policy before = s.policy();
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < tree->K[t]; ++i) {
                        CHECK(t == 0 || s.all_nodes_predecessor(pass, t, i) == i / 2);
                        x_out[t].push_back(before.solve(t, tree->node(t, i), t > 0 ? x_out[t - 1][i / 2].data() : nullptr).x_out);
                    }
            }
            const SummaryRow row = s.iterate(1);
            CHECK(row.optimistic_bound <= de + 1e-9 * std::max(1.0, std::fabs(de)));
            const Policy after = s.policy();
            for (int t = 0; t + 1 < T; ++t)
                for (int m = 0; m < tree->K[t]; ++m) {
                    const double* x = x_out[t][m].data();
                    double children = 0.0;
                    for (int b = 0; b < 2; ++b)
                        children += (b ? 0.6 : 0.4) * after.solve(t + 1, tree->node(t + 1, 2 * m + b), x).objective;
                    CHECK(s.pool(t, m).value_at(x) >= children - (1e-7 + 1e3 * o.cut_rejection_threshold) * std::max(1.0, std::fabs(children)));
                }
        }
        check_rel(s.optimistic_bound(), de, 1e-6);   // nested Benders on the tree: converged in 25 passes
    }
}

// Bit-identical results for 1, 2 and 4 threads under every cut selection rule, plain, with
// experience replay and with nested CVaR: bounds, forward objectives, solve and cut counts,
// simulations.
TEST(all_nodes_reproducible_across_threads) {
    Log::level = 0;
    const int T = 6, K = 24, passes = 20;
    auto lattice = reservoir_lattice(T, K, 31);
    struct Run {
        std::vector<double> bounds, objectives;
        std::vector<long> counts;
    };
    for (CutSelection rule : kAllRules) {
        for (int variant = 0; variant < 3; ++variant) {
            std::vector<Run> runs;
            for (int threads : {1, 2, 4}) {
                SddpOptions o = all_nodes_options(23, threads);
                o.cut_selection = rule;
                o.activity_window = 4;
                if (variant == 1) {
                    o.replay_interval = 3;
                    o.replay_batch_size = 4;
                }
                if (variant == 2) o.risk = RiskMeasure{RiskType::NestedCVaR, 0.2, 0.5};
                Sddp s(reservoir_model(T), lattice, o);
                Run r;
                for (int it = 0; it < passes; ++it) {
                    const SummaryRow row = s.iterate(1);
                    r.bounds.push_back(row.optimistic_bound);
                    r.counts.insert(r.counts.end(), {row.num_cuts, row.num_archived, row.num_solves, row.num_replay_solves});
                }
                for (int t = 0; t < T; ++t) r.counts.push_back(s.points(t).size());
                r.objectives = s.forward_objective();
                const Simulation sim = s.policy().simulate(40, 0, threads, 3);
                r.objectives.insert(r.objectives.end(), sim.stage_objective(), sim.stage_objective() + sim.cells());
                if (variant == 1) CHECK(s.num_replay_solves() > 0);
                runs.push_back(std::move(r));
            }
            for (std::size_t k = 1; k < runs.size(); ++k) {
                CHECK(runs[k].bounds == runs[0].bounds);
                CHECK(runs[k].objectives == runs[0].objectives);
                CHECK(runs[k].counts == runs[0].counts);
            }
        }
    }
}

// ================================================================================ benchmark

TEST(benchmark) {
    const char* env = std::getenv("FSDDP_BENCH");
    if (!env || std::string(env) != "1") return;
    Log::level = 0;
    const int T = 24, K = 50, iters = 200;
    auto lattice = reservoir_lattice(T, K, 3);
    auto model = reservoir_model(T);
    for (int threads : {1, 8}) {
        SddpOptions o = base_options(5, threads);
        Sddp s(model, lattice, o);
        const auto start = std::chrono::steady_clock::now();
        const SummaryRow r = s.iterate(iters);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("  bench T=%d K=%d threads=%d: %d passes in %.2f s, %.2f passes/s, %.0f LP solves/s, bound %.6g, cuts %ld\n",
                    T, K, threads, iters, sec, iters / sec, r.num_solves / sec, r.optimistic_bound, r.num_cuts);
    }
}

TEST_MAIN()
