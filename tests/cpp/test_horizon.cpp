// Tests for the horizon LPs and the HorizonSolver: horizon LPs against LPs built and solved
// directly with ClpSimplex, independence of the LP's history and of the thread count, the stop
// flag and the error report of an infeasible path.
#include <atomic>
#include <cmath>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

#include "ClpSimplex.hpp"
#include "CoinFinite.hpp"
#include "CoinPackedMatrix.hpp"
#include "fsddp/horizon.hpp"
#include "testing.hpp"

using namespace fsddp;

namespace {

bool throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// Column-wise LP collected as triplets and solved with a fresh ClpSimplex (minimization).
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
        rlb.push_back(lb);
        rub.push_back(ub);
        return static_cast<int>(rlb.size()) - 1;
    }
    void add(int r, int c, double v) {
        ri.push_back(r);
        ci.push_back(c);
        el.push_back(v);
    }
    double solve() const {
        CoinPackedMatrix m(true, ri.data(), ci.data(), el.data(), static_cast<CoinBigIndex>(el.size()));
        m.setDimensions(static_cast<int>(rlb.size()), static_cast<int>(clb.size()));
        ClpSimplex lp;
        lp.setLogLevel(0);
        lp.loadProblem(m, clb.data(), cub.data(), obj.data(), rlb.data(), rub.data());
        lp.primal();
        if (lp.status() != 0) throw std::runtime_error("direct LP not optimal");
        return lp.objectiveValue();
    }
};

// Inventory problem of test_sddp.cpp: order q_t (cost c_t, <= 15), inventory I_t (holding 0.5,
// <= 30), unmet demand u_t (cost 10); I_t - I_{t-1} - q_t - u_t = -d_t with I_{-1} = 5; d_t is the
// state "d" (the random right-hand side) and the order cost is scaled by the state "p".
const std::vector<double> kOrderCost{1.0, 1.8, 2.6, 3.4};

std::shared_ptr<Model> inventory_model(int T) {
    auto m = std::make_shared<Model>("inventory");
    const int d = m->state_id("d");
    const int p = m->state_id("p");
    int prev = -1;
    for (int t = 0; t < T; ++t) {
        const int q = m->add_var(t, "q", 0.0);
        const int I = m->add_var(t, "I", 0.0);
        const int u = m->add_var(t, "u", 0.0);
        m->var(q).obj = Coef::var(p).mul(kOrderCost[t]);
        m->var(q).ub = Coef::constant(15.0);
        m->var(I).obj = Coef::constant(0.5);
        m->var(I).ub = Coef::constant(30.0);
        m->var(u).obj = Coef::constant(10.0);
        std::vector<std::pair<int, Coef>> terms{{I, Coef::constant(1.0)}, {q, Coef::constant(-1.0)}, {u, Coef::constant(-1.0)}};
        if (prev >= 0) terms.push_back({prev, Coef::constant(-1.0)});
        m->add_row(t, "bal", Sense::Eq, std::move(terms), t == 0 ? Coef::constant(5.0) : Coef::var(d).neg());
        prev = I;
    }
    return m;
}

// The inventory LP of stages t0 .. T-1 along a path (d_t, p_t), discounted, with incoming
// inventory x_in at t0 > 0.
double inventory_direct(const std::vector<double>& d, const std::vector<double>& p, int t0, double x_in,
                        double gamma) {
    DirectLp lp;
    int prev = -1;
    double w = 1.0;
    for (int t = t0; t < static_cast<int>(d.size()); ++t, w *= gamma) {
        const int q = lp.col(0, 15, w * kOrderCost[t] * p[t]);
        const int I = lp.col(0, 30, w * 0.5);
        const int u = lp.col(0, kInf, w * 10.0);
        double rhs = t == 0 ? 5.0 : -d[t];
        if (prev < 0 && t > 0) rhs += x_in;
        const int r = lp.row(rhs, rhs);
        lp.add(r, I, 1.0);
        lp.add(r, q, -1.0);
        lp.add(r, u, -1.0);
        if (prev >= 0) lp.add(r, prev, -1.0);
        prev = I;
    }
    return lp.solve();
}

// Image of stage t at (d, p).
std::vector<double> image(const StageTemplate& tm, const Model& model, double d, double p) {
    struct View : StateView {
        double v[2];
        double value(int id) const override { return v[id]; }
        double expected(int, int) const override { throw std::runtime_error("no expectations"); }
    } view;
    view.v[model.find_state_id("d")] = d;
    view.v[model.find_state_id("p")] = p;
    std::vector<double> img(tm.image_size());
    tm.evaluate(view, img.data());
    return img;
}

// A model whose random data enter the matrix: per stage x (cost 1 + 0.1 t, <= 10), y (cost b,
// <= 8) and u (cost 20) with
//   x_t + max(a - 3, 0) y_t + u_t + max(b - 2, 0) x_{t-1} >= 4 + a   and   x_t + y_t <= 9 + b,
// so that matrix elements become zero on some paths and non-zero on others.
std::shared_ptr<Model> random_matrix_model(int T) {
    auto m = std::make_shared<Model>("random_matrix");
    const int a = m->state_id("a");
    const int b = m->state_id("b");
    int prev = -1;
    for (int t = 0; t < T; ++t) {
        const int x = m->add_var(t, "x", 0.0);
        const int y = m->add_var(t, "y", 0.0);
        const int u = m->add_var(t, "u", 0.0);
        m->var(x).obj = Coef::constant(1.0 + 0.1 * t);
        m->var(x).ub = Coef::constant(10.0);
        m->var(y).obj = Coef::var(b);
        m->var(y).ub = Coef::constant(8.0);
        m->var(u).obj = Coef::constant(20.0);
        std::vector<std::pair<int, Coef>> need{{x, Coef::constant(1.0)},
                                               {y, Coef::var(a).add(-3.0).max(Coef::constant(0.0))},
                                               {u, Coef::constant(1.0)}};
        if (prev >= 0) need.push_back({prev, Coef::var(b).add(-2.0).max(Coef::constant(0.0))});
        m->add_row(t, "need", Sense::Geq, std::move(need), Coef::var(a).add(4.0));
        m->add_row(t, "cap", Sense::Leq, {{x, Coef::constant(1.0)}, {y, Coef::constant(1.0)}}, Coef::var(b).add(9.0));
        prev = x;
    }
    return m;
}

// Image of stage t at the state values v (indexed by state id).
std::vector<double> image_at(const StageTemplate& tm, const std::vector<double>& v) {
    struct View : StateView {
        const std::vector<double>* v = nullptr;
        double value(int id) const override { return (*v)[id]; }
        double expected(int, int) const override { throw std::runtime_error("no expectations"); }
    } view;
    view.v = &v;
    std::vector<double> img(tm.image_size());
    tm.evaluate(view, img.data());
    return img;
}

// Two-dimensional lattice (d, p) with stagewise independent transitions: 1, 3, 2, 3 nodes.
std::shared_ptr<Lattice> lattice() {
    auto l = std::make_shared<Lattice>();
    l->T = 4;
    l->dim = 2;
    l->names = {"d", "p"};
    l->x = {{0.0, 1.0}, {2.0, 1.1, 5.0, 0.9, 8.0, 1.3}, {3.0, 1.0, 7.0, 1.2}, {1.0, 0.8, 4.0, 1.0, 9.0, 1.4}};
    l->K = {1, 3, 2, 3};
    l->prob = {{1.0}};
    const std::vector<std::vector<double>> p{{1.0}, {0.3, 0.4, 0.3}, {0.5, 0.5}, {0.2, 0.5, 0.3}};
    l->fwd.resize(4);
    for (int t = 0; t < 3; ++t) {
        Csr& c = l->fwd[t];
        c.ptr.push_back(0);
        for (int i = 0; i < l->K[t]; ++i) {
            for (int j = 0; j < l->K[t + 1]; ++j) {
                c.idx.push_back(j);
                c.val.push_back(p[t + 1][j]);
            }
            c.ptr.push_back(static_cast<int>(c.idx.size()));
        }
    }
    l->finalize();
    return l;
}

bool same(const Simulation& a, const Simulation& b) {
    if (a.data.size() != b.data.size()) return false;
    for (std::size_t k = 0; k < a.data.size(); ++k)
        if (!(a.data[k] == b.data[k] || (std::isnan(a.data[k]) && std::isnan(b.data[k])))) return false;
    return true;
}

}  // namespace

// The horizon LP equals the directly built LP for every first stage, with discounting and random
// right-hand sides and objective coefficients.
TEST(horizon_lp_matches_direct_lp) {
    Log::level = 0;
    const std::vector<double> d{0.0, 6.0, 4.0, 7.0}, p{1.0, 1.2, 0.8, 1.5};
    for (double gamma : {1.0, 0.7}) {
        auto model = inventory_model(4);
        const std::vector<StageTemplate> tm = compile_model(*model, gamma);
        for (int t0 = 0; t0 < 4; ++t0) {
            HorizonLp lp(tm, t0, StageLpOptions{});
            CHECK(lp.first_stage() == t0 && lp.num_stages() == 4 - t0);
            for (int s = t0; s < 4; ++s) lp.apply_image(s, image(tm[s], *model, d[s], p[s]).data());
            const double x_in = 3.0;
            if (t0 > 0) lp.set_initial_state(&x_in);
            lp.reset_basis();
            CHECK(lp.solve() == LpStatus::Optimal);
            CHECK_CLOSE(lp.objective(), inventory_direct(d, p, t0, x_in, gamma), 1e-8);
            // the undiscounted stage costs add up to the objective with the weights gamma^(s - t0)
            double sum = 0.0, w = 1.0;
            for (int s = t0; s < 4; ++s, w *= gamma) sum += w * lp.stage_objective(s);
            CHECK_CLOSE(sum, lp.objective(), 1e-8);
            // the linking dual of stage t0 is the derivative of the optimum in x_in (finite difference)
            if (t0 > 0) {
                double y;
                lp.linking_duals(t0, &y);
                const double h = 1e-4;
                const double diff = (inventory_direct(d, p, t0, x_in + h, gamma) - inventory_direct(d, p, t0, x_in - h, gamma)) / (2 * h);
                CHECK_CLOSE(y, diff, 1e-6);
            }
        }
    }
}

// Solving a sequence of different paths on one LP gives bit-identical results to fresh LPs (after
// load_basis or reset_basis a solve depends only on the data and the basis).
TEST(horizon_lp_independent_of_history) {
    Log::level = 0;
    auto model = inventory_model(4);
    const std::vector<StageTemplate> tm = compile_model(*model, 1.0);
    const std::vector<std::vector<double>> paths{{0, 6, 4, 7}, {0, 30, 0, 2}, {0, 1, 1, 1}, {0, 9, 12, 3}};
    HorizonLp reused(tm, 0, StageLpOptions{});
    std::vector<std::uint8_t> basis;
    for (int round = 0; round < 2; ++round)
        for (const auto& d : paths) {
            HorizonLp fresh(tm, 0, StageLpOptions{});
            for (HorizonLp* lp : {&reused, &fresh}) {
                for (int s = 0; s < 4; ++s) lp->apply_image(s, image(tm[s], *model, d[s], 1.0 + 0.1 * s).data());
                if (round == 0) lp->reset_basis();
                else lp->load_basis(basis);
                CHECK(lp->solve() == LpStatus::Optimal);
            }
            CHECK(reused.objective() == fresh.objective());
            for (int s = 0; s < 4; ++s) {
                double a[3], b[3];
                reused.own_solution(s, a);
                fresh.own_solution(s, b);
                for (int k = 0; k < 3; ++k) CHECK(a[k] == b[k]);
            }
            if (round == 0 && basis.empty()) basis = fresh.save_basis();
        }
}

// The same with random matrix elements, with and without Clp's scaling (whose scale factors would
// otherwise stay those of the first matrix the LP solved) and with both pricing rules: 150 paths
// solved one after another on one LP give bit-identical objectives, decisions and duals to a
// fresh LP per path.
TEST(horizon_lp_independent_of_history_random_matrix) {
    Log::level = 0;
    const int T = 6;
    auto model = random_matrix_model(T);
    const std::vector<StageTemplate> tm = compile_model(*model, 1.0);
    const int ida = model->find_state_id("a"), idb = model->find_state_id("b");
    for (int config = 0; config < 4; ++config) {
        StageLpOptions opt;
        opt.scaling = (config & 1) != 0;
        opt.steepest_edge = (config & 2) != 0;
        HorizonLp reused(tm, 0, opt);
        Rng rng = make_rng(11, 0, 0);
        int differences = 0;
        for (int path = 0; path < 150; ++path) {
            std::vector<std::vector<double>> images;
            for (int s = 0; s < T; ++s) {
                std::vector<double> v(2);
                v[ida] = 8.0 * static_cast<double>(rng() >> 11) * 0x1.0p-53;
                v[idb] = 6.0 * static_cast<double>(rng() >> 11) * 0x1.0p-53;
                images.push_back(image_at(tm[s], v));
            }
            HorizonLp fresh(tm, 0, opt);
            for (HorizonLp* lp : {&reused, &fresh}) {
                for (int s = 0; s < T; ++s) lp->apply_image(s, images[s].data());
                lp->reset_basis();
                CHECK(lp->solve() == LpStatus::Optimal);
            }
            bool same_result = reused.objective() == fresh.objective();
            for (int s = 0; s < T; ++s) {
                double a[3], b[3];
                reused.own_solution(s, a);
                fresh.own_solution(s, b);
                for (int k = 0; k < 3; ++k) same_result = same_result && a[k] == b[k];
                for (int r = 0; r < 2; ++r) same_result = same_result && reused.row_dual(s, r) == fresh.row_dual(s, r);
            }
            if (!same_result) ++differences;
        }
        CHECK(differences == 0);
    }
}

// Clairvoyant solutions, the lookahead policy and the EV problem do not depend on the thread count.
TEST(horizon_solver_thread_independent) {
    Log::level = 0;
    auto lat = lattice();
    for (bool update : {false, true}) {
        std::vector<Simulation> ws, la;
        for (int threads : {1, 3, 4}) {
            HorizonOptions o;
            o.num_threads = threads;
            o.update_expectations = update;
            HorizonSolver opt(inventory_model(4), nullptr, lat, o);
            ws.push_back(opt.clairvoyant(97, 5));
            la.push_back(opt.lookahead_simulate(41, 0, 5));
            CHECK(opt.expected_value().N == 1);
        }
        for (std::size_t k = 1; k < ws.size(); ++k) CHECK(same(ws[0], ws[k]) && same(la[0], la[k]));
        // perfect foresight never loses against the policy on the same path
        HorizonOptions o;
        o.update_expectations = update;
        HorizonSolver opt(inventory_model(4), nullptr, lat, o);
        const Simulation a = opt.clairvoyant(41, 5);
        const std::vector<double> ta = a.total_objective(), tb = la[0].total_objective();
        for (int p = 0; p < 41; ++p) CHECK(ta[p] <= tb[p] + 1e-9);
    }
}

// A stop flag set before a run stops it with SimulationInterrupted; an infeasible path is reported
// with its MPS file.
TEST(horizon_solver_stop_and_errors) {
    Log::level = 0;
    HorizonOptions o;
    o.num_threads = 2;
    o.error_dir = std::filesystem::temp_directory_path().string();
    HorizonSolver opt(inventory_model(4), nullptr, lattice(), o);
    std::atomic<bool> stop{true};
    bool interrupted = false;
    try {
        opt.clairvoyant(5000, 3, 2, &stop);
    } catch (const SimulationInterrupted&) {
        interrupted = true;
    }
    CHECK(interrupted);
    interrupted = false;
    try {
        opt.lookahead_simulate(100, 0, 3, 2, nullptr, &stop);
    } catch (const SimulationInterrupted&) {
        interrupted = true;
    }
    CHECK(interrupted);
    CHECK(opt.clairvoyant(10, 3).N == 10);
    // x + y >= d with x, y <= 1: infeasible on a path with d > 2
    auto m = std::make_shared<Model>("infeasible");
    const int d = m->state_id("d");
    const int x = m->add_var(0, "x", 0.0);
    m->var(x).ub = Coef::constant(1.0);
    const int y = m->add_var(1, "y", 0.0);
    m->var(y).ub = Coef::constant(1.0);
    m->add_row(1, "need", Sense::Geq, {{x, Coef::constant(1.0)}, {y, Coef::constant(1.0)}}, Coef::var(d));
    auto l = std::make_shared<Lattice>();
    l->T = 2;
    l->dim = 1;
    l->names = {"d"};
    l->x = {{0.0}, {1.0, 2.5}};   // the expected-value problem (d = 1.75) is feasible
    l->K = {1, 2};
    l->prob = {{1.0}};
    l->fwd.resize(2);
    l->fwd[0].ptr = {0, 2};
    l->fwd[0].idx = {0, 1};
    l->fwd[0].val = {0.5, 0.5};
    l->finalize();
    HorizonSolver bad(m, nullptr, l, o);
    const double paths[] = {0.0, 1.0, 0.0, 2.5};
    CHECK(bad.clairvoyant_paths(paths, 1).N == 1);
    CHECK(throws([&] { bad.clairvoyant_paths(paths, 2); }));
    CHECK(std::filesystem::exists(std::filesystem::path(o.error_dir) / "fast_sddp_error_INFEASIBLE_clairvoyant_path1.mps"));
    std::filesystem::remove(std::filesystem::path(o.error_dir) / "fast_sddp_error_INFEASIBLE_clairvoyant_path1.mps");
    // a process without conditional expectations supports the clairvoyant solutions only
    auto sample = std::make_shared<TimeSeriesSample>(std::vector<double>{0, 1, 3, 1, 4, 1, 2, 1, 0, 1, 6, 1, 1, 1, 5, 1},
                                                     2, 4, std::vector<std::string>{"d", "p"});
    HorizonSolver replay(inventory_model(4), sample, nullptr, o);
    CHECK(!replay.has_expectations());
    CHECK(replay.clairvoyant(3, 1).N == 3);
    CHECK(throws([&] { replay.expected_value(); }));
    CHECK(throws([&] { replay.lookahead_simulate(2, 0, 1); }));
}

TEST_MAIN()
