// Tests for compile_model and StageLp against LPs built and solved directly with ClpSimplex.
#include <cmath>
#include <cstdlib>
#include <functional>
#include <memory>
#include <stdexcept>
#include <thread>

#include "ClpSimplex.hpp"
#include "CoinFinite.hpp"
#include "fsddp/stagelp.hpp"
#include "testing.hpp"

using namespace fsddp;

namespace {

enum { kA, kD, kCap, kP };   // state ids

struct VecView : StateView {
    std::vector<double> v;
    explicit VecView(std::vector<double> x) : v(std::move(x)) {}
    double value(int id) const override { return v.at(id); }
    double expected(int, int) const override { throw std::runtime_error("no expectations"); }
};

// Three stages. Stage 1 (the LP under test):
//   min 0.1 x1 - P y + 0.5 z + theta
//   s.t. x1 + y + z - A x0 = D      (x0 from stage 0, random coefficient on the copy column)
//        0 <= x1 <= 10, 0 <= y <= Cap, z >= 0
// The objective is multiplied by `sense` (-1 builds the same problem as a maximization).
Model make_model(double sense = 1.0) {
    Model m("toy");
    m.set_maximize(sense < 0);
    for (const char* name : {"A", "D", "Cap", "P"}) m.state_id(name);   // ids kA, kD, kCap, kP
    int x0 = m.add_var(0, "x", 0.0);
    m.var(x0).ub = Coef::constant(10.0);
    m.var(x0).obj = Coef::constant(sense * 1.0);
    m.add_row(0, "init", Sense::Geq, {{x0, Coef::constant(1.0)}}, Coef::constant(1.0));

    int x1 = m.add_var(1, "x", 0.0);
    int y = m.add_var(1, "y", 0.0);
    int z = m.add_var(1, "z", 0.0);
    m.var(x1).ub = Coef::constant(10.0);
    m.var(x1).obj = Coef::constant(sense * 0.1);
    m.var(y).ub = Coef::var(kCap);
    m.var(y).obj = Coef::var(kP).mul(-sense);
    m.var(z).obj = Coef::constant(sense * 0.5);
    m.add_row(0, "bal", Sense::Eq,
              {{x1, Coef::constant(1.0)}, {y, Coef::constant(1.0)}, {z, Coef::constant(1.0)}, {x0, Coef::var(kA).neg()}},
              Coef::var(kD));

    int w = m.add_var(2, "w", 0.0);
    m.var(w).obj = Coef::constant(sense * -1.0);
    m.add_row(0, "use", Sense::Leq, {{w, Coef::constant(1.0)}, {x1, Coef::constant(-1.0)}}, Coef());
    return m;
}

struct Cut {
    double g, c;
};

struct Direct {
    double obj;
    double dual_bal, dual_fix;
    double x1, theta;
};

// The stage-1 LP written out by hand and solved with a fresh ClpSimplex.
Direct solve_direct(const std::vector<double>& s, double x_in, const std::vector<Cut>& cuts, bool theta_active) {
    const double inf = COIN_DBL_MAX;
    // columns: x1, y, z, theta, copy
    const int n = 5, m = 2 + static_cast<int>(cuts.size());
    std::vector<std::vector<double>> a(m, std::vector<double>(n, 0.0));
    a[0] = {1, 1, 1, 0, -s[kA]};
    a[1] = {0, 0, 0, 0, 1};
    std::vector<double> rlb{s[kD], x_in}, rub{s[kD], x_in};
    for (const Cut& c : cuts) {
        a[rlb.size()] = {-c.g, 0, 0, 1, 0};
        rlb.push_back(c.c);
        rub.push_back(inf);
    }
    std::vector<int> start{0}, index;
    std::vector<double> value;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i)
            if (a[i][j] != 0.0) {
                index.push_back(i);
                value.push_back(a[i][j]);
            }
        start.push_back(static_cast<int>(index.size()));
    }
    std::vector<double> clb{0, 0, 0, theta_active ? -inf : 0.0, 0};
    std::vector<double> cub{10, s[kCap], inf, theta_active ? inf : 0.0, 10};
    std::vector<double> obj{0.1, -s[kP], 0.5, 1.0, 0.0};
    ClpSimplex lp;
    lp.setLogLevel(0);
    lp.loadProblem(n, m, start.data(), index.data(), value.data(), clb.data(), cub.data(), obj.data(), rlb.data(),
                   rub.data());
    lp.dual();
    CHECK(lp.status() == 0);
    return {lp.objectiveValue(), lp.dualRowSolution()[0], lp.dualRowSolution()[1], lp.primalColumnSolution()[0],
            lp.primalColumnSolution()[3]};
}

std::vector<double> image_of(const StageTemplate& t, const std::vector<double>& state) {
    std::vector<double> img(t.image_size());
    t.evaluate(VecView(state), img.data());
    return img;
}

const std::vector<double> kState1{0.9, 2.0, 5.0, 3.0};
const std::vector<double> kState2{1.2, 1.0, 2.0, 1.0};
const std::vector<double> kState3{1.2, 8.0, 2.0, 1.0};   // x1 at its bound, z basic

void check_against_direct(const StageLp& lp, const Direct& d) {
    CHECK_CLOSE(lp.objective(), d.obj, 1e-9);
    CHECK_CLOSE(lp.row_dual(0), d.dual_bal, 1e-9);
    double fix = 0.0;
    lp.fixing_duals(&fix);
    CHECK_CLOSE(fix, d.dual_fix, 1e-9);
    CHECK_CLOSE(lp.primal(0), d.x1, 1e-9);
    CHECK_CLOSE(lp.theta(), d.theta, 1e-9);
}

}  // namespace

TEST(compile_layout) {
    Model m = make_model();
    std::vector<StageTemplate> ts = compile_model(m, 1.0);
    CHECK(ts.size() == 3);
    const StageTemplate& t = ts[1];
    CHECK(t.own_vars.size() == 3);
    CHECK(t.theta_col == 3);
    CHECK(t.num_cols() == 5);
    CHECK(t.initial_res == std::vector<int>{0});
    CHECK(t.final_res == std::vector<int>{1});
    CHECK(t.final_res_col == std::vector<int>{0});
    CHECK(t.final_res_ub[0] == 10.0 && t.final_res_lb[0] == 0.0);
    CHECK(t.num_model_rows == 1);
    CHECK(t.fixing_rows == std::vector<int>{1});
    CHECK(t.col_obj[3] == 1.0);
    CHECK(t.col_lb[4] == 0.0 && t.col_ub[4] == 10.0);   // copy column keeps constant bounds
    CHECK(t.stored_vars.size() == 3);
    CHECK(t.stored_rows == std::vector<int>{0});
    // Bindings: y ub, y obj, the copy-column coefficient of bal, the bal rhs.
    CHECK(t.image_size() == 4);
    CHECK(t.bindings[0].kind == BindKind::ColUb && t.bindings[0].index == 1);
    CHECK(t.bindings[1].kind == BindKind::ColObj && t.bindings[1].index == 1);
    CHECK(t.bindings[2].kind == BindKind::RowLhs && t.bindings[2].index == 0 && t.bindings[2].col == 4);
    CHECK(t.bindings[3].kind == BindKind::RowRhs && t.bindings[3].index == 0);
    std::vector<double> img = image_of(t, kState1);
    CHECK_CLOSE(img[0], 5.0, 0);
    CHECK_CLOSE(img[1], -3.0, 0);
    CHECK_CLOSE(img[2], -0.9, 0);
    CHECK_CLOSE(img[3], 2.0, 0);
    // Stage 0 has no state in, stage 2 no state out.
    CHECK(ts[0].initial_res.empty() && ts[0].final_res == std::vector<int>{0});
    CHECK(ts[2].final_res.empty() && ts[2].initial_res == std::vector<int>{1});
}

TEST(solve_matches_direct_clp) {
    std::vector<StageTemplate> ts = compile_model(make_model(), 1.0);
    StageLp lp(ts[1], StageLpOptions{});
    std::vector<double> img = image_of(ts[1], kState1);
    lp.apply_image(img.data());
    double x_in = 4.0;
    lp.set_initial_state(&x_in);
    CHECK(lp.solve() == LpStatus::Optimal);
    CHECK(lp.last_status() == LpStatus::Optimal);
    // y = Cap = 5 at -3, the remaining 0.6 go to x1 at 0.1.
    CHECK_CLOSE(lp.objective(), -15.0 + 0.06, 1e-9);
    check_against_direct(lp, solve_direct(kState1, x_in, {}, false));
    double fix = 0.0;
    lp.fixing_duals(&fix);
    CHECK_CLOSE(fix, 0.09, 1e-9);   // d objective / d x_in = A * 0.1
    CHECK_CLOSE(lp.stage_objective(), lp.objective(), 1e-12);
    double own[3], out = 0.0;
    lp.own_solution(own);
    CHECK_CLOSE(own[1], 5.0, 1e-9);
    lp.final_state(&out);
    CHECK_CLOSE(out, 0.6, 1e-9);
}

TEST(apply_image_changes_bounds_obj_rhs_and_matrix) {
    std::vector<StageTemplate> ts = compile_model(make_model(), 1.0);
    StageLp lp(ts[1], StageLpOptions{});
    double x_in = 4.0;
    lp.set_initial_state(&x_in);
    for (const auto& state : {kState1, kState2, kState1}) {
        std::vector<double> img = image_of(ts[1], state);
        lp.apply_image(img.data());
        CHECK(lp.solve() == LpStatus::Optimal);
        check_against_direct(lp, solve_direct(state, x_in, {}, false));
    }
    // kState2: RHS 1.2 * 4 + 1 = 5.8, y <= 2 at -1, z costs 0.5, so x1 = 3.8 (cheaper than z).
    std::vector<double> img = image_of(ts[1], kState2);
    lp.apply_image(img.data());
    CHECK(lp.solve() == LpStatus::Optimal);
    CHECK_CLOSE(lp.primal(0), 3.8, 1e-9);
    CHECK_CLOSE(lp.objective(), -2.0 + 0.38, 1e-9);
}

TEST(cut_write_free_and_shift) {
    std::vector<StageTemplate> ts = compile_model(make_model(), 1.0);
    StageLpOptions opt;
    opt.initial_cut_rows = 4;
    StageLp lp(ts[1], opt);
    std::vector<double> img = image_of(ts[1], kState1);
    lp.apply_image(img.data());
    double x_in = 4.0;
    lp.set_initial_state(&x_in);

    // theta >= -100 and theta >= -5 x1: storing is now worth 4.9 per unit, more than selling.
    lp.set_theta_active(true);
    double g0 = 0.0, g1 = -5.0;
    lp.write_cut(0, &g0, -100.0);
    lp.write_cut(1, &g1, 0.0);
    CHECK(lp.solve() == LpStatus::Optimal);
    CHECK_CLOSE(lp.objective(), 0.56 - 28.0, 1e-9);
    CHECK_CLOSE(lp.theta(), -28.0, 1e-9);
    CHECK_CLOSE(lp.stage_objective(), 0.56, 1e-9);
    check_against_direct(lp, solve_direct(kState1, x_in, {{0.0, -100.0}, {-5.0, 0.0}}, true));

    // Same cuts with the intercepts shifted by q: identical objective and theta.
    const double q = 7.0;
    lp.write_cut(0, &g0, -100.0 - q);
    lp.write_cut(1, &g1, 0.0 - q);
    lp.set_shift(q);
    CHECK(lp.solve() == LpStatus::Optimal);
    CHECK_CLOSE(lp.objective(), 0.56 - 28.0, 1e-9);
    CHECK_CLOSE(lp.theta(), -28.0, 1e-9);
    CHECK_CLOSE(lp.stage_objective(), 0.56, 1e-9);

    // Freeing the steep cut restores the no-future-value optimum.
    lp.set_slot_tag(1, SlotTag{3, 9});
    CHECK(lp.slot_tag(1).cut_serial == 9);
    CHECK(lp.slot_tag(0).cut_serial == 0);
    lp.free_slot(1);
    CHECK(lp.slot_tag(1).node == -1);
    CHECK(lp.solve() == LpStatus::Optimal);
    CHECK_CLOSE(lp.objective(), -15.0 + 0.06 - 100.0, 1e-9);
    CHECK_CLOSE(lp.theta(), -100.0, 1e-9);
    CHECK_CLOSE(lp.stage_objective(), -15.0 + 0.06, 1e-9);

    // Cut data are written unrounded: a cut with tiny coefficients is theta >= ~0.
    double tiny = 1e-12;
    lp.set_shift(0.0);
    lp.write_cut(0, &g0, -100.0);
    lp.write_cut(1, &tiny, 1e-12);   // theta >= 1e-12 + 1e-12 x
    CHECK(lp.solve() == LpStatus::Optimal);
    CHECK_CLOSE(lp.objective(), -15.0 + 0.06, 1e-9);
    CHECK_CLOSE(lp.theta(), 0.0, 1e-9);
    lp.set_slot_tag(2, SlotTag{1, 1});
    lp.clear_slot_tags();
    CHECK(lp.slot_tag(2).node == -1);
}

TEST(ensure_slots_keeps_solution) {
    std::vector<StageTemplate> ts = compile_model(make_model(), 1.0);
    StageLpOptions opt;
    opt.initial_cut_rows = 2;
    StageLp lp(ts[1], opt);
    std::vector<double> img = image_of(ts[1], kState1);
    lp.apply_image(img.data());
    double x_in = 4.0;
    lp.set_initial_state(&x_in);
    lp.set_theta_active(true);
    double g0 = 0.0, g1 = -5.0, g2 = -0.2;
    lp.write_cut(0, &g0, -100.0);
    lp.write_cut(1, &g1, 0.0);
    lp.set_slot_tag(1, SlotTag{5, 1});
    CHECK(lp.solve() == LpStatus::Optimal);
    const double before = lp.objective();
    CHECK(lp.num_slots() == 2);
    lp.ensure_slots(3);
    CHECK(lp.num_slots() == 4);
    CHECK(lp.slot_tag(1).node == 5);
    CHECK(lp.solve() == LpStatus::Optimal);
    CHECK_CLOSE(lp.objective(), before, 1e-9);
    lp.write_cut(3, &g2, 1.0);   // a third cut in a new slot, checked against the direct solve
    CHECK(lp.solve() == LpStatus::Optimal);
    check_against_direct(lp, solve_direct(kState1, x_in, {{0.0, -100.0}, {-5.0, 0.0}, {-0.2, 1.0}}, true));
    lp.ensure_slots(2);   // never shrinks
    CHECK(lp.num_slots() == 4);
}

TEST(basis_round_trip) {
    std::vector<StageTemplate> ts = compile_model(make_model(), 1.0);
    StageLp lp(ts[1], StageLpOptions{});
    std::vector<double> img1 = image_of(ts[1], kState1), img2 = image_of(ts[1], kState3);
    double x_in = 4.0;
    lp.set_initial_state(&x_in);
    lp.apply_image(img1.data());
    CHECK(lp.solve() == LpStatus::Optimal);
    std::vector<std::uint8_t> b1 = lp.save_basis();
    CHECK(static_cast<int>(b1.size()) == ts[1].num_cols() + 2 + lp.num_slots());
    lp.apply_image(img2.data());
    CHECK(lp.solve() == LpStatus::Optimal);
    CHECK(lp.save_basis() != b1);
    lp.apply_image(img1.data());
    lp.load_basis(b1);
    CHECK(lp.save_basis() == b1);
    CHECK(lp.solve() == LpStatus::Optimal);
    CHECK_CLOSE(lp.objective(), -15.0 + 0.06, 1e-9);
    CHECK(lp.save_basis() == b1);
    lp.load_basis(std::vector<std::uint8_t>(3, 1));   // wrong size: ignored
    CHECK(lp.save_basis() == b1);
    // A basis saved before slot growth is padded with basic slacks.
    lp.ensure_slots(lp.num_slots() + 1);
    lp.load_basis(b1);
    CHECK(lp.solve() == LpStatus::Optimal);
    CHECK_CLOSE(lp.objective(), -15.0 + 0.06, 1e-9);
}

// objective(), theta() and duals are in minimization form: a maximization model reports the
// negated maximum, and fixing_duals() are the slopes of the minimization-form value.
TEST(maximisation_reports_minimisation_form) {
    std::vector<StageTemplate> tmin = compile_model(make_model(1.0), 1.0);
    std::vector<StageTemplate> tmax = compile_model(make_model(-1.0), 1.0);
    CHECK(tmax[1].maximize);
    StageLp a(tmin[1], StageLpOptions{}), b(tmax[1], StageLpOptions{});
    double x_in = 4.0;
    std::vector<double> ia = image_of(tmin[1], kState1), ib = image_of(tmax[1], kState1);
    a.apply_image(ia.data());
    b.apply_image(ib.data());
    a.set_initial_state(&x_in);
    b.set_initial_state(&x_in);
    CHECK(a.solve() == LpStatus::Optimal);
    CHECK(b.solve() == LpStatus::Optimal);
    CHECK_CLOSE(b.objective(), a.objective(), 1e-9);
    CHECK_CLOSE(-b.objective(), 15.0 - 0.06, 1e-9);   // the maximum of the user's problem
    double da = 0.0, db = 0.0;
    a.fixing_duals(&da);
    b.fixing_duals(&db);
    CHECK_CLOSE(da, db, 1e-9);
    CHECK_CLOSE(tmax[1].col_obj[0], 0.1, 0);   // max -0.1 x1 compiles to min 0.1 x1
}

TEST(unbounded_and_artificial_bounds) {
    Model m;
    int v = m.add_var(0, "v", 0.0);
    m.var(v).obj = Coef::constant(-1.0);   // min -v with v unbounded above
    int u = m.add_var(1, "u", 0.0);
    m.add_row(0, "link", Sense::Leq, {{u, Coef::constant(1.0)}, {v, Coef::constant(-1.0)}}, Coef());
    std::vector<StageTemplate> ts = compile_model(m, 1.0);
    CHECK(std::isinf(ts[0].final_res_ub[0]));
    int saved = Log::level;
    Log::level = 0;
    {
        StageLpOptions off;
        off.artificial_bounds = false;
        StageLp lp(ts[0], off);
        CHECK(lp.solve() == LpStatus::Unbounded);
    }
    StageLpOptions opt;   // artificial bounds are on by default
    CHECK(opt.artificial_bounds);
    auto sink = Log::sink;
    int warnings = 0;
    Log::sink = [&](int lvl, const std::string&) { warnings += lvl == 0; };
    StageLp lp(ts[0], opt);
    LpStatus st = lp.solve();
    Log::sink = sink;
    Log::level = saved;
    CHECK(st == LpStatus::Optimal);
    CHECK(warnings == 1);
    double out = 0.0;
    lp.final_state(&out);
    CHECK_CLOSE(out, 99999.0, 1e-6);
    CHECK_CLOSE(lp.objective(), -99999.0, 1e-6);
}

// With Clp scaling on, in-place element writes must still reach the solver.
TEST(scaling_switch_gives_same_results) {
    std::vector<StageTemplate> ts = compile_model(make_model(), 1.0);
    StageLpOptions opt;
    opt.scaling = true;
    StageLp lp(ts[1], opt);
    double x_in = 4.0;
    lp.set_initial_state(&x_in);
    for (const auto& state : {kState1, kState2, kState3, kState1}) {
        std::vector<double> img = image_of(ts[1], state);
        lp.apply_image(img.data());
        CHECK(lp.solve() == LpStatus::Optimal);
        check_against_direct(lp, solve_direct(state, x_in, {}, false));
    }
    lp.set_theta_active(true);
    double g0 = 0.0, g1 = -5.0;
    lp.write_cut(0, &g0, -100.0);
    lp.write_cut(1, &g1, 0.0);
    CHECK(lp.solve() == LpStatus::Optimal);
    check_against_direct(lp, solve_direct(kState1, x_in, {{0.0, -100.0}, {-5.0, 0.0}}, true));
    g1 = -0.05;
    lp.write_cut(1, &g1, 3.0);
    CHECK(lp.solve() == LpStatus::Optimal);
    check_against_direct(lp, solve_direct(kState1, x_in, {{0.0, -100.0}, {-0.05, 3.0}}, true));
}

// Cut row scaling (scale_cut_rows, on by default) divides each cut row by the power of two at or
// above its largest coefficient: the LP is the same, so the solutions with and without it agree
// with each other and with the hand-written LP, and cut_binding reports the same rows (in the
// units of the unscaled cut). Slopes from 0.25 to 3e5, binding and slack cuts, three states.
TEST(cut_row_scaling_keeps_the_lp) {
    std::vector<StageTemplate> ts = compile_model(make_model(), 1.0);
    const std::vector<Cut> cuts{{0.0, -100.0}, {-5000.0, 2.0e4}, {-3.0e5, 1.2e6}, {-0.25, -99.0}, {-4096.0, -1.0e7}};
    StageLpOptions plain;
    plain.scale_cut_rows = false;
    StageLp a(ts[1], StageLpOptions{}), b(ts[1], plain);
    for (StageLp* lp : {&a, &b}) {
        lp->set_theta_active(true);
        for (std::size_t k = 0; k < cuts.size(); ++k) lp->write_cut(static_cast<int>(k), &cuts[k].g, cuts[k].c);
    }
    for (const auto& state : {kState1, kState2, kState3}) {
        for (double x_in : {0.5, 4.0, 9.0}) {
            std::vector<double> img = image_of(ts[1], state);
            for (StageLp* lp : {&a, &b}) {
                lp->apply_image(img.data());
                lp->set_initial_state(&x_in);
                lp->reset_basis();
                CHECK(lp->solve() == LpStatus::Optimal);
                CHECK(lp->last_attempts() == 1);
            }
            const Direct d = solve_direct(state, x_in, cuts, true);
            check_against_direct(a, d);
            check_against_direct(b, d);
            int binding = 0;
            for (std::size_t k = 0; k < cuts.size(); ++k) {
                CHECK(a.cut_binding(static_cast<int>(k)) == b.cut_binding(static_cast<int>(k)));
                binding += a.cut_binding(static_cast<int>(k)) ? 1 : 0;
            }
            CHECK(binding >= 1 && binding < static_cast<int>(cuts.size()));
        }
    }
    // A freed slot is not binding and the LP returns to the remaining cuts.
    a.free_slot(1);
    b.free_slot(1);
    CHECK(!a.cut_binding(1));
    CHECK(a.solve() == LpStatus::Optimal && b.solve() == LpStatus::Optimal);
    CHECK_CLOSE(a.objective(), b.objective(), 1e-9);
}

// Every solve runs on the calling thread's Clp factorization, which keeps its work areas (sized by
// the largest LP the thread has factorized) between solves of different LPs. The result of a solve
// must depend only on the LP and its basis: an LP solved on this thread, after much larger and
// smaller LPs, gives bit-identical objective, duals, primals and basis to a twin LP that received
// the same calls and whose every solve runs on a fresh thread. Each step also checks the solution
// against a fresh ClpSimplex, after every kind of change: image (bounds, objective, RHS and a
// matrix element), cuts written and freed, theta switched on, slot growth (more rows), basis
// loads and resets. Both pricing rules, with and without scaling.
TEST(solves_independent_of_thread_history) {
    std::vector<StageTemplate> ts = compile_model(make_model(), 1.0);
    for (int config = 0; config < 4; ++config) {
        StageLpOptions opt;
        opt.initial_cut_rows = 4;
        opt.steepest_edge = (config & 1) != 0;
        opt.scaling = (config & 2) != 0;
        StageLp a(ts[1], opt), b(ts[1], opt);

        // A large LP (6000 cut rows) and a small one, solved on this thread between the solves of a.
        StageLp big(ts[1], opt), small(ts[2], opt);
        std::vector<double> img_big = image_of(ts[1], kState2), img_small = image_of(ts[2], kState1);
        big.apply_image(img_big.data());
        small.apply_image(img_small.data());
        double x_big = 3.0;
        big.set_initial_state(&x_big);
        small.set_initial_state(&x_big);
        big.ensure_slots(6000);
        big.set_theta_active(true);
        for (int k = 0; k < big.num_slots(); ++k) {
            const double g = -0.001 * (k % 997), c = -50.0 + 0.01 * (k % 389);
            big.write_cut(k, &g, c);
        }

        double x_in = 4.0;
        std::vector<Cut> cuts;
        auto step = [&](const std::vector<double>& state, bool theta_active) {
            CHECK(big.solve() == LpStatus::Optimal);
            CHECK(small.solve() == LpStatus::Optimal);
            CHECK(a.solve() == LpStatus::Optimal);
            LpStatus sb = LpStatus::Error;
            std::thread([&] { sb = b.solve(); }).join();
            CHECK(sb == LpStatus::Optimal);
            CHECK(a.objective() == b.objective());
            CHECK(a.save_basis() == b.save_basis());
            const int rows = static_cast<int>(ts[1].row_lb.size()) + a.num_slots();
            for (int r = 0; r < rows; ++r) CHECK(a.row_dual(r) == b.row_dual(r));
            for (int c = 0; c < ts[1].num_cols(); ++c) CHECK(a.primal(c) == b.primal(c));
            check_against_direct(a, solve_direct(state, x_in, cuts, theta_active));
        };
        auto both = [&](const std::function<void(StageLp&)>& f) {
            f(a);
            f(b);
        };

        std::vector<double> img1 = image_of(ts[1], kState1), img2 = image_of(ts[1], kState2),
                            img3 = image_of(ts[1], kState3);
        both([&](StageLp& lp) {
            lp.apply_image(img1.data());
            lp.set_initial_state(&x_in);
        });
        step(kState1, false);
        both([&](StageLp& lp) { lp.apply_image(img2.data()); });   // bounds, objective, RHS, matrix element
        step(kState2, false);
        std::vector<std::uint8_t> saved = a.save_basis();

        double g0 = 0.0, g1 = -5.0, g2 = -0.2;
        both([&](StageLp& lp) {
            lp.set_theta_active(true);
            lp.write_cut(0, &g0, -100.0);
            lp.write_cut(1, &g1, 0.0);
        });
        cuts = {{0.0, -100.0}, {-5.0, 0.0}};
        step(kState2, true);
        both([&](StageLp& lp) { lp.apply_image(img3.data()); });
        step(kState3, true);
        both([&](StageLp& lp) { lp.free_slot(1); });   // a freed slot: the row has no entries and no bound
        cuts = {{0.0, -100.0}};
        step(kState3, true);
        both([&](StageLp& lp) {
            lp.ensure_slots(9);   // more rows: the LP is rebuilt with the basis carried over
            lp.write_cut(8, &g2, 1.0);
            lp.write_cut(1, &g1, 0.0);
        });
        cuts = {{0.0, -100.0}, {-5.0, 0.0}, {-0.2, 1.0}};
        step(kState3, true);
        both([&](StageLp& lp) {
            lp.apply_image(img1.data());
            lp.load_basis(saved);   // a basis from before the slot growth, padded with basic slacks
        });
        step(kState1, true);
        x_in = 2.5;
        both([&](StageLp& lp) {
            lp.set_initial_state(&x_in);
            lp.reset_basis();
        });
        step(kState1, true);
    }
}

TEST(write_mps) {
    std::vector<StageTemplate> ts = compile_model(make_model(), 1.0);
    StageLp lp(ts[1], StageLpOptions{});
    CHECK(lp.write_mps("build/test_stagelp_dump.mps"));
    CHECK(!lp.write_mps("build/no_such_directory/test_stagelp_dump.mps"));
    FILE* f = std::fopen("build/test_stagelp_dump.mps", "r");
    CHECK(f != nullptr);
    std::fclose(f);
    std::remove("build/test_stagelp_dump.mps");
}

TEST_MAIN()
