// Tests for Coef expression trees, the Model container and resource inference.
#include <cmath>
#include <stdexcept>

#include "fsddp/model.hpp"
#include "testing.hpp"

using namespace fsddp;

namespace {

struct VecView : StateView {
    std::vector<double> v;
    double value(int id) const override { return v.at(id); }
    double expected(int id, int k) const override { return v.at(id) + 100.0 * k; }
};

bool throws(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

}  // namespace

TEST(coef_constant_folding) {
    Coef c = Coef::constant(2.0).mul(3.0).add(1.0);
    CHECK(c.is_constant());
    CHECK_CLOSE(c.constant_value(), 7.0, 0);
    CHECK(c.nodes().size() == 1);
    CHECK(Coef().is_constant());
    CHECK_CLOSE(Coef().constant_value(), 0.0, 0);
}

TEST(coef_eval) {
    VecView view;
    view.v = {2.0, 5.0};
    Coef d = Coef::var(0), e = Coef::var(1);
    CHECK(!d.is_constant());
    CHECK(throws([&] { d.constant_value(); }));
    CHECK_CLOSE(d.mul(2.0).add(1.0).eval(view), 5.0, 1e-15);
    CHECK_CLOSE(d.mul(e).eval(view), 10.0, 1e-15);
    CHECK_CLOSE(d.pow(3.0).eval(view), 8.0, 1e-15);
    CHECK_CLOSE(d.exp().eval(view), std::exp(2.0), 1e-12);
    CHECK_CLOSE(d.max(e).eval(view), 5.0, 0);
    CHECK_CLOSE(d.min(e).eval(view), 2.0, 0);
    CHECK_CLOSE(d.ind(2.0).eval(view), 1.0, 0);
    CHECK_CLOSE(d.ind(2.5).eval(view), 0.0, 0);
    CHECK_CLOSE(Coef::avg(1, 2).eval(view), 205.0, 0);
    CHECK_CLOSE(d.neg().eval(view), -2.0, 0);
    // Nested trees keep their own node ids after combination.
    Coef nested = d.add(e.mul(3.0)).mul(d.exp().add(1.0));
    CHECK_CLOSE(nested.eval(view), (2.0 + 15.0) * (std::exp(2.0) + 1.0), 1e-12);
}

TEST(coef_printing) {
    std::vector<std::string> names{"D", "E"};
    Coef d = Coef::var(0);
    CHECK(d.to_string(names) == "rand(D)");
    CHECK(d.mul(2.0).to_string(names) == "2.0*rand(D)");
    CHECK(d.exp().to_string(names) == "exp(rand(D))");
    CHECK(d.add(1.0).to_string(names) == "(rand(D)+1.0)");
    CHECK(d.add(-1.5).to_string(names) == "(rand(D)-1.5)");
    CHECK(Coef::avg(0, 2).to_string(names) == "avg(D,+2)");
    CHECK(d.add(Coef::var(1)).to_string(names) == "(rand(D)+rand(E))");
    CHECK(d.max(Coef::var(1)).to_string(names) == "max(rand(D),rand(E))");
    CHECK(d.ind(3.0).to_string(names) == "ind(rand(D)>=3.0)");
    CHECK(d.pow(0.5).to_string(names) == "rand(D)^0.5");
    CHECK(Coef::constant(-3.0).to_string(names) == "-3.0");
    CHECK(Coef::constant(0.25).to_string(names) == "0.25");
}

TEST(state_ids_are_interned) {
    Model m;
    int a = m.state_id("A");
    int b = m.state_id("B");
    CHECK(a != b);
    CHECK(m.state_id("A") == a);
    CHECK(m.find_state_id("B") == b);
    CHECK(m.find_state_id("C") == -1);
}

TEST(duplicate_names_rejected) {
    Model m;
    m.add_var(0, "x");
    CHECK(throws([&] { m.add_var(0, "x"); }));
    m.add_var(1, "x");   // same name at another stage is fine
    int u = m.add_var(0, "");
    CHECK(m.var(u).name == "x_2");
    CHECK(!m.var(u).report);
    CHECK(m.var(0).report);
    CHECK(std::isinf(m.var(0).ub.constant_value()));
    CHECK(std::isinf(m.var(0).lb.constant_value()) && m.var(0).lb.constant_value() < 0.0);   // free by default
}

TEST(row_stage_is_max_var_stage) {
    Model m;
    int x = m.add_var(0, "x", 0.0);
    int y = m.add_var(2, "y", 0.0);
    int r = m.add_row(0, "r", Sense::Eq, {{x, Coef::constant(1.0)}, {y, Coef::constant(1.0)}}, Coef());
    CHECK(m.row(r).stage == 2);
    int e = m.add_row(1, "empty", Sense::Leq, {}, Coef());
    CHECK(m.row(e).stage == 1);
    CHECK(throws([&] { m.add_row(0, "bad", Sense::Eq, {{7, Coef()}}, Coef()); }));
    CHECK(m.num_stages() == 3);
    CHECK(m.rows_of_stage(2).size() == 1);
    CHECK(m.vars_of_stage(0).size() == 1);
    CHECK(m.find_var(2, "y") == y);
    CHECK(m.find_var(1, "y") == -1);
}

// I_t = I_{t-1} + b_t - s_t on four stages: I_t is the only state between t and t+1.
TEST(resources_inventory) {
    Model m;
    std::vector<int> inv, buy, sell;
    for (int t = 0; t < 4; ++t) {
        inv.push_back(m.add_var(t, "I", 0.0));
        buy.push_back(m.add_var(t, "b", 0.0));
        sell.push_back(m.add_var(t, "s", 0.0));
    }
    const Coef one = Coef::constant(1.0), minus = Coef::constant(-1.0);
    m.add_row(0, "bal", Sense::Eq, {{inv[0], one}, {buy[0], minus}, {sell[0], one}}, Coef::constant(10.0));
    for (int t = 1; t < 4; ++t)
        m.add_row(t, "bal", Sense::Eq, {{inv[t], one}, {inv[t - 1], minus}, {buy[t], minus}, {sell[t], one}}, Coef());
    ResourceInfo r = m.resources();
    CHECK(r.final_res.size() == 4 && r.initial_res.size() == 4);
    CHECK(r.initial_res[0].empty());
    CHECK(r.final_res[3].empty());
    for (int t = 0; t < 3; ++t) {
        CHECK(r.final_res[t] == std::vector<int>{inv[t]});
        CHECK(r.initial_res[t + 1] == r.final_res[t]);
    }
}

// A stage-0 variable used in a stage-2 row passes through stage 1 as a copy.
TEST(resources_skip_stage) {
    Model m;
    int x0 = m.add_var(0, "x", 0.0);
    int y0 = m.add_var(0, "y", 0.0);
    int z1 = m.add_var(1, "z", 0.0);
    int w2 = m.add_var(2, "w", 0.0);
    const Coef one = Coef::constant(1.0), minus = Coef::constant(-1.0);
    m.add_row(0, "r1", Sense::Eq, {{z1, one}, {x0, minus}}, Coef());
    m.add_row(0, "r2", Sense::Eq, {{w2, one}, {y0, minus}, {z1, minus}}, Coef());
    m.add_row(0, "r3", Sense::Leq, {{w2, one}, {y0, one}}, Coef::constant(3.0));   // y0 listed once
    ResourceInfo r = m.resources();
    CHECK((r.final_res[0] == std::vector<int>{x0, y0}));
    CHECK((r.final_res[1] == std::vector<int>{y0, z1}));
    CHECK(r.final_res[2].empty());
    CHECK(r.initial_res[0].empty());
    CHECK((r.initial_res[1] == std::vector<int>{x0, y0}));
    CHECK((r.initial_res[2] == std::vector<int>{y0, z1}));
}

TEST(lp_string) {
    Model m("toy");
    m.set_maximize(true);
    int d = m.state_id("D");
    int x = m.add_var(0, "x", 0.0);
    int y = m.add_var(1, "y", 0.0);
    m.var(x).obj = Coef::constant(2.0);
    m.var(y).obj = Coef::var(d).mul(2.0);
    m.var(y).ub = Coef::constant(5.0);
    m.add_row(0, "link", Sense::Eq, {{x, Coef::constant(2.0)}, {y, Coef::constant(-1.0)}}, Coef::constant(3.0));
    m.add_row(0, "cap", Sense::Leq, {{y, Coef::constant(1.0)}}, Coef::var(d));
    std::string s = m.to_lp();
    CHECK(s.find("Maximize") == 0);
    CHECK(s.find("obj: 2.0 x(t=0) + 2.0*rand(D) y(t=1)") != std::string::npos);
    CHECK(s.find("link: 2.0 x(t=0) - y(t=1) = 3.0") != std::string::npos);
    CHECK(s.find("cap: y(t=1) <= rand(D)") != std::string::npos);
    CHECK(s.find("0.0 <= y(t=1) <= 5.0") != std::string::npos);
    CHECK(s.find("0.0 <= x(t=0) <= inf") != std::string::npos);
    CHECK(s.find("End") != std::string::npos);
    VecView view;
    view.v = {4.0};
    std::string e = m.to_lp(&view);
    CHECK(e.find("obj: 2.0 x(t=0) + 8.0 y(t=1)") != std::string::npos);
    CHECK(e.find("cap: y(t=1) <= 4.0") != std::string::npos);
}

TEST_MAIN()
