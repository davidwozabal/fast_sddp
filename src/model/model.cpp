// Coefficient expression trees (Coef), the decision model container (Model), resource inference
// and the LP text output (model.hpp).
#include "fsddp/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace fsddp {

// ---------------------------------------------------------------------------------------------
// Coef
// ---------------------------------------------------------------------------------------------

Coef::Coef() : nodes_{Node{Op::Const, 0.0}}, root_(0) {}

Coef Coef::constant(double c) {
    Coef r;
    r.nodes_[0].c = c;
    return r;
}

Coef Coef::var(int state_id) {
    Coef r;
    r.nodes_[0] = Node{Op::Var, 0.0, state_id};
    return r;
}

Coef Coef::avg(int state_id, int stages_ahead) {
    Coef r;
    r.nodes_[0] = Node{Op::Avg, 0.0, state_id, stages_ahead};
    return r;
}

// Appends o's nodes behind this tree's nodes and adds a binary node over both roots. Two constant
// operands are folded into a single constant.
Coef Coef::combine(Op op, const Coef& o) const {
    Coef r;
    r.nodes_ = nodes_;
    const int offset = static_cast<int>(nodes_.size());
    for (Node n : o.nodes_) {
        if (n.a >= 0) n.a += offset;
        if (n.b >= 0) n.b += offset;
        r.nodes_.push_back(n);
    }
    Node n{op};
    n.a = root_;
    n.b = o.root_ + offset;
    r.nodes_.push_back(n);
    r.root_ = static_cast<int>(r.nodes_.size()) - 1;
    if (r.is_constant()) return constant(r.constant_value());
    return r;
}

Coef Coef::add(const Coef& o) const { return combine(Op::Add, o); }
Coef Coef::add(double c) const { return combine(Op::Add, constant(c)); }
Coef Coef::mul(const Coef& o) const { return combine(Op::Mul, o); }
Coef Coef::mul(double c) const { return combine(Op::Mul, constant(c)); }
Coef Coef::max(const Coef& o) const { return combine(Op::Max, o); }
Coef Coef::min(const Coef& o) const { return combine(Op::Min, o); }

// Unary operations append one node above the current root; a constant operand is folded.
Coef Coef::pow(double e) const {
    Coef r = *this;
    Node n{Op::Pow, e};
    n.a = root_;
    r.nodes_.push_back(n);
    r.root_ = static_cast<int>(r.nodes_.size()) - 1;
    return r.is_constant() ? constant(r.constant_value()) : r;
}

Coef Coef::exp() const {
    Coef r = *this;
    Node n{Op::Exp};
    n.a = root_;
    r.nodes_.push_back(n);
    r.root_ = static_cast<int>(r.nodes_.size()) - 1;
    return r.is_constant() ? constant(r.constant_value()) : r;
}

Coef Coef::ind(double threshold) const {
    Coef r = *this;
    Node n{Op::Ind, threshold};
    n.a = root_;
    r.nodes_.push_back(n);
    r.root_ = static_cast<int>(r.nodes_.size()) - 1;
    return r.is_constant() ? constant(r.constant_value()) : r;
}

bool Coef::is_constant() const {
    for (const Node& n : nodes_)
        if (n.op == Op::Var || n.op == Op::Avg) return false;
    return true;
}

namespace {

// View used to evaluate constant expressions: any access to a state variable is an error.
struct NoState : StateView {
    double value(int) const override { throw std::runtime_error("Coef: constant evaluation hit a state variable"); }
    double expected(int, int) const override { throw std::runtime_error("Coef: constant evaluation hit a state variable"); }
};

// Recursive evaluation of the subtree rooted at node i.
double eval_node(const std::vector<Coef::Node>& nodes, int i, const StateView& view) {
    const Coef::Node& n = nodes[i];
    switch (n.op) {
        case Coef::Op::Const: return n.c;
        case Coef::Op::Var: return view.value(n.id);
        case Coef::Op::Avg: return view.expected(n.id, n.k);
        case Coef::Op::Add: return eval_node(nodes, n.a, view) + eval_node(nodes, n.b, view);
        case Coef::Op::Mul: return eval_node(nodes, n.a, view) * eval_node(nodes, n.b, view);
        case Coef::Op::Pow: return std::pow(eval_node(nodes, n.a, view), n.c);
        case Coef::Op::Exp: return std::exp(eval_node(nodes, n.a, view));
        case Coef::Op::Max: return std::max(eval_node(nodes, n.a, view), eval_node(nodes, n.b, view));
        case Coef::Op::Min: return std::min(eval_node(nodes, n.a, view), eval_node(nodes, n.b, view));
        case Coef::Op::Ind: return eval_node(nodes, n.a, view) >= n.c ? 1.0 : 0.0;
    }
    return 0.0;
}

// Integral values print with one decimal ("2.0"), others with 16 significant digits.
std::string number(double v) {
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    if (std::isnan(v)) return "nan";
    char buf[64];
    if (v == std::floor(v) && std::fabs(v) < 1e15)
        std::snprintf(buf, sizeof buf, "%.1f", v);
    else
        std::snprintf(buf, sizeof buf, "%.16g", v);
    return buf;
}

// Text form of the subtree rooted at node i ("rand(D)", "2.0*rand(D)", "(rand(D)+1.0)", ...).
std::string node_string(const std::vector<Coef::Node>& nodes, int i, const std::vector<std::string>& names) {
    const Coef::Node& n = nodes[i];
    auto name = [&](int id) {
        return (id >= 0 && id < static_cast<int>(names.size())) ? names[id] : "s" + std::to_string(id);
    };
    auto child = [&](int c) { return node_string(nodes, c, names); };
    switch (n.op) {
        case Coef::Op::Const: return number(n.c);
        case Coef::Op::Var: return "rand(" + name(n.id) + ")";
        case Coef::Op::Avg: return "avg(" + name(n.id) + ",+" + std::to_string(n.k) + ")";
        case Coef::Op::Add: {
            const Coef::Node& b = nodes[n.b];
            if (b.op == Coef::Op::Const && b.c < 0) return "(" + child(n.a) + "-" + number(-b.c) + ")";
            return "(" + child(n.a) + "+" + child(n.b) + ")";
        }
        case Coef::Op::Mul:
            // A constant factor is printed first: 2.0*rand(D).
            if (nodes[n.b].op == Coef::Op::Const) return child(n.b) + "*" + child(n.a);
            return child(n.a) + "*" + child(n.b);
        case Coef::Op::Pow: return child(n.a) + "^" + number(n.c);
        case Coef::Op::Exp: return "exp(" + child(n.a) + ")";
        case Coef::Op::Max: return "max(" + child(n.a) + "," + child(n.b) + ")";
        case Coef::Op::Min: return "min(" + child(n.a) + "," + child(n.b) + ")";
        case Coef::Op::Ind: return "ind(" + child(n.a) + ">=" + number(n.c) + ")";
    }
    return "?";
}

}  // namespace

double Coef::constant_value() const {
    if (!is_constant()) throw std::runtime_error("Coef::constant_value: coefficient is random");
    return eval_node(nodes_, root_, NoState());
}

double Coef::eval(const StateView& view) const { return eval_node(nodes_, root_, view); }

std::string Coef::to_string(const std::vector<std::string>& names) const {
    return node_string(nodes_, root_, names);
}

// ---------------------------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------------------------

Model::Model(std::string name) : name_(std::move(name)) {}

namespace {

// Key of the variable index: the name, a separator that names cannot be confused with, the stage.
std::string var_key(int stage, const std::string& name) {
    std::string key = name;
    key.push_back('\0');
    key += std::to_string(stage);
    return key;
}

}  // namespace

int Model::state_id(const std::string& name) {
    int id = find_state_id(name);
    if (id >= 0) return id;
    state_names_.push_back(name);
    return static_cast<int>(state_names_.size()) - 1;
}

int Model::find_state_id(const std::string& name) const {
    for (std::size_t i = 0; i < state_names_.size(); ++i)
        if (state_names_[i] == name) return static_cast<int>(i);
    return -1;
}

int Model::add_var(int stage, const std::string& name) {
    if (stage < 0) throw std::runtime_error(format("add_var: negative stage %d for '%s'", stage, name.c_str()));
    Var v;
    v.stage = stage;
    v.lb = Coef::constant(0.0);
    v.ub = Coef::constant(kInf);
    if (name.empty()) {
        v.name = "x_" + std::to_string(vars_.size());
        v.report = false;
    } else {
        v.name = name;
    }
    const int id = static_cast<int>(vars_.size());
    if (!var_index_.emplace(var_key(stage, v.name), id).second)
        throw std::runtime_error(format("add_var: duplicate variable '%s' at stage %d", v.name.c_str(), stage));
    vars_.push_back(std::move(v));
    return id;
}

int Model::add_row(int stage_hint, const std::string& name, Sense sense,
                   std::vector<std::pair<int, Coef>> terms, Coef rhs) {
    int stage = terms.empty() ? stage_hint : -1;
    for (const auto& term : terms) {
        if (term.first < 0 || term.first >= num_vars())
            throw std::runtime_error(format("add_row '%s': unknown variable id %d", name.c_str(), term.first));
        stage = std::max(stage, vars_[term.first].stage);
    }
    Row r;
    r.stage = stage;
    r.name = name.empty() ? "c_" + std::to_string(rows_.size()) : name;
    r.sense = sense;
    r.terms = std::move(terms);
    r.rhs = std::move(rhs);
    r.report = !name.empty();
    rows_.push_back(std::move(r));
    return static_cast<int>(rows_.size()) - 1;
}

int Model::num_stages() const {
    int t = -1;
    for (const Var& v : vars_) t = std::max(t, v.stage);
    for (const Row& r : rows_) t = std::max(t, r.stage);
    return t + 1;
}

int Model::find_var(int stage, const std::string& name) const {
    const auto it = var_index_.find(var_key(stage, name));
    return it == var_index_.end() ? -1 : it->second;
}

std::vector<int> Model::vars_of_stage(int t) const {
    std::vector<int> out;
    for (std::size_t i = 0; i < vars_.size(); ++i)
        if (vars_[i].stage == t) out.push_back(static_cast<int>(i));
    return out;
}

std::vector<int> Model::rows_of_stage(int t) const {
    std::vector<int> out;
    for (std::size_t i = 0; i < rows_.size(); ++i)
        if (rows_[i].stage == t) out.push_back(static_cast<int>(i));
    return out;
}

// A variable of stage s used in a row of stage r > s is a final resource of stages s..r-1 and an
// initial resource of stages s+1..r. Both lists are filled in the same scan, so final[t] and
// initial[t+1] agree element-wise.
ResourceInfo Model::resources() const {
    const int T = num_stages();
    ResourceInfo info;
    info.final_res.assign(T, {});
    info.initial_res.assign(T, {});
    auto push_unique = [](std::vector<int>& list, int v) {
        if (std::find(list.begin(), list.end(), v) == list.end()) list.push_back(v);
    };
    for (const Row& row : rows_) {
        for (const auto& term : row.terms) {
            const int v = term.first;
            const int s = vars_[v].stage;
            if (s > row.stage)
                throw std::runtime_error(format("row '%s': variable stage exceeds row stage", row.name.c_str()));
            for (int t = s; t < row.stage; ++t) push_unique(info.final_res[t], v);
            for (int t = s + 1; t <= row.stage; ++t) push_unique(info.initial_res[t], v);
        }
    }
    return info;
}

namespace {

// A coefficient as text: its value when constant or when a view is given, else the expression.
std::string coef_text(const Coef& c, const StateView* view, const std::vector<std::string>& names) {
    if (c.is_constant()) return number(c.constant_value());
    if (view) return number(c.eval(*view));
    return c.to_string(names);
}

// Appends "a x" to a linear form: constant +/-1 are dropped, negative constants print as "- a x".
void append_term(std::string& out, const Coef& c, const std::string& var, const StateView* view,
                 const std::vector<std::string>& names) {
    const bool first = out.empty();
    if (c.is_constant() || view) {
        double v = c.is_constant() ? c.constant_value() : c.eval(*view);
        if (v < 0) {
            out += first ? "-" : " - ";
            v = -v;
        } else if (!first) {
            out += " + ";
        }
        if (v != 1.0) out += number(v) + " ";
    } else {
        if (!first) out += " + ";
        out += c.to_string(names) + " ";
    }
    out += var;
}

}  // namespace

// Sections: objective, constraints, bounds; variables print as name(t=stage).
std::string Model::to_lp(const StateView* view) const {
    auto vname = [&](int id) { return vars_[id].name + "(t=" + std::to_string(vars_[id].stage) + ")"; };
    std::string s = maximize_ ? "Maximize\n" : "Minimize\n";
    std::string obj;
    for (int i = 0; i < num_vars(); ++i) {
        const Coef& c = vars_[i].obj;
        if (c.is_constant() && c.constant_value() == 0.0) continue;
        append_term(obj, c, vname(i), view, state_names_);
    }
    s += " obj: " + (obj.empty() ? std::string("0.0") : obj) + "\n";
    s += "Subject To\n";
    for (const Row& r : rows_) {
        std::string lhs;
        for (const auto& term : r.terms) append_term(lhs, term.second, vname(term.first), view, state_names_);
        const char* op = r.sense == Sense::Eq ? "=" : r.sense == Sense::Leq ? "<=" : ">=";
        s += " " + r.name + ": " + (lhs.empty() ? std::string("0.0") : lhs) + " " + op + " " +
             coef_text(r.rhs, view, state_names_) + "\n";
    }
    s += "Bounds\n";
    for (int i = 0; i < num_vars(); ++i)
        s += " " + coef_text(vars_[i].lb, view, state_names_) + " <= " + vname(i) + " <= " +
             coef_text(vars_[i].ub, view, state_names_) + "\n";
    s += "End\n";
    return s;
}

}  // namespace fsddp
