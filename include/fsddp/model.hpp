// Decision model: variables and rows of a multistage linear program whose coefficients may depend
// on the random state, and the inference of the resources (state variables of the LP).
//
// Architecture: the Python layer (DecisionProblem) builds a Model; compile_model (stagelp.hpp)
// turns it into one LP template per stage, and Sddp (sddp.hpp) trains value functions over the
// model's resources. Random data enter through Coef expressions over the named state variables of
// the process/lattice; they are evaluated per lattice node or per sampled state.
#pragma once

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fsddp/common.hpp"

namespace fsddp {

/// Read access to a realized state for coefficient evaluation.
struct StateView {
    virtual ~StateView() = default;
    /// Value of the state variable with the given id (as interned by Model::state_id).
    virtual double value(int state_id) const = 0;
    /// Expected value k stages ahead; throws if unavailable.
    virtual double expected(int state_id, int k) const = 0;
};

/// Immutable expression tree over named state variables (ids interned by the Model).
///
/// The tree is stored as a flat node array; children are indices into it and root() is the
/// result node. Leaves are constants, state variables (Var, printed rand(NAME)) and expected values
/// k stages ahead (Avg, printed avg(NAME,+k)). Combinators return new expressions; combining two
/// constant expressions folds them into one constant, so is_constant() expressions are cheap.
class Coef {
public:
    enum class Op { Const, Var, Avg, Add, Mul, Pow, Exp, Max, Min, Ind };
    /// One node of the tree.
    struct Node {
        Op op;
        double c = 0.0;   // Const value, Pow exponent, Ind threshold
        int id = -1;      // state id for Var/Avg
        int k = 0;        // stages ahead for Avg
        int a = -1, b = -1;   // children
    };

    Coef();   // constant 0
    static Coef constant(double c);
    /// The value of state variable state_id.
    static Coef var(int state_id);
    /// The expected value of state variable state_id stages_ahead stages ahead.
    static Coef avg(int state_id, int stages_ahead);

    Coef add(const Coef& o) const;
    Coef add(double c) const;
    Coef mul(const Coef& o) const;
    Coef mul(double c) const;
    Coef pow(double e) const;
    Coef exp() const;
    Coef max(const Coef& o) const;
    Coef min(const Coef& o) const;
    Coef ind(double threshold) const;   // 1 if value >= threshold else 0
    Coef neg() const { return mul(-1.0); }

    /// True when the expression contains no Var or Avg node.
    bool is_constant() const;
    double constant_value() const;      // throws if not constant
    /// Value at a realized state.
    double eval(const StateView& view) const;
    /// Text form, e.g. "2.0*rand(D)"; names maps state ids to names (missing names print as s<id>).
    std::string to_string(const std::vector<std::string>& names) const;

    const std::vector<Node>& nodes() const { return nodes_; }
    int root() const { return root_; }

private:
    std::vector<Node> nodes_;
    int root_ = -1;
    Coef combine(Op op, const Coef& o) const;
};

/// Sense of a row: ==, <= or >=.
enum class Sense { Eq, Leq, Geq };

/// A continuous decision variable of one stage. Bounds and the linear objective coefficient may be
/// random (Coef). Its stage and name are fixed by Model::add_var (the model's name index refers to
/// them) and must not be changed.
struct Var {
    int stage = 0;
    std::string name;
    Coef lb, ub, obj;                ///< add_var sets lb = -inf, ub = +inf (a free variable)
    bool report = true;              ///< value reported in solutions and simulations
};

/// A linear constraint sum_k coef_k x_{var_k} (sense) rhs. Its stage is the latest stage of its
/// variables; variables of earlier stages make them resources (state) of the stages in between.
struct Row {
    int stage = 0;
    std::string name;
    Sense sense = Sense::Eq;
    std::vector<std::pair<int, Coef>> terms;   // (var id, coefficient)
    Coef rhs;
    bool report = false;                       ///< dual reported in solutions and simulations (named rows)
};

/// Resources (state variables of the stage LPs) per stage.
///
/// A variable v of stage s that appears in a row of stage r > s carries its value from stage s to
/// stage r: it is a final resource of the stages s .. r-1 (its value leaves the stage) and an
/// initial resource of the stages s+1 .. r (its value enters the stage, fixed by the fixing rows of
/// the stage LP). Lists are in order of first appearance while scanning rows in creation order,
/// without duplicates; final_res[t] equals initial_res[t+1] element-wise.
struct ResourceInfo {
    std::vector<std::vector<int>> final_res;     // final_res[t]: var ids that are state leaving stage t
    std::vector<std::vector<int>> initial_res;   // initial_res[t] == final_res[t-1]; empty at t = 0
};

/// Container of variables, rows and the interned state variable names of a multistage LP.
///
/// Stages are 0 .. num_stages()-1 with num_stages() = maximum stage of a variable or row + 1.
/// Ids of variables and rows are their creation indices.
class Model {
public:
    explicit Model(std::string name = "DecisionProblem");

    const std::string& name() const { return name_; }
    void set_name(std::string n) { name_ = std::move(n); }
    /// Objective sense of the user's problem (the core always minimizes; see compile_model).
    bool maximize() const { return maximize_; }
    void set_maximize(bool m) { maximize_ = m; }

    int state_id(const std::string& name);              // interns
    int find_state_id(const std::string& name) const;   // -1 if unknown
    const std::vector<std::string>& state_names() const { return state_names_; }

    /// Adds a variable with bounds [lb, +inf) and objective 0 and returns its id. The default
    /// lb = -inf makes it free; lb = 0 makes it nonnegative. Empty name -> auto name "x_<k>" and
    /// report = false. Throws on duplicate (stage, name).
    int add_var(int stage, const std::string& name, double lb = -kInf);
    /// Adds a row and returns its id. Its stage is the maximum stage of its variables (stage_hint
    /// only for a row without terms). An empty name gives "c_<k>" and report = false.
    int add_row(int stage_hint, const std::string& name, Sense sense,
                std::vector<std::pair<int, Coef>> terms, Coef rhs);   // stage = max(var stages)

    Var& var(int id) { return vars_[id]; }
    const Var& var(int id) const { return vars_[id]; }
    Row& row(int id) { return rows_[id]; }
    const Row& row(int id) const { return rows_[id]; }
    int num_vars() const { return static_cast<int>(vars_.size()); }
    int num_rows() const { return static_cast<int>(rows_.size()); }
    int num_stages() const;
    /// Id of the variable (stage, name), -1 if absent; a hash lookup, so that building a model
    /// with n variables costs O(n) and not O(n^2).
    int find_var(int stage, const std::string& name) const;
    /// Ids of the variables (rows) of stage t in creation order.
    std::vector<int> vars_of_stage(int t) const;
    std::vector<int> rows_of_stage(int t) const;

    /// Resource inference (see ResourceInfo).
    ResourceInfo resources() const;
    /// LP text of the whole model: random coefficients evaluated at *view when given, otherwise
    /// printed as expressions with rand(NAME) placeholders.
    std::string to_lp(const StateView* view = nullptr) const;

private:
    std::string name_;
    bool maximize_ = false;
    std::vector<std::string> state_names_;
    std::vector<Var> vars_;
    std::vector<Row> rows_;
    std::unordered_map<std::string, int> var_index_;   // var_key(stage, name) -> id
};

}  // namespace fsddp
