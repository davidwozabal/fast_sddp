// pybind11 module "fast_sddp._fast_sddp": the C++ core exposed to the Python package.
//
// Architecture: this module is a thin layer over the headers in include/fsddp/; the user-facing
// API with its keyword vocabulary lives in python/fast_sddp/*.py, which builds a Model, a process
// and a Lattice through these bindings and drives an Sddp. Python-side names follow the C++ names
// except where noted (options of the stage LPs are flattened into SddpOptions as lp_*).
//
// Conventions: enums cross the boundary as strings (option values in lower case, as the Python
// layer reports them: optimizer options, autoregressive kinds and lattice distance measures;
// constraint senses as "==", "<=", ">="; the stop status in upper case), C++ exceptions surface as
// RuntimeError (std::out_of_range as IndexError). Every call that may start worker threads
// releases the GIL; the log sink re-acquires it.
//
// Arrays: large results are handed to numpy
// without copies. Data owned by a long-lived C++ object (lattice node values, probabilities and
// transitions) is returned as read-only views that keep the owning Python object alive; results
// created for the caller (simulations, sampled paths) are written into memory that numpy owns, or
// moved into a heap object that the array owns through a capsule. Inputs are read in place where
// the core only reads them during the call; a copy is made only where the core keeps the data.
//
// pybind11 registry: the module keeps a registry ("internals") of its own instead of sharing the
// one of other pybind11 extensions in the interpreter (matplotlib's, for example). A shared
// registry holds C++ containers that every module of the same key allocates and frees with its
// own operator new/delete, which differ as soon as one module uses another allocator or another
// C++ runtime. pybind11 derives the key from PYBIND11_BUILD_ABI; setup.py and CMakeLists.txt
// define it for every translation unit, the fallback below covers other builds.
#ifndef PYBIND11_BUILD_ABI
#define PYBIND11_BUILD_ABI "_fast_sddp"
#endif
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "fsddp/common.hpp"
#include "fsddp/horizon.hpp"
#include "fsddp/lattice.hpp"
#include "fsddp/model.hpp"
#include "fsddp/persist.hpp"
#include "fsddp/process.hpp"
#include "fsddp/sddp.hpp"
#include "fsddp/stagelp.hpp"

namespace py = pybind11;
using namespace fsddp;

namespace {

using DArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
using IArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

// ------------------------------------------------------------------------------ conversions

std::vector<double> to_vec(const DArray& a) {
    std::vector<double> v(static_cast<std::size_t>(a.size()));
    std::copy_n(a.data(), a.size(), v.data());
    return v;
}

std::vector<int> to_ivec(const IArray& a) {
    std::vector<int> v(static_cast<std::size_t>(a.size()));
    std::copy_n(a.data(), a.size(), v.data());
    return v;
}

// Row-major dim x dim matrix from a 2-D array (a 1-D array of length dim*dim is accepted too).
std::vector<double> to_matrix(const DArray& a, int dim, const char* what) {
    if (a.size() != static_cast<py::ssize_t>(dim) * dim)
        throw std::runtime_error(std::string(what) + ": expected a " + std::to_string(dim) + " x " + std::to_string(dim) +
                                 " matrix");
    return to_vec(a);
}

DArray vec1(const double* p, std::size_t n) {
    DArray out(static_cast<py::ssize_t>(n));
    std::copy_n(p, n, out.mutable_data());
    return out;
}

DArray vec1(const std::vector<double>& v) { return vec1(v.data(), v.size()); }

DArray vec2(const double* p, std::size_t rows, std::size_t cols) {
    DArray out({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)});
    std::copy_n(p, rows * cols, out.mutable_data());
    return out;
}

// Read-only numpy view of C-ordered data of the given shape. `owner` is the Python object that
// owns the memory; the array holds a reference to it, so the memory stays valid as long as the
// array lives. Nothing is copied.
template <class T>
py::array readonly_view(const T* data, std::vector<py::ssize_t> shape, py::handle owner) {
    py::ssize_t n = 1;
    for (py::ssize_t s : shape) n *= s;
    if (n == 0 || data == nullptr) return py::array(py::dtype::of<T>(), shape);   // nothing to share
    py::array a(py::dtype::of<T>(), std::move(shape), data, owner);
    py::detail::array_proxy(a.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
    return a;
}

// A coefficient given as a Python number (a constant) or a Coef. Numbers skip the creation of a
// Python Coef object, which is most of the cost of building a model with constant coefficients.
Coef coef_arg(py::handle h) {
    if (PyFloat_Check(h.ptr())) return Coef::constant(PyFloat_AS_DOUBLE(h.ptr()));
    if (PyLong_Check(h.ptr())) return Coef::constant(PyLong_AsDouble(h.ptr()));
    return h.cast<Coef>();
}

// Ids of the active cuts of a pool (with archived also the archived ones), oldest first.
std::vector<int> cut_ids(const CutPool& pool, bool archived) {
    std::vector<int> ids;
    for (int id = 0; id < pool.size(); ++id)
        if (pool.active(id) || (archived && pool.archived(id))) ids.push_back(id);
    std::sort(ids.begin(), ids.end(), [&](int a, int b) { return pool.serial(a) < pool.serial(b); });
    return ids;
}

// Seed 0 means "random": draw a non-zero seed from the random device.
std::uint64_t resolve_seed(std::uint64_t seed) {
    if (seed != 0) return seed;
    std::random_device rd;
    std::uint64_t s = (static_cast<std::uint64_t>(rd()) << 32) ^ rd();
    return s == 0 ? 1 : s;
}

Sense parse_sense(const std::string& s) {
    if (s == "==") return Sense::Eq;
    if (s == "<=") return Sense::Leq;
    if (s == ">=") return Sense::Geq;
    throw std::runtime_error("unknown constraint sense '" + s + "' (==, <=, >=)");
}

std::string sense_str(Sense t) {
    switch (t) {
        case Sense::Eq: return "==";
        case Sense::Leq: return "<=";
        case Sense::Geq: return ">=";
    }
    return "==";
}

AutoregressiveModel::Kind parse_kind(const std::string& s) {
    if (s == "linear") return AutoregressiveModel::Kind::Linear;
    if (s == "log") return AutoregressiveModel::Kind::Log;
    if (s == "multiplicative") return AutoregressiveModel::Kind::Multiplicative;
    if (s == "geometric") return AutoregressiveModel::Kind::Geometric;
    throw std::runtime_error("unknown autoregressive kind '" + s + "' (linear, log, multiplicative, geometric)");
}

Distance parse_distance(const std::string& s) {
    if (s == "squared") return Distance::Squared;
    if (s == "fourth") return Distance::Fourth;
    throw std::runtime_error("unknown distance measure '" + s + "' (squared, fourth)");
}

RiskType parse_risk(const std::string& s) {
    if (s == "expectation") return RiskType::Expectation;
    if (s == "nested_cvar") return RiskType::NestedCVaR;
    if (s == "worst_case") return RiskType::WorstCase;
    throw std::runtime_error("unknown risk measure '" + s + "' (expectation, nested_cvar, worst_case)");
}

std::string risk_str(RiskType t) {
    switch (t) {
        case RiskType::Expectation: return "expectation";
        case RiskType::NestedCVaR: return "nested_cvar";
        case RiskType::WorstCase: return "worst_case";
    }
    return "expectation";
}

// A summary row as a dict (keys as in SummaryRow, status as its upper-case name).
py::dict row_dict(const SummaryRow& r) {
    py::dict d;
    d["iteration"] = r.iteration;
    d["optimistic_bound"] = r.optimistic_bound;
    d["policy_value"] = r.policy_value;
    d["std_error"] = r.std_error;
    d["sample_size"] = r.sample_size;
    d["variance_ratio"] = r.variance_ratio;
    d["seconds"] = r.seconds;
    d["num_cuts"] = r.num_cuts;
    d["num_archived"] = r.num_archived;
    d["num_solves"] = r.num_solves;
    d["num_replay_solves"] = r.num_replay_solves;
    d["primal_delta"] = r.primal_delta;
    d["dual_delta"] = r.dual_delta;
    d["fresh_test"] = to_string(r.fresh_test);
    d["test_value"] = r.test_value;
    d["test_std_error"] = r.test_std_error;
    d["test_sample_size"] = r.test_sample_size;
    d["test_variance_ratio"] = r.test_variance_ratio;
    d["status"] = to_string(r.status);
    return d;
}

// A test of the convergence check as a dict (keys as in ConvergenceTest, the trigger as its
// upper-case name).
py::dict test_dict(const ConvergenceTest& t) {
    py::dict d;
    d["iteration"] = t.iteration;
    d["trigger"] = to_string(t.trigger);
    d["number"] = t.number;
    d["optimistic_bound"] = t.optimistic_bound;
    d["sample_size"] = t.sample_size;
    d["mean"] = t.mean;
    d["std_dev"] = t.std_dev;
    d["level"] = t.level;
    d["half_width"] = t.half_width;
    d["certified_gap"] = t.certified_gap;
    d["variance_ratio"] = t.variance_ratio;
    d["passed"] = t.passed;
    return d;
}

// ------------------------------------------------------------------------------ logging

// Log sink that forwards core messages to the Python logger "fast_sddp" (warning/info/debug). It
// takes the GIL itself, so it may be called from worker threads; during interpreter shutdown it
// drops messages.
void python_sink(int lvl, const std::string& msg) {
    if (!Py_IsInitialized()) return;
#if PY_VERSION_HEX >= 0x030D0000
    if (Py_IsFinalizing()) return;
#else
    if (_Py_IsFinalizing()) return;
#endif
    py::gil_scoped_acquire gil;
    try {
        // The logger is looked up once; the reference is never released (the interpreter may be
        // gone when static objects are destroyed).
        static PyObject* logger = py::module_::import("logging").attr("getLogger")("fast_sddp").release().ptr();
        const char* method = lvl == 0 ? "warning" : lvl == 1 ? "info" : "debug";
        py::handle(logger).attr(method)(msg);
    } catch (py::error_already_set& e) {
        (void)e;   // logging must never raise into the core
    }
}

// Sink installed at interpreter exit (worker threads must not call into Python any more).
void stderr_sink(int lvl, const std::string& msg) {
    std::fprintf(stderr, "%s%s\n", lvl == 0 ? "[WARN] " : lvl == 1 ? "[INFO] " : "[DEBUG] ", msg.c_str());
}

// ------------------------------------------------------------------------------ policy handle

// A policy that owns its optimizer (fsddp::Policy only references the Sddp), with the stop flag
// of its simulations (set by request_stop from the Python thread that caught KeyboardInterrupt).
struct PolicyHandle {
    std::shared_ptr<Sddp> sddp;
    std::shared_ptr<const MarkovProcess> process;
    std::shared_ptr<std::atomic<bool>> stop = std::make_shared<std::atomic<bool>>(false);
    Policy policy() const { return Policy(*sddp, process); }
};

// A horizon solver with the stop flag of its runs (set by request_stop from the Python thread
// that caught KeyboardInterrupt; the clairvoyant solutions and the lookahead policy share it).
struct HorizonHandle {
    std::shared_ptr<HorizonSolver> opt;
    std::shared_ptr<std::atomic<bool>> stop = std::make_shared<std::atomic<bool>>(false);
};

std::vector<std::string> var_names(const Model& m, const std::vector<int>& ids) {
    std::vector<std::string> out;
    for (int id : ids) out.push_back(m.var(id).name);
    return out;
}

// Names of the quantities of a stage-t Solution: (stored variables, rows with report, final
// resources), in the order of Solution::decisions, duals and shadow_prices / x_out.
py::tuple solution_names(const Model& m, const StageTemplate& tm) {
    std::vector<std::string> dec, duals;
    for (int id : tm.stored_vars) dec.push_back(m.var(id).name);
    for (int r : tm.stored_rows) duals.push_back(m.row(tm.model_rows[r]).name);
    return py::make_tuple(dec, duals, var_names(m, tm.final_res));
}

py::tuple solution_names(const Sddp& sddp, int t) { return solution_names(sddp.model(), sddp.templates()[t]); }

// The lp_* properties of an options class with a StageLpOptions member `lp`.
template <class O>
void lp_properties(py::class_<O>& cls) {
    cls.def_property("lp_scaling", [](const O& o) { return o.lp.scaling; }, [](O& o, bool v) { o.lp.scaling = v; })
        .def_property("lp_primal_tolerance", [](const O& o) { return o.lp.primal_tolerance; },
                      [](O& o, double v) { o.lp.primal_tolerance = v; })
        .def_property("lp_dual_tolerance", [](const O& o) { return o.lp.dual_tolerance; },
                      [](O& o, double v) { o.lp.dual_tolerance = v; })
        .def_property("lp_perturbation", [](const O& o) { return o.lp.perturbation; },
                      [](O& o, int v) { o.lp.perturbation = v; })
        .def_property("lp_steepest_edge", [](const O& o) { return o.lp.steepest_edge; },
                      [](O& o, bool v) { o.lp.steepest_edge = v; })
        .def_property("lp_coefficient_rounding", [](const O& o) { return o.lp.coefficient_rounding; },
                      [](O& o, double v) { o.lp.coefficient_rounding = v; })
        .def_property("lp_max_simplex_iterations", [](const O& o) { return o.lp.max_simplex_iterations; },
                      [](O& o, int v) { o.lp.max_simplex_iterations = v; })
        .def_property("lp_log_level", [](const O& o) { return o.lp.log_level; }, [](O& o, int v) { o.lp.log_level = v; });
}

// A Solution as the tuple of Policy.solve: (decisions, duals, shadow prices, x_out, stage
// objective, objective), arrays in the order of solution_names.
py::tuple solution_tuple(const Solution& sol) {
    return py::make_tuple(vec1(sol.decisions), vec1(sol.duals), vec1(sol.shadow_prices), vec1(sol.x_out),
                          sol.stage_objective, sol.objective);
}

// Paths (n, T_paths, dim) as a contiguous (n, Tn, dim) block: the array itself when T_paths == Tn,
// otherwise the first Tn stages of every path copied into buf.
const double* path_block(const DArray& paths, int Tn, int dim, std::vector<double>& buf, const char* what) {
    if (paths.ndim() != 3) throw std::runtime_error(std::string(what) + ": paths must be a 3-D array (n, T, dim)");
    if (paths.shape(2) != dim)
        throw std::runtime_error(std::string(what) + ": last dimension differs from the number of state variables");
    const int n = static_cast<int>(paths.shape(0));
    const int Tp = static_cast<int>(paths.shape(1));
    if (Tn > Tp) throw std::runtime_error(format("%s: the paths have %d stages, %d are needed", what, Tp, Tn));
    if (Tn == Tp) return paths.data();
    buf.resize(static_cast<std::size_t>(n) * Tn * dim);
    for (int p = 0; p < n; ++p)
        std::copy_n(paths.data() + static_cast<std::size_t>(p) * Tp * dim, static_cast<std::size_t>(Tn) * dim,
                    buf.data() + static_cast<std::size_t>(p) * Tn * dim);
    return buf.data();
}

// A simulation for Python without copying its values: {"N", "T", "decision_names", "dual_names",
// "shadow_names", "state_names", "block"}, where block is a float64 array (series, N, T) over
// Simulation::data (series order: stage objectives, decisions, duals, shadow prices, states). The
// Simulation is moved to the heap and deleted when the last array using it is gone.
py::dict simulation_result(Simulation&& sim) {
    const py::ssize_t S = sim.num_series(), N = sim.N, T = sim.T;
    py::dict d;
    d["N"] = sim.N;
    d["T"] = sim.T;
    d["decision_names"] = sim.decision_names;
    d["dual_names"] = sim.dual_names;
    d["shadow_names"] = sim.shadow_names;
    d["state_names"] = sim.state_names;
    if (sim.data.empty()) {
        d["block"] = DArray({S, N, T});
        return d;
    }
    auto* heap = new Simulation(std::move(sim));
    py::capsule owner(heap, [](void* p) { delete static_cast<Simulation*>(p); });
    d["block"] = py::array(py::dtype::of<double>(), std::vector<py::ssize_t>{S, N, T}, heap->data.data(), owner);
    return d;
}

// Lattice from raw arrays (node values per stage, optional root weights, forward transitions as
// CSR triples of weights); finalize() normalises and prunes, validate() checks the result.
std::shared_ptr<Lattice> lattice_from_arrays(int T, int dim, std::vector<std::string> names, std::vector<int> K,
                                             const std::vector<DArray>& values, const DArray& root_prob,
                                             const std::vector<std::tuple<IArray, IArray, DArray>>& fwd,
                                             const DArray& distance_weights) {
    auto l = std::make_shared<Lattice>();
    l->T = T;
    l->dim = dim;
    l->names = std::move(names);
    l->K = std::move(K);
    if (T < 1 || dim < 1) throw std::runtime_error("Lattice.from_arrays: T and dim must be positive");
    if (static_cast<int>(l->K.size()) != T || static_cast<int>(values.size()) != T)
        throw std::runtime_error("Lattice.from_arrays: K and values must have T entries");
    for (int k : l->K)
        if (k < 1) throw std::runtime_error("Lattice.from_arrays: every stage needs at least one node");
    if (root_prob.size() != 0 && root_prob.size() != l->K[0])
        throw std::runtime_error("Lattice.from_arrays: root_prob must have K[0] entries");
    if (static_cast<int>(fwd.size()) < T - 1) throw std::runtime_error("Lattice.from_arrays: fwd must have T-1 entries");
    l->x.resize(T);
    for (int t = 0; t < T; ++t) l->x[t] = to_vec(values[t]);
    l->prob.assign(T, {});
    l->prob[0] = to_vec(root_prob);
    l->fwd.resize(T);
    for (int t = 0; t + 1 < T; ++t) {
        l->fwd[t].ptr = to_ivec(std::get<0>(fwd[t]));
        l->fwd[t].idx = to_ivec(std::get<1>(fwd[t]));
        l->fwd[t].val = to_vec(std::get<2>(fwd[t]));
    }
    l->fwd[T - 1].ptr.assign(l->K[T - 1] + 1, 0);
    l->distance_weights = to_vec(distance_weights);
    l->finalize();
    l->validate();
    return l;
}

// (ptr, idx, val, shared_rows) of a CSR matrix, the arrays as read-only views kept alive by owner
// (the Python lattice); shared_rows is -1 for a general matrix and the row count of a shared one
// (ptr == [0, n]: the one stored row is every row).
py::tuple csr_tuple(const Csr& c, py::handle owner) {
    return py::make_tuple(readonly_view(c.ptr.data(), {static_cast<py::ssize_t>(c.ptr.size())}, owner),
                          readonly_view(c.idx.data(), {static_cast<py::ssize_t>(c.idx.size())}, owner),
                          readonly_view(c.val.data(), {static_cast<py::ssize_t>(c.val.size())}, owner),
                          c.shared_rows);
}

void check_stage(const Lattice& l, int t) {
    if (t < 0 || t >= l.T) throw py::index_error("stage " + std::to_string(t) + " out of range");
}

}  // namespace

PYBIND11_MODULE(_fast_sddp, m) {
    m.doc() = "C++ core of fast-sddp: processes, lattices, models, SDDP and policies";
    // A simulation stopped through Policy.request_stop (a subclass of RuntimeError).
    py::register_exception<SimulationInterrupted>(m, "SimulationInterrupted", PyExc_RuntimeError);

    // --------------------------------------------------------------------------- logging
    Log::sink = python_sink;
    m.def("set_log_level", [](int level) { Log::level = level; },
          "Core log level: 0 warnings only, 1 info, 2 debug (messages go to the Python logger 'fast_sddp').");
    m.def("get_log_level", []() { return Log::level; });
    // Detach the sink before the interpreter shuts down (worker threads must not call into Python).
    py::module_::import("atexit").attr("register")(py::cpp_function([]() { Log::sink = stderr_sink; }));

    // --------------------------------------------------------------------------- Coef
    py::class_<Coef>(m, "Coef")
        .def(py::init<>())
        .def_static("constant", &Coef::constant)
        .def_static("var", &Coef::var)
        .def_static("avg", &Coef::avg)
        .def("add", py::overload_cast<const Coef&>(&Coef::add, py::const_))
        .def("add", py::overload_cast<double>(&Coef::add, py::const_))
        .def("mul", py::overload_cast<const Coef&>(&Coef::mul, py::const_))
        .def("mul", py::overload_cast<double>(&Coef::mul, py::const_))
        .def("pow", &Coef::pow)
        .def("exp", &Coef::exp)
        .def("max", &Coef::max)
        .def("min", &Coef::min)
        .def("ind", &Coef::ind)
        .def("neg", &Coef::neg)
        .def("is_constant", &Coef::is_constant)
        .def("constant_value", &Coef::constant_value)
        .def("to_string", &Coef::to_string, py::arg("names") = std::vector<std::string>{})
        .def("__repr__", [](const Coef& c) { return "Coef(" + c.to_string({}) + ")"; });

    // --------------------------------------------------------------------------- Model
    // Stage and name are fixed when the variable is added (the model's name index refers to them).
    py::class_<Var>(m, "Var")
        .def_readonly("stage", &Var::stage)
        .def_readonly("name", &Var::name)
        .def_readwrite("lb", &Var::lb)
        .def_readwrite("ub", &Var::ub)
        .def_readwrite("obj", &Var::obj)
        .def_readwrite("report", &Var::report);

    py::class_<Row>(m, "Row")
        .def_readwrite("stage", &Row::stage)
        .def_readwrite("name", &Row::name)
        .def_property("sense", [](const Row& r) { return sense_str(r.sense); },
                      [](Row& r, const std::string& s) { r.sense = parse_sense(s); })
        .def_readwrite("terms", &Row::terms)
        .def_readwrite("rhs", &Row::rhs)
        .def_readwrite("report", &Row::report);

    py::class_<Model, std::shared_ptr<Model>>(m, "Model")
        .def(py::init<std::string>(), py::arg("name") = "DecisionProblem")
        .def_property("name", &Model::name, &Model::set_name)
        .def_property("maximize", &Model::maximize, &Model::set_maximize)
        .def("state_id", &Model::state_id)
        .def("find_state_id", &Model::find_state_id)
        .def_property_readonly("state_names", &Model::state_names)
        // Adds a variable and sets the attributes that are not None in the same call (lb, ub, obj:
        // a number or a Coef). Returns the id.
        .def("add_var", [](Model& mo, int stage, const std::string& name, py::handle lb, py::handle ub,
                           py::handle obj, py::handle report) {
                 const int id = mo.add_var(stage, name);
                 Var& v = mo.var(id);
                 if (!lb.is_none()) v.lb = coef_arg(lb);
                 if (!ub.is_none()) v.ub = coef_arg(ub);
                 if (!obj.is_none()) v.obj = coef_arg(obj);
                 if (!report.is_none()) v.report = report.cast<bool>();
                 return id;
             }, py::arg("stage"), py::arg("name") = "", py::arg("lb") = py::none(), py::arg("ub") = py::none(),
             py::arg("obj") = py::none(), py::arg("report") = py::none())
        // Adds len(names) variables of one stage (empty names: unnamed); returns the first id (the
        // ids are consecutive).
        .def("add_vars", [](Model& mo, int stage, const std::vector<std::string>& names, py::handle report) {
                 const int first = mo.num_vars();
                 for (const std::string& n : names) {
                     const int id = mo.add_var(stage, n);
                     if (!report.is_none()) mo.var(id).report = report.cast<bool>();
                 }
                 return first;
             }, py::arg("stage"), py::arg("names"), py::arg("report") = py::none())
        // Sets attribute attr ("lb", "ub" or "obj") of the variables ids[k] to values[k]
        // (numbers or Coefs) in one call.
        .def("set_var_attr", [](Model& mo, const std::vector<int>& ids, const std::string& attr, py::sequence values) {
                 if (static_cast<std::size_t>(py::len(values)) != ids.size())
                     throw std::runtime_error("set_var_attr: one value per variable expected");
                 Coef Var::*field = attr == "lb" ? &Var::lb : attr == "ub" ? &Var::ub
                                  : attr == "obj" ? &Var::obj : nullptr;
                 if (!field) throw std::runtime_error("set_var_attr: unknown attribute '" + attr + "'");
                 for (std::size_t k = 0; k < ids.size(); ++k) {
                     if (ids[k] < 0 || ids[k] >= mo.num_vars()) throw py::index_error("variable id out of range");
                     mo.var(ids[k]).*field = coef_arg(values[k]);
                 }
             }, py::arg("ids"), py::arg("attr"), py::arg("values"))
        // Adds a row sum_k coefs[k] x[var_ids[k]] (sense) rhs; coefficients and rhs are numbers or
        // Coefs. Returns the row id.
        .def("add_row", [](Model& mo, int stage_hint, const std::string& name, const std::string& sense,
                           const std::vector<int>& var_ids, py::sequence coefs, py::handle rhs) {
                 if (static_cast<std::size_t>(py::len(coefs)) != var_ids.size())
                     throw std::runtime_error("add_row: one coefficient per variable expected");
                 std::vector<std::pair<int, Coef>> terms;
                 terms.reserve(var_ids.size());
                 for (std::size_t k = 0; k < var_ids.size(); ++k) terms.emplace_back(var_ids[k], coef_arg(coefs[k]));
                 return mo.add_row(stage_hint, name, parse_sense(sense), std::move(terms), coef_arg(rhs));
             }, py::arg("stage_hint"), py::arg("name"), py::arg("sense"), py::arg("var_ids"), py::arg("coefs"),
             py::arg("rhs"))
        // Adds the rows of a sparse matrix in CSR form (ptr, var ids, numeric values): row r has the
        // terms ptr[r] .. ptr[r+1]-1, the sense senses[r] and the right-hand side rhs[r] (a number or
        // a Coef); names may be empty strings (unnamed rows). Returns the id of the first row.
        .def("add_rows", [](Model& mo, const std::vector<std::string>& senses, const IArray& ptr, const IArray& var_ids,
                            const DArray& vals, py::sequence rhs, const std::vector<std::string>& names) {
                 const std::size_t m = senses.size();
                 if (static_cast<std::size_t>(ptr.size()) != m + 1 || static_cast<std::size_t>(py::len(rhs)) != m ||
                     names.size() != m || var_ids.size() != vals.size())
                     throw std::runtime_error("add_rows: inconsistent CSR arrays");
                 const int* p = ptr.data();
                 const int* id = var_ids.data();
                 const double* v = vals.data();
                 if (p[0] != 0 || static_cast<py::ssize_t>(p[m]) != var_ids.size()) throw std::runtime_error("add_rows: inconsistent CSR arrays");
                 const int first = mo.num_rows();
                 for (std::size_t r = 0; r < m; ++r) {
                     if (p[r + 1] < p[r]) throw std::runtime_error("add_rows: row pointers must not decrease");
                     std::vector<std::pair<int, Coef>> terms;
                     terms.reserve(p[r + 1] - p[r]);
                     for (int e = p[r]; e < p[r + 1]; ++e) terms.emplace_back(id[e], Coef::constant(v[e]));
                     mo.add_row(0, names[r], parse_sense(senses[r]), std::move(terms), coef_arg(rhs[r]));
                 }
                 return first;
             }, py::arg("senses"), py::arg("ptr"), py::arg("var_ids"), py::arg("vals"), py::arg("rhs"), py::arg("names"))
        // Numeric coefficients of row id: (var ids, values); None when a coefficient is random.
        .def("row_constant_terms", [](const Model& mo, int id) -> py::object {
                 if (id < 0 || id >= mo.num_rows()) throw py::index_error("row id out of range");
                 const Row& r = mo.row(id);
                 std::vector<int> ids;
                 std::vector<double> vals;
                 for (const auto& [v, c] : r.terms) {
                     if (!c.is_constant()) return py::none();
                     ids.push_back(v);
                     vals.push_back(c.constant_value());
                 }
                 return py::make_tuple(ids, vals);
             }, py::arg("id"))
        .def("var", [](Model& mo, int id) -> Var& {
                 if (id < 0 || id >= mo.num_vars()) throw py::index_error("variable id out of range");
                 return mo.var(id);
             }, py::return_value_policy::reference_internal)
        .def("row", [](Model& mo, int id) -> Row& {
                 if (id < 0 || id >= mo.num_rows()) throw py::index_error("row id out of range");
                 return mo.row(id);
             }, py::return_value_policy::reference_internal)
        .def_property_readonly("num_vars", &Model::num_vars)
        .def_property_readonly("num_rows", &Model::num_rows)
        .def_property_readonly("num_stages", &Model::num_stages)
        .def("find_var", &Model::find_var)
        .def("vars_of_stage", &Model::vars_of_stage)
        .def("rows_of_stage", &Model::rows_of_stage)
        .def("resources", [](const Model& mo) {
            ResourceInfo r = mo.resources();
            return py::make_tuple(r.final_res, r.initial_res);
        })
        .def("to_lp", [](const Model& mo) { return mo.to_lp(nullptr); })
        .def("copy", [](const Model& mo) { return std::make_shared<Model>(mo); });

    // --------------------------------------------------------------------------- distributions
    py::class_<Distribution, std::shared_ptr<Distribution>>(m, "Distribution")
        .def_property_readonly("dim", &Distribution::dim)
        .def("sample", [](const Distribution& d, int sample_size, std::uint64_t seed) {
                 const int n = sample_size;
                 if (n < 0) throw std::runtime_error("sample: negative sample size");
                 const int dim = d.dim();
                 DArray out({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(dim)});
                 double* buf = out.mutable_data();
                 {
                     py::gil_scoped_release release;
                     Rng rng = make_rng(resolve_seed(seed), 0, 0);
                     for (int i = 0; i < n; ++i) d.sample(buf + static_cast<std::size_t>(i) * dim, rng);
                 }
                 return out;
             }, py::arg("sample_size"), py::arg("seed") = 0)
        .def("mean", [](const Distribution& d) {
            std::vector<double> out(d.dim());
            d.mean(out.data());
            return vec1(out);
        });

    py::class_<ConstantDist, Distribution, std::shared_ptr<ConstantDist>>(m, "ConstantDist")
        .def(py::init([](const DArray& v) { return std::make_shared<ConstantDist>(to_vec(v)); }), py::arg("values"));

    py::class_<UniformDist, Distribution, std::shared_ptr<UniformDist>>(m, "UniformDist")
        .def(py::init([](const DArray& low, const DArray& high) {
                 return std::make_shared<UniformDist>(to_vec(low), to_vec(high));
             }), py::arg("low"), py::arg("high"));

    py::class_<NormalDist, Distribution, std::shared_ptr<NormalDist>>(m, "NormalDist")
        .def(py::init([](const DArray& mean, const DArray& cov) {
                 const int n = static_cast<int>(mean.size());
                 return std::make_shared<NormalDist>(to_vec(mean), to_matrix(cov, n, "NormalDist covariance"));
             }), py::arg("mean"), py::arg("cov"))
        .def_static("diagonal", [](const DArray& mean, const DArray& sd) {
            return std::make_shared<NormalDist>(NormalDist::diagonal(to_vec(mean), to_vec(sd)));
        }, py::arg("mean"), py::arg("std"));

    py::class_<LognormalDist, Distribution, std::shared_ptr<LognormalDist>>(m, "LognormalDist")
        .def(py::init([](const DArray& log_mean, const DArray& log_cov) {
                 const int n = static_cast<int>(log_mean.size());
                 return std::make_shared<LognormalDist>(to_vec(log_mean), to_matrix(log_cov, n, "LognormalDist covariance"));
             }), py::arg("log_mean"), py::arg("log_cov"));

    py::class_<EmpiricalDist, Distribution, std::shared_ptr<EmpiricalDist>>(m, "EmpiricalDist")
        .def(py::init([](const DArray& data, bool bootstrap) {
                 if (data.ndim() != 2) throw std::runtime_error("EmpiricalDist: data must be a 2-D array (n, dim)");
                 return std::make_shared<EmpiricalDist>(to_vec(data), static_cast<int>(data.shape(1)), bootstrap);
             }), py::arg("data"), py::arg("bootstrap") = true);

    py::class_<StudentTDist, Distribution, std::shared_ptr<StudentTDist>>(m, "StudentTDist")
        .def(py::init([](const DArray& location, const DArray& loadings, const DArray& degrees_of_freedom) {
                 if (loadings.ndim() != 2 || loadings.shape(0) != location.size() ||
                     loadings.shape(1) != degrees_of_freedom.size())
                     throw std::runtime_error("StudentTDist: loadings must be a (dim, number of degrees of freedom) matrix");
                 return std::make_shared<StudentTDist>(to_vec(location), to_vec(loadings), to_vec(degrees_of_freedom));
             }), py::arg("location"), py::arg("loadings"), py::arg("degrees_of_freedom"))
        .def_static("multivariate", [](const DArray& location, const DArray& scale, const DArray& correlation,
                                       const DArray& degrees_of_freedom) {
            return std::make_shared<StudentTDist>(StudentTDist::multivariate(
                to_vec(location), to_vec(scale),
                to_matrix(correlation, static_cast<int>(location.size()), "StudentTDist correlation"),
                to_vec(degrees_of_freedom)));
        }, py::arg("location"), py::arg("scale"), py::arg("correlation"), py::arg("degrees_of_freedom"))
        .def_static("diagonal", [](const DArray& location, const DArray& scale, const DArray& degrees_of_freedom) {
            return std::make_shared<StudentTDist>(
                StudentTDist::diagonal(to_vec(location), to_vec(scale), to_vec(degrees_of_freedom)));
        }, py::arg("location"), py::arg("scale"), py::arg("degrees_of_freedom"))
        .def_static("reduced", [](const DArray& location, const DArray& scale, const DArray& degrees_of_freedom,
                                  const DArray& components) {
            if (components.ndim() != 2) throw std::runtime_error("StudentTDist: components must be a 2-D array (k, dim)");
            return std::make_shared<StudentTDist>(
                StudentTDist::reduced(to_vec(location), to_vec(scale), to_vec(degrees_of_freedom), to_vec(components)));
        }, py::arg("location"), py::arg("scale"), py::arg("degrees_of_freedom"), py::arg("components"));

    py::class_<GaussianCopula, Distribution, std::shared_ptr<GaussianCopula>>(m, "GaussianCopula")
        .def(py::init([](const DArray& data, const DArray& rank_correlation) {
                 if (data.ndim() != 2) throw std::runtime_error("GaussianCopula: data must be a 2-D array (n, dim)");
                 const int dim = static_cast<int>(data.shape(1));
                 return std::make_shared<GaussianCopula>(to_vec(data), dim,
                                                         to_matrix(rank_correlation, dim, "GaussianCopula rank correlation"));
             }), py::arg("data"), py::arg("rank_correlation"))
        .def("normal_correlation", [](const GaussianCopula& c) {
            return vec2(c.normal_correlation().data(), c.dim(), c.dim());
        });

    py::class_<CombinedDist, Distribution, std::shared_ptr<CombinedDist>>(m, "CombinedDist")
        .def(py::init([](std::vector<std::shared_ptr<Distribution>> distributions) {
                 return std::make_shared<CombinedDist>(std::move(distributions));
             }), py::arg("distributions"));

    // --------------------------------------------------------------------------- processes
    py::class_<MarkovProcess, std::shared_ptr<MarkovProcess>>(m, "MarkovProcess")
        .def_property_readonly("num_stages", &MarkovProcess::num_stages)
        .def_property_readonly("dim", &MarkovProcess::dim)
        .def_property_readonly("names", &MarkovProcess::names)
        .def_property_readonly("is_stagewise_independent", &MarkovProcess::is_stagewise_independent)
        .def("sample_paths", [](const MarkovProcess& p, int sample_size, std::uint64_t seed) {
                 const int n = sample_size;
                 if (n < 0) throw std::runtime_error("sample_paths: negative number of paths");
                 // The paths are written straight into the array (no intermediate buffer).
                 const std::size_t len = static_cast<std::size_t>(p.num_stages()) * p.dim();
                 DArray out({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(p.num_stages()),
                             static_cast<py::ssize_t>(p.dim())});
                 double* buf = out.mutable_data();
                 {
                     py::gil_scoped_release release;
                     Rng rng = make_rng(resolve_seed(seed), 0, 0);
                     for (int i = 0; i < n; ++i) p.sample_path(buf + i * len, rng);
                 }
                 return out;
             }, py::arg("sample_size"), py::arg("seed") = 0)
        .def("expected_next", [](const MarkovProcess& p, int t, const DArray& x) -> py::object {
            if (x.size() != p.dim()) throw std::runtime_error("expected_next: state has wrong dimension");
            std::vector<double> out(p.dim());
            if (!p.expected_next(t, x.data(), out.data())) return py::none();
            return vec1(out);
        })
        // (n, dim) arrays: E[x_{t+k} | x_t = x] for k = 1 .. n, and E[x_s] for s = 0 .. n-1.
        .def("expected_ahead", [](const MarkovProcess& p, int t, const DArray& x, int n) -> py::object {
            if (x.size() != p.dim()) throw std::runtime_error("expected_ahead: state has wrong dimension");
            if (n < 0) throw std::invalid_argument("expected_ahead: stages_ahead must be non-negative");
            py::array_t<double> out({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(p.dim())});
            if (!p.expected_ahead(t, x.data(), n, out.mutable_data())) return py::none();
            return std::move(out);
        }, py::arg("stage"), py::arg("state"), py::arg("stages_ahead"))
        .def("expected_path", [](const MarkovProcess& p, int n) -> py::object {
            if (n < 0) throw std::invalid_argument("expected_path: num_stages must be non-negative");
            py::array_t<double> out({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(p.dim())});
            if (!p.expected_path(n, out.mutable_data())) return py::none();
            return std::move(out);
        }, py::arg("num_stages"));

    using ArParams = std::tuple<DArray, DArray, std::shared_ptr<Distribution>>;
    py::class_<AutoregressiveModel, MarkovProcess, std::shared_ptr<AutoregressiveModel>>(m, "AutoregressiveModel")
        .def(py::init([](int num_stages, std::vector<std::string> names, const std::string& kind,
                         const std::vector<ArParams>& params, int initial_season, std::optional<DArray> initial_state,
                         std::shared_ptr<Distribution> initial_dist) {
                 std::vector<AutoregressiveModel::Params> ps;
                 for (const auto& p : params) {
                     AutoregressiveModel::Params q;
                     q.a = to_vec(std::get<0>(p));
                     q.A = to_matrix(std::get<1>(p), static_cast<int>(q.a.size()), "AutoregressiveModel A");
                     q.eps = std::get<2>(p);
                     ps.push_back(std::move(q));
                 }
                 return std::make_shared<AutoregressiveModel>(
                     num_stages, std::move(names), parse_kind(kind), std::move(ps), initial_season,
                     initial_state ? to_vec(*initial_state) : std::vector<double>{}, initial_dist);
             }), py::arg("num_stages"), py::arg("names"), py::arg("kind"), py::arg("params"), py::arg("initial_season") = 0,
             py::arg("initial_state") = py::none(), py::arg("initial_dist") = py::none());

    py::class_<IndependentProcess, MarkovProcess, std::shared_ptr<IndependentProcess>>(m, "IndependentProcess")
        .def(py::init([](int num_stages, std::vector<std::string> names,
                         std::vector<std::shared_ptr<Distribution>> distributions, int initial_season,
                         std::optional<DArray> initial_state, std::shared_ptr<Distribution> initial_dist) {
                 return std::make_shared<IndependentProcess>(
                     num_stages, std::move(names), std::move(distributions), initial_season,
                     initial_state ? to_vec(*initial_state) : std::vector<double>{}, initial_dist);
             }), py::arg("num_stages"), py::arg("names"), py::arg("distributions"), py::arg("initial_season") = 0,
             py::arg("initial_state") = py::none(), py::arg("initial_dist") = py::none());

    // Parameter set (c, C, eps) of a state space model; C is an (outputs, hidden dimension) matrix.
    using SsmParams = std::tuple<DArray, DArray, std::shared_ptr<Distribution>>;
    py::class_<StateSpaceModel, MarkovProcess, std::shared_ptr<StateSpaceModel>>(m, "StateSpaceModel")
        .def(py::init([](std::shared_ptr<MarkovProcess> hidden, std::vector<std::string> names,
                         const std::vector<SsmParams>& params, std::vector<bool> geometric, bool expose_hidden,
                         int initial_season, std::optional<DArray> initial_output, std::shared_ptr<Distribution> initial_dist) {
                 if (!hidden) throw std::runtime_error("StateSpaceModel: the hidden process is None");
                 std::vector<StateSpaceModel::Params> ps;
                 for (const auto& p : params) {
                     StateSpaceModel::Params q;
                     q.c = to_vec(std::get<0>(p));
                     const DArray& C = std::get<1>(p);
                     if (C.ndim() != 2 || C.shape(0) != static_cast<py::ssize_t>(names.size()) || C.shape(1) != hidden->dim())
                         throw std::runtime_error("StateSpaceModel: output matrix must have shape (" +
                                                  std::to_string(names.size()) + ", " + std::to_string(hidden->dim()) + ")");
                     q.C = to_vec(C);
                     q.eps = std::get<2>(p);
                     ps.push_back(std::move(q));
                 }
                 return std::make_shared<StateSpaceModel>(
                     hidden, std::move(names), std::move(ps), std::move(geometric), expose_hidden, initial_season,
                     initial_output ? to_vec(*initial_output) : std::vector<double>{}, initial_dist);
             }), py::arg("hidden"), py::arg("names"), py::arg("params"), py::arg("geometric"), py::arg("expose_hidden"),
             py::arg("initial_season") = 0, py::arg("initial_output") = py::none(), py::arg("initial_dist") = py::none());

    py::class_<CombinedProcess, MarkovProcess, std::shared_ptr<CombinedProcess>>(m, "CombinedProcess")
        .def(py::init([](const std::vector<std::shared_ptr<MarkovProcess>>& processes) {
                 return std::make_shared<CombinedProcess>(
                     std::vector<std::shared_ptr<const MarkovProcess>>(processes.begin(), processes.end()));
             }), py::arg("processes"));

    py::class_<TimeSeriesSample, MarkovProcess, std::shared_ptr<TimeSeriesSample>>(m, "TimeSeriesSample")
        .def(py::init([](const DArray& data, std::vector<std::string> names) {
                 if (data.ndim() != 3) throw std::runtime_error("TimeSeriesSample: data must be a 3-D array (n, T, dim)");
                 if (data.shape(2) != static_cast<py::ssize_t>(names.size()))
                     throw std::runtime_error("TimeSeriesSample: last dimension of data differs from the number of names");
                 return std::make_shared<TimeSeriesSample>(to_vec(data), static_cast<int>(data.shape(0)),
                                                           static_cast<int>(data.shape(1)), std::move(names));
             }), py::arg("data"), py::arg("names"))
        .def("set_bootstrap", &TimeSeriesSample::set_bootstrap)
        .def_property_readonly("num_paths", &TimeSeriesSample::num_paths)
        .def("path", [](const TimeSeriesSample& s, int i) {
            if (i < 0 || i >= s.num_paths()) throw py::index_error("path index out of range");
            return vec2(s.path(i), s.num_stages(), s.dim());
        });

    // --------------------------------------------------------------------------- lattice
    py::class_<Lattice, std::shared_ptr<Lattice>>(m, "Lattice")
        .def_readonly("T", &Lattice::T)
        .def_readonly("dim", &Lattice::dim)
        .def_readonly("names", &Lattice::names)
        .def_readonly("K", &Lattice::K)
        .def_property_readonly("distance_weights", [](const Lattice& l) { return vec1(l.distance_weights); })
        // Node values (K_t, dim), probabilities (K_t), transitions and posteriors (CSR) of stage t:
        // read-only views of the lattice's own arrays (the lattice is immutable from Python).
        .def("values", [](py::object self, int t) {
            const Lattice& l = self.cast<const Lattice&>();
            check_stage(l, t);
            return readonly_view(l.x[t].data(), {l.K[t], l.dim}, self);
        })
        .def("prob", [](py::object self, int t) {
            const Lattice& l = self.cast<const Lattice&>();
            check_stage(l, t);
            return readonly_view(l.prob[t].data(), {static_cast<py::ssize_t>(l.prob[t].size())}, self);
        })
        .def("transitions", [](py::object self, int t) {
            const Lattice& l = self.cast<const Lattice&>();
            check_stage(l, t);
            return csr_tuple(l.fwd[t], self);
        })
        .def("posteriors", [](py::object self, int t) {
            const Lattice& l = self.cast<const Lattice&>();
            check_stage(l, t);
            return csr_tuple(l.bwd[t], self);
        })
        .def("nearest", [](const Lattice& l, int t, const DArray& v) {
            check_stage(l, t);
            if (v.size() != l.dim) throw std::runtime_error("nearest: state has wrong dimension");
            return l.nearest(t, v.data());
        })
        .def("global_index", [](const Lattice& l, int t, int i) {
            check_stage(l, t);
            if (i < 0 || i >= l.K[t]) throw py::index_error("node index out of range");
            return l.global_index(t, i);
        })
        .def_property_readonly("num_nodes", &Lattice::num_nodes)
        // Node indices of n sampled paths, (n, T) int32.
        .def("sample_paths", [](const Lattice& l, int n, std::uint64_t seed) {
                 if (n < 0) throw std::runtime_error("sample_paths: negative number of paths");
                 IArray out({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(l.T)});
                 int* buf = out.mutable_data();
                 {
                     py::gil_scoped_release release;
                     Rng rng = make_rng(resolve_seed(seed), 0, 0);
                     for (int i = 0; i < n; ++i) l.sample_path(buf + static_cast<std::size_t>(i) * l.T, rng);
                 }
                 return out;
             }, py::arg("sample_size"), py::arg("seed") = 0)
        // Node values along n sampled paths, (n, num_stages, dim): the same draws as sample_paths
        // with the same seed, written straight into the array.
        .def("sample_values", [](const Lattice& l, int n, int num_stages, std::uint64_t seed) {
                 if (n < 0) throw std::runtime_error("sample_values: negative number of paths");
                 if (num_stages < 1 || num_stages > l.T) throw std::runtime_error("sample_values: stages out of range");
                 const int dim = l.dim;
                 DArray out({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(num_stages), static_cast<py::ssize_t>(dim)});
                 double* buf = out.mutable_data();
                 {
                     py::gil_scoped_release release;
                     Rng rng = make_rng(resolve_seed(seed), 0, 0);
                     std::vector<int> nodes(l.T);
                     for (int i = 0; i < n; ++i) {
                         l.sample_path(nodes.data(), rng);
                         double* row = buf + static_cast<std::size_t>(i) * num_stages * dim;
                         for (int t = 0; t < num_stages; ++t) std::copy_n(l.node(t, nodes[t]), dim, row + t * dim);
                     }
                 }
                 return out;
             }, py::arg("sample_size"), py::arg("num_stages"), py::arg("seed") = 0)
        .def("expected", [](const Lattice& l, int t, int i, int k) {
            check_stage(l, t);
            if (i < 0 || i >= l.K[t]) throw py::index_error("node index out of range");
            if (k < 1 || t + k > l.T - 1) throw py::index_error("expected: horizon out of range");
            std::vector<double> out(l.dim);
            l.expected(t, i, k, out.data());
            return vec1(out);
        })
        // Binary lattice files (persist.hpp); the GIL is released during the file IO.
        .def("save", [](const Lattice& l, const std::string& path) {
                 py::gil_scoped_release release;
                 save_lattice(l, path);
             }, py::arg("path"))
        .def_static("load", [](const std::string& path) {
                 py::gil_scoped_release release;
                 return std::make_shared<Lattice>(load_lattice(path));
             }, py::arg("path"))
        .def_property_readonly("fingerprint", &lattice_fingerprint)
        .def_static("from_arrays", &lattice_from_arrays, py::arg("T"), py::arg("dim"), py::arg("names"), py::arg("K"),
                    py::arg("values"), py::arg("root_probabilities"), py::arg("fwd"),
                    py::arg("distance_weights") = DArray(0));

    py::class_<LatticeProcess, MarkovProcess, std::shared_ptr<LatticeProcess>>(m, "LatticeProcess")
        .def(py::init([](std::shared_ptr<Lattice> l) { return std::make_shared<LatticeProcess>(l); }), py::arg("lattice"));

    m.def("build_lattice",
          [](std::shared_ptr<MarkovProcess> process, int num_stages, std::optional<std::vector<int>> nodes_per_stage,
             int default_nodes, int placement_sample_size, int transition_sample_size,
             const std::string& distance_measure, std::optional<std::vector<double>> distance_weights, int num_threads,
             std::uint64_t seed) {
              if (!process) throw std::runtime_error("build_lattice: process is None");
              LatticeBuilderOptions o;
              if (nodes_per_stage) o.nodes_per_stage = *nodes_per_stage;
              o.default_nodes = default_nodes;
              o.placement_sample_size = placement_sample_size;
              o.transition_sample_size = transition_sample_size;
              o.distance_measure = parse_distance(distance_measure);
              if (distance_weights) o.distance_weights = *distance_weights;
              o.num_threads = num_threads;
              o.seed = seed;
              py::gil_scoped_release release;
              return std::make_shared<Lattice>(build_lattice(*process, num_stages, o));
          },
          py::arg("process"), py::arg("num_stages"), py::arg("nodes_per_stage") = py::none(),
          py::arg("default_nodes") = 100, py::arg("placement_sample_size") = 100000,
          py::arg("transition_sample_size") = 100000, py::arg("distance_measure") = "squared",
          py::arg("distance_weights") = py::none(), py::arg("num_threads") = 0,
          py::arg("seed") = 0);

    // --------------------------------------------------------------------------- options
    py::class_<SddpOptions>(m, "SddpOptions")
        .def(py::init<>())
        .def_readwrite("discount", &SddpOptions::discount)
        .def_readwrite("num_threads", &SddpOptions::num_threads)
        .def_property("forward_pass",
                      [](const SddpOptions& o) { return std::string(to_string(o.forward_pass)); },
                      [](SddpOptions& o, const std::string& s) {
                          for (ForwardPassType f : {ForwardPassType::SinglePath, ForwardPassType::AllNodes})
                              if (s == to_string(f)) {
                                  o.forward_pass = f;
                                  return;
                              }
                          throw std::runtime_error("unknown forward pass '" + s + "' (single_path, all_nodes)");
                      })
        .def_readwrite("forward_on_process", &SddpOptions::forward_on_process)
        .def_property("risk_type", [](const SddpOptions& o) { return risk_str(o.risk.type); },
                      [](SddpOptions& o, const std::string& s) { o.risk.type = parse_risk(s); })
        .def_property("cvar_alpha", [](const SddpOptions& o) { return o.risk.alpha; },
                      [](SddpOptions& o, double a) { o.risk.alpha = a; })
        .def_property("cvar_lambda", [](const SddpOptions& o) { return o.risk.lambda; },
                      [](SddpOptions& o, double l) { o.risk.lambda = l; })
        .def_property("cut_selection", [](const SddpOptions& o) { return std::string(to_string(o.cut_selection)); },
                      [](SddpOptions& o, const std::string& s) {
                          for (CutSelection c : {CutSelection::Off, CutSelection::Dominance, CutSelection::Level1,
                                                 CutSelection::Activity})
                              if (s == to_string(c)) {
                                  o.cut_selection = c;
                                  return;
                              }
                          throw std::runtime_error("unknown cut selection '" + s + "' (level1, dominance, activity, off)");
                      })
        .def_readwrite("activity_window", &SddpOptions::activity_window)
        .def_readwrite("replay_interval", &SddpOptions::replay_interval)
        .def_readwrite("replay_batch_size", &SddpOptions::replay_batch_size)
        .def_property("replay_selection",
                      [](const SddpOptions& o) { return std::string(to_string(o.replay_selection)); },
                      [](SddpOptions& o, const std::string& s) {
                          static const ReplaySelection all[] = {ReplaySelection::Cyclic, ReplaySelection::Random,
                                                                ReplaySelection::Recent, ReplaySelection::Best,
                                                                ReplaySelection::Worst};
                          for (ReplaySelection r : all)
                              if (s == to_string(r)) {
                                  o.replay_selection = r;
                                  return;
                              }
                          throw std::runtime_error("unknown replay selection '" + s +
                                                   "' (cyclic, random, recent, best, worst)");
                      })
        .def_readwrite("max_archived_cuts", &SddpOptions::max_archived_cuts)
        .def_readwrite("cut_rejection_threshold", &SddpOptions::cut_rejection_threshold)
        .def_readwrite("cut_impact_tolerance", &SddpOptions::cut_impact_tolerance)
        .def_readwrite("cut_coef_tolerance", &SddpOptions::cut_coef_tolerance)
        .def_readwrite("log_interval", &SddpOptions::log_interval)
        .def_readwrite("min_iterations", &SddpOptions::min_iterations)
        .def_readwrite("max_iterations", &SddpOptions::max_iterations)
        .def_readwrite("time_limit", &SddpOptions::time_limit)
        .def_readwrite("window_size", &SddpOptions::window_size)
        .def_readwrite("bound_test", &SddpOptions::bound_test)
        .def_readwrite("gap_tolerance", &SddpOptions::gap_tolerance)
        .def_readwrite("confidence_level", &SddpOptions::confidence_level)
        .def_readwrite("bound_test_initial_sample_size", &SddpOptions::bound_test_initial_sample_size)
        .def_readwrite("bound_test_precision", &SddpOptions::bound_test_precision)
        .def_readwrite("bound_test_fail_level", &SddpOptions::bound_test_fail_level)
        .def_readwrite("bound_test_max_sample_size", &SddpOptions::bound_test_max_sample_size)
        .def_readwrite("bound_test_schedule", &SddpOptions::bound_test_schedule)
        .def_readwrite("bound_test_spending", &SddpOptions::bound_test_spending)
        .def_readwrite("bound_test_spacing", &SddpOptions::bound_test_spacing)
        .def_readwrite("control_variate", &SddpOptions::control_variate)
        .def_property("control_variate_cuts",
                      [](const SddpOptions& o) { return std::string(to_string(o.control_variate_cuts)); },
                      [](SddpOptions& o, const std::string& s) {
                          for (ControlVariateCuts c : {ControlVariateCuts::Last, ControlVariateCuts::All,
                                                       ControlVariateCuts::Level1})
                              if (s == to_string(c)) {
                                  o.control_variate_cuts = c;
                                  return;
                              }
                          throw std::runtime_error("unknown control variate cuts '" + s + "' (last, all, level1)");
                      })
        .def_readwrite("control_variate_size", &SddpOptions::control_variate_size)
        .def_readwrite("seed", &SddpOptions::seed)
        .def_readwrite("per_node_basis", &SddpOptions::per_node_basis)
        .def_readwrite("share_cuts", &SddpOptions::share_cuts)
        .def_readwrite("error_dir", &SddpOptions::error_dir)
        .def_property("lp_initial_cut_rows", [](const SddpOptions& o) { return o.lp.initial_cut_rows; },
                      [](SddpOptions& o, int v) { o.lp.initial_cut_rows = v; })
        .def_property("lp_scaling", [](const SddpOptions& o) { return o.lp.scaling; },
                      [](SddpOptions& o, bool v) { o.lp.scaling = v; })
        .def_property("lp_primal_tolerance", [](const SddpOptions& o) { return o.lp.primal_tolerance; },
                      [](SddpOptions& o, double v) { o.lp.primal_tolerance = v; })
        .def_property("lp_dual_tolerance", [](const SddpOptions& o) { return o.lp.dual_tolerance; },
                      [](SddpOptions& o, double v) { o.lp.dual_tolerance = v; })
        .def_property("lp_perturbation", [](const SddpOptions& o) { return o.lp.perturbation; },
                      [](SddpOptions& o, int v) { o.lp.perturbation = v; })
        .def_property("lp_steepest_edge", [](const SddpOptions& o) { return o.lp.steepest_edge; },
                      [](SddpOptions& o, bool v) { o.lp.steepest_edge = v; })
        .def_property("lp_scale_cut_rows", [](const SddpOptions& o) { return o.lp.scale_cut_rows; },
                      [](SddpOptions& o, bool v) { o.lp.scale_cut_rows = v; })
        .def_property("lp_coefficient_rounding", [](const SddpOptions& o) { return o.lp.coefficient_rounding; },
                      [](SddpOptions& o, double v) { o.lp.coefficient_rounding = v; })
        .def_property("lp_artificial_bounds", [](const SddpOptions& o) { return o.lp.artificial_bounds; },
                      [](SddpOptions& o, bool v) { o.lp.artificial_bounds = v; })
        .def_property("lp_max_simplex_iterations", [](const SddpOptions& o) { return o.lp.max_simplex_iterations; },
                      [](SddpOptions& o, int v) { o.lp.max_simplex_iterations = v; })
        .def_property("lp_log_level", [](const SddpOptions& o) { return o.lp.log_level; },
                      [](SddpOptions& o, int v) { o.lp.log_level = v; });

    // --------------------------------------------------------------------------- policy
    py::class_<PolicyHandle>(m, "Policy")
        // Names of the decisions, duals and resources of a stage's solutions (constant per stage).
        .def("solution_names", [](const PolicyHandle& h, int stage) {
                 if (stage < 0 || stage >= static_cast<int>(h.sddp->templates().size()))
                     throw py::index_error("stage " + std::to_string(stage) + " out of range");
                 return solution_names(*h.sddp, stage);
             }, py::arg("stage"))
        // Solves a stage at a state: (decisions, duals, shadow prices, x_out, stage objective,
        // objective) as arrays in the order of solution_names(stage), values in the user's sense.
        .def("solve", [](const PolicyHandle& h, int stage, const DArray& state, std::optional<DArray> x_in) {
                 const Sddp& s = *h.sddp;
                 const int T = static_cast<int>(s.templates().size());
                 if (stage < 0 || stage >= T) throw py::index_error("stage " + std::to_string(stage) + " out of range");
                 if (state.size() != s.lattice().dim) throw std::runtime_error("Policy.solve: state has wrong dimension");
                 const std::size_t n_in = s.templates()[stage].initial_res.size();
                 if (stage > 0 && (!x_in || static_cast<std::size_t>(x_in->size()) != n_in))
                     throw std::runtime_error(format("Policy.solve: stage %d expects %zu incoming resource values, got %zu",
                                                     stage, n_in, x_in ? static_cast<std::size_t>(x_in->size()) : 0));
                 const double* xin = stage > 0 ? x_in->data() : nullptr;
                 Solution sol;
                 {
                     py::gil_scoped_release release;
                     sol = h.policy().solve(stage, state.data(), xin);
                 }
                 return solution_tuple(sol);
             }, py::arg("stage"), py::arg("state"), py::arg("x_in") = py::none())
        // Stop flag of the simulations: request_stop makes a running simulate / simulate_paths
        // start no further path and raise SimulationInterrupted; reset_stop clears it (the Python
        // layer calls it before it starts a simulation).
        .def("request_stop", [](const PolicyHandle& h) { h.stop->store(true); })
        .def("reset_stop", [](const PolicyHandle& h) { h.stop->store(false); })
        // Simulations return simulation_result() dicts (the values are not copied).
        .def("simulate", [](const PolicyHandle& h, int n, int num_stages, int num_threads, std::uint64_t seed) {
                 Simulation sim;
                 {
                     py::gil_scoped_release release;
                     sim = h.policy().simulate(n, num_stages, num_threads, seed, h.stop.get());
                 }
                 return simulation_result(std::move(sim));
             }, py::arg("sample_size"), py::arg("num_stages") = 0, py::arg("num_threads") = 0, py::arg("seed") = 0)
        .def("simulate_paths", [](const PolicyHandle& h, const DArray& paths, int num_stages, int num_threads) {
                 if (paths.ndim() != 3) throw std::runtime_error("simulate_paths: paths must be a 3-D array (n, T, dim)");
                 const Sddp& s = *h.sddp;
                 if (paths.shape(2) != s.lattice().dim)
                     throw std::runtime_error("simulate_paths: last dimension differs from the lattice dimension");
                 const int n = static_cast<int>(paths.shape(0));
                 const int Tp = static_cast<int>(paths.shape(1));
                 const int Tm = static_cast<int>(s.templates().size());
                 const int Tn = num_stages > 0 ? num_stages : std::min(Tp, Tm);
                 if (Tn > Tp) throw std::runtime_error("simulate_paths: paths are shorter than the requested stages");
                 // The core reads paths with stride Tn * dim: longer paths are repacked, paths of
                 // exactly Tn stages are read in place (the array is held by this call).
                 const int dim = s.lattice().dim;
                 std::vector<double> buf;
                 const double* data = paths.data();
                 if (Tn != Tp) {
                     buf.resize(static_cast<std::size_t>(n) * Tn * dim);
                     for (int p = 0; p < n; ++p)
                         std::copy_n(paths.data() + static_cast<std::size_t>(p) * Tp * dim, static_cast<std::size_t>(Tn) * dim,
                                     buf.data() + static_cast<std::size_t>(p) * Tn * dim);
                     data = buf.data();
                 }
                 Simulation sim;
                 {
                     py::gil_scoped_release release;
                     sim = h.policy().simulate_paths(data, n, Tn, num_threads, h.stop.get());
                 }
                 return simulation_result(std::move(sim));
             }, py::arg("paths"), py::arg("num_stages") = 0, py::arg("num_threads") = 0);

    // --------------------------------------------------------------------------- horizon solver
    py::class_<HorizonOptions> horizon_options(m, "HorizonOptions");
    horizon_options.def(py::init<>())
        .def_readwrite("discount", &HorizonOptions::discount)
        .def_readwrite("num_threads", &HorizonOptions::num_threads)
        .def_readwrite("update_expectations", &HorizonOptions::update_expectations)
        .def_readwrite("error_dir", &HorizonOptions::error_dir);
    lp_properties(horizon_options);

    // Runs return simulation_result() dicts (the values are not copied); every call that solves
    // releases the GIL.
    py::class_<HorizonHandle>(m, "HorizonSolver")
        .def(py::init([](std::shared_ptr<Model> model, std::shared_ptr<MarkovProcess> process,
                         std::shared_ptr<Lattice> lattice, HorizonOptions options) {
                 if (!model) throw std::runtime_error("HorizonSolver: model is None");
                 // The optimizer works on a snapshot of the model (later edits do not affect it).
                 auto snapshot = std::make_shared<const Model>(*model);
                 py::gil_scoped_release release;
                 return HorizonHandle{std::make_shared<HorizonSolver>(snapshot, process, lattice, std::move(options))};
             }), py::arg("model"), py::arg("process"), py::arg("lattice"), py::arg("options"))
        .def_property_readonly("num_stages", [](const HorizonHandle& h) { return h.opt->num_stages(); })
        .def_property_readonly("maximize", [](const HorizonHandle& h) { return h.opt->model().maximize(); })
        .def_property_readonly("state_names", [](const HorizonHandle& h) { return h.opt->state_names(); })
        .def("has_expectations", [](const HorizonHandle& h) {
            py::gil_scoped_release release;
            return h.opt->has_expectations();
        })
        .def("solution_names", [](const HorizonHandle& h, int stage) {
                 if (stage < 0 || stage >= h.opt->num_stages())
                     throw py::index_error("stage " + std::to_string(stage) + " out of range");
                 return solution_names(h.opt->model(), h.opt->templates()[stage]);
             }, py::arg("stage"))
        .def("resource_names", [](const HorizonHandle& h, int stage) {
                 if (stage < 0 || stage >= h.opt->num_stages())
                     throw py::index_error("stage " + std::to_string(stage) + " out of range");
                 return var_names(h.opt->model(), h.opt->templates()[stage].final_res);
             }, py::arg("stage"))
        .def("request_stop", [](const HorizonHandle& h) { h.stop->store(true); })
        .def("reset_stop", [](const HorizonHandle& h) { h.stop->store(false); })
        .def("clairvoyant", [](const HorizonHandle& h, int n, std::uint64_t seed, int num_threads) {
                 Simulation sim;
                 {
                     py::gil_scoped_release release;
                     sim = h.opt->clairvoyant(n, seed, num_threads, h.stop.get());
                 }
                 return simulation_result(std::move(sim));
             }, py::arg("sample_size"), py::arg("seed") = 0, py::arg("num_threads") = 0)
        .def("clairvoyant_paths", [](const HorizonHandle& h, const DArray& paths, int num_threads) {
                 std::vector<double> buf;
                 const double* data = path_block(paths, h.opt->num_stages(), h.opt->dim(), buf, "clairvoyant");
                 const int n = static_cast<int>(paths.shape(0));
                 Simulation sim;
                 {
                     py::gil_scoped_release release;
                     sim = h.opt->clairvoyant_paths(data, n, num_threads, h.stop.get());
                 }
                 return simulation_result(std::move(sim));
             }, py::arg("paths"), py::arg("num_threads") = 0)
        .def("expected_value", [](const HorizonHandle& h) {
            Simulation sim;
            {
                py::gil_scoped_release release;
                sim = h.opt->expected_value();
            }
            return simulation_result(std::move(sim));
        })
        // The expected path as a (T, dim) array.
        .def("expected_path", [](const HorizonHandle& h) {
            std::vector<double> z;
            {
                py::gil_scoped_release release;
                z = h.opt->expected_path();
            }
            return vec2(z.data(), static_cast<std::size_t>(h.opt->num_stages()), static_cast<std::size_t>(h.opt->dim()));
        })
        .def("lookahead_solve", [](const HorizonHandle& h, int stage, const DArray& state, std::optional<DArray> x_in) {
                 const int T = h.opt->num_stages();
                 if (stage < 0 || stage >= T) throw py::index_error("stage " + std::to_string(stage) + " out of range");
                 if (state.size() != h.opt->dim()) throw std::runtime_error("LookaheadPolicy: state has wrong dimension");
                 const std::size_t n_in = h.opt->templates()[stage].initial_res.size();
                 if (stage > 0 && (!x_in || static_cast<std::size_t>(x_in->size()) != n_in))
                     throw std::runtime_error(format("LookaheadPolicy: stage %d expects %zu incoming resource values, got %zu",
                                                     stage, n_in, x_in ? static_cast<std::size_t>(x_in->size()) : 0));
                 const double* xin = stage > 0 ? x_in->data() : nullptr;
                 Solution sol;
                 {
                     py::gil_scoped_release release;
                     sol = h.opt->lookahead_solve(stage, state.data(), xin);
                 }
                 return solution_tuple(sol);
             }, py::arg("stage"), py::arg("state"), py::arg("x_in") = py::none())
        .def("lookahead_simulate", [](const HorizonHandle& h, int n, int num_stages, int num_threads, std::uint64_t seed,
                                      std::shared_ptr<MarkovProcess> process) {
                 Simulation sim;
                 {
                     py::gil_scoped_release release;
                     sim = h.opt->lookahead_simulate(n, num_stages, seed, num_threads, process, h.stop.get());
                 }
                 return simulation_result(std::move(sim));
             }, py::arg("sample_size"), py::arg("num_stages") = 0, py::arg("num_threads") = 0, py::arg("seed") = 0,
             py::arg("process") = py::none())
        .def("lookahead_paths", [](const HorizonHandle& h, const DArray& paths, int num_stages, int num_threads) {
                 if (paths.ndim() != 3) throw std::runtime_error("simulate_paths: paths must be a 3-D array (n, T, dim)");
                 const int Tp = static_cast<int>(paths.shape(1));
                 const int Tn = num_stages > 0 ? num_stages : std::min(Tp, h.opt->num_stages());
                 std::vector<double> buf;
                 const double* data = path_block(paths, Tn, h.opt->dim(), buf, "simulate_paths");
                 const int n = static_cast<int>(paths.shape(0));
                 Simulation sim;
                 {
                     py::gil_scoped_release release;
                     sim = h.opt->lookahead_paths(data, n, Tn, num_threads, h.stop.get());
                 }
                 return simulation_result(std::move(sim));
             }, py::arg("paths"), py::arg("num_stages") = 0, py::arg("num_threads") = 0);

    // --------------------------------------------------------------------------- Sddp
    // Several stopping rules on one training run (for experiments, Sddp::evaluate_stopping_rule).
    // window_size, spending and spacing: the rule's own; None: those of the run.
    py::class_<StoppingRule>(m, "StoppingRule")
        .def(py::init([](double gap_tolerance, bool control_variate, std::int64_t next_scheduled,
                         std::optional<int> window_size, std::optional<bool> spending, std::optional<double> spacing) {
            StoppingRule r;
            r.gap_tolerance = gap_tolerance;
            r.control_variate = control_variate;
            r.next_scheduled = next_scheduled;
            r.window_size = window_size;
            r.spending = spending;
            r.spacing = spacing;
            return r;
        }), py::arg("gap_tolerance"), py::arg("control_variate"), py::arg("next_scheduled"),
            py::arg("window_size") = py::none(), py::arg("spending") = py::none(), py::arg("spacing") = py::none())
        .def_readonly("gap_tolerance", &StoppingRule::gap_tolerance)
        .def_readonly("control_variate", &StoppingRule::control_variate)
        .def_readonly("window_size", &StoppingRule::window_size)
        .def_readonly("spending", &StoppingRule::spending)
        .def_readonly("spacing", &StoppingRule::spacing)
        .def_readonly("last_test", &StoppingRule::last_test)
        .def_readonly("next_scheduled", &StoppingRule::next_scheduled)
        .def_readonly("num_tests", &StoppingRule::num_tests);

    py::class_<Sddp, std::shared_ptr<Sddp>>(m, "Sddp")
        .def(py::init([](std::shared_ptr<Model> model, std::shared_ptr<Lattice> lattice, SddpOptions options,
                         std::shared_ptr<MarkovProcess> process) {
                 if (!model) throw std::runtime_error("Sddp: model is None");
                 if (!lattice) throw std::runtime_error("Sddp: lattice is None");
                 // The optimizer works on a snapshot of the model (later edits do not affect it).
                 auto snapshot = std::make_shared<const Model>(*model);
                 py::gil_scoped_release release;
                 return std::make_shared<Sddp>(snapshot, lattice, std::move(options), process);
             }), py::arg("model"), py::arg("lattice"), py::arg("options"), py::arg("process") = py::none())
        .def("iterate", [](Sddp& s, int n) {
                 SummaryRow r;
                 {
                     py::gil_scoped_release release;
                     r = s.iterate(n);
                 }
                 return row_dict(r);
             }, py::arg("num_iterations"))
        .def("solve", [](Sddp& s) {
            StopStatus st;
            {
                py::gil_scoped_release release;
                st = s.solve();
            }
            return std::string(to_string(st));
        })
        .def("request_stop", &Sddp::request_stop)
        .def("reset_stop", &Sddp::reset_stop)
        // The summary rows from index `start` on (all by default): the rows an iterate() call
        // appended are summary(n) with n the number of rows before the call.
        .def("summary", [](const Sddp& s, std::size_t start) {
            py::list out;
            const std::vector<SummaryRow>& rows = s.summary();
            for (std::size_t k = start; k < rows.size(); ++k) out.append(row_dict(rows[k]));
            return out;
        }, py::arg("start") = 0)
        .def("forward_objective", [](const Sddp& s) { return vec1(s.forward_objective()); })
        // The tests of the run's own convergence check from index `start` on (all by default).
        .def("convergence_tests", [](const Sddp& s, std::size_t start) {
            py::list out;
            const std::vector<ConvergenceTest>& tests = s.convergence_tests();
            for (std::size_t k = start; k < tests.size(); ++k) out.append(test_dict(tests[k]));
            return out;
        }, py::arg("start") = 0)
        // Objectives of the current policy on test paths first .. first + count - 1 (a diagnostic).
        .def("evaluate_test_paths", [](Sddp& s, int first, int count, bool adjusted) {
            std::vector<double> v;
            {
                py::gil_scoped_release release;
                v = s.evaluate_test_paths(first, count, adjusted);
            }
            return vec1(v);
        }, py::arg("first"), py::arg("count"), py::arg("adjusted") = false)
        .def("adjusted_forward_objective", [](const Sddp& s) { return vec1(s.adjusted_forward_objective()); })
        .def("evaluate_stopping_rule", [](Sddp& s, StoppingRule& rule) {
            StoppingRuleResult r;
            {
                py::gil_scoped_release release;
                r = s.evaluate_stopping_rule(rule);
            }
            py::dict d;
            d["status"] = to_string(r.status);
            d["fresh_test"] = to_string(r.fresh_test);
            d["policy_value"] = r.policy_value;
            d["std_error"] = r.std_error;
            d["sample_size"] = r.sample_size;
            d["variance_ratio"] = r.variance_ratio;
            d["test"] = r.test.trigger == TestTrigger::None ? py::object(py::none()) : py::object(test_dict(r.test));
            d["solves"] = r.solves;
            d["seconds"] = r.seconds;
            return d;
        }, py::arg("rule"))
        .def("optimistic_bound", [](Sddp& s) {
            py::gil_scoped_release release;
            return s.optimistic_bound();
        })
        // Diagnostic of the control variate (Sddp::evaluate_control_variate; tangents -1: all
        // stored); a dict of numpy arrays, per-stage arrays N x T.
        .def("evaluate_control_variate", [](Sddp& s, int num_paths, std::uint64_t seed, int tangents, bool exact) {
            ControlVariateSample r;
            {
                py::gil_scoped_release release;
                r = s.evaluate_control_variate(num_paths, seed, tangents, exact);
            }
            py::dict d;
            d["bound"] = r.bound;
            d["objective"] = vec1(r.objective);
            d["root_value"] = vec1(r.root_value);
            d["control"] = vec2(r.control.data(), r.N, r.T);
            if (exact) {
                d["transition"] = vec2(r.transition.data(), r.N, r.T);
                d["gap"] = vec2(r.gap.data(), r.N, r.T);
            }
            return d;
        }, py::arg("num_paths"), py::arg("seed"), py::arg("tangents"), py::arg("exact"))
        .def_property_readonly("maximize", [](const Sddp& s) { return s.model().maximize(); })
        .def_property_readonly("num_stages", [](const Sddp& s) { return static_cast<int>(s.templates().size()); })
        .def_property_readonly("num_threads", &Sddp::num_threads)
        .def_property_readonly("options", [](const Sddp& s) { return s.options(); })
        .def("num_cuts", [](const Sddp& s, int t, int i) { return s.pool(t, i).num_active(); })
        .def("num_tangents", &Sddp::num_tangents, py::arg("t"), py::arg("i"))
        .def("num_archived", [](const Sddp& s, int t, int i) { return s.pool(t, i).num_archived(); })
        .def("num_dropped_coefficients", &Sddp::num_dropped_coefficients)
        .def("num_recovered_solves", &Sddp::num_recovered_solves)
        .def("num_replay_solves", &Sddp::num_replay_solves)
        // Replay batch of stage t in the last replay iteration (point ids of points(t), ascending).
        .def("replay_batch", [](const Sddp& s, int t) {
            if (t < 0 || t >= static_cast<int>(s.templates().size())) throw py::index_error("stage out of range");
            return s.replay_batch(t);
        }, py::arg("t"))
        // Predecessor of node (t, i) drawn by the all-nodes forward pass of an iteration (0-based
        // index: the number of iterations before it).
        .def("all_nodes_predecessor", &Sddp::all_nodes_predecessor, py::arg("iteration"), py::arg("t"),
             py::arg("i"))
        // Active cuts (with archived=True also the archived ones) as (anchors, slopes, intercepts),
        // oldest first (serial order).
        .def("cuts", [](const Sddp& s, int t, int i, bool archived) {
            const CutPool& pool = s.pool(t, i);
            const int dim = pool.dim();
            std::vector<double> anchors, slopes, intercepts;
            int n = 0;
            for (int id : cut_ids(pool, archived)) {
                const double* a = pool.anchor(id);
                const double* g = pool.slope(id);
                anchors.insert(anchors.end(), a, a + dim);
                slopes.insert(slopes.end(), g, g + dim);
                intercepts.push_back(pool.intercept(id));
                ++n;
            }
            return py::make_tuple(vec2(anchors.data(), n, dim), vec2(slopes.data(), n, dim), vec1(intercepts));
        }, py::arg("t"), py::arg("i"), py::arg("archived") = false)
        .def("add_cut", [](Sddp& s, int t, int i, const DArray& anchor, const DArray& slope, double intercept) {
                 const CutPool& pool = s.pool(t, i);
                 if (anchor.size() != pool.dim() || slope.size() != pool.dim())
                     throw std::runtime_error(format("add_cut: stage %d node %d expects cuts of dimension %d", t, i, pool.dim()));
                 const std::vector<double> a = to_vec(anchor), g = to_vec(slope);
                 return s.add_cut(t, i, a.data(), g.data(), intercept);
             }, py::arg("t"), py::arg("i"), py::arg("anchor"), py::arg("slope"), py::arg("intercept"))
        // Anchor point ids (into points(t)) of the cuts returned by cuts(t, i, archived), same order.
        .def("cut_anchor_ids", [](const Sddp& s, int t, int i, bool archived) {
            const CutPool& pool = s.pool(t, i);
            std::vector<int> out;
            for (int id : cut_ids(pool, archived)) out.push_back(pool.anchor_point(id));
            return out;
        }, py::arg("t"), py::arg("i"), py::arg("archived") = false)
        // All cuts of the nodes of stage t in one call, node after node and oldest first within a
        // node (the order of cuts(t, i, archived)): (counts (K_t,), anchors (n, dim), slopes (n, dim),
        // intercepts (n,), anchor point ids (n,)).
        .def("stage_cuts", [](const Sddp& s, int t, bool archived) {
            const Lattice& l = s.lattice();
            if (t < 0 || t + 1 >= static_cast<int>(s.templates().size())) throw py::index_error("stage out of range");
            const int K = l.K[t];
            const int dim = s.pool(t, 0).dim();
            std::vector<std::vector<int>> ids(K);
            py::ssize_t n = 0;
            for (int i = 0; i < K; ++i) {
                ids[i] = cut_ids(s.pool(t, i), archived);
                n += static_cast<py::ssize_t>(ids[i].size());
            }
            IArray counts(K), anchor_ids(n);
            DArray anchors({n, static_cast<py::ssize_t>(dim)}), slopes({n, static_cast<py::ssize_t>(dim)}), intercepts(n);
            double* a = anchors.mutable_data();
            double* g = slopes.mutable_data();
            double* c = intercepts.mutable_data();
            int* ai = anchor_ids.mutable_data();
            for (int i = 0; i < K; ++i) {
                const CutPool& pool = s.pool(t, i);
                counts.mutable_data()[i] = static_cast<int>(ids[i].size());
                for (int id : ids[i]) {
                    a = std::copy_n(pool.anchor(id), dim, a);
                    g = std::copy_n(pool.slope(id), dim, g);
                    *c++ = pool.intercept(id);
                    *ai++ = pool.anchor_point(id);
                }
            }
            return py::make_tuple(counts, anchors, slopes, intercepts, anchor_ids);
        }, py::arg("t"), py::arg("archived") = false)
        // Point lists of all nodes of stage t: (counts (K_t,), point ids (sum of counts,)).
        .def("stage_stored_points", [](const Sddp& s, int t) {
            const Lattice& l = s.lattice();
            if (t < 0 || t + 1 >= static_cast<int>(s.templates().size())) throw py::index_error("stage out of range");
            const int K = l.K[t];
            py::ssize_t n = 0;
            for (int i = 0; i < K; ++i) n += s.pool(t, i).num_points();
            IArray counts(K), ids(n);
            int* out = ids.mutable_data();
            for (int i = 0; i < K; ++i) {
                const CutPool& pool = s.pool(t, i);
                counts.mutable_data()[i] = pool.num_points();
                for (int k = 0; k < pool.num_points(); ++k) *out++ = pool.point_id(k);
            }
            return py::make_tuple(counts, ids);
        }, py::arg("t"))
        // Value and slope of the highest active cut of node (t, i) at x, in minimisation form (the
        // oldest such cut on ties); None when the node has no cut.
        .def("cut_value", [](const Sddp& s, int t, int i, const DArray& x) -> py::object {
            const CutPool& pool = s.pool(t, i);
            const int dim = pool.dim();
            if (x.size() != dim) throw std::runtime_error(format("cut_value: stage %d expects %d resource values", t, dim));
            int best = -1;
            double value = -kInf;
            for (int id : cut_ids(pool, false)) {
                double v = pool.intercept(id);
                const double* g = pool.slope(id);
                for (int d = 0; d < dim; ++d) v += g[d] * x.data()[d];
                if (best < 0 || v > value) {
                    best = id;
                    value = v;
                }
            }
            if (best < 0) return py::none();
            return py::make_tuple(value, vec1(pool.slope(best), dim));
        }, py::arg("t"), py::arg("i"), py::arg("x"))
        // Ids of the trial points stored by pool (t, i) (level-1), in registration order.
        .def("stored_points", [](const Sddp& s, int t, int i) {
            const CutPool& pool = s.pool(t, i);
            std::vector<int> out(pool.num_points());
            for (int k = 0; k < pool.num_points(); ++k) out[k] = pool.point_id(k);
            return out;
        }, py::arg("t"), py::arg("i"))
        // Point table of stage t as an (n, dim) array.
        .def("points", [](const Sddp& s, int t) {
            const PointTable& table = s.points(t);
            const int n = table.size(), dim = table.dim();
            return vec2(n > 0 && dim > 0 ? table.point(0) : nullptr, n, dim);
        }, py::arg("t"))
        .def("set_points", [](Sddp& s, int t, const DArray& x) {
            const int dim = s.points(t).dim();
            if (dim == 0 ? x.size() != 0 : x.size() % dim != 0)
                throw std::runtime_error(format("set_points: stage %d expects points of dimension %d", t, dim));
            const std::vector<double> v = to_vec(x);
            const int n = dim == 0 ? 0 : static_cast<int>(v.size() / dim);
            s.set_points(t, v.data(), n);
        }, py::arg("t"), py::arg("x"))
        .def("restore_pool", [](Sddp& s, int t, int i, const IArray& points, const IArray& anchors,
                                const DArray& slopes, const DArray& intercepts) {
            const int dim = s.pool(t, i).dim();
            const int n = static_cast<int>(intercepts.size());
            if (anchors.size() != n || slopes.size() != static_cast<py::ssize_t>(n) * dim)
                throw std::runtime_error(format("restore_pool: stage %d node %d expects %d anchors and %d x %d slopes",
                                                t, i, n, n, dim));
            const std::vector<int> p = to_ivec(points), a = to_ivec(anchors);
            const std::vector<double> g = to_vec(slopes), c = to_vec(intercepts);
            return s.restore_pool(t, i, p.data(), static_cast<int>(p.size()), g.data(), c.data(), a.data(), n);
        }, py::arg("t"), py::arg("i"), py::arg("points"), py::arg("anchors"), py::arg("slopes"), py::arg("intercepts"))
        .def("clear_cuts", [](Sddp& s, int t, int i) { s.pool(t, i).clear(); })
        .def("shared_pool", [](const Sddp& s, int t) {
            if (t < 0 || t >= static_cast<int>(s.templates().size())) throw py::index_error("stage out of range");
            return s.shared_pool(t);
        })
        // Binary value-function files (persist.hpp); the GIL is released during the file IO.
        .def("save_value_function", [](const Sddp& s, const std::string& path, bool include_archive) {
                 py::gil_scoped_release release;
                 save_value_function(s, path, include_archive);
             }, py::arg("path"), py::arg("include_archive") = false)
        .def("load_value_function", [](Sddp& s, const std::string& path) {
                 ValueFunctionFileInfo info;
                 {
                     py::gil_scoped_release release;
                     info = load_value_function(s, path);
                 }
                 py::dict d;
                 d["cut_selection"] = std::string(to_string(info.cut_selection));
                 d["has_archive"] = info.has_archive;
                 d["num_cuts"] = info.num_cuts;
                 d["num_archived"] = info.num_archived;
                 d["num_points"] = info.num_points;
                 d["num_idle"] = info.num_idle;
                 return d;
             }, py::arg("path"))
        .def("resource_ids", [](const Sddp& s, int t) {
            if (t < 0 || t >= static_cast<int>(s.templates().size())) throw py::index_error("stage out of range");
            return s.templates()[t].final_res;
        })
        .def("resource_names", [](const Sddp& s, int t) {
            if (t < 0 || t >= static_cast<int>(s.templates().size())) throw py::index_error("stage out of range");
            return var_names(s.model(), s.templates()[t].final_res);
        })
        .def("policy", [](std::shared_ptr<Sddp> s, std::shared_ptr<MarkovProcess> process) {
            return PolicyHandle{std::move(s), std::move(process)};
        }, py::arg("process") = py::none());
}
