// Generic StOpt SDDP (tree version) runner for the benchmark exports (sddpjl/export.py).
//
// Usage: stopt_sddp <case> <variant> <threads> <tag>      (normally through run_stopt.sh, which sets the
//                                                           directories below to their defaults)
//   reads  $BENCH_DATA/<case>.sddpjl.json   (per-node LP data, lattice, eval paths)
//          $BENCH_DATA/<case>.variants.json (iterations, interval, risk measure)
//   writes $BENCH_RESULTS/<case>/<variant>/stopt_t<threads>_<tag>.json
// StOpt's own scheme: every iteration simulates NSIM forward paths through the lattice; a forward state
// yields a cut only at the node it was visited at (the cut is the expectation over that node's children).
// Environment:
//   BENCH_DATA, BENCH_RESULTS  input and result directories (required)
//   STOPT_WORK  directory under which each run creates its work directory for StOpt's geners archives
//            (required unless WORKDIR is set)
// Environment (optional):
//   ITERS    override the variant's iteration count
//   NSIM     forward simulations (lattice paths) per SDDP iteration (default 1)
//   TMAX     training time cap in seconds (default none): no new iteration starts after TMAX
//   CHECKPOINTS  comma-separated training seconds (default none): policy values at equal training time. After
//            the first iteration that ends at or after a checkpoint the policy is evaluated on the common paths
//            (not counted as training: the summary's seconds leave the evaluations out) and the training
//            continues. The training ends after the last checkpoint's evaluation. "checkpoints" has one entry per
//            checkpoint (the fields of harness/common.py's checkpoint_record, with the per-path costs), status
//            "checkpoints", no final evaluation
//   INTERVAL summary row every INTERVAL iterations (default: the variant's interval)
//   TARGET, STOP_REL  stop training once the bound is within STOP_REL (relative) of the value TARGET
//            (on the valid side or beyond: bound - TARGET <= STOP_REL |TARGET| for a maximisation)
//   LPCACHE  1 (default): keep one Clp model per (thread, date, node) and append new cuts / warm start;
//            0: build and solve a fresh Clp model for every LP (as StOpt's test optimizers do)
//   MEMO     1 (default): within one backward date, an LP (state, arrival node) solved once is reused
//   SEED     forward sampling seed (default 12345)
//   WORKDIR  directory for StOpt's geners archives (tree, cuts, visited states) of this run
//            (default $STOPT_WORK/<case>_<variant>_t<threads>_<tag>_<pid>); deleted at the end unless KEEP=1
//   KEEP     1: keep the archives (and the work directory)
//   FDCHECK  n>0: check the LP derivatives of the first n backward LPs by finite differences
//   OUTNAME  override the result file's lib prefix (default "stopt")
//   CUTBUF   data buffer (bytes) of the geners cut archive (default 4096; geners/StOpt default 1048576)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <Eigen/Dense>
#include <nlohmann/json.hpp>
#include "ClpSimplex.hpp"
#include "CoinPackedMatrix.hpp"
#include "geners/BinaryFileArchive.hh"
#include "geners/Record.hh"
#include "geners/Reference.hh"
#include "geners/vectorIO.hh"
#include "geners/arrayIO.hh"
#include "StOpt/core/utils/eigenGeners.h"
#include "StOpt/sddp/OptimizerSDDPBase.h"
#include "StOpt/sddp/SimulatorSDDPBaseTree.h"
#include "StOpt/sddp/SDDPFinalCutTree.h"
#include "StOpt/sddp/SDDPCutTree.h"
#include "StOpt/sddp/SDDPVisitedStatesTree.h"
#include "StOpt/sddp/SDDPVisitedStatesTreeGeners.h"
#include "StOpt/sddp/backwardSDDPTree.h"
#include "StOpt/sddp/forwardSDDPTree.h"

using json = nlohmann::json;
static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double cpuSeconds()
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec + ru.ru_stime.tv_sec + 1e-6 * (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
}
static int envInt(const char *n, int d)
{
    const char *v = std::getenv(n);
    return v ? std::atoi(v) : d;
}
static std::string envStr(const char *n, const std::string &d)
{
    const char *v = std::getenv(n);
    return v ? std::string(v) : d;
}
static int threadNum()
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

// ---------------------------------------------------------------- problem data (the per-node export)
struct Coef
{
    bool pernode = false;
    double v = 0.;
    std::vector<double> nv;
    double at(int i) const { return pernode ? nv[i] : v; }
};
static Coef parseCoef(const json &c)
{
    Coef r;
    if (c.is_number())
        r.v = c.get<double>();
    else if (c.is_string())
        r.v = (c.get<std::string>() == "inf") ? COIN_DBL_MAX : -COIN_DBL_MAX;
    else
    {
        r.pernode = true;
        for (const auto &x : c.at("node"))
            r.nv.push_back(x.get<double>());
    }
    return r;
}
static double clampInf(double v)
{
    if (v >= 1e30) return COIN_DBL_MAX;
    if (v <= -1e30) return -COIN_DBL_MAX;
    return v;
}
struct Var
{
    int stage;
    std::string name;
    Coef lb, ub, obj;
    int slot = -1, last_use = -1;
};
struct Term
{
    int var;
    Coef coef;
};
struct Con
{
    int stage;
    int sense; // -1 <=, 0 ==, 1 >=
    std::vector<Term> terms;
    Coef rhs;
};
struct Problem
{
    bool maximize = false;
    int T = 0;
    std::vector<int> K;
    std::vector<double> rootProbs;
    std::vector<std::vector<std::map<int, double>>> trans; // trans[t][i][j] = p, t -> t+1
    std::vector<Var> vars;
    std::vector<Con> cons;
    int nslot = 0;
    double objConst = 0., bound = 0., gamma = 1.;
    std::vector<std::vector<int>> paths;
    std::vector<std::vector<int>> stageVars, stageCons;
};

static Problem readProblem(const std::string &file, double gamma)
{
    std::ifstream in(file);
    if (!in) throw std::runtime_error("cannot open " + file);
    json d = json::parse(in);
    Problem P;
    P.maximize = d.at("maximize").get<bool>();
    P.T = d.at("T").get<int>();
    P.K = d.at("K").get<std::vector<int>>();
    P.rootProbs = d.at("root_probs").get<std::vector<double>>();
    P.gamma = gamma;
    P.trans.resize(P.T > 0 ? P.T - 1 : 0);
    for (int t = 0; t + 1 < P.T; ++t)
    {
        const json &tr = d.at("trans")[t];
        auto I = tr.at("i").get<std::vector<int>>();
        auto J = tr.at("j").get<std::vector<int>>();
        auto Pp = tr.at("p").get<std::vector<double>>();
        P.trans[t].resize(P.K[t]);
        for (size_t e = 0; e < I.size(); ++e)
            P.trans[t][I[e]][J[e]] += Pp[e];
    }
    for (const auto &v : d.at("vars"))
    {
        Var x;
        x.stage = v.at("stage").get<int>();
        x.name = v.at("name").get<std::string>();
        x.lb = parseCoef(v.at("lb"));
        x.ub = parseCoef(v.at("ub"));
        x.obj = parseCoef(v.at("obj"));
        if (v.contains("slot"))
        {
            x.slot = v.at("slot").get<int>();
            x.last_use = v.at("last_use").get<int>();
        }
        P.vars.push_back(std::move(x));
    }
    for (const auto &c : d.at("cons"))
    {
        Con x;
        x.stage = c.at("stage").get<int>();
        std::string s = c.at("sense").get<std::string>();
        x.sense = (s == "<=") ? -1 : (s == ">=" ? 1 : 0);
        for (const auto &tm : c.at("terms"))
            x.terms.push_back(Term{tm[0].get<int>(), parseCoef(tm[1])});
        x.rhs = parseCoef(c.at("rhs"));
        P.cons.push_back(std::move(x));
    }
    P.nslot = d.at("num_slots").get<int>();
    P.objConst = d.at("obj_const").get<double>();
    P.bound = d.at("bound").get<double>();
    for (const auto &p : d.at("paths"))
        P.paths.push_back(p.get<std::vector<int>>());
    P.stageVars.resize(P.T);
    P.stageCons.resize(P.T);
    for (size_t k = 0; k < P.vars.size(); ++k)
        P.stageVars[P.vars[k].stage].push_back(k);
    for (size_t k = 0; k < P.cons.size(); ++k)
        P.stageCons[P.cons[k].stage].push_back(k);
    return P;
}

// ---------------------------------------------------------------- per-date LP templates
// StOpt dates: 0 = artificial root (one node, passes the zero initial state, moves to the stage-0 nodes
// with root_probs), d = 1..T = lattice stage d-1, T+1 = final date (one node, final cut 0).
// The LP of a node, internally always a minimisation (sign = -1 for maximisation problems):
//   min sum_k sign*gamma^s*c_k(i) y_k + theta
//   s.t. stage constraints: own-stage variables in the matrix, earlier-stage variables (state slots,
//        incoming values x_q) moved to the row bounds;
//        cuts  theta - sum_{q created here} b_q y_{k(q)} >= a + sum_{q passed through} b_q x_q,
//        theta >= sign*bound.
// The outgoing state x_out (SDDP state of StOpt, size num_slots) has per slot q: y of the variable that
// creates the slot at this stage, x_q (pass-through: the resource lives on), or 0 (slot inactive).
struct StageTemplate
{
    int stage = -1;        // lattice stage (-1: artificial root)
    int nv = 0;            // own variables (columns 0..nv-1), theta = column nv
    std::vector<int> vars; // global var index per column
    struct Row
    {
        int sense;
        const Coef *rhs;
        std::vector<std::pair<int, const Coef *>> a; // (column, coef)
        std::vector<std::pair<int, const Coef *>> b; // (slot, coef) of incoming state terms
    };
    std::vector<Row> rows;
    std::vector<int> outKind; // per slot: column (>=0), -1 pass-through, -2 inactive
    std::vector<int> ptSlots; // pass-through slots
};

static std::vector<StageTemplate> buildTemplates(const Problem &P)
{
    int ns = P.nslot;
    // slot status per stage as in run_sddp.jl
    std::vector<std::vector<int>> status(P.T, std::vector<int>(ns, -2));
    for (size_t k = 0; k < P.vars.size(); ++k)
    {
        const Var &v = P.vars[k];
        if (v.slot < 0) continue;
        status[v.stage][v.slot] = k;
        for (int s = v.stage + 1; s < v.last_use; ++s)
            status[s][v.slot] = -1;
    }
    std::vector<StageTemplate> tm(P.T + 1);
    tm[0].stage = -1;
    tm[0].nv = 0;
    tm[0].outKind.assign(ns, -2);
    for (int t = 0; t < P.T; ++t)
    {
        StageTemplate &S = tm[t + 1];
        S.stage = t;
        S.vars = P.stageVars[t];
        S.nv = S.vars.size();
        std::unordered_map<int, int> col;
        for (int c = 0; c < S.nv; ++c)
            col[S.vars[c]] = c;
        S.outKind.assign(ns, -2);
        for (int q = 0; q < ns; ++q)
        {
            int st = status[t][q];
            if (st >= 0) S.outKind[q] = col.at(st);
            else if (st == -1)
            {
                S.outKind[q] = -1;
                S.ptSlots.push_back(q);
            }
        }
        for (int kc : P.stageCons[t])
        {
            const Con &c = P.cons[kc];
            StageTemplate::Row r;
            r.sense = c.sense;
            r.rhs = &c.rhs;
            for (const Term &tmm : c.terms)
            {
                const Var &v = P.vars[tmm.var];
                if (v.stage == t)
                    r.a.push_back({col.at(tmm.var), &tmm.coef});
                else
                {
                    if (v.slot < 0 || v.stage > t) throw std::runtime_error("term without state slot");
                    r.b.push_back({v.slot, &tmm.coef});
                }
            }
            S.rows.push_back(std::move(r));
        }
    }
    return tm;
}

// ---------------------------------------------------------------- the tree of uncertainty (geners archive)
static void writeTree(const Problem &P, const std::string &name)
{
    int nd = P.T + 2;
    gs::BinaryFileArchive ar(name.c_str(), "w");
    Eigen::ArrayXd dates(nd);
    for (int d = 0; d < nd; ++d) dates(d) = d;
    ar << gs::Record(dates, "dates", "");
    for (int d = 0; d < nd; ++d)
    {
        int k = (d == 0 || d == nd - 1) ? 1 : P.K[d - 1];
        Eigen::ArrayXXd pts(1, k);
        for (int i = 0; i < k; ++i) pts(0, i) = i; // node values are labels only
        ar << gs::Record(pts, "points", "");
    }
    for (int d = 0; d < nd - 1; ++d)
    {
        std::vector<double> proba;
        std::vector<std::vector<std::array<int, 2>>> con;
        auto add = [&](int i, int j, double p)
        {
            if (p <= 0.) return;
            con[i].push_back(std::array<int, 2> {{j, (int)proba.size()}});
            proba.push_back(p);
        };
        if (d == 0)
        {
            con.resize(1);
            for (int j = 0; j < P.K[0]; ++j) add(0, j, P.rootProbs[j]);
        }
        else if (d == nd - 2)
        {
            con.resize(P.K[P.T - 1]);
            for (int i = 0; i < P.K[P.T - 1]; ++i) add(i, 0, 1.);
        }
        else
        {
            int t = d - 1;
            con.resize(P.K[t]);
            for (int i = 0; i < P.K[t]; ++i)
                for (const auto &jp : P.trans[t][i]) add(i, jp.first, jp.second);
        }
        ar << gs::Record(proba, "proba", "");
        ar << gs::Record(con, "connection", "");
    }
    ar.flush();
}

// ---------------------------------------------------------------- simulator: lattice as StOpt tree
class LatticeSimulator : public StOpt::SimulatorSDDPBaseTree
{
    int m_mode; // 0 backward, 1 forward sampling, 2 forward along given paths
    int m_nbSimul;
    Eigen::ArrayXi m_nodePos;
    std::mt19937_64 m_gen;
    std::uniform_real_distribution<double> m_unif;
    const std::vector<std::vector<int>> *m_paths;

    int pathNode(int s, int d) const
    {
        int t = d - 1; // lattice stage
        if (t < 0 || t >= (int)(*m_paths)[s].size()) return 0;
        return (*m_paths)[s][t];
    }
    void startPositions()
    {
        m_nodePos = Eigen::ArrayXi::Zero(m_nbSimul);
        if (m_mode == 2)
            for (int s = 0; s < m_nbSimul; ++s) m_nodePos(s) = pathNode(s, 0);
    }

public:
    LatticeSimulator(const std::shared_ptr<gs::BinaryFileArchive> &ar, int mode, int nbSimul, unsigned long seed,
                     const std::vector<std::vector<int>> *paths = nullptr)
        : StOpt::SimulatorSDDPBaseTree(ar), m_mode(mode), m_nbSimul(nbSimul), m_gen(seed), m_unif(0., 1.), m_paths(paths)
    {
        resetTime();
    }
    int getNbSimul() const override { return m_nbSimul; }
    int getNbSample() const override { return 1; }
    int getNodeAssociatedToSim(const int &p_isim) const override { return m_nodePos(p_isim); }
    Eigen::ArrayXd getValueAssociatedToNode(const int &p_nodeIndex) const override { return m_nodesCurr.col(p_nodeIndex); }
    void stepForward() override
    {
        for (int s = 0; s < m_nbSimul; ++s)
            m_nodePos(s) = (m_mode == 2) ? pathNode(s, m_idateCur + 1) : getNodeReachedInForward(m_nodePos(s), m_unif(m_gen));
        updateDateIndex(m_idateCur + 1);
    }
    void stepBackward() override { updateDateIndex(m_idateCur - 1); }
    void resetTime() override
    {
        if (m_mode == 0)
            updateDateIndex(m_dates.size() - 1);
        else
        {
            updateDateIndex(0);
            startPositions();
        }
    }
    void updateSimulationNumberAndResetTime(const int &p_nbSimul) override
    {
        m_nbSimul = p_nbSimul;
        updateDateIndex(0);
        startPositions();
    }
};

// ---------------------------------------------------------------- the one-step optimizer (Clp)
struct CutView
{
    const std::vector<std::shared_ptr<StOpt::SDDPACut>> *tree = nullptr;
    Eigen::ArrayXXd arr; // final cuts (or empty)
    int size() const { return tree ? (int)tree->size() : (int)arr.cols(); }
    const double *col(int c) const { return tree ? (*tree)[c]->getCut()->data() : arr.data() + c * arr.rows(); }
};

struct NodeLP
{
    std::unique_ptr<ClpSimplex> model;
    int nrow0 = 0;
    std::vector<double> lo0, up0;      // constraint row bounds without the state shift
    std::vector<std::vector<double>> cuts; // stored cuts (a, b_0..b_{n-1})
    bool solved = false;
};

// Clp's status 0 ("optimal") with secondary status 2/3/4 means: the scaled problem is optimal but the
// unscaled one has primal and/or dual infeasibilities (5: gave up with flagged variables, 7: postsolve says
// not optimal, 8: bad element check). Such a solution can carry wrong duals, i.e. an invalid cut.
static bool lpGood(const ClpSimplex &m)
{
    if (!m.isProvenOptimal()) return false;
    int s = m.secondaryStatus();
    return !(s == 2 || s == 3 || s == 4 || s == 5 || s == 7 || s == 8);
}

struct LPResult
{
    double value = 0.;      // internal (min) value incl. theta
    double stageObj = 0.;   // user-sense stage objective
    std::vector<double> grad, xout, y;
    bool ok = true;
};

class LatticeOptimizer : public StOpt::OptimizerSDDPBase
{
public:
    const Problem &P;
    std::vector<StageTemplate> tm;
    double sign;
    std::shared_ptr<LatticeSimulator> m_back, m_for;
    double m_date = 0., m_dateNext = 0.;
    bool lpCache, memoOn;
    mutable std::vector<std::unordered_map<long long, std::unique_ptr<NodeLP>>> caches;
    std::vector<Eigen::ArrayXd> admissible;
    mutable std::atomic<long long> nsolves {0}, nfail {0}, nretry {0}, nsecondary {0};
    // backward memo (per backward date)
    mutable std::mutex memoMutex;
    mutable std::unordered_map<std::string, Eigen::ArrayXd> memo;
    // evaluation recording
    bool record = false;
    mutable std::vector<double> simTotals;
    mutable std::mutex fsMutex;
    mutable bool fsDone = false;
    mutable std::vector<double> fsValues;
    int r0 = 0;
    mutable std::atomic<int> fdLeft {0};
    mutable double fdMaxErr = 0.;

    LatticeOptimizer(const Problem &p, int nthreads, bool cache, bool memo_)
        : P(p), tm(buildTemplates(p)), sign(p.maximize ? -1. : 1.), lpCache(cache), memoOn(memo_), caches(nthreads)
    {
        r0 = std::max_element(P.rootProbs.begin(), P.rootProbs.end()) - P.rootProbs.begin();
    }

    void setSimulators(const std::shared_ptr<LatticeSimulator> &b, const std::shared_ptr<LatticeSimulator> &f)
    {
        m_back = b;
        m_for = f;
    }

    NodeLP *buildLP(int d, int node) const
    {
        const StageTemplate &S = tm[d];
        int s = S.stage;
        double w = (s >= 0) ? std::pow(P.gamma, s) : 1.;
        auto *lp = new NodeLP();
        int ncol = S.nv + 1, nrow = S.rows.size();
        std::vector<double> clo(ncol), cup(ncol), obj(ncol);
        for (int c = 0; c < S.nv; ++c)
        {
            const Var &v = P.vars[S.vars[c]];
            clo[c] = clampInf(v.lb.at(node));
            cup[c] = clampInf(v.ub.at(node));
            obj[c] = sign * w * v.obj.at(node);
        }
        clo[S.nv] = sign * P.bound; // valid bound on the (internal, min) cost-to-go
        cup[S.nv] = COIN_DBL_MAX;
        obj[S.nv] = 1.;
        std::vector<int> ri, ci;
        std::vector<double> el;
        lp->lo0.resize(nrow);
        lp->up0.resize(nrow);
        for (int r = 0; r < nrow; ++r)
        {
            const auto &R = S.rows[r];
            std::map<int, double> agg;
            for (const auto &a : R.a) agg[a.first] += a.second->at(node);
            for (const auto &a : agg)
            {
                ri.push_back(r);
                ci.push_back(a.first);
                el.push_back(a.second);
            }
            double rhs = R.rhs->at(node);
            lp->lo0[r] = (R.sense >= 0) ? rhs : -COIN_DBL_MAX;
            lp->up0[r] = (R.sense <= 0) ? rhs : COIN_DBL_MAX;
        }
        CoinPackedMatrix M(true, ri.data(), ci.data(), el.data(), (CoinBigIndex)el.size());
        M.setDimensions(nrow, ncol);
        lp->model.reset(new ClpSimplex());
        lp->model->setLogLevel(0);
        lp->model->loadProblem(M, clo.data(), cup.data(), obj.data(), lp->lo0.data(), lp->up0.data());
        lp->nrow0 = nrow;
        return lp;
    }

    CutView getCuts(const StOpt::SDDPCutOptBase &linCut, int node) const
    {
        CutView cv;
        if (const auto *ct = dynamic_cast<const StOpt::SDDPCutTree *>(&linCut))
        {
            const auto &all = ct->getCuts();
            if (node < (int)all.size()) cv.tree = &all[node];
            else cv.arr.resize(P.nslot + 1, 0);
        }
        else
            cv.arr = linCut.getCutsAssociatedToTheParticle(node);
        return cv;
    }

    void addCut(NodeLP &lp, const StageTemplate &S, const double *c) const
    {
        int ns = P.nslot;
        std::vector<int> cols {S.nv};
        std::vector<double> els {1.};
        for (int q = 0; q < ns; ++q)
            if (S.outKind[q] >= 0 && c[1 + q] != 0.)
            {
                cols.push_back(S.outKind[q]);
                els.push_back(-c[1 + q]);
            }
        lp.model->addRow(cols.size(), cols.data(), els.data(), c[0], COIN_DBL_MAX);
        lp.cuts.emplace_back(c, c + 1 + ns);
    }

    // Solve the LP of (date d, node) at incoming state x with the cuts of linCut.
    LPResult solve(int d, int node, const Eigen::ArrayXd &x, const StOpt::SDDPCutOptBase &linCut, bool wantY = false,
                   bool forceCold = false, bool probe = false) const
    {
        const StageTemplate &S = tm[d];
        int ns = P.nslot;
        CutView cv = getCuts(linCut, node);
        int nc = cv.size();
        std::unique_ptr<NodeLP> tmp;
        NodeLP *lp = nullptr;
        bool cache = lpCache && !forceCold;
        if (cache)
        {
            auto &C = caches[threadNum()];
            long long key = (long long)d * 1000000LL + node;
            auto it = C.find(key);
            if (it != C.end()) lp = it->second.get();
            bool rebuild = (lp == nullptr) || ((int)lp->cuts.size() > nc);
            if (!rebuild && !lp->cuts.empty())
            {
                const double *c = cv.col(lp->cuts.size() - 1);
                for (int k = 0; k <= ns && !rebuild; ++k)
                    if (c[k] != lp->cuts.back()[k]) rebuild = true;
            }
            if (rebuild)
            {
                C[key].reset(buildLP(d, node));
                lp = C[key].get();
            }
        }
        else
        {
            tmp.reset(buildLP(d, node));
            lp = tmp.get();
        }
        auto prepare = [&](NodeLP &L)
        {
            for (int c = L.cuts.size(); c < nc; ++c) addCut(L, S, cv.col(c));
            ClpSimplex &m = *L.model;
            // row bounds for the incoming state
            for (int r = 0; r < L.nrow0; ++r)
            {
                double sh = 0.;
                for (const auto &b : S.rows[r].b) sh += b.second->at(node) * x(b.first);
                double lo = L.lo0[r], up = L.up0[r];
                m.setRowBounds(r, lo > -COIN_DBL_MAX ? lo - sh : lo, up < COIN_DBL_MAX ? up - sh : up);
            }
            for (int c = 0; c < nc; ++c)
            {
                const auto &cut = L.cuts[c];
                double lo = cut[0];
                for (int q : S.ptSlots) lo += cut[1 + q] * x(q);
                m.setRowLower(L.nrow0 + c, lo);
            }
        };
        prepare(*lp);
        if (cache && lp->solved)
            lp->model->dual(0);
        else
        {
            ClpSolve so;
            so.setSolveType(ClpSolve::useDual);
            so.setPresolveType(cache ? ClpSolve::presolveOff : ClpSolve::presolveOn);
            lp->model->initialSolve(so);
        }
        if (!lpGood(*lp->model))
        {
            // numerical trouble (mostly of a warm-started model): solve a freshly built model (dual with
            // presolve; then primal without scaling on another fresh model) and keep it in the cache
            nretry++;
            if (lp->model->isProvenOptimal())
            {
                long long k = nsecondary++;
                if (k < 5 && !probe)
                    std::cerr << "LP optimal only in the scaled problem: date " << d << " node " << node << " secondary status "
                              << lp->model->secondaryStatus() << " cuts " << nc << std::endl;
            }
            std::unique_ptr<NodeLP> fresh(buildLP(d, node));
            prepare(*fresh);
            ClpSolve so;
            so.setSolveType(ClpSolve::useDual);
            so.setPresolveType(ClpSolve::presolveOn);
            fresh->model->initialSolve(so);
            if (!lpGood(*fresh->model))
            {
                fresh.reset(buildLP(d, node));
                prepare(*fresh);
                fresh->model->scaling(0);
                fresh->model->primal();
            }
            if (lpGood(*fresh->model) || !lpGood(*lp->model))
            {
                if (cache)
                {
                    auto &C = caches[threadNum()];
                    long long key = (long long)d * 1000000LL + node;
                    C[key] = std::move(fresh);
                    lp = C[key].get();
                }
                else
                {
                    tmp = std::move(fresh);
                    lp = tmp.get();
                }
            }
        }
        ClpSimplex &m = *lp->model;
        nsolves++;
        LPResult res;
        lp->solved = true;
        if (!lpGood(m))
        {
            res.ok = false;
            lp->solved = false;
            if (!probe)
            {
                long long nf = nfail++;
                if (nf < 5)
                {
                    std::cerr << "LP not optimal: date " << d << " node " << node << " status " << m.status() << "/"
                              << m.secondaryStatus() << " cuts " << nc << " state";
                    for (int q = 0; q < ns; ++q) std::cerr << " " << x(q);
                    std::cerr << std::endl;
                    if (std::getenv("DUMPFAIL"))
                    {
                        std::string f = std::string(std::getenv("DUMPFAIL")) + "_d" + std::to_string(d) + "_n" + std::to_string(node) + "_" + std::to_string(nf) + ".mps";
                        m.writeMps(f.c_str());
                    }
                }
            }
        }
        const double *dual = m.dualRowSolution();
        const double *pr = m.primalColumnSolution();
        res.value = m.objectiveValue();
        res.grad.assign(ns, 0.);
        for (int r = 0; r < lp->nrow0; ++r)
            for (const auto &b : S.rows[r].b) res.grad[b.first] -= dual[r] * b.second->at(node);
        for (int q : S.ptSlots)
        {
            double g = 0.;
            for (int c = 0; c < nc; ++c) g += dual[lp->nrow0 + c] * lp->cuts[c][1 + q];
            res.grad[q] += g;
        }
        res.xout.assign(ns, 0.);
        for (int q = 0; q < ns; ++q)
        {
            int k = S.outKind[q];
            res.xout[q] = (k >= 0) ? pr[k] : (k == -1 ? x(q) : 0.);
        }
        double so = 0.;
        double w = (S.stage >= 0) ? std::pow(P.gamma, S.stage) : 1.;
        for (int c = 0; c < S.nv; ++c) so += w * P.vars[S.vars[c]].obj.at(node) * pr[c];
        if (S.stage == 0) so += P.objConst;
        res.stageObj = so;
        if (wantY) res.y.assign(pr, pr + S.nv);
        return res;
    }

    void fdCheck(int d, int node, const Eigen::ArrayXd &x, const StOpt::SDDPCutOptBase &linCut, const LPResult &r) const
    {
        double h = 1e-4;
        for (int q = 0; q < P.nslot; ++q)
        {
            Eigen::ArrayXd xp = x, xm = x;
            xp(q) += h;
            xm(q) -= h;
            LPResult a = solve(d, node, xp, linCut, false, true, true), b = solve(d, node, xm, linCut, false, true, true);
            double fdp = (a.value - r.value) / h, fdm = (r.value - b.value) / h;
            // convexity: a subgradient lies between the one-sided difference quotients; a side whose probe
            // is infeasible (boundary of the domain) does not constrain it
            double err = 0.;
            if (b.ok && r.grad[q] < fdm) err = fdm - r.grad[q];
            if (a.ok && r.grad[q] > fdp) err = r.grad[q] - fdp;
            err /= std::max(1., std::fabs(r.grad[q]));
            std::lock_guard<std::mutex> g(fsMutex);
            if (err > fdMaxErr) fdMaxErr = err;
            if (err > 1e-5)
                std::cerr << "FD mismatch date " << d << " node " << node << " slot " << q << " grad " << r.grad[q]
                          << " fd- " << fdm << " fd+ " << fdp << std::endl;
        }
    }

    Eigen::ArrayXd oneStepBackward(const StOpt::SDDPCutOptBase &p_linCut, const std::tuple<std::shared_ptr<Eigen::ArrayXd>, int, int> &p_aState,
                                   const Eigen::ArrayXd &, const int &) const override
    {
        int d = std::lround(m_dateNext);
        int node = std::get<1>(p_aState);
        const Eigen::ArrayXd &x = *std::get<0>(p_aState);
        std::string key;
        if (memoOn)
        {
            key.assign((const char *)x.data(), x.size() * sizeof(double));
            key.append((const char *)&node, sizeof(int));
            std::lock_guard<std::mutex> g(memoMutex);
            auto it = memo.find(key);
            if (it != memo.end()) return it->second;
        }
        LPResult r = solve(d, node, x, p_linCut);
        if (fdLeft > 0 && fdLeft-- > 0) fdCheck(d, node, x, p_linCut, r);
        Eigen::ArrayXd out(1 + P.nslot);
        out(0) = r.value;
        for (int q = 0; q < P.nslot; ++q) out(1 + q) = r.grad[q];
        if (!r.ok)
        {
            // no reliable solution: the cut theta >= bound (the valid bound of every cost-to-go) instead of a
            // cut from a wrong solution
            out.setZero();
            out(0) = sign * P.bound;
        }
        if (memoOn)
        {
            std::lock_guard<std::mutex> g(memoMutex);
            memo.emplace(key, out);
        }
        return out;
    }

    double oneStepForward(const Eigen::ArrayXd &p_aParticle, Eigen::ArrayXd &p_state, Eigen::ArrayXd &p_stateToStore,
                          const StOpt::SDDPCutOptBase &p_linCut, const int &p_isimu) const override
    {
        int d = std::lround(m_date);
        int node = std::lround(p_aParticle(0));
        bool wantY = record && tm[d].stage == 0 && node == r0 && !fsDone;
        LPResult r = solve(d, node, p_state, p_linCut, wantY);
        for (int q = 0; q < P.nslot; ++q) p_state(q) = r.xout[q];
        p_stateToStore = p_state;
        if (record)
        {
            simTotals[p_isimu] += r.stageObj;
            if (wantY)
            {
                std::lock_guard<std::mutex> g(fsMutex);
                if (!fsDone)
                {
                    fsValues = r.y;
                    fsDone = true;
                }
            }
        }
        return r.stageObj;
    }

    void updateDates(const double &p_date, const double &p_dateNext) override
    {
        m_date = p_date;
        m_dateNext = p_dateNext;
        std::lock_guard<std::mutex> g(memoMutex);
        memo.clear();
    }

    Eigen::ArrayXd oneAdmissibleState(const double &p_date) override { return admissible.at(std::lround(p_date)); }
    int getStateSize() const override { return P.nslot; }
    std::shared_ptr<StOpt::SimulatorSDDPBase> getSimulatorBackward() const override { return m_back; }
    std::shared_ptr<StOpt::SimulatorSDDPBase> getSimulatorForward() const override { return m_for; }

    // admissible states for StOpt's first backward sweep: outgoing states of a forward pass without cuts
    // (theta at its bound) along the first evaluation path
    void computeAdmissible()
    {
        int nd = P.T + 2;
        admissible.assign(nd, Eigen::ArrayXd::Zero(P.nslot));
        StOpt::SDDPFinalCutTree noCut(Eigen::ArrayXXd::Zero(P.nslot + 1, 0));
        Eigen::ArrayXd x = Eigen::ArrayXd::Zero(P.nslot);
        for (int d = 1; d < nd - 1; ++d)
        {
            int node = P.paths.empty() ? 0 : P.paths[0][d - 1];
            LPResult r = solve(d, node, x, noCut, false, true);
            if (!r.ok) throw std::runtime_error("warm-up LP infeasible at date " + std::to_string(d));
            for (int q = 0; q < P.nslot; ++q) x(q) = r.xout[q];
            admissible[d] = x;
        }
    }
};

// ---------------------------------------------------------------- helpers
static int countVisited(const std::string &name, int ndatesMinus1)
{
    gs::BinaryFileArchive ar(name.c_str(), "r");
    gs::Reference<StOpt::SDDPVisitedStatesTree> ref(ar, "States", "Top");
    int n = 0;
    for (int d = 0; d < ndatesMinus1 - 1 && d < (int)ref.size(); ++d) n += ref.get(d)->getStateSize();
    return n;
}

// Peak resident memory in MB.
static double maxrssMb()
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return ru.ru_maxrss / 1048576.0;   // bytes on macOS
#else
    return ru.ru_maxrss / 1024.0;      // kilobytes on Linux
#endif
}

// Load averages (1, 5, 15 minutes), rounded to 0.01.
static std::vector<double> loadAverages()
{
    double l[3] = {0., 0., 0.};
    if (getloadavg(l, 3) != 3) return {};
    return {std::round(l[0] * 100) / 100, std::round(l[1] * 100) / 100, std::round(l[2] * 100) / 100};
}

int main(int argc, char **argv)
{
    double T_START = now();
    if (argc < 5)
    {
        std::cerr << "usage: stopt_sddp <case> <variant> <threads> <tag>" << std::endl;
        return 1;
    }
    std::string caseName = argv[1], variant = argv[2], tag = argv[4];
    int threads = std::atoi(argv[3]);
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    const char *dataDir = std::getenv("BENCH_DATA"), *resultsDir = std::getenv("BENCH_RESULTS");
    if (!dataDir || !*dataDir || !resultsDir || !*resultsDir || ((!std::getenv("WORKDIR") || !*std::getenv("WORKDIR")) &&
                                                               (!std::getenv("STOPT_WORK") || !*std::getenv("STOPT_WORK"))))
    {
        std::cerr << "stopt_sddp needs BENCH_DATA, BENCH_RESULTS and STOPT_WORK (or WORKDIR); run_stopt.sh sets them" << std::endl;
        return 1;
    }
    std::string base = std::string(dataDir) + "/" + caseName;
    if (!std::ifstream(base + ".variants.json"))
    {
        std::cerr << "cannot open " << base << ".variants.json (run harness/prepare.py and sddpjl/export.py first)" << std::endl;
        return 1;
    }
    json vall = json::parse(std::ifstream(base + ".variants.json"));
    if (!vall.contains(variant)) { std::cerr << "unknown variant " << variant << std::endl; return 1; }
    json vopt = vall[variant];
    json fo = vopt.value("fast", json::object());
    if (fo.contains("risk_measure") && fo["risk_measure"].get<std::string>() != "expectation")
    {
        std::cerr << "UNSUPPORTED: StOpt's tree SDDP has no risk measure (conditional expectation of cuts with the tree "
                  "probabilities only); variant " << variant << " uses " << fo["risk_measure"] << std::endl;
        return 2;
    }
    double gamma = fo.value("discount_factor", 1.0);
    int iters = vopt.at("iterations").get<int>();
    if (std::getenv("ITERS")) iters = std::atoi(std::getenv("ITERS"));
    int interval = envInt("INTERVAL", vopt.value("interval", 10));
    int nsim = envInt("NSIM", 1);
    double tmax = std::getenv("TMAX") ? std::atof(std::getenv("TMAX")) : -1.;
    bool useTarget = std::getenv("TARGET") && std::getenv("STOP_REL");
    double target = useTarget ? std::atof(std::getenv("TARGET")) : 0., stopRel = useTarget ? std::atof(std::getenv("STOP_REL")) : 0.;
    bool lpcache = envInt("LPCACHE", 1) != 0;
    bool memo = envInt("MEMO", 1) != 0;
    unsigned long seed = envInt("SEED", 12345);
    std::string libName = envStr("OUTNAME", "stopt");
    std::vector<double> checkpoints;
    {
        std::stringstream ss(envStr("CHECKPOINTS", ""));
        std::string item;
        while (std::getline(ss, item, ','))
            if (!item.empty()) checkpoints.push_back(std::atof(item.c_str()));
        std::sort(checkpoints.begin(), checkpoints.end());
    }
    if (!checkpoints.empty() && (tmax > 0. || useTarget))
    {
        std::cerr << "CHECKPOINTS excludes TMAX and TARGET" << std::endl;
        return 1;
    }

    Problem P = readProblem(base + ".sddpjl.json", gamma);
    json out;
    out["lib"] = libName;
    out["case"] = caseName;
    out["variant"] = variant;
    out["threads"] = threads;
    out["tag"] = tag;
    out["iterations"] = iters;
    {   // commit and dirty flag from run_stopt.sh (BENCH_COMMIT, BENCH_DIRTY), machine and load, as the other runners
        char host[256] = "";
        gethostname(host, sizeof host - 1);
        out["provenance"] = {{"commit", envStr("BENCH_COMMIT", "unknown")}, {"dirty", envStr("BENCH_DIRTY", "0") == "1"},
                             {"host", std::string(host)}, {"cpus", (int)std::thread::hardware_concurrency()},
                             {"loadavg_start", loadAverages()}};
    }
    out["t_import"] = now() - T_START;
    out["solver"] = "clp";
#ifdef STOPT_GIT
    out["version"] = std::string("StOpt git ") + STOPT_GIT;
#endif
    out["config"] = {{"nsim_per_iteration", nsim}, {"lpcache", lpcache}, {"memo", memo}, {"seed", seed},
                     {"risk", "expectation"}, {"cut_archive_buffer", envInt("CUTBUF", 4096)}, {"interval", interval},
                     {"time_cap", tmax}, {"checkpoints", checkpoints}};
    if (useTarget) out["config"]["stop"] = {{"target", target}, {"rel", stopRel}};

    // ---------------- build: tree archive, simulators, optimizer
    double t0 = now();
    std::string work = envStr("WORKDIR", "");
    if (work.empty())
        work = envStr("STOPT_WORK", "") + "/" + caseName + "_" + variant + "_t" + std::to_string(threads) + "_" + tag + "_" +
               std::to_string(getpid());
    std::string cmd = "mkdir -p '" + work + "'";
    if (std::system(cmd.c_str()) != 0) { std::cerr << "cannot create " << work << std::endl; return 1; }
    std::string nameTree = work + "/tree", nameCut = work + "/cuts", nameVisited = work + "/visited";
    writeTree(P, nameTree);
    auto treeAr = std::make_shared<gs::BinaryFileArchive>(nameTree.c_str(), "r");
    auto simBack = std::make_shared<LatticeSimulator>(treeAr, 0, 0, seed);
    auto simFor = std::make_shared<LatticeSimulator>(treeAr, 1, nsim, seed);
    auto opt = std::make_shared<LatticeOptimizer>(P, std::max(threads, 1), lpcache, memo);
    opt->setSimulators(simBack, simFor);
    std::shared_ptr<StOpt::OptimizerSDDPBase> optBase = opt;
    std::shared_ptr<StOpt::SimulatorSDDPBaseTree> simBackBase = simBack, simForBase = simFor;
    Eigen::ArrayXd dates = simBack->getDates();
    int nd = dates.size();
    Eigen::ArrayXd initialState = Eigen::ArrayXd::Zero(P.nslot);
    StOpt::SDDPFinalCutTree finCut(Eigen::ArrayXXd::Zero(P.nslot + 1, 1));
    out["t_build"] = now() - t0;

    // ---------------- solve: the loop of StOpt's backwardForwardSDDPTree (which does not compile without
    // USE_MPI) without its convergence test: backward sweep (cuts), then forward sweep (new states)
    double ts = now(), cs = cpuSeconds();
    opt->computeAdmissible();
    {
        gs::BinaryFileArchive arInit(nameVisited.c_str(), "w");
        std::vector<std::unique_ptr<StOpt::SDDPVisitedStatesTree>> vec(nd - 1);
        for (int idate = nd - 2; idate > 0; --idate)
        {
            simBack->updateDateIndex(idate);
            vec[idate] = std::make_unique<StOpt::SDDPVisitedStatesTree>(simBack->getNbNodes());
            auto st = std::make_shared<Eigen::ArrayXd>(opt->oneAdmissibleState(dates(idate)));
            vec[idate]->addVisitedStateForAll(st, simBack->getNbNodes());
        }
        simBack->updateDateIndex(0);
        vec[0] = std::make_unique<StOpt::SDDPVisitedStatesTree>(1);
        vec[0]->addVisitedStateForAll(std::make_shared<Eigen::ArrayXd>(initialState), simBack->getNbNodes());
        for (int idate = 0; idate < nd - 1; ++idate) arInit << gs::Record(*vec[idate], "States", "Top");
    }
    opt->fdLeft = envInt("FDCHECK", 0);
    // StOpt's own driver opens the cut archive with geners' default 1 MB data buffer; every cut record read
    // after a seek then refills the whole buffer. CUTBUF sets the buffer size (default 4096 bytes).
    unsigned cutbuf = envInt("CUTBUF", 4096);
    auto archiveForCuts = std::make_shared<gs::BinaryFileArchive>(nameCut.c_str(), "w+", nullptr, cutbuf);
    // policy evaluation on the common lattice paths (StOpt's forward sweep along given paths, without new
    // visited states): the discounted path totals in opt->simTotals, and returns StOpt's own forward mean
    int npath = P.paths.size();
    auto evaluate = [&]() {
        auto simPath = std::make_shared<LatticeSimulator>(treeAr, 2, npath, seed, &P.paths);
        std::shared_ptr<StOpt::SimulatorSDDPBaseTree> simPathBase = simPath;
        opt->record = true;
        opt->fsDone = false;
        opt->simTotals.assign(npath, 0.);
        double meanFwd = StOpt::forwardSDDPTree(optBase, simPathBase, dates, initialState, finCut, false, archiveForCuts, nameVisited);
        opt->record = false;
        return meanFwd;
    };
    auto meanSe = [&](double &mu, double &se) {
        mu = 0.;
        for (double v : opt->simTotals) mu += v;
        mu /= npath;
        double var = 0.;
        for (double v : opt->simTotals) var += (v - mu) * (v - mu);
        var /= (npath - 1);
        se = std::sqrt(var / npath);
    };
    std::vector<int> sIter, sCuts;
    std::vector<double> sBound, sSec;
    std::vector<long long> sSolves;
    long long totalCuts = 0;
    double bound = 0.;
    int done = 0;
    bool capped = false, reached = false;
    double tEval = 0.;                   // evaluation seconds at the checkpoints (not training time)
    long long evalSolves = 0, evalFails = 0;   // their LP solves and failures (not training either)
    size_t nextCk = 0;
    json cks = json::array();
    auto trained = [&]() { return now() - ts - tEval; };
    for (int it = 0; it < iters; ++it)
    {
        if (tmax > 0. && trained() >= tmax)
        {
            capped = true;
            break;
        }
        totalCuts += countVisited(nameVisited, nd - 1);
        simBack->resetTime();
        double bwd = StOpt::backwardSDDPTree(optBase, simBackBase, dates, initialState, finCut, nameVisited, archiveForCuts);
        bound = opt->sign * bwd + P.objConst; // user sense
        simFor->resetTime();
        StOpt::forwardSDDPTree(optBase, simForBase, dates, initialState, finCut, true, archiveForCuts, nameVisited);
        int k = it + 1;
        done = k;
        if (useTarget)
        {
            double gap = P.maximize ? bound - target : target - bound;
            reached = gap <= stopRel * std::fabs(target);
        }
        double sec = trained();
        bool due = nextCk < checkpoints.size() && sec >= checkpoints[nextCk];
        bool last = (k == iters) || reached || (tmax > 0. && sec >= tmax) || due;
        if (k % interval == 0 || last)
        {
            sIter.push_back(k);
            sBound.push_back(bound);
            sSec.push_back(sec);
            sCuts.push_back(totalCuts);
            sSolves.push_back(opt->nsolves.load() - evalSolves);
            std::cerr.precision(10);
            std::cerr << "iter " << k << " bound " << bound << " cuts " << totalCuts << " solves " << sSolves.back()
                      << " t " << sec << std::endl;
        }
        for (; nextCk < checkpoints.size() && sec >= checkpoints[nextCk]; ++nextCk)
        {
            double te = now();
            long long ns = opt->nsolves.load(), nf = opt->nfail.load();
            evaluate();
            te = now() - te;
            tEval += te;
            evalSolves += opt->nsolves.load() - ns;
            evalFails += opt->nfail.load() - nf;
            double mu, se;
            meanSe(mu, se);
            cks.push_back({{"checkpoint", checkpoints[nextCk]}, {"seconds", sec}, {"iteration", k}, {"bound", bound},
                           {"sim_mean", mu}, {"sim_se", se}, {"sim_n", npath}, {"t_sim", te}, {"maxrss_mb", maxrssMb()},
                           {"loadavg", loadAverages()}, {"memory_stop", false}, {"costs", opt->simTotals}});
            std::cerr << "checkpoint " << checkpoints[nextCk] << " s: iteration " << k << " policy value " << mu
                      << " (se " << se << "), evaluation " << te << " s" << std::endl;
        }
        if (reached || (!checkpoints.empty() && nextCk == checkpoints.size())) break;
    }
    out["t_solve"] = now() - ts - tEval;
    out["cpu_solve"] = cpuSeconds() - cs; // process CPU time of the training (all threads)
    out["iterations"] = done;
    out["iterations_requested"] = iters;
    out["time_capped"] = !reached && (capped || (tmax > 0. && done < iters));
    if (!checkpoints.empty())
    {
        out["checkpoints"] = cks;
        out["t_sim"] = tEval;
    }
    out["stopped_at_target"] = reached;
    out["summary"] = {{"iteration", sIter}, {"bound", sBound}, {"seconds", sSec}, {"cuts", sCuts}, {"solves", sSolves}};
    long long failTrain = opt->nfail.load() - evalFails;
    out["lp_failures_train"] = failTrain;
    out["bound"] = bound;
    if (opt->fdLeft.load() != envInt("FDCHECK", 0)) out["fd_max_rel_err"] = opt->fdMaxErr;

    // ---------------- policy evaluation on the common lattice paths (the last checkpoint's with CHECKPOINTS,
    // unless the iterations ran out before the first checkpoint)
    double mu, se;
    if (cks.empty())
    {
        double tsim = now();
        double meanFwd = evaluate();
        out["t_sim"] = now() - tsim;
        out["sim_mean_stopt_forward"] = meanFwd;
        meanSe(mu, se);
    }
    else
    {
        mu = cks.back()["sim_mean"].get<double>();
        se = cks.back()["sim_se"].get<double>();
    }
    out["lp_failures_sim"] = opt->nfail.load() - failTrain;
    if (!checkpoints.empty()) out["lp_solves_sim"] = evalSolves;
    out["status"] = opt->nfail.load() ? "lp_failures" : (!checkpoints.empty() ? "checkpoints" : out["time_capped"].get<bool>() ? "time_limit" : (reached ? "target_reached" : "iteration_limit"));
    out["sim_mean"] = mu;
    out["sim_se"] = se;
    out["sim_n"] = npath;
    json fs = json::object();
    const StageTemplate &S0 = opt->tm[1];
    for (int c = 0; c < S0.nv && c < (int)opt->fsValues.size(); ++c) fs[P.vars[S0.vars[c]].name] = opt->fsValues[c];
    out["first_stage"] = fs;
    out["lp_solves"] = opt->nsolves.load();
    out["lp_fresh_retries"] = opt->nretry.load();
    out["lp_scaled_only_optimal"] = opt->nsecondary.load();
    out["t_total"] = now() - T_START;
    out["provenance"]["loadavg_end"] = loadAverages();
    out["maxrss_mb"] = maxrssMb();
    struct stat stc;
    if (stat((nameCut + ".0.gsbd").c_str(), &stc) == 0) out["cut_archive_mb"] = stc.st_size / 1048576.0;

    std::string destDir = std::string(resultsDir) + "/" + caseName + "/" + variant;
    cmd = "mkdir -p '" + destDir + "'";
    if (std::system(cmd.c_str()) != 0) return 1;
    std::string dest = destDir + "/" + libName + "_t" + std::to_string(threads) + "_" + tag + ".json";
    std::ofstream(dest) << out.dump(1);
    if (envInt("KEEP", 0) == 0)
    {
        archiveForCuts.reset();
        cmd = "rm -rf '" + work + "'";
        if (std::system(cmd.c_str()) != 0) std::cerr << "cannot remove " << work << std::endl;
    }
    json brief = {{"lib", libName}, {"case", caseName}, {"variant", variant}, {"threads", threads}, {"bound", out["bound"]},
                  {"sim_mean", out["sim_mean"]}, {"sim_se", out["sim_se"]}, {"t_solve", out["t_solve"]}, {"t_total", out["t_total"]}};
    std::cout << brief.dump() << std::endl;
    return 0;
}
