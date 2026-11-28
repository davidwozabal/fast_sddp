// Probability distributions and Markov processes that generate sample paths of the random state.
//
// Architecture: the stochastic input of a model is a MarkovProcess over named state variables
// (for example the inflows of the Brazilian case). Its paths are used in three places: to build
// the scenario lattice (lattice.hpp, build_lattice), to drive the forward pass of the SDDP
// iteration directly (SddpOptions::forward_on_process) and to simulate the trained policy
// (Policy::simulate). Distributions are the building blocks of processes (error terms, initial
// states, stagewise independent draws).
//
// Thread safety: all const member functions may be called concurrently, each caller with its own
// Rng. EmpiricalDist without replacement and TimeSeriesSample in round-robin mode keep shared
// state that is guarded by a mutex.
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fsddp/common.hpp"

namespace fsddp {

/// A multivariate probability distribution of fixed dimension.
class Distribution {
public:
    virtual ~Distribution() = default;
    /// Number of components of a draw.
    virtual int dim() const = 0;
    /// Writes one draw (dim() values) into out, consuming random numbers from rng.
    virtual void sample(double* out, Rng& rng) const = 0;
    /// Writes the mean (dim() values) into out.
    virtual void mean(double* out) const = 0;
};

/// Point mass at a fixed vector.
class ConstantDist : public Distribution {
public:
    explicit ConstantDist(std::vector<double> value);
    int dim() const override;
    void sample(double* out, Rng& rng) const override;
    void mean(double* out) const override;
    const std::vector<double>& values() const { return value_; }
private:
    std::vector<double> value_;
};

/// Independent uniform components on [lo[i], hi[i]].
class UniformDist : public Distribution {
public:
    UniformDist(std::vector<double> lo, std::vector<double> hi);
    int dim() const override;
    void sample(double* out, Rng& rng) const override;
    void mean(double* out) const override;
private:
    std::vector<double> lo_, hi_;
};

/// Multivariate normal with full covariance (row-major dim x dim).
///
/// A draw is mu + L z with z standard normal and L the lower Cholesky factor of the covariance,
/// computed once at construction. An all-zero covariance gives a point mass at mu; a singular
/// positive semi-definite covariance is factorized with a tiny diagonal jitter, and a component of
/// zero variance then gets a zero row of L (it is exactly mu_i in every draw).
class NormalDist : public Distribution {
public:
    NormalDist(std::vector<double> mu, std::vector<double> cov);
    /// Independent components with standard deviations sd.
    static NormalDist diagonal(std::vector<double> mu, std::vector<double> sd);
    int dim() const override;
    void sample(double* out, Rng& rng) const override;
    void mean(double* out) const override;
    const std::vector<double>& mu() const { return mu_; }
    const std::vector<double>& cov() const { return cov_; }
private:
    std::vector<double> mu_, cov_, chol_;   // chol_ lower triangular, row-major
};

/// Lognormal: exp of a NormalDist. The parameters are the mean and covariance of the logarithm;
/// mean() returns the mean of the lognormal itself, exp(mu_i + cov_ii / 2).
class LognormalDist : public Distribution {
public:
    LognormalDist(std::vector<double> mu_log, std::vector<double> cov_log);
    int dim() const override;
    void sample(double* out, Rng& rng) const override;
    void mean(double* out) const override;
    /// The normal distribution of the logarithm.
    const NormalDist& log_normal() const { return normal_; }
private:
    NormalDist normal_;
};

/// Rows of a sample matrix (n x dim, row-major). With replacement: uniform row draws. Without:
/// a shuffled cycle through all rows, reshuffled when exhausted (the cycle is shared by all callers).
class EmpiricalDist : public Distribution {
public:
    EmpiricalDist(std::vector<double> rows, int dim, bool with_replacement = true);
    int dim() const override;
    void sample(double* out, Rng& rng) const override;
    void mean(double* out) const override;
private:
    std::vector<double> rows_;
    int dim_;
    bool with_replacement_;
    mutable std::vector<int> order_;   // shuffled row order (without replacement)
    mutable std::size_t cursor_ = 0;   // next position in order_
};

/// Student-t type distribution x = mu + B t, where t has independent univariate Student-t components
/// t_k with df[k] degrees of freedom and B is a dim x k loading matrix (row-major). The factories
/// give three standard forms: multivariate (B = diag(scale) L with L the Cholesky factor of a
/// correlation matrix), diagonal (B = diag(scale)) and reduced (column k of B = scale[k] * component k).
/// With equal degrees of freedom nu > 2 the covariance is nu / (nu - 2) B B^T. mean() returns mu
/// (the mean exists for df > 1).
class StudentTDist : public Distribution {
public:
    StudentTDist(std::vector<double> mu, std::vector<double> loading, std::vector<double> df);
    static StudentTDist multivariate(std::vector<double> mu, std::vector<double> scale,
                                     std::vector<double> correlation, std::vector<double> df);
    static StudentTDist diagonal(std::vector<double> mu, std::vector<double> scale, std::vector<double> df);
    /// components: k x dim, row-major (one loading vector per row).
    static StudentTDist reduced(std::vector<double> mu, std::vector<double> scale, std::vector<double> df,
                                std::vector<double> components);
    int dim() const override;
    void sample(double* out, Rng& rng) const override;
    void mean(double* out) const override;
    /// Number of Student-t factors k.
    int num_factors() const { return static_cast<int>(df_.size()); }
    /// Loading matrix B (dim x k, row-major).
    const std::vector<double>& loading() const { return loading_; }
private:
    std::vector<double> mu_, loading_, df_;   // loading_ dim x k, row-major
};

/// Gaussian copula with empirical marginals. The sample (n x dim, row-major) is sorted per column;
/// the given Spearman rank correlation is converted to the Pearson correlation 2 sin(pi rho / 6) of
/// the latent normal vector z = L n (L its Cholesky factor). A draw maps z_i through the standard
/// normal CDF to u_i and returns the sorted sample value of rank floor(u_i n) (0-based, at most
/// n - 1) in column i, so every sample value has probability 1/n: the marginals are the empirical
/// distributions of the columns, and mean() is the sample mean.
class GaussianCopula : public Distribution {
public:
    GaussianCopula(std::vector<double> rows, int dim, std::vector<double> rank_correlation);
    int dim() const override;
    void sample(double* out, Rng& rng) const override;
    void mean(double* out) const override;
    /// Pearson correlation of the latent normal vector (row-major dim x dim).
    const std::vector<double>& normal_correlation() const { return corr_; }
private:
    int dim_, n_;
    std::vector<double> sorted_;   // dim x n: column i sorted ascending at sorted_[i * n_ ...]
    std::vector<double> mean_, corr_, chol_;
};

/// Concatenation of independent distributions: the parts are drawn one after the other from the
/// same random stream, and the draw is their concatenation.
class CombinedDist : public Distribution {
public:
    explicit CombinedDist(std::vector<std::shared_ptr<Distribution>> parts);
    int dim() const override;
    void sample(double* out, Rng& rng) const override;
    void mean(double* out) const override;
    const std::vector<std::shared_ptr<Distribution>>& parts() const { return parts_; }
private:
    std::vector<std::shared_ptr<Distribution>> parts_;
    int dim_ = 0;
};

/// A discrete-time stochastic process with a fixed number of stages and a constant state dimension.
///
/// Stages are t = 0 .. num_stages()-1; the state at every stage has dim() components named by
/// names(). Implementations are immutable after construction (apart from the documented shared
/// cursors), so paths can be sampled concurrently with separate random streams.
class MarkovProcess {
public:
    virtual ~MarkovProcess() = default;
    virtual int num_stages() const = 0;
    virtual int dim() const = 0;
    virtual const std::vector<std::string>& names() const = 0;
    /// Writes one path, num_stages() * dim() values, stage-major (path[t * dim() + d]).
    virtual void sample_path(double* path, Rng& rng) const = 0;
    /// Conditional expectation E[x_{t+1} | x_t = x] (dim() values into out); returns false when the
    /// process cannot provide it. Used for coefficients that refer to expected values (Coef::avg)
    /// at states that are not lattice nodes.
    virtual bool expected_next(int t, const double* x, double* out) const { (void)t; (void)x; (void)out; return false; }
    /// Expected stage-0 state (dim() values into out): the fixed initial state or the mean of the
    /// initial distribution; returns false when the process cannot provide it. Used as the start of
    /// the expected path (HorizonSolver, horizon.hpp).
    virtual bool initial_mean(double* out) const { (void)out; return false; }
    /// E[x_{t+k} | x_t = x] for k = 1 .. n (n * dim() values into out, stage-major); returns false
    /// when the process cannot provide it. The default chains expected_next, which is exact when
    /// the one-step expectation is affine in the state (linear and multiplicative autoregressive
    /// models, independent processes); AutoregressiveModel overrides it with the exact lognormal
    /// moments of its Log kind.
    virtual bool expected_ahead(int t, const double* x, int n, double* out) const;
    /// E[x_s] for s = 0 .. n-1 (n * dim() values, stage-major), the expected path from the initial
    /// state; returns false when the process cannot provide it. The default starts at initial_mean
    /// and chains expected_next (exact under the conditions of expected_ahead and a fixed initial
    /// state or an affine one-step expectation).
    virtual bool expected_path(int n, double* out) const;
    /// True when the distribution of every stage does not depend on the earlier stages
    /// (IndependentProcess, and a CombinedProcess of such processes). build_lattice then gives all
    /// nodes of a stage the same transition probabilities.
    virtual bool is_stagewise_independent() const { return false; }
};

/// Periodic (vector) autoregressive model of order one. Kinds:
/// Linear x' = a + A x + e; Log ln x' = a + A ln x + e; Multiplicative x' = exp(e) o (a + A x);
/// Geometric x' = exp(a + A ln x) o e with a multiplicative error e of any distribution
/// ("o" is the componentwise product). The Log kind is the GPAR model of the Brazilian case.
///
/// Seasons (the same convention in every process): with period p = params.size(), stage t is in
/// season season(t) = (t + initial_season) % p, and params[s] produces the values of the stages in
/// season s, so the transition t -> t+1 uses params[season(t + 1)].
///
/// A component that copies another one (intercept 0, one coefficient 1 and the rest 0 in its row of
/// A, and an error component that is a point mass at 0, or at 1 for Geometric: the lagged values of
/// the companion form of an AR(p) model) is copied exactly, without the round trip exp(ln x) of the
/// Log and Geometric kinds.
class AutoregressiveModel : public MarkovProcess {
public:
    enum class Kind { Linear, Log, Multiplicative, Geometric };

    /// Parameters of one transition.
    struct Params {
        std::vector<double> a;                 // dim
        std::vector<double> A;                 // dim x dim, row-major
        std::shared_ptr<Distribution> eps;     // dim
    };

    /// params[s] is the parameter set of season s (period p = params.size()); 0 <= initial_season < p
    /// is the season of stage 0. Exactly one of initial_state (fixed) and initial_dist (a
    /// distribution of the initial state) is used.
    AutoregressiveModel(int num_stages, std::vector<std::string> names, Kind kind,
                        std::vector<Params> params, int initial_season,
                        std::vector<double> initial_state, std::shared_ptr<Distribution> initial_dist = nullptr);

    int num_stages() const override;
    int dim() const override;
    const std::vector<std::string>& names() const override;
    void sample_path(double* path, Rng& rng) const override;
    /// Available for Linear (uses the error mean), for Log and Multiplicative with a NormalDist
    /// error (lognormal mean correction) and for Geometric (uses the error mean); false otherwise.
    bool expected_next(int t, const double* x, double* out) const override;
    /// The fixed initial state or the mean of the initial distribution.
    bool initial_mean(double* out) const override;
    /// Exact for every kind whose one-step expectation is available: Linear and Multiplicative by
    /// the chain of expected_next (affine in the state); Log with NormalDist errors and Geometric
    /// with LognormalDist errors by the Gaussian recursion of y = ln x, mean m' = a + A m + mu and
    /// covariance C' = A C A^T + S, E[x_i] = exp(m_i + C_ii / 2). Geometric with another error
    /// distribution chains expected_next (the plug-in approximation E[f(x)] ~ f(E[x])).
    bool expected_ahead(int t, const double* x, int n, double* out) const override;
    /// As expected_ahead from stage 0; for the Log recursion the initial state is fixed or
    /// LognormalDist (other initial distributions start the recursion at the log of their mean).
    bool expected_path(int n, double* out) const override;

    /// One transition from state x at stage t to out at stage t+1 (exposed for tests and for
    /// conditional sampling).
    void next(int t, const double* x, double* out, Rng& rng) const;

    Kind kind() const { return kind_; }
    int period() const { return static_cast<int>(params_.size()); }
    int initial_season() const { return initial_season_; }
    /// Season of stage t, (t + initial_season) % period.
    int season(int t) const { return (t + initial_season_) % period(); }
    /// Parameter set of the transition t -> t+1 (the set of the season of stage t+1).
    const Params& params(int t) const { return params_[season(t + 1)]; }

private:
    void log_recursion(int t, int n, std::vector<double>& m, std::vector<double>& C, double* out) const;
    /// Overwrites the copying components of out (see the class description) with their source in x.
    void copy_lags(int t, const double* x, double* out) const;

    int num_stages_;
    std::vector<std::string> names_;
    Kind kind_;
    std::vector<Params> params_;
    int initial_season_;
    std::vector<double> initial_state_;
    std::shared_ptr<Distribution> initial_dist_;
    std::vector<std::vector<std::pair<int, int>>> copies_;   // per season: (component, source) pairs
};

/// Stagewise independent draws: stage t >= 1 draws from dists[season(t)] with season(t) = (t +
/// initial_season) % dists.size() (the season convention of AutoregressiveModel); stage 0 is the
/// fixed initial state or a draw from initial_dist. expected_next returns the mean of the next stage's distribution.
class IndependentProcess : public MarkovProcess {
public:
    /// 0 <= initial_season < dists.size() is the season of stage 0.
    IndependentProcess(int num_stages, std::vector<std::string> names,
                       std::vector<std::shared_ptr<Distribution>> dists, int initial_season,
                       std::vector<double> initial_state, std::shared_ptr<Distribution> initial_dist = nullptr);
    int num_stages() const override;
    int dim() const override;
    const std::vector<std::string>& names() const override;
    void sample_path(double* path, Rng& rng) const override;
    bool expected_next(int t, const double* x, double* out) const override;
    /// The fixed initial state or the mean of the initial distribution.
    bool initial_mean(double* out) const override;
    /// Always true.
    bool is_stagewise_independent() const override { return true; }
    /// Season of stage t, (t + initial_season) % period.
    int season(int t) const { return (t + initial_season_) % static_cast<int>(dists_.size()); }
private:
    int num_stages_;
    std::vector<std::string> names_;
    std::vector<std::shared_ptr<Distribution>> dists_;
    int initial_season_;
    std::vector<double> initial_state_;
    std::shared_ptr<Distribution> initial_dist_;
};

/// State space model on a hidden process h (any MarkovProcess with the same number of stages).
/// Observed values y (dimension m): y_0 is initial_output or a draw from initial_dist; stage t >= 1
/// uses the parameter set of its season, k = season(t) = (t + initial_season) % p (the season
/// convention of AutoregressiveModel), and gives, row by row,
///   linear rows:    y_{t,i} = c_i + (C h_t)_i + e_i,
///   geometric rows: y_{t,i} = exp(c_i + (C h_t)_i) * e_i,
/// with C an m x n matrix (n = hidden dimension) and e a draw from eps (dimension m). The model's
/// seasons are counted independently of the hidden process's.
/// With expose_hidden the state is [h, y] (names hidden names then observed names), otherwise y.
class StateSpaceModel : public MarkovProcess {
public:
    /// Parameters of one transition.
    struct Params {
        std::vector<double> c;                 // m
        std::vector<double> C;                 // m x n, row-major
        std::shared_ptr<Distribution> eps;     // m
    };

    /// params[s] is the parameter set of season s; 0 <= initial_season < params.size().
    /// geometric: one flag per observed row (empty means all linear). Exactly one of initial_output
    /// (fixed) and initial_dist is used.
    StateSpaceModel(std::shared_ptr<const MarkovProcess> hidden, std::vector<std::string> names,
                    std::vector<Params> params, std::vector<bool> geometric, bool expose_hidden, int initial_season,
                    std::vector<double> initial_output, std::shared_ptr<Distribution> initial_dist = nullptr);

    int num_stages() const override;
    int dim() const override;
    const std::vector<std::string>& names() const override;
    /// Samples the hidden path first, then the outputs stage by stage from the same stream.
    void sample_path(double* path, Rng& rng) const override;
    /// Needs the exposed hidden state and a hidden process with expected_next. Linear rows use
    /// c + C E[h'] + E[e]. Geometric rows have a closed form only when the hidden process is a linear
    /// AutoregressiveModel with a normal error (lognormal mean of c + C h'); otherwise false.
    bool expected_next(int t, const double* x, double* out) const override;
    /// The hidden process's expected initial state (with the exposed hidden state) followed by
    /// initial_output or the mean of the initial output distribution; false when the hidden process has none.
    bool initial_mean(double* out) const override;

    int observed_dim() const { return m_; }
    int hidden_dim() const { return n_; }
    bool expose_hidden() const { return expose_hidden_; }
    /// Season of stage t, (t + initial_season) % period.
    int season(int t) const { return (t + initial_season_) % static_cast<int>(params_.size()); }
    /// Parameter set of the transition t -> t+1 (the set of the season of stage t+1).
    const Params& params(int t) const { return params_[season(t + 1)]; }

private:
    std::shared_ptr<const MarkovProcess> hidden_;
    std::vector<std::string> names_;   // state names: [hidden names,] observed names
    std::vector<Params> params_;
    std::vector<bool> geometric_;
    bool expose_hidden_;
    int initial_season_;
    std::vector<double> initial_output_;
    std::shared_ptr<Distribution> initial_dist_;
    int m_, n_;                        // observed and hidden dimension
};

/// Concatenation of independent processes with the same number of stages: the state is the
/// concatenated component states (names must be distinct). Each component samples its path with
/// its own random stream, seeded from one draw of the path's stream and the component index.
class CombinedProcess : public MarkovProcess {
public:
    explicit CombinedProcess(std::vector<std::shared_ptr<const MarkovProcess>> parts);
    int num_stages() const override;
    int dim() const override;
    const std::vector<std::string>& names() const override;
    void sample_path(double* path, Rng& rng) const override;
    /// Available when every component provides expected_next.
    bool expected_next(int t, const double* x, double* out) const override;
    /// Available when every component provides initial_mean.
    bool initial_mean(double* out) const override;
    /// Each component's expected_ahead / expected_path (components are independent).
    bool expected_ahead(int t, const double* x, int n, double* out) const override;
    bool expected_path(int n, double* out) const override;
    /// True when every component is stagewise independent.
    bool is_stagewise_independent() const override;
    const std::vector<std::shared_ptr<const MarkovProcess>>& parts() const { return parts_; }
private:
    std::vector<std::shared_ptr<const MarkovProcess>> parts_;
    std::vector<int> offset_;          // first state index of each component
    std::vector<std::string> names_;
    int num_stages_ = 0;
};

/// Stored sample paths (n x T x dim, row-major), for example historical records. As a process it
/// returns stored paths, either round-robin (default) or drawn with replacement (bootstrap).
class TimeSeriesSample : public MarkovProcess {
public:
    TimeSeriesSample(std::vector<double> data, int num_paths, int num_stages, std::vector<std::string> names);
    int num_stages() const override;
    int dim() const override;
    const std::vector<std::string>& names() const override;
    /// bootstrap: random path with replacement; otherwise round-robin through the stored paths.
    void sample_path(double* path, Rng& rng) const override;
    /// Mean of the stored stage-0 values.
    bool initial_mean(double* out) const override;
    void set_bootstrap(bool on) { bootstrap_ = on; }
    int num_paths() const { return num_paths_; }
    /// Stored path i (num_stages() * dim() values); throws std::out_of_range for a bad index.
    const double* path(int i) const;
    const std::vector<double>& data() const { return data_; }
private:
    std::vector<double> data_;
    int num_paths_, num_stages_;
    std::vector<std::string> names_;
    bool bootstrap_ = false;
    mutable std::size_t cursor_ = 0;   // guarded by a mutex in the implementation
};

}  // namespace fsddp
