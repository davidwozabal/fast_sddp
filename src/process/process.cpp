// Distributions and Markov processes (process.hpp): sampling, means,
// conditional expectations, and the validation of their parameters at construction.
#include "fsddp/process.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numeric>
#include <stdexcept>

namespace fsddp {

namespace {

// Throws std::runtime_error(msg) when cond is false.
void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

// Checks 0 <= initial_season < period.
void check_season(int initial_season, std::size_t period, const std::string& what) {
    require(initial_season >= 0 && static_cast<std::size_t>(initial_season) < period,
            what + ": initial_season must lie in [0, period - 1] (period " + std::to_string(period) + ")");
}

// True when component i of d is a point mass at value: a ConstantDist, or a NormalDist with zero
// variance in component i.
bool point_mass_at(const Distribution* d, int i, double value) {
    if (const auto* c = dynamic_cast<const ConstantDist*>(d)) return c->values()[i] == value;
    if (const auto* nd = dynamic_cast<const NormalDist*>(d)) {
        const int n = nd->dim();
        return nd->cov()[static_cast<std::size_t>(i) * n + i] == 0.0 && nd->mu()[i] == value;
    }
    return false;
}

// Lower Cholesky factor of a row-major n x n matrix; returns false if a pivot is not positive.
bool cholesky(const std::vector<double>& a, int n, std::vector<double>& l) {
    l.assign(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = a[i * n + j];
            for (int k = 0; k < j; ++k) s -= l[i * n + k] * l[j * n + k];
            if (i == j) {
                if (!(s > 0.0)) return false;
                l[i * n + i] = std::sqrt(s);
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    return true;
}

// Cholesky factor of a symmetric positive semi-definite matrix: a tiny diagonal jitter is added when
// the plain factorisation fails (singular but PSD input); throws when that fails too.
std::vector<double> cholesky_psd(const std::vector<double>& a, int n, const std::string& what) {
    std::vector<double> l;
    if (cholesky(a, n, l)) return l;
    double trace = 0.0;
    for (int i = 0; i < n; ++i) trace += a[i * n + i];
    std::vector<double> jittered = a;
    for (int i = 0; i < n; ++i) jittered[i * n + i] += 1e-12 * std::max(trace, 1.0);
    if (!cholesky(jittered, n, l)) throw std::runtime_error(what + ": matrix is not positive semi-definite");
    return l;
}

// Checks that a row-major n x n matrix is a correlation matrix (symmetric, unit diagonal, entries in [-1, 1]).
void check_correlation(const std::vector<double>& r, int n, const std::string& what) {
    require(r.size() == static_cast<std::size_t>(n) * n, what + ": correlation must be dim x dim");
    for (int i = 0; i < n; ++i) {
        require(std::fabs(r[i * n + i] - 1.0) <= 1e-9, what + ": correlation diagonal must be 1");
        for (int j = 0; j < i; ++j) {
            require(std::fabs(r[i * n + j] - r[j * n + i]) <= 1e-9, what + ": correlation is not symmetric");
            require(std::fabs(r[i * n + j]) <= 1.0 + 1e-12, what + ": correlation entries must lie in [-1, 1]");
        }
    }
}

// Standard normal cumulative distribution function.
double normal_cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }

// out = a + A x (dim n, A row-major).
void affine(const std::vector<double>& a, const std::vector<double>& A, const double* x, int n, double* out) {
    for (int i = 0; i < n; ++i) {
        double s = a[i];
        const double* row = A.data() + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < n; ++j) s += row[j] * x[j];
        out[i] = s;
    }
}

// Scratch buffer that stays on the stack for small dimensions.
class Scratch {
public:
    explicit Scratch(int n) {
        if (n > kSmall) heap_.resize(n);
    }
    double* data() { return heap_.empty() ? small_ : heap_.data(); }
private:
    static constexpr int kSmall = 16;
    double small_[kSmall];
    std::vector<double> heap_;
};

// The given names, or x0, x1, ... when none are given.
std::vector<std::string> default_names(std::vector<std::string> names, int dim) {
    if (names.empty())
        for (int i = 0; i < dim; ++i) names.push_back("x" + std::to_string(i));
    return names;
}

}  // namespace

// ---------------------------------------------------------------- MarkovProcess

bool MarkovProcess::expected_ahead(int t, const double* x, int n, double* out) const {
    const int d = dim();
    const double* cur = x;
    for (int k = 0; k < n; ++k) {
        double* o = out + static_cast<std::size_t>(k) * d;
        if (!expected_next(t + k, cur, o)) return false;
        cur = o;
    }
    return true;
}

bool MarkovProcess::expected_path(int n, double* out) const {
    if (n <= 0) return true;
    if (!initial_mean(out)) return false;
    return expected_ahead(0, out, n - 1, out + dim());
}

// ---------------------------------------------------------------- ConstantDist

ConstantDist::ConstantDist(std::vector<double> value) : value_(std::move(value)) {
    require(!value_.empty(), "ConstantDist: empty value");
}
int ConstantDist::dim() const { return static_cast<int>(value_.size()); }
void ConstantDist::sample(double* out, Rng&) const { std::copy(value_.begin(), value_.end(), out); }
void ConstantDist::mean(double* out) const { std::copy(value_.begin(), value_.end(), out); }

// ---------------------------------------------------------------- UniformDist

UniformDist::UniformDist(std::vector<double> lo, std::vector<double> hi) : lo_(std::move(lo)), hi_(std::move(hi)) {
    require(!lo_.empty() && lo_.size() == hi_.size(), "UniformDist: lo and hi must be non-empty and of equal size");
    for (std::size_t i = 0; i < lo_.size(); ++i) require(lo_[i] <= hi_[i], "UniformDist: lo > hi");
}
int UniformDist::dim() const { return static_cast<int>(lo_.size()); }
void UniformDist::sample(double* out, Rng& rng) const {
    for (std::size_t i = 0; i < lo_.size(); ++i) out[i] = lo_[i] + (hi_[i] - lo_[i]) * uniform01(rng);
}
void UniformDist::mean(double* out) const {
    for (std::size_t i = 0; i < lo_.size(); ++i) out[i] = 0.5 * (lo_[i] + hi_[i]);
}

// ---------------------------------------------------------------- NormalDist

NormalDist::NormalDist(std::vector<double> mu, std::vector<double> cov) : mu_(std::move(mu)), cov_(std::move(cov)) {
    const int n = static_cast<int>(mu_.size());
    require(n > 0, "NormalDist: empty mean");
    require(cov_.size() == static_cast<std::size_t>(n) * n, "NormalDist: covariance must be dim x dim");
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j)
            require(std::fabs(cov_[i * n + j] - cov_[j * n + i]) <= 1e-9 * (1.0 + std::fabs(cov_[i * n + j])),
                    "NormalDist: covariance is not symmetric");
    // Cholesky factor of the covariance; a singular positive semi-definite covariance gets a
    // diagonal jitter of 1e-12 times its trace, except on the components of zero variance.
    double trace = 0.0;
    for (int i = 0; i < n; ++i) trace += cov_[i * n + i];
    if (std::all_of(cov_.begin(), cov_.end(), [](double v) { return v == 0.0; })) {
        // Zero covariance: a point mass at mu.
        chol_.assign(static_cast<std::size_t>(n) * n, 0.0);
        return;
    }
    if (cholesky(cov_, n, chol_)) return;
    std::vector<double> jittered = cov_;
    for (int i = 0; i < n; ++i) jittered[i * n + i] += 1e-12 * trace;
    if (!cholesky(jittered, n, chol_)) throw std::runtime_error("NormalDist: covariance is not positive definite");
    // A component of zero variance (a zero row and column of a positive semi-definite matrix) gets a
    // zero row of the factor, so that it is exactly mu_i in every draw; the other rows, and so the
    // other components of every draw, stay as the jittered factorisation gives them.
    for (int i = 0; i < n; ++i)
        if (cov_[i * n + i] == 0.0) std::fill(chol_.begin() + i * n, chol_.begin() + (i + 1) * n, 0.0);
}

NormalDist NormalDist::diagonal(std::vector<double> mu, std::vector<double> sd) {
    const std::size_t n = mu.size();
    require(sd.size() == n, "NormalDist::diagonal: mu and sd sizes differ");
    std::vector<double> cov(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) cov[i * n + i] = sd[i] * sd[i];
    return NormalDist(std::move(mu), std::move(cov));
}

int NormalDist::dim() const { return static_cast<int>(mu_.size()); }

// out = mu + L z with z standard normal (L lower triangular).
void NormalDist::sample(double* out, Rng& rng) const {
    const int n = dim();
    Scratch zs(n);
    double* z = zs.data();
    for (int i = 0; i < n; ++i) z[i] = standard_normal(rng);
    for (int i = 0; i < n; ++i) {
        double s = mu_[i];
        for (int k = 0; k <= i; ++k) s += chol_[i * n + k] * z[k];
        out[i] = s;
    }
}

void NormalDist::mean(double* out) const { std::copy(mu_.begin(), mu_.end(), out); }

// ---------------------------------------------------------------- LognormalDist

LognormalDist::LognormalDist(std::vector<double> mu_log, std::vector<double> cov_log)
    : normal_(std::move(mu_log), std::move(cov_log)) {}

int LognormalDist::dim() const { return normal_.dim(); }

void LognormalDist::sample(double* out, Rng& rng) const {
    normal_.sample(out, rng);
    for (int i = 0; i < dim(); ++i) out[i] = std::exp(out[i]);
}

void LognormalDist::mean(double* out) const {
    const int n = dim();
    for (int i = 0; i < n; ++i) out[i] = std::exp(normal_.mu()[i] + 0.5 * normal_.cov()[i * n + i]);
}

// ---------------------------------------------------------------- EmpiricalDist

EmpiricalDist::EmpiricalDist(std::vector<double> rows, int dim, bool with_replacement)
    : rows_(std::move(rows)), dim_(dim), with_replacement_(with_replacement) {
    require(dim_ > 0, "EmpiricalDist: dim must be positive");
    require(!rows_.empty() && rows_.size() % dim_ == 0, "EmpiricalDist: sample size must be a positive multiple of dim");
}

int EmpiricalDist::dim() const { return dim_; }

// Without replacement the shuffled order and cursor are shared state, guarded by one mutex for all
// instances so that concurrent callers (parallel forward passes) are safe.
void EmpiricalDist::sample(double* out, Rng& rng) const {
    const int n = static_cast<int>(rows_.size() / dim_);
    int row;
    if (with_replacement_) {
        row = static_cast<int>(uniform_below(rng, static_cast<std::uint64_t>(n)));
    } else {
        static std::mutex order_mutex;
        std::lock_guard<std::mutex> lock(order_mutex);
        if (order_.size() != static_cast<std::size_t>(n) || cursor_ >= order_.size()) {
            order_.resize(n);
            std::iota(order_.begin(), order_.end(), 0);
            fisher_yates_shuffle(order_.begin(), order_.end(), rng);
            cursor_ = 0;
        }
        row = order_[cursor_++];
    }
    std::copy_n(rows_.data() + static_cast<std::size_t>(row) * dim_, dim_, out);
}

void EmpiricalDist::mean(double* out) const {
    const std::size_t n = rows_.size() / dim_;
    std::fill(out, out + dim_, 0.0);
    for (std::size_t r = 0; r < n; ++r)
        for (int d = 0; d < dim_; ++d) out[d] += rows_[r * dim_ + d];
    for (int d = 0; d < dim_; ++d) out[d] /= static_cast<double>(n);
}

// ---------------------------------------------------------------- StudentTDist

StudentTDist::StudentTDist(std::vector<double> mu, std::vector<double> loading, std::vector<double> df)
    : mu_(std::move(mu)), loading_(std::move(loading)), df_(std::move(df)) {
    require(!mu_.empty(), "StudentTDist: empty location vector");
    require(!df_.empty(), "StudentTDist: at least one degree-of-freedom value is required");
    require(loading_.size() == mu_.size() * df_.size(), "StudentTDist: loading matrix must be dim x (number of df values)");
    for (double v : df_) require(v > 0.0, "StudentTDist: degrees of freedom must be positive");
}

StudentTDist StudentTDist::multivariate(std::vector<double> mu, std::vector<double> scale,
                                        std::vector<double> correlation, std::vector<double> df) {
    const int n = static_cast<int>(mu.size());
    require(static_cast<int>(scale.size()) == n && static_cast<int>(df.size()) == n,
            "StudentTDist: location, scale and df must have the same dimension");
    check_correlation(correlation, n, "StudentTDist");
    // B = diag(scale) L, L the Cholesky factor of the correlation matrix.
    std::vector<double> b = cholesky_psd(correlation, n, "StudentTDist correlation");
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) b[i * n + j] *= scale[i];
    return StudentTDist(std::move(mu), std::move(b), std::move(df));
}

StudentTDist StudentTDist::diagonal(std::vector<double> mu, std::vector<double> scale, std::vector<double> df) {
    const std::size_t n = mu.size();
    require(scale.size() == n && df.size() == n, "StudentTDist: location, scale and df must have the same dimension");
    std::vector<double> b(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) b[i * n + i] = scale[i];
    return StudentTDist(std::move(mu), std::move(b), std::move(df));
}

StudentTDist StudentTDist::reduced(std::vector<double> mu, std::vector<double> scale, std::vector<double> df,
                                   std::vector<double> components) {
    const std::size_t n = mu.size(), k = scale.size();
    require(df.size() == k, "StudentTDist: scale and df must have one entry per component");
    require(components.size() == k * n, "StudentTDist: components must be (number of components) x dim");
    // Column j of B is scale[j] times component j.
    std::vector<double> b(n * k);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < k; ++j) b[i * k + j] = scale[j] * components[j * n + i];
    return StudentTDist(std::move(mu), std::move(b), std::move(df));
}

int StudentTDist::dim() const { return static_cast<int>(mu_.size()); }

// out = mu + B t with independent Student-t factors t_j.
void StudentTDist::sample(double* out, Rng& rng) const {
    const int n = dim(), k = num_factors();
    Scratch ts(k);
    double* t = ts.data();
    for (int j = 0; j < k; ++j) t[j] = student_t(rng, df_[j]);
    for (int i = 0; i < n; ++i) {
        double s = mu_[i];
        const double* row = loading_.data() + static_cast<std::size_t>(i) * k;
        for (int j = 0; j < k; ++j) s += row[j] * t[j];
        out[i] = s;
    }
}

void StudentTDist::mean(double* out) const { std::copy(mu_.begin(), mu_.end(), out); }

// ---------------------------------------------------------------- GaussianCopula

GaussianCopula::GaussianCopula(std::vector<double> rows, int dim, std::vector<double> rank_correlation)
    : dim_(dim) {
    require(dim_ > 0, "GaussianCopula: dim must be positive");
    require(!rows.empty() && rows.size() % dim_ == 0, "GaussianCopula: sample size must be a positive multiple of dim");
    n_ = static_cast<int>(rows.size() / dim_);
    check_correlation(rank_correlation, dim_, "GaussianCopula");
    // Sorted marginals and sample mean.
    sorted_.resize(rows.size());
    mean_.assign(dim_, 0.0);
    for (int i = 0; i < dim_; ++i) {
        double* col = sorted_.data() + static_cast<std::size_t>(i) * n_;
        for (int r = 0; r < n_; ++r) {
            col[r] = rows[static_cast<std::size_t>(r) * dim_ + i];
            mean_[i] += col[r];
        }
        mean_[i] /= n_;
        std::sort(col, col + n_);
    }
    // Spearman rank correlation -> Pearson correlation of the latent normal vector.
    corr_.assign(static_cast<std::size_t>(dim_) * dim_, 0.0);
    for (int i = 0; i < dim_; ++i) {
        corr_[i * dim_ + i] = 1.0;
        for (int j = 0; j < i; ++j) {
            const double pi = 3.14159265358979323846;
            const double rho = 2.0 * std::sin(pi * rank_correlation[i * dim_ + j] / 6.0);
            corr_[i * dim_ + j] = corr_[j * dim_ + i] = rho;
        }
    }
    chol_ = cholesky_psd(corr_, dim_, "GaussianCopula correlation");
}

int GaussianCopula::dim() const { return dim_; }

void GaussianCopula::sample(double* out, Rng& rng) const {
    Scratch zs(dim_);
    double* z = zs.data();
    for (int i = 0; i < dim_; ++i) z[i] = standard_normal(rng);
    // Latent correlated normal (row i of L times z), its uniform rank and the empirical quantile.
    // Rank floor(u n) gives every sample value of the column the probability 1/n, so the marginal
    // is the empirical distribution of the column and its mean is the sample mean.
    for (int i = 0; i < dim_; ++i) {
        double s = 0.0;
        for (int k = 0; k <= i; ++k) s += chol_[i * dim_ + k] * z[k];
        const double u = normal_cdf(s);
        int rank = static_cast<int>(u * n_);
        rank = std::min(std::max(rank, 0), n_ - 1);
        out[i] = sorted_[static_cast<std::size_t>(i) * n_ + rank];
    }
}

void GaussianCopula::mean(double* out) const { std::copy(mean_.begin(), mean_.end(), out); }

// ---------------------------------------------------------------- CombinedDist

CombinedDist::CombinedDist(std::vector<std::shared_ptr<Distribution>> parts) : parts_(std::move(parts)) {
    require(!parts_.empty(), "CombinedDist: at least one distribution is required");
    for (const auto& p : parts_) {
        require(p != nullptr, "CombinedDist: missing distribution");
        dim_ += p->dim();
    }
}

int CombinedDist::dim() const { return dim_; }

void CombinedDist::sample(double* out, Rng& rng) const {
    for (const auto& p : parts_) {
        p->sample(out, rng);
        out += p->dim();
    }
}

void CombinedDist::mean(double* out) const {
    for (const auto& p : parts_) {
        p->mean(out);
        out += p->dim();
    }
}

// ---------------------------------------------------------------- AutoregressiveModel

AutoregressiveModel::AutoregressiveModel(int num_stages, std::vector<std::string> names, Kind kind,
                                         std::vector<Params> params, int initial_season, std::vector<double> initial_state,
                                         std::shared_ptr<Distribution> initial_dist)
    : num_stages_(num_stages), kind_(kind), params_(std::move(params)), initial_season_(initial_season),
      initial_state_(std::move(initial_state)), initial_dist_(std::move(initial_dist)) {
    require(num_stages_ >= 1, "AutoregressiveModel: num_stages must be >= 1");
    require(!params_.empty(), "AutoregressiveModel: at least one parameter set is required");
    check_season(initial_season_, params_.size(), "AutoregressiveModel");
    const int n = static_cast<int>(params_[0].a.size());
    require(n > 0, "AutoregressiveModel: empty intercept vector");
    names_ = default_names(std::move(names), n);
    require(static_cast<int>(names_.size()) == n, "AutoregressiveModel: names size differs from the state dimension");
    for (std::size_t p = 0; p < params_.size(); ++p) {
        const Params& pr = params_[p];
        const std::string where = "AutoregressiveModel: parameter set " + std::to_string(p) + ": ";
        require(static_cast<int>(pr.a.size()) == n, where + "intercept has wrong dimension");
        require(pr.A.size() == static_cast<std::size_t>(n) * n, where + "A must be dim x dim");
        require(pr.eps && pr.eps->dim() == n, where + "error distribution missing or of wrong dimension");
    }
    if (initial_dist_) {
        require(initial_dist_->dim() == n, "AutoregressiveModel: initial distribution has wrong dimension");
    } else {
        require(static_cast<int>(initial_state_.size()) == n, "AutoregressiveModel: initial state has wrong dimension");
    }
    // Components that copy another one: intercept 0, a row of A with a single 1, and an error that
    // is a point mass at the neutral value (1 for the factor of Geometric, 0 otherwise).
    const double neutral = kind_ == Kind::Geometric ? 1.0 : 0.0;
    copies_.resize(params_.size());
    for (std::size_t p = 0; p < params_.size(); ++p) {
        const Params& pr = params_[p];
        for (int i = 0; i < n; ++i) {
            if (pr.a[i] != 0.0) continue;
            int source = -1, nonzero = 0;
            for (int j = 0; j < n; ++j) {
                const double v = pr.A[static_cast<std::size_t>(i) * n + j];
                if (v == 0.0) continue;
                ++nonzero;
                if (v == 1.0) source = j;
            }
            if (nonzero == 1 && source >= 0 && point_mass_at(pr.eps.get(), i, neutral))
                copies_[p].emplace_back(i, source);
        }
    }
}

int AutoregressiveModel::num_stages() const { return num_stages_; }
int AutoregressiveModel::dim() const { return static_cast<int>(names_.size()); }
const std::vector<std::string>& AutoregressiveModel::names() const { return names_; }

void AutoregressiveModel::copy_lags(int t, const double* x, double* out) const {
    for (const auto& c : copies_[season(t + 1)]) out[c.first] = x[c.second];
}

// One transition: draw the error e, then apply the kind's recursion componentwise; the copying
// components (the lags of an AR(p) model) take their source value exactly.
void AutoregressiveModel::next(int t, const double* x, double* out, Rng& rng) const {
    const Params& p = params(t);
    const int n = dim();
    Scratch es(n);
    double* e = es.data();
    p.eps->sample(e, rng);
    switch (kind_) {
        case Kind::Linear:
            affine(p.a, p.A, x, n, out);
            for (int i = 0; i < n; ++i) out[i] += e[i];
            break;
        case Kind::Log: {
            Scratch lxs(n);
            double* lx = lxs.data();
            for (int i = 0; i < n; ++i) lx[i] = std::log(x[i]);
            affine(p.a, p.A, lx, n, out);
            for (int i = 0; i < n; ++i) out[i] = std::exp(out[i] + e[i]);
            break;
        }
        case Kind::Multiplicative:
            affine(p.a, p.A, x, n, out);
            for (int i = 0; i < n; ++i) out[i] *= std::exp(e[i]);
            break;
        case Kind::Geometric: {
            Scratch lxs(n);
            double* lx = lxs.data();
            for (int i = 0; i < n; ++i) lx[i] = std::log(x[i]);
            affine(p.a, p.A, lx, n, out);
            for (int i = 0; i < n; ++i) out[i] = std::exp(out[i]) * e[i];
            break;
        }
    }
    copy_lags(t, x, out);
}

// Stage 0 is the initial state or a draw from the initial distribution; stage t+1 is next(t, stage t).
void AutoregressiveModel::sample_path(double* path, Rng& rng) const {
    const int n = dim();
    if (initial_dist_)
        initial_dist_->sample(path, rng);
    else
        std::copy(initial_state_.begin(), initial_state_.end(), path);
    for (int t = 0; t + 1 < num_stages_; ++t) next(t, path + static_cast<std::size_t>(t) * n, path + static_cast<std::size_t>(t + 1) * n, rng);
}

// Closed forms of E[x' | x] per kind. For Log and Multiplicative the error must be normal: then
// E[exp(e_i)] = exp(mu_i + S_ii / 2).
bool AutoregressiveModel::expected_next(int t, const double* x, double* out) const {
    const Params& p = params(t);
    const int n = dim();
    const auto* normal = dynamic_cast<const NormalDist*>(p.eps.get());
    switch (kind_) {
        case Kind::Linear: {
            Scratch ms(n);
            double* m = ms.data();
            p.eps->mean(m);
            affine(p.a, p.A, x, n, out);
            for (int i = 0; i < n; ++i) out[i] += m[i];
            break;
        }
        case Kind::Log: {
            if (!normal) return false;
            Scratch lxs(n);
            double* lx = lxs.data();
            for (int i = 0; i < n; ++i) lx[i] = std::log(x[i]);
            affine(p.a, p.A, lx, n, out);
            for (int i = 0; i < n; ++i) out[i] = std::exp(out[i] + normal->mu()[i] + 0.5 * normal->cov()[i * n + i]);
            break;
        }
        case Kind::Multiplicative: {
            if (!normal) return false;
            affine(p.a, p.A, x, n, out);
            for (int i = 0; i < n; ++i) out[i] *= std::exp(normal->mu()[i] + 0.5 * normal->cov()[i * n + i]);
            break;
        }
        case Kind::Geometric: {
            Scratch lxs(n), ms(n);
            double* lx = lxs.data();
            double* m = ms.data();
            p.eps->mean(m);
            for (int i = 0; i < n; ++i) lx[i] = std::log(x[i]);
            affine(p.a, p.A, lx, n, out);
            for (int i = 0; i < n; ++i) out[i] = std::exp(out[i]) * m[i];
            break;
        }
    }
    copy_lags(t, x, out);
    return true;
}

bool AutoregressiveModel::initial_mean(double* out) const {
    if (initial_dist_)
        initial_dist_->mean(out);
    else
        std::copy(initial_state_.begin(), initial_state_.end(), out);
    return true;
}

namespace {

// The normal distribution of ln e for the Log kind (e normal) and the Geometric kind (e
// lognormal), or null when the kind's logarithm is not Gaussian.
const NormalDist* log_error(AutoregressiveModel::Kind kind, const Distribution* eps) {
    if (kind == AutoregressiveModel::Kind::Log) return dynamic_cast<const NormalDist*>(eps);
    if (kind == AutoregressiveModel::Kind::Geometric) {
        const auto* ln = dynamic_cast<const LognormalDist*>(eps);
        return ln ? &ln->log_normal() : nullptr;
    }
    return nullptr;
}

}  // namespace

// Log kind (and Geometric with lognormal errors): y = ln x is a Gaussian VAR(1), so y_{t+k} given
// (m, C) at stage t is normal with mean a + A m + mu and covariance A C A^T + S, and
// E[x_i] = exp(m_i + C_ii / 2) at every stage.
bool AutoregressiveModel::expected_ahead(int t, const double* x, int n, double* out) const {
    if (kind_ != Kind::Log && kind_ != Kind::Geometric) return MarkovProcess::expected_ahead(t, x, n, out);
    for (int k = 0; k < n; ++k)
        if (!log_error(kind_, params(t + k).eps.get())) {
            if (kind_ == Kind::Geometric) return MarkovProcess::expected_ahead(t, x, n, out);   // plug-in chain
            return false;
        }
    const int d = dim();
    std::vector<double> m(d), C(static_cast<std::size_t>(d) * d, 0.0);
    for (int i = 0; i < d; ++i) m[i] = std::log(x[i]);
    log_recursion(t, n, m, C, out);
    return true;
}

bool AutoregressiveModel::expected_path(int n, double* out) const {
    if (n <= 0) return true;
    const int d = dim();
    const auto* ln0 = dynamic_cast<const LognormalDist*>(initial_dist_.get());
    bool gaussian_log = kind_ == Kind::Log || kind_ == Kind::Geometric;
    for (int k = 0; k + 1 < n && gaussian_log; ++k) gaussian_log = log_error(kind_, params(k).eps.get()) != nullptr;
    if (!gaussian_log || (initial_dist_ && !ln0)) return MarkovProcess::expected_path(n, out);
    std::vector<double> m(d), C(static_cast<std::size_t>(d) * d, 0.0);
    if (ln0) {
        m = ln0->log_normal().mu();
        C = ln0->log_normal().cov();
    } else {
        for (int i = 0; i < d; ++i) m[i] = std::log(initial_state_[i]);
    }
    for (int i = 0; i < d; ++i) out[i] = std::exp(m[i] + 0.5 * C[static_cast<std::size_t>(i) * d + i]);
    log_recursion(0, n - 1, m, C, out + d);
    return true;
}

// n steps of the Gaussian recursion of ln x from stage t: (m, C) are the mean and covariance of
// ln x_t on entry; out[k * dim + i] = E[x_{t+k+1, i}].
void AutoregressiveModel::log_recursion(int t, int n, std::vector<double>& m, std::vector<double>& C,
                                        double* out) const {
    const int d = dim();
    std::vector<double> m2(d), AC(static_cast<std::size_t>(d) * d), C2(static_cast<std::size_t>(d) * d);
    for (int k = 0; k < n; ++k) {
        const Params& p = params(t + k);
        const NormalDist* e = log_error(kind_, p.eps.get());
        affine(p.a, p.A, m.data(), d, m2.data());
        for (int i = 0; i < d; ++i) m2[i] += e->mu()[i];
        // C2 = A C A^T + S
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) {
                double s = 0.0;
                for (int l = 0; l < d; ++l) s += p.A[static_cast<std::size_t>(i) * d + l] * C[static_cast<std::size_t>(l) * d + j];
                AC[static_cast<std::size_t>(i) * d + j] = s;
            }
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) {
                double s = 0.0;
                for (int l = 0; l < d; ++l) s += AC[static_cast<std::size_t>(i) * d + l] * p.A[static_cast<std::size_t>(j) * d + l];
                C2[static_cast<std::size_t>(i) * d + j] = s + e->cov()[static_cast<std::size_t>(i) * d + j];
            }
        m.swap(m2);
        C.swap(C2);
        double* o = out + static_cast<std::size_t>(k) * d;
        for (int i = 0; i < d; ++i) o[i] = std::exp(m[i] + 0.5 * C[static_cast<std::size_t>(i) * d + i]);
    }
}

// ---------------------------------------------------------------- IndependentProcess

IndependentProcess::IndependentProcess(int num_stages, std::vector<std::string> names,
                                       std::vector<std::shared_ptr<Distribution>> dists, int initial_season,
                                       std::vector<double> initial_state, std::shared_ptr<Distribution> initial_dist)
    : num_stages_(num_stages), dists_(std::move(dists)), initial_season_(initial_season),
      initial_state_(std::move(initial_state)), initial_dist_(std::move(initial_dist)) {
    require(num_stages_ >= 1, "IndependentProcess: num_stages must be >= 1");
    require(!dists_.empty() && dists_[0], "IndependentProcess: at least one distribution is required");
    check_season(initial_season_, dists_.size(), "IndependentProcess");
    const int n = dists_[0]->dim();
    names_ = default_names(std::move(names), n);
    require(static_cast<int>(names_.size()) == n, "IndependentProcess: names size differs from the state dimension");
    for (const auto& d : dists_) require(d && d->dim() == n, "IndependentProcess: distribution missing or of wrong dimension");
    if (initial_dist_)
        require(initial_dist_->dim() == n, "IndependentProcess: initial distribution has wrong dimension");
    else
        require(static_cast<int>(initial_state_.size()) == n, "IndependentProcess: initial state has wrong dimension");
}

int IndependentProcess::num_stages() const { return num_stages_; }
int IndependentProcess::dim() const { return static_cast<int>(names_.size()); }
const std::vector<std::string>& IndependentProcess::names() const { return names_; }

void IndependentProcess::sample_path(double* path, Rng& rng) const {
    const int n = dim();
    if (initial_dist_)
        initial_dist_->sample(path, rng);
    else
        std::copy(initial_state_.begin(), initial_state_.end(), path);
    for (int t = 1; t < num_stages_; ++t)
        dists_[season(t)]->sample(path + static_cast<std::size_t>(t) * n, rng);
}

bool IndependentProcess::expected_next(int t, const double*, double* out) const {
    dists_[season(t + 1)]->mean(out);
    return true;
}

bool IndependentProcess::initial_mean(double* out) const {
    if (initial_dist_)
        initial_dist_->mean(out);
    else
        std::copy(initial_state_.begin(), initial_state_.end(), out);
    return true;
}

// ---------------------------------------------------------------- StateSpaceModel

StateSpaceModel::StateSpaceModel(std::shared_ptr<const MarkovProcess> hidden, std::vector<std::string> names,
                                 std::vector<Params> params, std::vector<bool> geometric, bool expose_hidden,
                                 int initial_season, std::vector<double> initial_output,
                                 std::shared_ptr<Distribution> initial_dist)
    : hidden_(std::move(hidden)), params_(std::move(params)), geometric_(std::move(geometric)),
      expose_hidden_(expose_hidden), initial_season_(initial_season), initial_output_(std::move(initial_output)),
      initial_dist_(std::move(initial_dist)) {
    require(hidden_ != nullptr, "StateSpaceModel: the hidden process is missing");
    require(!names.empty(), "StateSpaceModel: output names must be given");
    require(!params_.empty(), "StateSpaceModel: at least one parameter set is required");
    check_season(initial_season_, params_.size(), "StateSpaceModel");
    m_ = static_cast<int>(names.size());
    n_ = hidden_->dim();
    if (geometric_.empty()) geometric_.assign(m_, false);
    require(static_cast<int>(geometric_.size()) == m_, "StateSpaceModel: one geometric flag per output is required");
    for (std::size_t p = 0; p < params_.size(); ++p) {
        Params& pr = params_[p];
        const std::string where = "StateSpaceModel: parameter set " + std::to_string(p) + ": ";
        if (pr.c.empty()) pr.c.assign(m_, 0.0);
        require(static_cast<int>(pr.c.size()) == m_, where + "constant has wrong dimension");
        require(pr.C.size() == static_cast<std::size_t>(m_) * n_, where + "output matrix must be outputs x hidden dimension");
        require(pr.eps && pr.eps->dim() == m_, where + "error distribution missing or of wrong dimension");
    }
    if (initial_dist_)
        require(initial_dist_->dim() == m_, "StateSpaceModel: initial distribution has wrong dimension");
    else
        require(static_cast<int>(initial_output_.size()) == m_, "StateSpaceModel: initial output has wrong dimension");
    // State names: the hidden names (when exposed) in front of the output names, all distinct.
    if (expose_hidden_) names_ = hidden_->names();
    for (auto& s : names) names_.push_back(std::move(s));
    for (std::size_t i = 0; i < names_.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            require(names_[i] != names_[j], "StateSpaceModel: duplicate state variable " + names_[i]);
}

int StateSpaceModel::num_stages() const { return hidden_->num_stages(); }
int StateSpaceModel::dim() const { return static_cast<int>(names_.size()); }
const std::vector<std::string>& StateSpaceModel::names() const { return names_; }

void StateSpaceModel::sample_path(double* path, Rng& rng) const {
    const int T = num_stages(), d = dim();
    const int off = expose_hidden_ ? n_ : 0;   // position of the outputs in the state vector
    // Hidden path first, then the outputs stage by stage.
    std::vector<double> h(static_cast<std::size_t>(T) * n_);
    hidden_->sample_path(h.data(), rng);
    Scratch es(m_);
    double* e = es.data();
    for (int t = 0; t < T; ++t) {
        double* row = path + static_cast<std::size_t>(t) * d;
        const double* ht = h.data() + static_cast<std::size_t>(t) * n_;
        if (expose_hidden_) std::copy(ht, ht + n_, row);
        double* y = row + off;
        if (t == 0) {
            if (initial_dist_)
                initial_dist_->sample(y, rng);
            else
                std::copy(initial_output_.begin(), initial_output_.end(), y);
            continue;
        }
        // Stage t uses the parameter set of its season.
        const Params& p = params_[season(t)];
        p.eps->sample(e, rng);
        for (int i = 0; i < m_; ++i) {
            double s = p.c[i];
            const double* ci = p.C.data() + static_cast<std::size_t>(i) * n_;
            for (int j = 0; j < n_; ++j) s += ci[j] * ht[j];
            y[i] = geometric_[i] ? std::exp(s) * e[i] : s + e[i];
        }
    }
}

bool StateSpaceModel::expected_next(int t, const double* x, double* out) const {
    if (!expose_hidden_) return false;   // the outputs alone do not determine the hidden state
    if (!hidden_->expected_next(t, x, out)) return false;
    const double* hn = out;              // E[h_{t+1} | h_t], written to the front of out
    const Params& p = params(t);
    // Variance of the hidden innovation, needed only for geometric rows: available when the hidden
    // process is a linear autoregressive model with a normal error (h' = a + A h + eps, eps ~ N(mu, S)).
    const NormalDist* hidden_normal = nullptr;
    if (std::find(geometric_.begin(), geometric_.end(), true) != geometric_.end()) {
        const auto* ar = dynamic_cast<const AutoregressiveModel*>(hidden_.get());
        if (!ar || ar->kind() != AutoregressiveModel::Kind::Linear) return false;
        hidden_normal = dynamic_cast<const NormalDist*>(ar->params(t).eps.get());
        if (!hidden_normal) return false;
    }
    Scratch ms(m_);
    double* me = ms.data();
    p.eps->mean(me);
    double* y = out + n_;
    for (int i = 0; i < m_; ++i) {
        const double* ci = p.C.data() + static_cast<std::size_t>(i) * n_;
        double s = p.c[i];
        for (int j = 0; j < n_; ++j) s += ci[j] * hn[j];
        if (!geometric_[i]) {
            y[i] = s + me[i];
        } else {
            // c_i + C_i h' is normal with variance C_i S C_i^T; e is independent of h'.
            const std::vector<double>& S = hidden_normal->cov();
            double v = 0.0;
            for (int j = 0; j < n_; ++j)
                for (int k = 0; k < n_; ++k) v += ci[j] * S[j * n_ + k] * ci[k];
            y[i] = std::exp(s + 0.5 * v) * me[i];
        }
    }
    return true;
}

bool StateSpaceModel::initial_mean(double* out) const {
    if (expose_hidden_) {
        std::vector<double> h(static_cast<std::size_t>(n_));
        if (!hidden_->initial_mean(h.data())) return false;
        std::copy(h.begin(), h.end(), out);
    }
    double* y = out + (expose_hidden_ ? n_ : 0);
    if (initial_dist_)
        initial_dist_->mean(y);
    else
        std::copy(initial_output_.begin(), initial_output_.end(), y);
    return true;
}

// ---------------------------------------------------------------- CombinedProcess

CombinedProcess::CombinedProcess(std::vector<std::shared_ptr<const MarkovProcess>> parts) : parts_(std::move(parts)) {
    require(!parts_.empty(), "CombinedProcess: at least one process is required");
    for (const auto& p : parts_) {
        require(p != nullptr, "CombinedProcess: missing process");
        if (num_stages_ == 0) num_stages_ = p->num_stages();
        require(p->num_stages() == num_stages_, "CombinedProcess: the processes have different numbers of stages");
        offset_.push_back(static_cast<int>(names_.size()));
        for (const auto& s : p->names()) {
            require(std::find(names_.begin(), names_.end(), s) == names_.end(),
                    "MarkovProcess: duplicate state variable " + s);
            names_.push_back(s);
        }
    }
}

int CombinedProcess::num_stages() const { return num_stages_; }
int CombinedProcess::dim() const { return static_cast<int>(names_.size()); }
const std::vector<std::string>& CombinedProcess::names() const { return names_; }

void CombinedProcess::sample_path(double* path, Rng& rng) const {
    // One draw of the path's stream seeds the component streams: component k uses
    // make_rng(base, purpose, k), so its path does not depend on what the other components consume.
    constexpr std::uint64_t kPurpose = 0x434f4d42;   // "COMB"
    const std::uint64_t base = rng();
    const int T = num_stages_, d = dim();
    std::vector<double> buf;
    for (std::size_t k = 0; k < parts_.size(); ++k) {
        const int dk = parts_[k]->dim();
        buf.resize(static_cast<std::size_t>(T) * dk);
        Rng sub = make_rng(base, kPurpose, k);
        parts_[k]->sample_path(buf.data(), sub);
        for (int t = 0; t < T; ++t)
            std::copy_n(buf.data() + static_cast<std::size_t>(t) * dk, dk,
                        path + static_cast<std::size_t>(t) * d + offset_[k]);
    }
}

bool CombinedProcess::expected_next(int t, const double* x, double* out) const {
    for (std::size_t k = 0; k < parts_.size(); ++k)
        if (!parts_[k]->expected_next(t, x + offset_[k], out + offset_[k])) return false;
    return true;
}

bool CombinedProcess::initial_mean(double* out) const {
    for (std::size_t k = 0; k < parts_.size(); ++k)
        if (!parts_[k]->initial_mean(out + offset_[k])) return false;
    return true;
}

namespace {

// Copies a component's stage-major block (rows of dk values) into the combined layout.
void scatter_part(const std::vector<double>& part, int rows, int dk, int d, int offset, double* out) {
    for (int r = 0; r < rows; ++r)
        std::copy_n(part.data() + static_cast<std::size_t>(r) * dk, dk, out + static_cast<std::size_t>(r) * d + offset);
}

}  // namespace

bool CombinedProcess::expected_ahead(int t, const double* x, int n, double* out) const {
    std::vector<double> part;
    for (std::size_t k = 0; k < parts_.size(); ++k) {
        const int dk = parts_[k]->dim();
        part.resize(static_cast<std::size_t>(n) * dk);
        if (!parts_[k]->expected_ahead(t, x + offset_[k], n, part.data())) return false;
        scatter_part(part, n, dk, dim(), offset_[k], out);
    }
    return true;
}

bool CombinedProcess::expected_path(int n, double* out) const {
    std::vector<double> part;
    for (std::size_t k = 0; k < parts_.size(); ++k) {
        const int dk = parts_[k]->dim();
        part.resize(static_cast<std::size_t>(n) * dk);
        if (!parts_[k]->expected_path(n, part.data())) return false;
        scatter_part(part, n, dk, dim(), offset_[k], out);
    }
    return true;
}

bool CombinedProcess::is_stagewise_independent() const {
    for (const auto& p : parts_)
        if (!p->is_stagewise_independent()) return false;
    return true;
}

// ---------------------------------------------------------------- TimeSeriesSample

TimeSeriesSample::TimeSeriesSample(std::vector<double> data, int num_paths, int num_stages, std::vector<std::string> names)
    : data_(std::move(data)), num_paths_(num_paths), num_stages_(num_stages), names_(std::move(names)) {
    require(num_paths_ >= 1 && num_stages_ >= 1, "TimeSeriesSample: need at least one path and one stage");
    require(!names_.empty(), "TimeSeriesSample: names must be given (they define the dimension)");
    require(data_.size() == static_cast<std::size_t>(num_paths_) * num_stages_ * names_.size(),
            "TimeSeriesSample: data size must be num_paths * num_stages * dim");
}

int TimeSeriesSample::num_stages() const { return num_stages_; }
int TimeSeriesSample::dim() const { return static_cast<int>(names_.size()); }
const std::vector<std::string>& TimeSeriesSample::names() const { return names_; }

const double* TimeSeriesSample::path(int i) const {
    if (i < 0 || i >= num_paths_) throw std::out_of_range("TimeSeriesSample: path index out of range");
    return data_.data() + static_cast<std::size_t>(i) * num_stages_ * names_.size();
}

void TimeSeriesSample::sample_path(double* out, Rng& rng) const {
    int i;
    if (bootstrap_) {
        i = static_cast<int>(uniform_below(rng, static_cast<std::uint64_t>(num_paths_)));
    } else {
        // One lock for all samples: the cursor is the only shared mutable state and is touched briefly.
        static std::mutex cursor_mutex;
        std::lock_guard<std::mutex> lock(cursor_mutex);
        i = static_cast<int>(cursor_ % static_cast<std::size_t>(num_paths_));
        ++cursor_;
    }
    const double* p = path(i);
    std::copy(p, p + static_cast<std::size_t>(num_stages_) * names_.size(), out);
}

bool TimeSeriesSample::initial_mean(double* out) const {
    const int d = dim();
    std::fill_n(out, d, 0.0);
    for (int i = 0; i < num_paths_; ++i) {
        const double* p = path(i);
        for (int k = 0; k < d; ++k) out[k] += p[k];
    }
    for (int k = 0; k < d; ++k) out[k] /= num_paths_;
    return true;
}

}  // namespace fsddp
