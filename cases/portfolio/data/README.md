# Data of the portfolio tutorial

The three CSV files in this folder are copied unchanged from the data of MSPPy's portfolio
example. MSPPy is the multi-stage stochastic programming package of Lingquan Ding, Shabbir Ahmed
and Alexander Shapiro:

* repository: <https://github.com/lingquant/msppy>, folder
  `doc/source/examples/portfolio_optimization/data`, commit
  `bdb10ef7a674a673d7838c3efc7ec58c33e431aa` (retrieved 2026-10-18); the example itself is the
  notebook `doc/source/examples/portfolio_optimization/portfolio.ipynb`;
* license: BSD 3-clause, copyright (c) 2019 Lingquan Ding; `LICENSE-MSPPy` is MSPPy's license
  file (`LICENSE` of the repository, renamed) and has to stay with the files;
* citation: L. Ding, S. Ahmed and A. Shapiro, "A Python package for multi-stage stochastic
  programming", Optimization Online, 2019.

MSPPy's repository says nothing about the origin of the data: the folder has no README, and the
notebook reads `coefficients.csv` and `parameters.csv` without comment. MSPPy's README refers to
the paper above for details of the examples; the paper was not checked. `prices.csv` is read by
no MSPPy file. Its columns `^GSPC` and `^TNX` are the symbols under which Yahoo Finance lists the
S&P 500 index and the CBOE 10-year Treasury yield index; that suggests, but does not establish,
Yahoo Finance as the source of the prices.

This README and `.gitattributes` (which keeps git from changing the line endings of the copies)
belong to <samp>fast_sddp</samp>. The tutorial `docs/source/tutorials/portfolio.ipynb` reads the
files from this folder, or from the folder named by the environment variable
`FAST_SDDP_PORTFOLIO_DATA`.

The problem that uses these data is specified, with its mathematical formulation, on the page
[Portfolio](https://davidwozabal.github.io/fast_sddp/examples/portfolio.html) of the documentation. The
[portfolio tutorial](https://davidwozabal.github.io/fast_sddp/tutorials/portfolio.html) treats the same model in depth.
[../../README.md](../../README.md) lists the formulation pages of all test problems of the paper.

## Files

| file | content |
|---|---|
| `coefficients.csv` | one row per stock (100 US large caps, index: ticker): `alpha`, `beta` and `epsilon` (the standard deviation of the idiosyncratic return) of the model $r_i = r_f + \beta_i (r_M - r_f) + \epsilon_i$, $\epsilon_i \sim N(\alpha_i, \sigma_i)$ |
| `parameters.csv` | the AR(1)-GARCH(1,1) model of the market return, column `params`: `Const` ($\mu$), `y[1]` ($\phi$), `omega` ($\omega$), `alpha[1]` ($\alpha_1$), `beta[1]` ($\alpha_2$) of $r_{M,t} = \mu + \phi r_{M,t-1} + \epsilon_{M,t}$, $\epsilon_{M,t} = \sigma_{M,t} e_t$, $\sigma^2_{M,t} = \omega + \alpha_1 \epsilon^2_{M,t-1} + \alpha_2 \sigma^2_{M,t-1}$ |
| `prices.csv` | daily prices of 102 series on the 755 trading days from 2016-01-04 to 2019-01-02 (index: `Date`): the 100 stocks of `coefficients.csv`, `^GSPC` (S&P 500) and `^TNX` (10-year Treasury yield in percent; missing on 2016-11-11) |

The table uses the names of `parameters.csv` and the symbols of MSPPy's notebook. These names
(`Const`, `y[1]`, `omega`, `alpha[1]`, `beta[1]`, column `params`) are those under which the Python
package `arch` reports the parameters of an AR(1) mean with GARCH(1,1) volatility; that suggests,
but does not establish, a maximum-likelihood fit with `arch`. MSPPy's repository does not state
the frequency of the returns. The tutorial (section 2) re-estimates the coefficients from
`prices.csv`: weekly simple returns of Friday closes, with `^GSPC` as the market and
$r_f = 0.0005$ per week (MSPPy's constant), come close to `coefficients.csv` but do not reproduce
it exactly.

All files are plain ASCII with LF line endings and a final newline. SHA-256 checksums of the
copies:

```
be5365bb29bfd12d78b5315c933475dd7aca54cc0143b70bbadba5fdbb179d11  coefficients.csv
5b8d0d7597613afbbd5079d2ef104afcc1e4999d7eeed842a9e7d0b72aeda300  parameters.csv
9ea628c2c06cf39d04fb6d3ca55313b421fd495f3ee414c932d3ebac74e7aa20  prices.csv
f4d803fe3c356b7144a1973b4c3203de83cff9347862ece14d13680431e4fb75  LICENSE-MSPPy
```
