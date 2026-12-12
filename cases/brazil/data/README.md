# Data of the Brazilian hydro-thermal case

The 27 CSV files in this folder (all CSV files at the top level of MSPPy's data folder except
`mu.csv` and `sigma.csv`) are copied unchanged from the example data of MSPPy, the multi-stage
stochastic programming package of Lingquan Ding, Shabbir Ahmed and Alexander Shapiro:

* repository: <https://github.com/lingquant/msppy>, folder
  `doc/source/examples/hydro_thermal/data`, commit `bdb10ef7a674a673d7838c3efc7ec58c33e431aa`
  (retrieved 2026-10-18);
* license: BSD 3-clause, copyright (c) 2019 Lingquan Ding; `LICENSE-MSPPy` is MSPPy's license
  file (`LICENSE` of the repository, renamed) and has to stay with the files;
* citation: L. Ding, S. Ahmed and A. Shapiro, "A Python package for multi-stage stochastic
  programming", Optimization Online, 2019. MSPPy's documentation states that the example
  originates from A. Shapiro, W. Tekaya, J. P. da Costa and M. P. Soares, "Risk neutral and risk
  averse Stochastic Dual Dynamic Programming method", European Journal of Operational Research
  224(2), 2013, 375-391, whose inflow data were provided by the Brazilian system operator ONS.

This README and `.gitattributes` (which keeps git from changing the line endings of the copies)
belong to <samp>fast_sddp</samp>.

The problem that uses these data is specified, with its mathematical formulation, on the page
[The Brazilian hydro-thermal system](https://davidwozabal.github.io/fast_sddp/examples/brazil.html) of the documentation.

## Files

Regions are indexed 0 = SE (Southeast), 1 = S (South), 2 = NE (Northeast), 3 = N (North) and
4 = IM (the transshipment node Imperatriz). (MSPPy's prose lists the regions as "SE, S, N and NE";
the data are in the order above: the interconnections of `exchange.csv` and the storage
capacities of `hydro.csv` match Tables 2 and 7 of Shapiro et al. 2013 only in this order.)
Energies are in MWm (average MW over a month), costs per MWm.

| file | content |
|---|---|
| `hydro.csv` | rows `StoredEnergy_0..3`: storage capacity (`UB`) and initial storage (`INITIAL`); `inflow_0..3`: the inflow of the first stage (`INITIAL`); `hydro_0..3`: hydro generation capacity (`UB`) |
| `demand.csv` | demand per month (rows 0..11 = January..December) and region (columns 0..3) |
| `deficit.csv` | four deficit tiers: cost (`OBJ`) and maximal size as a share of the demand (`DEPTH`) |
| `exchange.csv` | 5 x 5 capacities of the energy exchange from region (row) to region (column); 99999 means no limit |
| `exchange_cost.csv` | 5 x 5 costs of the exchange |
| `thermal_0..3.csv` | the thermal plants of each region: minimal (`LB`) and maximal (`UB`) generation, cost (`OBJ`) |
| `hist_0..3.csv` | monthly natural energy inflow of each region, years 1931-2013 (one row per year, semicolon-separated); the year 1983 is missing (`NA`) for regions 1, 2 and 3 |
| `exp_mu.csv`, `gamma.csv`, `sigma_0..11.csv` | MSPPy's fitted inflow model (below): per month (rows 0..11) and region `exp_mu` and `gamma`, and the 4 x 4 error covariance of each month |

The first-stage inflow of `hydro.csv` (55 899.54, 7 237.84, 14 156.98, 10 551.62) equals the
mean January inflow of `hist_0..3.csv` without 1983 (to about 1e-6); it is not the January 2011
inflow of Table 6 of Shapiro et al. 2013 (53 442.7, 6 029.9, 18 154.9, 5 514.4). The storage
values of `hydro.csv` equal Tables 6 and 7 of that paper.

Some files start with a UTF-8 byte-order mark, some end their lines with CRLF, and some have
no final newline. Python's csv module reads them all when the file is opened with `newline=""`
and `encoding="utf-8-sig"` (as `case.py` does); `pandas.read_csv(..., encoding="utf-8-sig")`
reads them as well. The `.gitattributes` of this folder keeps git from normalizing the line
endings, so a checkout has the same bytes. SHA-256 checksums of the copies:

```
377716d98e07cf64f877220d7ad477a98772560f3947b55a3aa1b1d2d1fe7be1  deficit.csv
545225ce320389589493f84119eef77baff8fd12cb5b19fc69504bc730f86aa0  demand.csv
4c492d1ac999df09902bdb56b02a79dd63d8f5dfefedd0a2f7681654e4cc532b  exchange.csv
131e57aa71a636390b221a23ed1fe6c5dcad13f63192dfa5ae44a6aa8d1d6741  exchange_cost.csv
5253058e8bae020358e1f666161095e2a38945f3d1bfca54adc5e261c54059cd  exp_mu.csv
5f3bc6d2f3171223a0569be7c3e21e52dace2f4ecf80e6d96c9a2bc0b77b818d  gamma.csv
24a6cb32dd4f34e47ed5696044b35bdcb876d5f760cb96be267f109b1403ffbc  hist_0.csv
1dbab524cd2a8d0749e01660399a25f3795668e1a945009145e5caa774366401  hist_1.csv
2438d265f3e23aa7895c7c5f4f539a5d58fb3bc1791f0474c8273ec2dc8b0b3f  hist_2.csv
af459da83891c8ebf0a1dbba8066773d3b73a817d5aee7c7ed72da5cd1d88afb  hist_3.csv
9640dd5554543b453cde996f6064e6e3fbff955d122ba09c612d8ac0cba18e67  hydro.csv
aa3e7524b531318c76745694c30e82571937cfcb3e550f687b4b638ba9a0ce58  sigma_0.csv
1b79a139f3d01a9c57b7b66559c964e2ec57b65191701dd7ed869ed294bc1025  sigma_1.csv
1c84ef643d2e81badc017c1fbea92bff6851e3996452d49451b364c47ebbe2c2  sigma_2.csv
3a871e472e9b09b019591f3caa0ef2043558353978dfa94844aceac17d1ff974  sigma_3.csv
25d85961caee44d491d7dc5ab08b2a3584306ce38c6a970706779b7ea83dcdf1  sigma_4.csv
d0936819dae516027787569fdf1b51d3ed7e85a9482926a73678c0d21b6c7fc6  sigma_5.csv
4cdacfe0381d3cbb2398cd80c8df8fcd8a446c4885475d169f46e350a8742375  sigma_6.csv
7ec3a66168df8d2fefbff390a5e54e1d7f63ed08c21d44f410ab519dbac93e01  sigma_7.csv
70dd7cefb6d981296b8d786b29e401fe43398c50387713f71e8b1ad3a73cee22  sigma_8.csv
49b313d5d8e15fcacb1515803a45e12fc4503aae85b8681b610fd9b4cd76d4ff  sigma_9.csv
4fc1e8ed75623aa74440ac40a62a90fe8fdb63ca7d4baa2c4454bf75f72c2739  sigma_10.csv
b4f95f4b8904bc468eb92889b8089eb98763f18d0b0cf3c855f96b5355fa55a9  sigma_11.csv
bff5a7c17bd42d03d906b85387f1a5bf3c5106624fd900230a6f0516f711ee04  thermal_0.csv
0bb045c9c8a35666c0a40a7b05e39ab59c26e09008471a1cf3fcc4488d6021a4  thermal_1.csv
3758c448ba7cae1f3453bdae54147840964db09c32eced7d6d89ca3f8c17a243  thermal_2.csv
4e66ba0e88b243e37e640009b2d075c2ed248828895a3aa97437816950076b36  thermal_3.csv
```

MSPPy's fitted inflow model (the model of Shapiro et al. 2013) is, in the code of its examples
(`TS.ipynb`, `Markovian.ipynb`), for stage `t >= 1` in month `m = t % 12` (stage 0 has the
first-stage inflow of `hydro.csv`):

```
X_t = exp(e_t) * ((1 - gamma[m]) * exp_mu[m] + gamma[m] * exp_mu[m] / exp_mu[m - 1] * X_{t-1}),
e_t ~ N(0, sigma_m)   (componentwise; m - 1 taken modulo 12)
```

The MC model of the case does not use it: it fits its own model to `hist_0..3.csv` (`case.py`).
The TS variant (`case.build_ts_problem`, `README.md` section 7) uses it as written above. The
hydro tutorial compares the two.

Not copied: MSPPy's Markov chains (folders `SA50`, `SA100`, `RSA50`, `RSA100`, `SAA50`) and the
files `mu.csv` and `sigma.csv` (12 x 4 each). These two files hold, per month and region, the mean
and the standard deviation (ddof 1) of the logarithm of the inflow of `hist_0..3.csv` in 1000 MWm,
with 1983 skipped where it is missing; they agree with values recomputed from the history to 5e-5.
No code of MSPPy's examples reads them. `exp(mu) x 1000` differs from `exp_mu.csv` by at most
0.35 %, and `sigma.csv` is not the root of the diagonal of `sigma_m` (January, SE: 0.280 against
0.227).

MSPPy's examples also fix three constants in their code, which the case takes over: the monthly
discount factor 0.9906 (`MSLP(..., discount=0.9906)`), the spillage cost 0.001 and the horizon
of 120 months.
