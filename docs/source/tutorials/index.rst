Tutorials
=========

The tutorials are Jupyter notebooks. They are shown here with the outputs of a run on a machine
shared with other jobs (times depend on the machine and its load). Every tutorial has a download
link in its introduction, and the notebooks are also in ``docs/source/tutorials/`` of the
repository.

All of them need :tt:`fast_sddp`, matplotlib and pandas. Two need more:

1. :doc:`hydro_from_data` needs polars and the data in ``cases/brazil/data/`` of the repository,
   the example data of MSPPy. Run it from ``docs/source/tutorials/`` of a checkout, or set
   ``FAST_SDDP_BRAZIL_DATA`` to that folder.
2. :doc:`portfolio` needs the data in ``cases/portfolio/data/`` of the repository, the data of
   MSPPy's portfolio example. Run it from ``docs/source/tutorials/`` of a checkout, or set
   ``FAST_SDDP_PORTFOLIO_DATA`` to that folder.

:doc:`hydro_from_data`
   The complete workflow of a study, from data to a tested policy: monthly inflow records of
   the four Brazilian subsystems, a periodic log-autoregressive inflow model fitted with
   :meth:`AutoregressiveModel.fit_periodic <fast_sddp.AutoregressiveModel.fit_periodic>` and
   compared with MSPPy's fitted model, and a scenario lattice.

   Then a hydro-thermal model with four reservoirs and MSPPy's monthly discount factor, SDDP
   training, water values, out-of-sample tests on the fitted process and on the historical
   record, and comparisons with a myopic and a risk-averse policy.

:doc:`inventory_risk`
   A multi-period newsvendor under risk: stagewise independent demand and its lattice with one
   transition pattern, nested CVaR (what ``cvar_alpha`` and ``cvar_lambda`` mean), validation of
   the bound and the order-up-to levels against the closed-form (critical-fractile) solution,
   and an out-of-sample risk analysis: profit distributions, quantiles and CVaR, and the price
   of risk aversion.

:doc:`battery_arbitrage`
   Many short stages: a battery trading on hourly prices over a week (168 stages), with a
   periodic autoregressive price model with a daily pattern, power limits and charge and
   discharge losses. The performance options compared by the bound per LP solve: threads, the
   cut-selection rule, experience replay and the forward pass.

   Out of sample: the policy on the lattice and on the process, the value of updating the price
   forecast (SDDP against lookahead policies), and saving and loading the policy.

:doc:`gas_storage`
   Valuing a natural gas storage, a maximization with prices in the objective: a seasonal,
   mean-reverting log price in weekly stages over a storage year and its lattice, and a storage
   with capacity, rate limits and losses. The four values traders quote, computed out of sample
   on the same price paths with standard errors:

   1. intrinsic, the expected-value plan of :class:`~fast_sddp.Averager`,
   2. rolling intrinsic, its lookahead policy,
   3. the SDDP policy,
   4. perfect foresight (:class:`~fast_sddp.Clairvoyant`).

   Then the intrinsic plan as a control variate, decision regions (inject, hold, withdraw) over
   price and inventory, and the marginal value of gas in storage over the year.

:doc:`portfolio`
   The portfolio case of the benchmarks: MSPPy's portfolio example on MSPPy's data with all 100
   US stocks and a bank account, weekly rebalancing against proportional transaction costs over
   twelve weeks, terminal wealth under a nested mean-CVaR measure.

   A single-index (CAPM) return model with an AR(1)-GARCH(1,1) market return, its coefficients
   re-estimated from the daily prices that come with them, and market paths simulated with
   numpy. Why one lattice on all 102 variables fails, and the product
   (:meth:`Lattice.combine <fast_sddp.Lattice.combine>`) of a market lattice from a
   :class:`~fast_sddp.TimeSeriesSample` and a lattice of drawn idiosyncratic returns.

   MSPPy's three-stage setting and its ``set_AVaR(l, a)`` as ``cvar_lambda`` and
   ``cvar_alpha``, then twelve weeks across the CVaR weight :math:`\lambda`, with the
   benchmark's :math:`\lambda = 0.2`. Out of sample: the terminal-wealth distribution, mean
   and CVaR on fresh paths and on the lattice, and allocations that depend on the last market
   return and the conditional volatility.

.. toctree::
   :hidden:

   hydro_from_data
   inventory_risk
   battery_arbitrage
   gas_storage
   portfolio
