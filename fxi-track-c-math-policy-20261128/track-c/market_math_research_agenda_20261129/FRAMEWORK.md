# A probability forecast that can be tested from an executable fill

## The private-credit analogue

Ahmed's recollection is consistent with the family of structural credit models built from Black–Scholes option logic. In a simple Merton model, the firm's asset value relative to its debt at maturity gives a standardized distance to default. Under constant physical drift μ and volatility σ, a terminal lognormal model gives

\[
P(V_T<D)=\Phi\!\left(-\frac{\ln(V_0/D)+(\mu-\sigma^2/2)T}{\sigma\sqrt T}\right).
\]

The exact model used at Ahmed's firm is unknown. Black–Cox adds a boundary that can trigger before maturity, which better matches an intraday stop. The distinction matters in practice. In a direct comparison of corporate default forecasts, Bharath and Shumway found that a simpler distance-based predictor could outperform the full Merton implementation. Our corresponding control is an empirical table using the same distances, volatility, remaining time and costs. [Merton](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1974.tb03058.x/full) · [Black and Cox](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1976.tb01891.x) · [Bharath and Shumway](https://www.tylergshumway.org/Bharath-ForecastingDefaultMerton-2008.pdf)

For a chart, replace assets versus debt with an attainable entry and two price boundaries. At a closed-bar decision, state the target distance, protective rule, horizon and order latency. Forecast bidirectionally. A long buys at the available Ask and liquidates at the Bid. A short sells at the Bid and buys back at the Ask. A close-only signal arrives after the last input minute. The future entry price, final day range and future wave count cannot enter the feature row.

For side s, estimate the probability of filling the order and, conditional on a fill, the three mutually exclusive events of target first, stop first, and neither reached by the deadline. Also estimate the time to the event and the net payoff distribution in each branch. A certain time expiry has a known outcome. A missing minute or unorderable target/stop touch has an unresolved label and contributes to explicit bounds. An ordinary touch and a clean directional move receive distinct labels. The latter uses the inherited price-path requirements for efficiency and adverse travel.

An accounting check is

\[
V_t(s)=P(\mathrm{fill}\mid\mathcal F_t,s)
\sum_{k\in\{\mathrm{target,stop,expiry}\}}
P(k\mid\mathrm{fill},\mathcal F_t,s)\,
E[R_{\rm net}\mid k,\mathrm{fill},\mathcal F_t,s].
\]

This expression assumes a known unfilled order has zero cash flow. R may be measured in basis points of entry notional or initial-risk units and the two must be reported separately. Costs enter each branch once. Gap-through, irregular liquidity and a priced timeout can change the branch payoff. The possible actions are long, short and pass. Independent forecasts at each clock measure signal quality. A second ledger allows one live or pending position per instrument to measure attainable value.

**Illustration.** Assume exact binary fills, a gross favorable outcome of 0.25 ADR, a gross loss of 0.10 ADR and a round-trip cost of 0.01 ADR. Break-even is a target-first probability of (0.10+0.01)/(0.25+0.10), or 31.4%. The driftless arithmetic-Brownian eventual-hit benchmark for these two distances is 0.10/0.35, or 28.6%, before costs and with unlimited time. For a finite horizon, symmetric barriers and a symmetric driftless process, each side's unconditional hit probability is half the probability of any hit. The remaining mass belongs to timeout. The finite two-barrier distribution needs its own solution or simulation. The probability for our strategy must be calibrated to historical market frequencies under the physical measure.

## Where the mathematics enters

Log price ratios are invariant to a change of units and add across consecutive periods. Exponentiation turns cumulative log return into a price factor. Exponential memory with a half-life h has weight exp[−ln(2)Δ/h]. A 2π phase maps one session onto one cycle. These are mathematically valid representations. Predictive credit belongs to the incremental forecast they deliver over ordinary time, volatility and price features. Simply changing the log base, rewriting the same exponential kernel or expressing radians as cycles reproduces the same model.

The prime number theorem and the known critical-line zeros describe mathematical objects. A proposed mapping into elapsed market time, lag, price or volatility is a new market hypothesis. Specify a dimensionless input, physical origin and fixed scale before testing. Apply the same fit and search budget to matched random lag sets and spectral or ratio controls. Known critical-line ordinates can be used without assuming that every nontrivial zero lies there. The Riemann hypothesis itself remains open. [Clay Mathematics Institute](https://www.claymath.org/millennium/riemann-hypothesis/)

## Forecasting and validation

1. **Make the clock explicit.** Treat bar duration and forecast horizon independently. The resampler accepts any supported integer-minute interval from 1m through a session, and 1D is the instrument's scheduled trading day. Start with 1, 3, 5, 15, 30, 60, 120 and 240 minutes plus 1D. Freeze a few omitted intervals as transfer checks. Short-horizon targets can use elapsed minutes or trading-session close. Swing targets use completed future sessions, for example one, three and five sessions. The same 30-minute target viewed at 5m and 15m measures representation transfer. A 5-bar target on those two charts changes the forecast problem.
2. **Build the ordinary controls first.** Estimate empirical frequencies by side, volatility, time remaining, spread and target/stop distance. Compare with the local symmetric range model, signed price lags and a driftless finite-horizon diffusion. Price-neutral direction and cash are mandatory reference outcomes. A multi-horizon volatility model can combine earlier daily, weekly and slower variation with session seasonality. [Corsi's HAR model](https://doi.org/10.1093/jjfinec/nbp001) · [Intraday FX seasonality](https://public.econ.duke.edu/~boller/Published_Papers/joef_97.pdf)
3. **Let ML earn complexity.** Use regularized regression for conditional location/scale and a discrete-time multinomial hazard for side and timing. Hazard means the probability of each event during the next interval conditional on no earlier event. The survival recursion keeps up, down and timeout probabilities coherent. Challenge this with a shallow boosted-tree correction using the same information. Calibrate only on earlier chronological folds. Score future quantiles using pinball or interval loss, joint probabilities using Brier or log loss, and direction on common clocks with equal initial geometry. Compare a side-specific forecast with its own symmetric counterpart. Higher-timeframe features use only completed higher-timeframe bars.
4. **Measure actual cash separately.** Evaluate the frozen long/short/pass rule versus cash, the simple price policy and an activity- or timing-matched control, on all eligible dates including flat days. Show both ordinary and stressed costs, gaps through stops, missing-payoff bounds, exact positive/negative days, trade coverage and concentration. Fit a held exit only after entry has earned its earlier gate, and compare it on identical fills. Report bar-count and elapsed-time horizons, independent opportunities and one-position economics separately.
5. **Respect the sample already spent.** Use expanding earlier folds in 2013–2017 and identify all data already seen. Calendar-purge overlapping labels through their maximum maturity. Treat 2018–2021 as reused forward development. Preserve 2022 onward until a separately authorized, frozen validation. Use shared calendar blocks across correlated markets and frames, long enough for the relevant exposure, and simultaneously adjust the predeclared contrasts and placebo searches. Count shared legs and reused forecast clocks once where appropriate. A supported probability result can remain a benchmark even if the trading rule fails.
