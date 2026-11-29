# Track C · GBM, 3x+1, stochastic zeta and Benford

**Keep a neutral next-bar probability benchmark.** In 3,009 measured USA500 5m cases, geometric Brownian motion (GBM) with zero expected simple return beat the fitted local price model by 0.010170 on the three-outcome Brier score. Its simultaneous 95% gain interval was [0.003084, 0.017255]. This was the only one of 128 registered claims to qualify. A subsequent check found that giving up and down equal odds and using the historical probability of an unchanged close scored slightly better than GBM. The experiment found no after-cost trading lead. [Chart](GBM_COMPARISON.png) · [Updated research list](RESEARCH_LIST.md) · [All 128 decisions](REGISTRY.csv)

## What the GBM result means

The USA500 5m result held in each of the four years and after excluding 2020. Even charging the worst possible class to each of the five missing closes left a positive point gain of 0.009866. The GBM assigned 49.84% to 49.99% to an up close. Its most probable class was down on every clock, with 49.19% top-class accuracy, and its expected move after costs never paid for an order. The fitted local model varied its up probabilities between 29.51% and 67.75%. Its direction forecasts proved too confident for this comparison. [Annual and missing-outcome comparisons](CONTRASTS.csv) · [Forecast scores](FORECAST_SCORES.csv)

The following diagnostic was added after the registered scores were known. Lower Brier scores mean more accurate probabilities for down, unchanged and up. The GBM assigned about 0.01% to an unchanged close, while 1.89% of observed closes were unchanged. The historical tie-rate comparator used only 2016 for its tie estimate. [All neutral controls](NEUTRAL_BENCHMARKS.csv)

```text
USA500 5m comparator                       Brier score
Fitted local model                            0.529098
50/50 up and down                             0.518943
Price-martingale GBM                          0.518928
50/50 after allowing for historical ties      0.518684
```

Opus pointed to the predeclared shuffled-outcome control. On USA500 5m it scored 0.520809, recovering 0.008289 of the 0.010170 gap with the fitted local model. The same weakness had appeared on 315 measurable rehearsal closes, where the shuffled model scored 0.520500 and the local model 0.523286. The USA500 5m location model had 1,190 core and 848 calibration observations. Taken together, the neutral and shuffled comparisons point to excess confidence in the fitted directional signal. [Rehearsal readback](REHEARSAL_READBACK.csv) · [Review dispositions](REVIEWS.md)

Adding rolling drift to GBM worsened the direction score relative to the martingale in all eight market/timeframe cells. The fitted local model beat martingale GBM on the separate endpoint-quantile score in all eight cells. This study's one-bar terminal quantiles and the earlier retained whole-path band measure different outcomes. [Endpoint scores](FORECAST_SCORES.csv) · [Earlier whole-path band](../zeta_sat_transfer/REPORT.md)

## The other constructions

| Idea | Result on the registered tests |
| --- | --- |
| **3x+1 on log returns** | A 12-step Collatz trajectory on a dimensionless recent-return seed had mixed, small directional gains versus the within-magnitude scrambled trajectory. None of the eight cells qualified after the local price model and half-bin seed change were included. |
| **Stochastic zeta spectrum** | A Student-t predictive distribution conditioned on three zeta-zero frequencies did not add qualified directional or quantile skill. Its direct posterior beat the equally spaced posterior on Brier score in all four 5m cells and lost that comparison in all four 15m cells. It trailed the ordinary local price model in all eight. |
| **Stochastic zeta event spacing** | At the primary 95th-percentile threshold, the repulsion model scored worse than constant-hazard, self-exciting and flexible local alternatives in all eight cells, with adverse simultaneous intervals in each of the 24 comparisons. The flexible model's Brier advantage was 0.00343–0.01178. The repulsion model assigned almost no chance to an immediate repeat. The unweighted mean of the eight observed immediate-repeat rates was 12.1%. |
| **Benford digits** | The leading digit of nonzero native return magnitudes was 1 in 24.7–31.8% of observations counted in the overlapping history windows. Benford's theoretical proportion is 30.1%. Some index digit frequencies came fairly close. Departures from the law offered no qualified directional, magnitude or economic gain after the historical-frequency, alternative-unit and price controls. |

The primary directional point estimates below compare each selected representation with its own prespecified control. Positive values favor the named model. Only the USA500 5m GBM gain cleared the full registered criteria. [All comparisons and simultaneous intervals](CONTRASTS.csv) · [Event scores](EVENT_SCORES.csv) · [Observed event rates by age](EVENT_BY_AGE.csv) · [Digit support](INPUT_DIAGNOSTICS.csv)

```text
Market   Frame  Known closes   GBM vs local   3x+1 vs scramble   Zeta vs equal grid   Benford vs empirical
EURUSD     5m       3,958         0.001110          0.000001            0.000237               0.000310
EURUSD    15m       3,958         0.001771         -0.000345           -0.000217               0.000107
GBPUSD     5m       3,788         0.002511          0.000159           -0.000340               0.000467
GBPUSD    15m       3,788         0.001619          0.000339           -0.000627              -0.000564
USA500     5m       3,009         0.010170          0.000090           -0.001572              -0.000659
USA500    15m       3,004         0.002216         -0.000516           -0.000308              -0.001395
USTech     5m       3,879         0.002201          0.000168            0.000716              -0.001107
USTech    15m       3,875         0.001352         -0.000313            0.000164              -0.000764
```

## Direct stochastic Euler-product check

After the main results were known, Track C separately registered a third stochastic zeta construction on the same development years. It uses the magnitude of the finite Euler product over the eleven primes from 2 to 31. A shared, randomly drawn vertical starting argument generates a distribution of next-bar changes. Bayes' rule weights the possible starting arguments using only the observed history. The mathematical source defines the Euler product. The market mapping is a Track C proposal. [Additional protocol](EULER_PROTOCOL.md) · [NIST definition](https://dlmf.nist.gov/25.2.iv)

Neither the raw mixture nor the locally fitted version cleared the registered controls in any of the eight cells. The raw product had worse Brier scores than equal frequency spacing in all eight, with adverse simultaneous intervals in six. It also trailed the ordinary local and historical-tie neutral models in all eight, with adverse simultaneous intervals in every comparison. The fitted version trailed the neutral model on point estimates in all eight. Moving from 256 to 512 candidate starting arguments changed upward probabilities by a median 5.91 percentage points and by 23.43 points at the 95th percentile over 320 preselected clocks. This limits the inference to the finite constructions tested. An independent calculation reconstructed 24 complex-product posteriors and all 64 additional intervals. [Additional decisions](EULER_REGISTRY.csv) · [All 64 comparisons](EULER_CONTRASTS.csv) · [Grid sensitivity](EULER_RESULTS.json) · [Verification](EULER_VERIFICATION.json)

## Trading and coverage

The study included 32,176 eligible market/timeframe opportunities. Both chart histories supported forecasts at 29,278. Of those, 29,259 had the next close and 29,247 had both scheduled execution marks. The primary event model also knew the event age and observed the next bar on 28,699 opportunities, including 1,758 large moves. A 5m and a 15m observation at the same time share context and have different forward endpoints. [Coverage by year](COVERAGE.csv)

The GBM with rolling drift ordered 5,901 trades. Of the 5,895 priced outcomes, the mean was −1.669 bps after normal costs, with losses per priced trade in each cell. Across the eight cells, the priced trades averaged −1.639 bps for the proposed Collatz model (1,893), −1.652 bps for the zeta spectrum (1,935), and −1.611 bps for the standard Benford model (2,116). Each of these three models also had three unpriced orders. These are descriptive averages over priced paper trades across both frames. The side-by-side outcome table records every long, short, cash decision and missing mark in aggregate. The FX calculations use historical bid/ask openings and fees. USA500 and USTech use CFD quote proxies with modeled MES/MNQ costs. [Economics by year, market, frame and side](ECONOMICS.csv)

At the first preselected GBPUSD clock, 3 January 2018 at 11:00 UTC, the 5m martingale forecast gave 49.72% to an up close. Its central 80% interval was −3.437 to +3.437 bps around the current midpoint of 1.357575. The actual next 5m close moved −2.984 bps. The 15m close moved −6.189 bps. The martingale stayed flat on both charts. [Frozen choice](PREFLIGHT.json) · [Example including alternative forecasts and sided payoffs](EXAMPLE.csv)

## Evidence and scope

Core fitting used 2013–15, scale calibration used 2016, and natural-order rehearsal used 2017. The last ten eligible sessions of each period were excluded from its use. The full study spans 1 January 2013 through 20 December 2021 (3,276 calendar days). The fixed forward period spans 1 January 2018 through 20 December 2021 (1,450 calendar days). Those years have been used in earlier development. Inference reused identical four-week calendar blocks across all markets and model comparisons, with 8,192 joint multipliers. No 2022 or later market observations were opened. [Registration](REGISTRATION.json) · [Protocol and primary mathematical sources](PROTOCOL.md) · [Sealed forecasts](FORECAST_SEAL.json)

A separate synthetic experiment simulated 4,096 independent GBM paths. The central 80% interval covered 79.44% of the next log returns. Absolute returns began with 1 only 21.98% of the time, even though the price process was a correctly specified GBM. Signed next-return correlations with the arithmetic features were between −0.0112 and +0.0033. Multiplication by ten preserved every leading digit, and rescaling price quotes by 100 preserved every checked Collatz encoding. [Simulation](SYNTHETIC_NULL.json)

An independent implementation reconstructed all 32,176 forward marks, 216 native-history prefixes, 747,600 policy decisions and all 576 simultaneous gain intervals. It reproduced every registered disposition. One benchmark qualified, 104 claims fell short, and 23 economic claims lacked support or complete execution marks. [Verification](VERIFICATION.json) · [Advisory reviews and decisions](REVIEWS.md)
