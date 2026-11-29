# Experiment 10 · Fibonacci ratio specificity

**Continuous confirmed swing geometry improved forecasts. Exact Fibonacci placement did not clear the specificity test.** Continuous geometry beat the price, volatility and indicator model in six of eight model and market-clock cells after the simultaneous and adverse-label checks. None of the 56 exact-ratio comparisons cleared the registered criteria. On USTech 15m, the HGB comparison that motivated the follow-up gave **−0.000476 Brier** for exact versus continuous, simultaneous 95% **[−0.004710, +0.003759]**, and **−0.000581** against the identical grid shifted by one-sixteenth of the swing. The earlier four-slot gain of 0.003395 against continuous geometry did not repeat under the broader, confirmed-basis design. [Primary intervals](PRIMARY_INTERVALS.csv) · [Earlier wave](../../market_math_wave1_20261129/REPORT.md)

## Broader causal roster

The study walked 1,110,524 scheduled 5m and 15m closes across EURUSD and USTech and found 175,724 active confirmed bases at individual clocks. The retained feature sample includes all active clocks and both sides. The first-visit cohort takes the first outside-to-inside close for each registered exact or symmetrically shifted zone, then counts a clock only once. Each tested arm receives that same roster. An older basis cannot be assigned retroactively. The new basis is usable one completed native bar after confirmation. [Frozen design](PROTOCOL.md) · [Source counts](SUPPORT.csv)

| Market | Chart | Development active clocks | First-visit clocks | Unique-label sides at 60m | HGB continuous vs price gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| EURUSD | 5m | 40,402 | 16,353 | 32,267 / 32,706 | +0.005526 |
| EURUSD | 15m | 16,912 | 6,745 | 13,213 / 13,490 | +0.004029 |
| USTech | 5m | 18,284 | 7,453 | 14,601 / 14,906 | +0.028284 |
| USTech | 15m | 3,239 | 1,323 | 2,598 / 2,646 | +0.027971 |

EURUSD 15m HGB was the closest geometry result that missed the ambiguity criterion. Its worst-label simultaneous lower limit was −0.0000085. The USTech 5m HGB gain was +0.028284 with a simultaneous interval of **+0.013532 to +0.043036**, worst-label lower +0.010694 and improvement in all four years. Its HGB geometry gain was already +0.019090 at 15 minutes and +0.032470 at 30 minutes on the same first-visit clocks. In the swing-aligned direction, 1,801 of the USTech 5m visits had definite continuation, 1,918 had definite reversal, 3,565 had expiry or neither, and 169 were ambiguous. [Timing and cohort contrasts](CONTRASTS.csv) · [Outcome frequencies and reliability](SCORECARD.csv) · [Calibration bins](CALIBRATION.csv)

The exact arm uses the supplied EW `c_targets` .618, 1 and 1.236 price projections and the registered .382/.618 retracements and 1.618 extension. The near, round and positive/negative shifted grids keep the same cardinality. The origin/scale arm uses the confirmation close and five-bar range, and the ordinary learned arm searches earlier-only offsets with matched reach. All 24 learned coefficients satisfied the earlier reach tolerance, with maximum departure from corresponding exact reach of 12.2%–20.0% across the four cells. Feature support is retained for every level, including rare reaches. The price comparator already sees the project MACD, RADS and EMA fields, ADX14 and the native price-path features. [Grid visits](GRID_VISITS.csv) · [Learned reach selection](REACH_USTech_15.csv) · [Model input support](FEATURE_SUPPORT.csv)

## Changed decisions and cash marks

The two probability models convert favorable-minus-adverse probability to long, short or pass using arm-specific 2017 thresholds set to the same percentile rule. These are independent observations on identical reference fills and monitored exits. The HGB exact and round arms changed decisions even though their placement is numerically close. The paired net differences below weight sessions equally and report the known subtotal. Intervals are simultaneous across registered decision comparisons. Normal costs are historical sided FX quotes plus proportional fees, and modeled sided CFD quotes plus a fixed fee for USTech. [Instruction counts and paired cash](ACTIONS.csv) · [Cash intervals](ECONOMIC_INTERVALS.csv)

| Market | Chart | Changed to long / short / pass | Priced / changed | Normal known gain per eligible clock, bp | 95% interval, bp |
| --- | ---: | ---: | ---: | ---: | ---: |
| EURUSD | 5m | 245 / 241 / 440 | 923 / 926 | +0.035 | −0.060 to +0.129 |
| EURUSD | 15m | 143 / 173 / 252 | 565 / 568 | +0.008 | −0.114 to +0.130 |
| USTech | 5m | 76 / 50 / 60 | 186 / 186 | +0.167 | −0.093 to +0.427 |
| USTech | 15m | 4 / 15 / 54 | 73 / 73 | −0.381 | −1.191 to +0.430 |

On USTech 5m the 186 priced differences amounted to +6.52 bp per changed observation at normal costs. On USTech 15m the same 73 priced differences averaged −4.06 bp. The stressed signs were the same on those cells. No registered economic contrast had a positive simultaneous lower limit. EURUSD 5m had three unpriced differences versus round. To erase the known normal subtotal over the full set of clocks, their average paired difference would have to be −206.48 bp. EURUSD 15m had three unpriced differences, with a −11.93 bp break-even average. The broker and capacity characteristics of the overlapping opportunities remain untested. [Normal and stressed decomposition](ACTIONS.csv)

## Verification

Training used mature labels before 19 December 2016. Purged 2017 calls set the action thresholds. The forecast lock predates the reuse of 2018–21 labels through 20 December. Source readback rebuilt 384 sided paths, 64 primary intervals, 128 paid-action contrasts and all 1,419,066 frozen instruction choices. Twenty-four earlier selected reach coefficients were independently checked. One EURUSD example confirmed P0/A/B at 17:55 UTC on 1 March 2018, then registered the first eligible close at 18:00 UTC. The hypothetical long hit neither boundary by 15 or 30 minutes. It reached the adverse boundary by 60 minutes and marked −15.90 bp with normal costs. The source traces include both sides and altered future tails to check pivot prefix invariance. [Independent check](VERIFICATION.json) · [Raw traces](SOURCE_TRACES.csv)

For replay in a fresh sibling directory with the same source dependencies, run `python -B fibonacci_data.py register`, generate `features MARKET` for both markets, fit `fibonacci_fit.py fit MARKET FRAME` in all four cells, then run `fibonacci_fit.py lock`, `fibonacci_score.py` and `verify_fibonacci.py`. Two initial pre-fit feature attempts exposed integer typing and minute-offset arithmetic errors. Their registration receipts remain preserved. Both fixes preceded feature and label outputs and left the protocol bytes unchanged. The study did not decode prices from 2022 onward. [Feature construction](fibonacci_data.py) · [Issued lock](FORECAST_LOCK.json) · [Delivery receipt](DELIVERY.json)
