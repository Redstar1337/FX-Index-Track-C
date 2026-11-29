# Experiment 05 · Weekly range remaining

**AWR14 failed to improve on the ordinary model under the registered criteria.** One of 93 primary contrasts passed. At EURUSD’s 1h checkpoint on the third scheduled session, AWR14 beat AWR10 by **0.002087 ADR14 units of 80th-percentile pinball loss**. The simultaneous 95% interval was **0.000129 to 0.004044**, and the adverse-censor interval was **0.000132 to 0.004041** on the same 60 weeks. The gain was positive in four of four reused development years. Against the ordinary model at that checkpoint, AWR14 gained **0.004171** with a simultaneous interval of **−0.002601 to +0.010944**. At the EURUSD 1D continuity checkpoint the two regularized forecasts tied on 120 graded weeks. [Primary intervals](PRIMARY_INTERVALS.csv) · [All checkpoints and horizons](CONTRASTS.csv)

## Clock and source support

The 1h and 4h decisions use the actual first completed 60 and 240 minutes of the second or third scheduled session. The 1D decision uses that session’s scheduled close. The forecast starts from the completed week-to-date high and low. It measures how far later observed highs and lows extend those edges before W expiry or the next one, three or five scheduled closes. A missing future measurement leaves a price-supported lower extension. The 0.50 ADR14 barrier can still be witnessed before a gap. Known upper-band misses remain misses under censoring. [Protocol](PROTOCOL.md) · [Source traces](SOURCE_TRACES.csv)

| Source view | Third-session complete W horizons, 1h / 4h / 1D | 1D AWR14 / all rulers available | 1D censored W |
| --- | ---: | ---: | ---: |
| EURUSD primary | 101 / 83 / 190 | 145 / 121 | 1 |
| GBPUSD primary | 1 / 1 / 1 | 0 / 0 | 0 |
| GBPUSD Bid-only | 101 / 86 / 191 | 145 / 121 | 1 |
| USA500 primary | 28 / 28 / 28 | 0 / 0 | 5 |
| USTech primary | 172 / 169 / 172 | 24 / 6 | 11 |
| USTech measured cash | 192 / 189 / 193 | 160 / 142 | 1 |
| ES continuous trades | 158 / 157 / 158 | 118 / 114 | 1 |
| NQ continuous trades | 111 / 110 / 111 | 91 / 81 | 2 |
| AAPL, MSFT, HBI | 157 per name at 1D | 157 / 157 per name | 0 |

The GBPUSD Bid-only view restored usable weekly forecasts with the inherited decision calendar. The fuller USTech measurement view raised third-session daily AWR14 support from **24 to 160 forward weeks**, and produced 193 complete range forecasts from the empirical and direct ordinary models. Its earlier matched-ruler set had **23** complete 1D weeks against the **35** required for the AWR ablation. Forty-two complete prior weeks had AWR14 without requiring AWR20. USA500 had 17 earlier complete third-session daily weeks and supplied only the empirical model on that cell. [Year and blocker counts](SUPPORT.csv) · [Earlier fit support](TRAINING.csv)

NQ supplied 51 mature matched earlier 1D weeks, 80 resolved forward comparisons and no retained AWR14 gain against ordinary. ES supplied 40 earlier daily core weeks and 19 matched earlier weeks, supporting the core models. Native outcomes use cash-session trade OHLC and exclude horizons or prefixes touching the declared quarterly guard. The lagged native rulers use the published continuous history, which can include guard-week roll effects. NQ source values end on 13 October 2020. The US adjusted equity files end on 31 December 2020 and cover three names on the same 157 weekly dates. The native and equity results concern chart range geometry. [Input receipts](INPUTS.json) · [Native source audit](../NATIVE_SOURCE_AUDIT.json) · [Score support](SUPPORT.csv)

## Forecast loss and the observed extension

These results use the broader third-session 1D roster through W expiry. Loss is mean 0.80 pinball in ADR14 units. Central 80% coverage is conditional on the complete horizon. The full bounds for censored weeks and annual, 1h and 4h results are in the scorecard. [Scorecard](SCORECARD.csv)

| Source | Resolved weeks | Empirical / direct loss | Empirical / direct band coverage |
| --- | ---: | ---: | ---: |
| EURUSD | 190 | 0.1875 / 0.1883 | 91.6% / 93.2% |
| GBPUSD Bid-only | 191 | 0.1947 / 0.2068 | 92.7% / 93.2% |
| USA500 | 28 | 0.2710 / unavailable | 75.0% / unavailable |
| USTech primary | 172 | 0.2327 / 0.2367 | 76.7% / 75.0% |
| USTech measured cash | 193 | 0.2180 / 0.2216 | 88.6% / 90.2% |
| ES | 158 | 0.2653 / 0.2950 | 92.4% / 88.0% |
| NQ | 111 | 0.2452 / 0.2392 | 91.0% / 91.0% |
| AAPL | 157 | 0.2986 / 0.2841 | 84.7% / 84.1% |
| MSFT | 157 | 0.2430 / 0.2446 | 89.8% / 89.8% |
| HBI | 157 | 0.3025 / 0.3149 | 91.1% / 90.4% |

For the USTech measured view the empirical barrier forecast averaged 53.1%. A one-side half-ADR extension was witnessed on 93 of 194 weeks, with one unresolved week. The empirical and direct barrier Brier losses were 0.2492 and 0.2464. On the USA500 empirical band, five censored weeks move full-roster coverage to **63.6%–78.8%**. NQ’s complete-case 91.0% band coverage corresponds to **89.4%–91.2%** on the 113 issued weeks. [Event probabilities and reliability bins](CALIBRATION.csv) · [Band and Brier scores](SCORECARD.csv)

At the third daily close, EURUSD’s observed 80th-percentile additional combined range was **0.637, 1.025, 1.337 and 1.813 ADR14** at H1, W, H3 and H5. The USTech measured view gave **0.699, 1.001, 1.785 and 2.392 ADR14**. NQ gave **0.674, 1.009, 1.699 and 2.062 ADR14** on its distinct guarded cohorts. At EURUSD W expiry the resolved mean upper and lower extensions were **0.294 and 0.345 ADR14**. H3 and H5 can cross week rollover, and the horizon cohorts lose different weeks to censoring or guard rules. [Up and down extensions and total tails](EXTENSIONS.csv)

## Reproduction and readback

The ordinary linear models, AWR variants and supported shallow HGB pairs use frozen earlier-only features and targets. Native local fits use mature data through 2017 because their histories start later and have no separate 2017 rehearsal. The other local fits use the purged 2013–16 portion, with 2017 diagnostics. The forecast lock contains **981 fitted model bundles** and predates the forward outcome release. Earlier 2018–21 prices were reused. No 2022 or later price observations entered the study. [Forecast lock](FORECAST_LOCK.json) · [Training menu](TRAINING.csv)

Independent readback reconstructed **369 source checkpoints and paths**, including exact 1h, 4h and daily clocks, literal daily and weekly ruler prefixes and partial-window lower bounds. It also verified three edge cases and all **93** primary paired intervals. Reproduce in a fresh sibling directory with the same dependencies by running `python -B weekly_data.py register`, then `inputs` and `outcomes prior` with that script. Run `weekly_fit.py` before `weekly_data.py outcomes forward`, then `weekly_score.py` and `verify_weekly.py`. [Verification](VERIFICATION.json) · [Delivery receipt](DELIVERY.json)
