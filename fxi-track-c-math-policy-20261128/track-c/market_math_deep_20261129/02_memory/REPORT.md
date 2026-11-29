# Experiment 02 · Recent returns forecast size more reliably than direction

Unsigned price and volatility lowered absolute-move MAE in **42 of 42 intraday** comparisons and **5 of 8 daily** comparisons against the clock-and-spread baseline. USTech supplied a small, repeatable one-minute **midpoint** direction improvement across two estimators. Its quote-cleared interval spans zero. The earlier USTech 15m size result did not clear the new exact 59-minute test. Ordered candles failed to add measurable value over the same tuples without temporal order. [Paired intervals](PAIRED.csv) · [Absolute scores](SCORECARD.csv)

## Signed returns and bar order

| Forecast | Result across 2018–21 |
| --- | --- |
| USTech 1m inputs, 1-minute midpoint direction | Signed lags lowered log loss versus unsigned by 0.000670 [0.000394, 0.000946] for linear and 0.000482 [0.000167, 0.000796] for boosting. Both also beat regime-matched shuffled signs. The linear quote-side model gained 0.000371 [−0.000010, 0.000752]. |
| EURUSD 15m inputs, 15-minute midpoint direction | The linear gain was 0.000460 [0.000043, 0.000877] versus unsigned and 0.000838 [0.000178, 0.001499] versus shuffled signs. Boosting gave a weaker result. |
| USA500 1m inputs, 60-minute absolute size | The boosted sign model improved MAE by 0.02006 bps [0.00142, 0.03870] against unsigned and 0.01912 [0.00501, 0.03323] against shuffled signs. The linear comparison remained uncertain. |
| Last three candles | All 50 direction and all 50 size intervals for ordered versus order-free candles included zero or favored the order-free model. The few gains against shuffled training order did not also clear the order-free comparison. |

The first-wave USTech 15m result gained 0.04489 bps. Restricting the earlier arm to 19,428 clocks with the identical new 59-minute outcome gives 0.04954 bps. On those clocks the new linear and boosted gains were 0.03410 and 0.00774 bps. Across the full setup-free 59-minute sample, the gains were 0.00616 [−0.21463, 0.22696] and 0.01011 [−0.01253, 0.03275] bps. With a 60-minute mark, the boosted 15m fit gained 0.02294 bps against unsigned and lost 0.03031 bps against shuffled signs. The unsigned scale forecast on the 59-minute task beat clock MAE by 3.05971 [1.72672, 4.39271] bps for linear and 2.92109 [1.80624, 4.03594] for boosting. [Earlier study](../../market_math_wave1_20261129/MAGNITUDE_forward.csv) · [Exact 59-minute match](PRIOR_MATCH.csv) · [Paired intervals](PAIRED.csv)

| Decision year | Forecast views | Known endpoints | USTech 59m signed size gain, linear / boosted bps | USTech 1m midpoint sign gain, linear / boosted log loss |
| --- | ---: | ---: | ---: | ---: |
| 2018 | 407,492 | 393,228 | +0.1773 / +0.0084 | +0.000679 / +0.000394 |
| 2019 | 407,831 | 402,827 | −0.0157 / −0.0070 | +0.000309 / +0.000176 |
| 2020 | 409,799 | 395,523 | −0.2344 / +0.0271 | +0.001147 / +0.001006 |
| 2021 through 20 December | 398,215 | 389,061 | +0.1025 / +0.0118 | +0.000537 / +0.000342 |

Positive gains mean lower loss. The pooled intervals use 4,000 synchronized 28-day calendar block draws with maximum-statistic adjustment within each endpoint and hypothesis. Yearly intervals are pointwise. Unknown-label bounds accompany the paired scores. [Yearly and pooled support](SUPPORT.csv) · [Yearly and pooled intervals](PAIRED.csv)

## Clock overlap and source limits

All 25 market/frame/horizon fits met the earlier support requirement. Across 336,660 exact shared 60-minute forecast pairs, 327,901 targets were resolved and 319,784 also had five return lags on both clocks. A decision can appear in more than one pairing. On 4,780 USTech joint-history decisions, boosted unsigned size forecasts using 15m bars improved MAE by 0.489 bps [0.307, 0.728] against 60m bars at the same mark. [Shared timestamps](SHARED_CLOCKS.parquet) · [Shared comparisons](SHARED_PAIRED.csv)

The 58,290 unavailable-history views used the common clock head. GBPUSD had six consecutive scheduled sessions without a 1m/60-minute target from 13–20 April 2018. Daily three-candle morphology was complete on 193/1,022 EURUSD and 148/1,022 GBPUSD calls. The next-admitted daily target crossed exclusions on 58 calls and uses a duration covariate tied to the historical admission roster on those calls. The immediate next-session comparison retains 3,934 calls, including 3,838 known targets, and preserves the unsigned daily size gains in both proxies. [Missing dates](MISSING_DAYS.csv) · [Missing runs](MISSING_RUNS.csv) · [Daily calendar](DAILY_CALENDAR.csv) · [Daily sensitivity](DAILY_SENSITIVITY.csv)

The static fits used 2013–16 mature labels for training and purged 2017 for calibration. Sixteen source-prefix traces reproduced all 70 raw features as of the decision, and readback recalculated 50 paired size points. A pre-label restart raised the logistic iteration cap after a convergence failure, with the objective and tolerance held fixed. The 2022 reserve stayed closed. Results measure historical quote forecasting on reused dates. [Protocol](PROTOCOL.md) · [Feature ledger](FEATURES.md) · [Verification](VERIFICATION.json) · [Reproduction](REPRODUCE.md)
