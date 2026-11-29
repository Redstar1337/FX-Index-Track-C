# Experiment 03 · Keep the symmetric corridor and use HAR for central intraday range

The retained symmetric 15-minute path corridor remains the upper-excursion benchmark. Every one of the 64 new comparisons against it had an adjusted interval that spanned zero or favored the retained corridor, in both bps and its original normalized units. Realized path coverage was 77.9% to 82.5% across the eight cells. For the separate central 80% interval for the scalar 15-minute span and root realized volatility, the simple log-scale HAR was the most consistent improvement. [Scores](SCORECARD.csv) · [Paired intervals](PAIRED.csv)

| 15-minute scalar forecast | HAR improves over trailing | HAR improves over EWMA |
| --- | ---: | ---: |
| Maximum absolute excursion | 6/8 | 7/8 |
| Midpoint path span | 7/8 | 8/8 |
| Root realized volatility | 7/8 | 8/8 |

Counts use pooled simultaneous 95% lower bounds above zero. In the USTech 15m span cell, HAR lowered the interval score by 8.01 bps [5.55, 10.46] against trailing, with a worst-case missing-path gain of 8.04 bps. Coverage increased from 66.2% to 78.9% and average width fell from 22.71 to 19.13 bps. In its high earlier-volatility stratum, coverage went from 63.1% to 79.4%. USA500 15m coverage remained at 73.1% under HAR. The additional daily and weekly terms produced no adjusted gain over the local HAR in the intraday cells. Adding the archived price and indicator block to the context tree improved GBPUSD 5m span by 0.356 bps [0.082, 0.629] and root volatility by 0.318 [0.108, 0.528] against the same tree, two narrow ablation results. [Regime and model scores](SCORECARD.csv) · [Feature ledger](FEATURES.md)

## Daily and weekly high–low forecasts

| USTech daily population | HAR gain versus trailing, bps | Trailing → HAR coverage |
| --- | ---: | ---: |
| Original 565 paired dates | +48.21 [23.95, 72.47] | 67.3% → 76.8% |
| Exact 393 common dates | +50.51 [21.52, 79.51] | 65.4% → 75.6% |
| Full available 968 resolved dates | +28.36 [−12.48, 69.19] | 68.1% → 77.4% |

The prior 565-date result was +25.11 bps for its own local tree, compared with +26.28 bps on the 393 dates where its interval spanned zero. Rebuilding both exact date-and-maturity sets preserved the old empirical scores. The new HAR gain over EWMA remained uncertain on both sets. On the 393 common dates its width was 134.29 bps versus 156.05 for trailing, with coverage of 77.1%, 79.3% and 70.1% in 2018, 2019 and 2020. EURUSD daily HAR scored 80.51 bps with 79.9% coverage across 1,022 known targets. The USA500 daily local fit finished with 31 rehearsal dates, under the 35-date floor. [Prior comparison](PRIOR_USTECH.csv) · [Yearly support](COVERAGE.csv)

For next-week high–low range, EURUSD HAR beat clock climatology by 97.89 bps [61.20, 134.58] with 90.0% coverage. USTech EWMA beat trailing by 96.64 bps [16.67, 176.62] over 179 known weeks, but the adverse-missing point gain was −13.04 bps. Qualified earlier weekly observations were too sparse for local GBPUSD and USA500 fits. The regional GCC metadata certified 15 links on the same 2012 venue transition and zero eligible links for this study. [Weekly support](WEEKLY_SUPPORT.csv) · [GCC metadata](GCC_METADATA.json)

The three US equity series shared 755 exact daily pairs and 155 exact weekly pairs per name through 2020. Daily pooling averaged a −0.71 bps gain [−15.92, 14.50] versus matched local trees, even with MSFT’s +15.29 bps [1.40, 29.17]. Weekly leave-one-name-out averaged −203.88 bps [−365.21, −42.54]. The all-name daily pool’s coverage and width were 79.4% and 231.17 bps, versus 78.5% and 238.46 bps locally. The US results favor careful local benchmarking and show a transfer gap, especially for HBI. [Matched US sample](US_MATCH.csv) · [US paired scores](PAIRED.csv)

## Support and verification

| Decision year | Forecast views | Known outcomes |
| --- | ---: | ---: |
| 2018 | 26,381 | 24,476 |
| 2019 | 26,434 | 24,702 |
| 2020 | 26,581 | 25,476 |
| 2021 through 20 December | 24,754 | 23,918 |

The 38 cells issued 104,150 forecasts with 98,572 known outcomes. The two intraday frames share 16,088 exact source timestamps and outcomes on all three endpoints. Thirty-five cells met the earlier local-fit floors. The scorer used 3,000 shared 28-day block draws and whole-support bounds for each paired difference with missing outcomes. Eight intraday and 14 daily or weekly source traces bound feature availability, and an independent interval formula reproduced 38 contrasts. A registration preflight corrected the Arrow date type used for GCC metadata before a design or forecast lock existed. The 2022 reserve stayed closed. [Protocol](PROTOCOL.md) · [Forecast lock](FORECAST_LOCK.json) · [Readback](INDEPENDENT_READBACK.json)
