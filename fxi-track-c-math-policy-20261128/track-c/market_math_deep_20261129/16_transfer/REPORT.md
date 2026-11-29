# Experiment 16 · Forecasts across chart clocks and markets

Two intraday comparisons merit separate replication. USTech 5m forecasts of a 10 bp move improved on the native 15m through 4h forecasts when both used the same decision and 30-minute endpoint. For GBPUSD 3m direction, pooling other clocks beat both the price-only model and the historical session rate. Literal coefficient transfer to the receiving clock's own features usually worsened magnitude forecasts. The next-session tests yielded no reliable positive transfer. [Paired Brier scores](PAIRED_BRIER.csv) · [Direct price and seasonal comparisons](DIRECT_BASELINES.csv)

## Keep the donor inputs when evaluating a forecast on a slower clock

For USTech at 15m decision times, the 5m model kept its own completed-bar inputs and gained **0.002135** Brier on 23,351 common observations. Applying the same fitted 5m coefficients to the receiving clock's 15m inputs yielded −0.001848, interval [−0.005117, +0.001420]. At common times the two native forecasts differed on all 23,351 graded 15m observations. This is a new 30-minute midpoint target and feature panel. Wave one's identical common-time USTech probabilities concerned a different first-passage target and model. [Paired probabilities and log loss](PAIRED_LOG_LOSS_AND_IDENTITY.csv) · [Wave-one comparison](../../market_math_wave1_20261129/REPORT.md)

Positive values mean lower Brier loss than a native refit. Intervals are simultaneous 95% calendar-block intervals. Each gain below was positive in 2018, 2019, 2020 and 2021 and retained a positive lower limit when missing outcomes were assigned against it.

| USTech 10 bp target | Graded observations | Brier gain | 95% interval |
| --- | ---: | ---: | ---: |
| 1m, add completed 5m context | 350,763 | +0.001043 | +0.000435 to +0.001651 |
| Held 10m, reuse 5m forecasts at the same times | 35,052 | +0.001876 | +0.000569 to +0.003184 |
| 15m, reuse 5m forecasts | 23,351 | +0.002135 | +0.001025 to +0.003245 |
| 30m, reuse 5m forecasts | 11,664 | +0.003420 | +0.001436 to +0.005404 |
| 1h, reuse 5m forecasts | 5,816 | +0.005050 | +0.001315 to +0.008786 |
| 2h, reuse 5m forecasts | 2,895 | +0.008816 | +0.002852 to +0.014779 |
| 4h, reuse 5m forecasts | 955 | +0.010714 | +0.000462 to +0.020966 |

The slower grids reuse USTech paths. At 4h the cash calendar supplies one completed bar per session, and the common MACD and RADS fields have zero native support. The 1m context model lowered Brier from 0.208083 to 0.207040, log loss from 0.607847 to 0.607035 and its calibration shortfall from 1.05 to 0.56 percentage points. It also beat both direct baselines. USA500 5m gained 0.000717 with completed higher-clock inputs, interval [+0.000310, +0.001124], with an adverse-missing lower limit of +0.000230. [Coverage and feature support](COVERAGE.csv) · [Model and annual scores](SCORES.csv)

## Pooling helped selected direction forecasts

For GBPUSD 3m, the full pool gained +0.001018 Brier against the native refit on 458,014 graded rows across 1,000 sessions. Fitting a pool that excluded all 3m inputs gained +0.001016, interval [+0.000521, +0.001512]. That held-clock pool also improved on the price-only model by +0.000602 and the seasonal prior by +0.000505, with simultaneous lower limits +0.000153 and +0.000056 in the direct baseline family. Both gains were positive each year. Using the same number of training rows as each native fit yielded zero reliable direction gains. The full pool included 224,635 distinct earlier market/timestamp examples after removing 140,319 duplicates.

At EURUSD 3m, the full pool beat the native fit on 374,841 graded timestamps belonging only to the 3m grid by +0.001191, interval [+0.000758, +0.001623]. The direct full-roster gain over price was +0.000345 with an interval spanning zero. The pooled directional gain on held 10m GBPUSD had a resolved-label lower limit of +0.000014 against native. Its adverse assignment crossed zero. The same market's held 10m magnitude model lost −0.003766. [Matched and distinct clocks](PAIRED_BRIER.csv) · [Fit rows and duplicate accounting](TRAINING.csv)

## Daily outcomes and coverage

The next scheduled close supplied 987 EURUSD, 951 GBPUSD, 951 USA500 and 949 USTech graded forecasts. Exactly 24-hour pairs supplied 793, 764, 761 and 760 respectively. Exact-24-hour native refits, added intraday context, and the full pool had intervals spanning zero in every positive daily comparison. Applying the USA500 daily coefficients to USTech features worsened the magnitude estimate by 0.020584 Brier, interval [−0.035538, −0.005631] on the gain scale. The daily endpoint used each market's own closing calendar. Longer links span weekends or known closures. Unsupported early closes and unverified sessions interrupt the daily links. The earlier stock study is the separate source for AAPL/MSFT/HBI daily range pooling. [Daily link counts](DAILY_LINKS.csv) · [Earlier equity range study](../../market_math_wave1_20261129/REPORT.md)

All 36 declared market/frame cells and four held 10m cells produced both event forecasts. The eight declared intraday views contained 5,957,832 scheduled clock rows on 3,586,860 distinct market/decision/target pairs. The four sources shared 326,073 resolved exact 1m pairs and 9,857 exact 30m pairs. The hourly and longer native grids and daily calendars have zero timestamps in common across all four markets. The within-FX and within-index daily matches are separately counted. Observed 5m 10 bp prevalence ranged from 8.1% (EURUSD) to 57.7% (USTech). The different native risk scales, source spreads and support are in the coverage matrix. [Duplicate counts](TARGET_IDENTITY.csv) · [Exact cross-market clock intersections](SYNCHRONOUS_COVERAGE.csv) · [Coverage matrix](COVERAGE.csv)

## Construction and readback

The models used 1 January 2013 to 16 December 2016 (1,446 calendar days), then selected regularization from the 2017 rehearsal through 16 December (350 calendar days). The 1 January 2018 to 20 December 2021 evaluation (1,450 calendar days) reuses development history. Calls were sealed before their forward outcome join. The safe reader restricted all values to pre-2022 source partitions. Regularized logistic models and session-time rate controls were fitted separately for direction and magnitude. The common feature subset includes Bid returns, true range, spread, range location, and available DEMA, RADS and EMA174 inputs. The native-price and fixed-elapsed alternatives fit their own earlier coefficients. The first preparation attempt stopped before writing a feature panel because Pandas rejected the timestamp unit spelling. The corrected path used integer UTC seconds under the original protocol. [Protocol](PROTOCOL.md) · [Forecast lock](FORECAST_LOCK.json) · [2017 selection](REHEARSAL_SELECTION.csv)

Raw readback on USTech at 15:35 UTC on 8 January 2018 reconstructed a 6,671.830 midpoint and a −4.99238 bp change by 16:05. The saved 5m magnitude probability reproduced at 0.464671. Twelve source traces tested 35 features against a perturbed future suffix and reconstructed priced endpoints. The verifier rebuilt 160 native and pooled Brier scores and checked every fitted maturity cutoff. The forecasts use midpoint research targets on pre-cut FX quotes and the index CFD proxies. Economic and deployment decisions require their own evidence. [Source traces](TRACES.json) · [Readback receipt](VERIFICATION.json)
