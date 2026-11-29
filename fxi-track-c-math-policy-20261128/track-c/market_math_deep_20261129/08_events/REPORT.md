# Experiment 8 · The scheduled FOMC clock and subsequent range

The advance-known 14:00 New York FOMC flag improved five-minute range expansion forecasts in all four price feeds on resolved event/control pairs. USTech and EURUSD retained positive limits after matching ordinary dates on pre-release price and quote state. The flag's incremental gains became uncertain at 14:05, once the first five minutes of observed price response were available. Observed opening gaps and added project momentum had no reliable incremental gain. [Paired forecasts](COMPARISONS.csv) · [Model scores and calibration](SCORES.csv)

## Initial expansion

Expansion means the completed midpoint-close path reached the 80th-percentile range of earlier ordinary windows at the same market and clock. The 14:00 forecasts saw only completed quotes through the 13:59 start-minute bar. The price model used volatility, spread, lagged returns, and distance to prior completed extremes. Its companion used those same training rows and added the binary regular-statement flag known by 09:45. Positive gains mean lower Brier loss. Intervals use 10,000 common draws over the physical event weeks, jointly across the primary market/clock contrasts.

| Market | 2017 rehearsal gain | 2018–21 resolved pairs | 14:00–14:05 Brier gain | Simultaneous 95% interval | Lower limit allowing all missing pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| EURUSD | +0.12138 | 31/31 | +0.09769 | +0.05508 to +0.14029 | +0.05508 |
| GBPUSD | +0.06834 | 27/31 | +0.06458 | +0.01005 to +0.11912 | −0.10531 |
| USA500 | +0.13404 | 28/31 | +0.13829 | +0.05344 to +0.22313 | +0.01277 |
| USTech | +0.11732 | 31/31 | +0.17230 | +0.09666 to +0.24794 | +0.09666 |

Each five-minute gain was positive in every forward year and against the separately fitted historical expansion-rate baseline. The USTech mean Brier score fell from 0.28028 to 0.10798 on the 31 matched pairs. Its 10.98 bp threshold was exceeded on 29 of 31 scheduled dates and 9 of 31 ordinary dates. Its gain ranged from +0.16609 to +0.18854 after dropping one event. All 31 alternate controls matched weekday, year and UTC offset within 42 days, and were chosen using USTech's as-of volatility, spread and nearer range edge. USTech gained +0.16145 on that comparison, interval [+0.07552, +0.24739]. EURUSD gained +0.06423, interval [+0.00473, +0.12373]. [Thresholds](THRESHOLDS.csv) · [Calendar-only matches](CALENDAR_MATCHES.csv) · [Volatility and quote-state matches](BALANCED_MATCHES.csv)

## Persistence, tails and opening gaps

At 14:00 over a 20-minute horizon, EURUSD retained a positive simultaneous lower limit under both control assignments. GBPUSD cleared zero on the resolved calendar-only pairs by +0.00050 at the lower end, and its whole-denominator interval crossed zero. USTech's gain was +0.12761 with an interval of [−0.00292, +0.25815]. At 14:05 all eight primary 5- and 20-minute intervals included zero. USTech's observed 14:05–14:25 path range still averaged 40.49 bp on event dates versus 17.00 bp on ordinary dates. The first five-minute move already averaged 30.40 bp versus 7.65 bp. The forecast comparison conditions on that observed response. [Observed market responses](OBSERVED_RESPONSE.csv)

The event-conditioned Student-t mixture improved on the equal-parameter heavy-tail control for the five-minute expansion in both FX markets and USTech. USTech gained +0.13058, interval [+0.03602, +0.22514]. The scheduled flag also improved selected pre-clock first-barrier and terminal-tail forecasts. Barrier outcomes use the first observed midpoint-close crossing of either symmetric threshold. The dated flag provides anticipated timing. The proxy tapes supply no observed policy surprise, first-release millisecond, revision or intraminute first passage. [Secondary comparisons](COMPARISONS.csv)

The opening-gap model used the exact current-session paired opening quote and the exact preceding expected session close. It tested the next 20-minute range from five minutes after reopening. The two models were fitted and scored on identical gap-supported rows. The scheduled 09:45 flag was outside this opening model's inputs. FX used its NY17 session boundaries and indices used the CFD cash clocks.

| Market | Graded physical pairs | Opening-gap Brier gain | Simultaneous 95% interval |
| --- | ---: | ---: | ---: |
| EURUSD | 16 | −0.00244 | −0.00575 to +0.00088 |
| GBPUSD | 16 | +0.00379 | −0.01651 to +0.02410 |
| USA500 | 30 | −0.00900 | −0.06652 to +0.04853 |
| USTech | 30 | −0.01075 | −0.09443 to +0.07293 |

Using that same known opening gap at 14:00 or 14:05 also gave no reliable increment. The earlier AAPL, MSFT and HBI pilot forecast the sign of the next opening gap from daily data. Its −0.00380 Brier gain, interval [−0.00952, +0.00193], answers a separate endpoint. The earlier FOMC continuation rule's USTech net was −0.72 bp per event after modeled normal cost. Here the targets use forecast probabilities for observed midpoint paths. [Gap and clock coverage](COVERAGE.csv) · [Earlier equity gap-sign scores](../../market_math_wave1_20261129/SWING_forward.csv) · [Earlier FOMC cash replay](../../../../fxi-owner-replay-and-fed-calendar-20261128/track-b/REPORT.md)

## Support and custody

The models fit 31 earlier events and their matched controls from 1 January 2013 through 16 December 2016 (1,446 calendar days). The eight 2017 rehearsal events through 16 December (350 calendar days) selected logistic C 0.2 using a pre-clock Brier score of 0.12181 versus 0.13129 for C 0.05. The forecast seal preceded the outcome join for 1 January 2018 through 20 December 2021 (1,450 calendar days). Thirty-one physical forward events drive every feed and clock comparison. The probability and calibration scores apply to the matched sample, which weights event and ordinary dates equally. The estimated 80%-power scale from the small rehearsal ranged from 0.0369 to 0.2461 Brier at 31 pairs across markets and horizons. These planning values and the actual confidence intervals are recorded separately. [Fit support](FIT_SUPPORT.csv) · [Prior power](PRIOR_POWER.csv) · [Forecast lock](FORECAST_LOCK.json)

A Boolean index conversion stopped the first fit before any forecasts were issued. The corrected runner verified and reused the exact earlier feature and path bytes under the original protocol. The final readback reproduced 20 thresholds, 32 paired scores and 16 raw traces including the archived 5m momentum clocks. On 31 January 2018 USTech's 14:00 midpoint was 6,953.900. The next 20 minutes ranged 19.25675 bp across 21 completed marks. The sealed expansion probability reproduced at 0.843911. The reserve stayed closed. [Verification and raw traces](VERIFICATION.json)
