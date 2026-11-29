# Track C · Four 5m findings at new intraday hours

**Keep the symmetric 15-minute range band as the reference. None of the four findings passed every registered comparison.** On the primary schedule, all three frozen profitability forecasts again showed small nominal gains. The two index short-probability gains were close to their discovery values. Refitting the same recipe on earlier data at the new hours erased those three principal gains. The USTech downside forecast beat equal halves, but a simpler allocation based on the time slot scored better. [Four-claim chart](FOUR_WATCHES.png) · [Decision registry](REGISTRY.csv)

## Results on the new session hours

Positive gains mean lower forecast error. The index probabilities use the binary Brier score, EURUSD uses three-class log loss, and the downside range uses volatility-normalized 90% pinball loss. The intervals below cover all 72 prespecified contrasts simultaneously. The principal comparator is the pooled magnitude model for profitability and the frozen equal-half band for downside.

```text
Market   5m question                     Graded   Discovery gain   Frozen gain   Simultaneous 95% interval    Refit gain
USA500   Profitable short                 3,205       +0.000880     +0.000887       -0.000073 to +0.001847     -0.000339
USTech   Profitable short                 3,859       +0.001040     +0.001077       -0.000028 to +0.002181     -0.000003
EURUSD   Short / neither / long profit    3,983       +0.001892     +0.001392       -0.000207 to +0.002991     -0.001380
USTech   Downside range                   3,856       +0.001137     +0.003164       +0.001214 to +0.005113     +0.002642
```

The primary schedule yielded 11,052 forecastable opportunities across the three markets where a watch existed. The two USTech rows use the same stream of decisions. The original probability improvements lie inside the new intervals. All three probability comparisons had positive pointwise lower bounds against the pooled control, positive estimates against every registered control and at least three favorable years for each control. None had positive simultaneous lower bounds across its full control set. The pooled comparisons also remained positive with 2020 excluded. [Matched comparisons, annual results and uncertainty](CONTRASTS.csv) · [Observation counts](COVERAGE.csv)

**Index short profitability.** At the new USA500 hours, 37.47% of priceable hypothetical shorts paid after modeled costs. The split model predicted 31.95% on average, compared with 31.76% for pooled magnitude. On USTech, 42.96% paid. The split model predicted 39.05% and pooled magnitude predicted 38.02%. The split had lower grouped calibration error than pooled magnitude on both indices. Grouping leaves a remainder, especially on USA500. The earlier slot-frequency benchmark had higher Brier error than the split on both indices. [Absolute scores](ABSOLUTE_SCORES.csv) · [Reliability and resolution](CALIBRATION.csv) · [Observed frequencies in the rehearsal-defined bins](CALIBRATION_BINS.csv)

**EURUSD profitability.** The split model's log loss was 1.06970, compared with 1.07109 for pooled magnitude. A model that used only the earlier observed rates of short, neither and long profitability in each time slot scored **1.05666**. Lower is better. That simple benchmark weakens the case for using the EURUSD split. [Absolute scores](ABSOLUTE_SCORES.csv)

**USTech downside.** The frozen split improved downside loss by 0.003164 against equal halves on the retained width budget. Against the time-slot allocation it lost 0.000741, and under the second width budget it lost 0.001419 to that budget's slot allocation. The retained equal, split and slot allocations saw 615, 593 and 565 downside breaches respectively on the same 3,856 complete paths. The slot-only advantage is a point estimate with an interval spanning zero. This comparison supports keeping the symmetric reference and gives no basis for preferring the learned allocation to the simpler control. [Tail scores and breach counts](BANDS.csv) · [Simultaneous intervals](CONTRASTS.csv)

## What changed on refitting

The frozen and refitted models saw the same timestamps, hypothetical payoffs and symmetric half-width at every decision. The refits used only earlier outcomes at the appropriate shifted hours. On the primary schedule, the refitted principal gain turned negative for all three profitability questions. A post-score comparison of the frozen gain minus the refitted gain on identical outcomes was positive beyond its diagnostic interval for EURUSD and USA500. The interval for USTech included zero. These results describe sensitivity to fitting history. [Paired version diagnostic](VERSION_READBACK.csv) · [Earlier fitting sample sizes](FIT_COUNTS.csv)

The secondary schedule moved each discovery decision forward by 20 minutes. None of the four claims passed every control with either model there. Individual comparisons did improve, including frozen EURUSD log loss and frozen USTech short Brier against pooled magnitude. The other registered controls did not support those claims. Across the two schedules and two model versions there were three nominal results, all on the primary frozen schedule, and 13 that fell short of the nominal rule. [All 16 dispositions](REGISTRY.csv)

## Forecast probabilities and actual trades

Both short probabilities were scored on all priceable hypothetical shorts, including rows where the policy chose cash. The frozen policy placed 68 USA500 shorts and 285 USTech shorts at the primary hours. All had known exits. Their normal-cost returns averaged **+0.766 bps per USA500 short** and **−4.284 bps per USTech short**. Neither index took a short at these hours in the 2017 rehearsal. USA500's positive sample does not establish trading profitability. EURUSD had four such shorts at −6.439 bps each on average. FX uses actual bid/ask marks and fees. Index cash flows use historical CFD quotes and modeled micro-futures costs. [Actual orders and payoffs by side and year](ECONOMICS.csv) · [Hypothetical sides on every priceable clock](SHADOW_SIDES.csv)

**The symmetric band also needs a clock-specific coverage reading.** Its nominal 80% width contained the complete 15-minute closing path on 74.3% of EURUSD, 76.1% of USA500 and 70.9% of USTech primary-schedule opportunities with complete paths. The new hours had different volatility. For example, the median predecision volatility scale at 10:30 New York time on USTech was 21.62 bps, compared with 11.08 bps at the corresponding 13:30 discovery slot. [Coverage and widths](BANDS.csv) · [Session covariates by slot](CLOCK_COVARIATES.csv)

## How independent the new observations are

The primary schedule used 13:00, 14:00, 15:00 and 16:00 London time on EURUSD and 09:45, 10:30, 11:15 and 12:00 New York time on the indices. Each primary outcome window was disjoint from the original 15-minute outcomes, the earlier 45-minute paths and the other new schedule. Every secondary outcome window overlapped the older study's longer path envelope. Both schedules share the same market dates and broad regimes as the discovery study. This is a test across intraday hours. Independent future-period confirmation remains open. [EURUSD calendar audit](CALENDAR_EURUSD.csv) · [USA500 calendar audit](CALENDAR_USA500.csv) · [USTech calendar audit](CALENDAR_USTech.csv) · [Matched-day readback](MATCHED_DAY_READBACK.csv)

All research stayed within 1 January 2013 through 20 December 2021, 3,276 calendar days. The fixed forward period was 1 January 2018 through 20 December 2021, 1,450 days. Across both schedules there were 23,888 eligible future observations. Inference used the same 52 consecutive four-week blocks for every market, outcome and model. The original models, threshold, symmetric surface and 2022 onward reserve were preserved. GBPUSD had no corresponding 5m discovery watch and contributed no new claim here. [Registered protocol](PROTOCOL.md) · [Forecast seal](FORECAST_SEAL.json)

The original feature and forecast code reproduced all 59 stored forecast arrays per market on 10,860 discovery decisions. A separate implementation reconstructed all 23,888 new eligible path and cash records, 265,810 policy decisions, all 72 simultaneous intervals and all 16 dispositions. Fable and Opus reviewed the design, and Opus reviewed the results. [Verification](VERIFICATION.json) · [Review decisions](REVIEWS.md)
