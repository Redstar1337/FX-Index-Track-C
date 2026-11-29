# Discrete Taylor nomination found stable interactions and missed the forecast gate

On pre-2022 USTech 5-minute data, the three pairs and two triples chosen by the residual contrast gave a **0.000024 binary Brier gain over the additive model**, with a simultaneous 95% interval from −0.000205 to +0.000254. The gain was −0.000035 against ordinary sparse nomination and −0.000037 against a seeded random nomination. All three resolved intervals spanned zero. Assigning the 900 ambiguous outcomes against the Taylor model also failed the registered comparison. Track C would park the claim of superior nomination on this endpoint. [Design](PROTOCOL.md) · [All paired scores, bounds and years](PAIRED_INTERVALS.csv)

## What the rule selected

The supplied disagreement example gave a signed pair contrast of −0.20 and a nomination score of 0.20. A pure third-order fixture recovered its injected coefficient, and opposite signed effects in two folds cancelled before taking the absolute value. The contrasts give equal weight to each binary configuration. In observational market data the score measures unexplained conditional structure and can include effects of correlated states.

We built 39,514 out-of-fold residuals on 604 sessions in 2014–16. Each residual used an additive forecast trained entirely on earlier years. All 15 pairs and 18 of 20 triples had at least 100 resolved observations in every configuration in every fold. The excluded triples were MACD slope / HMA slope / RADS level (minimum 36) and MACD slope / HMA slope / VWMA deviation (minimum 88). Every selected group retained the same contrast sign in all three folds. [Cell counts, session counts and residuals](OOF_CELLS.csv) · [All candidates](CANDIDATES.csv)

| Taylor nominee | Mean signed training contrast, percentage points | Smallest cell in any fold |
| --- | ---: | ---: |
| HMA slope × VWMA deviation | −1.18 | 1,001 |
| MACD slope × RADS level | −1.17 | 2,038 |
| MACD slope × VWMA deviation | −0.99 | 1,758 |
| MACD slope × RADS level × VWMA deviation | −0.74 | 106 |
| Cash-range consumption × RADS level × return autocorrelation | +0.59 | 422 |

The sparse selector chose HMA × VWMA and MACD × RADS as well. The seeded selector shared two other nominees with Taylor. All three interaction arms used the same admissible groups, arity counts, feature encoding and final ridge logistic regression. Sparse nomination used a joint L1 logistic fit to the same dates with the earlier additive logits supplied as offsets. The common cell inventory plus Taylor calculations took 0.246 s in this run, the additional three sparse selector fits took 0.097 s, and the rankings and random draw took 0.002 s. These timings exclude downstream fits and raw-data preparation. [Exact nominations, timings and seed](NOMINATIONS.json) · [Fold contrasts and forward comparison](NOMINATION_RESULTS.png)

## Later-date forecasts

The target was a 0.25% touch in either direction within 30 minutes from the paired opening midpoint at T+1 through the opening at T+31. The earlier fitting period ran from 2 January 2013 through 30 December 2016 (1,459 calendar days). Only 2017 forecasts set the economic alert boundaries. The model and all four arms' 2018–21 forecasts were locked before constructing the later labels. Evaluation covered 2 January 2018 through 20 December 2021, 1,449 calendar days. These dates had been used for earlier Track C development.

There were 69,225 scheduled clocks on 975 sessions. The six states and completed decision bar supported 64,878 forecasts on 924 sessions. Of these, 63,978 had resolved labels and 900 had ambiguous touch outcomes. The graded windows contained 27,583 events. A year with thinner source support contributes fewer available clocks; every represented session has equal weight in the loss comparisons. The paired intervals use 52 four-week blocks and the three simultaneous Taylor contrasts. [Source support by year](FEATURE_SUPPORT.csv) · [Forecast seal](FORECAST_LOCK.json)

| Comparator | Taylor Brier gain, resolved | Simultaneous 95% interval | Gain with ambiguity adverse to Taylor | Adverse 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Additive | +0.000024 | −0.000205 to +0.000254 | −0.000244 | −0.000480 to −0.000008 |
| Sparse nomination | −0.000035 | −0.000126 to +0.000055 | −0.000128 | −0.000210 to −0.000046 |
| Seeded random nomination | −0.000037 | −0.000188 to +0.000115 | −0.000222 | −0.000373 to −0.000070 |

The Taylor model's resolved Brier loss was 0.154292 and its log loss was 0.472452. The additive, sparse and random log losses were 0.472392, 0.472366 and 0.472293 respectively. Among resolved forecasts Taylor averaged 37.77% against 43.11% observed; the other three arms showed similar underprediction. The adverse intervals describe assignments chosen against Taylor. The actual outcomes on ambiguous windows remain unknown, and the favorable and resolved alternatives are available in the full table. [All four probability scores](PROBABILITY_LEVELS.csv) · [Fixed-decile calibration](RELIABILITY.csv)

## Separate economic check

For this diagnostic Track C fixed HMA20 slope sign as the side and a 30-minute expiry. A model could change which clocks triggered. Each arm used its own cutoff fixed at the weighted 90th percentile of its 2017 forecasts. Actual alert frequency was free to change in later years. Trades used USTech CFD reference midpoints, modeled 0.375-point aggression and 0.305-point commission per side. Stress added 0.125 points per side. Only one position could be active at a time and all 975 scheduled dates entered the cash figures. In this evaluation every accepted order was priced.

```text
Arm                  Priced trades   Win rate   Net bp/trade   Net bp/session   Stressed bp/session
Additive                     4,216      47.6%          −1.07            −4.63                 −5.84
Sparse nomination            4,254      47.8%          −0.82            −3.58                 −4.79
Taylor nomination            4,275      48.1%          −0.87            −3.79                 −5.01
Random nomination            4,252      47.9%          −0.78            −3.42                 −4.64
```

Taylor's mean difference versus cash was −3.79 bp per scheduled session, simultaneous 95% interval −8.87 to +1.29. Its difference versus additive was +0.84 bp, interval −0.81 to +2.49. The directional overlay therefore supplied no economic case for the selector. Generalization to a different side rule, another endpoint or a multi-horizon coherent surface remains unmeasured. [Cash levels](CASH_LEVELS.csv) · [Paired cash intervals](CASH_INTERVALS.csv)

## Verification

The shared #110 fixture reproduced main, signal and gap for all 120 bars and rejected the deliberate swap on 119. The reconstructed main-slope state matched the archived native slope on all supported study comparisons. An independent readback used original integer Bid/Ask candle fields to reproduce all 69,935 earlier and 69,225 later scheduled touch labels, checked six features on 18 truncated raw prefixes, verified all 105 group/fold contrasts and checked the sparse fits' optimality conditions. It reproduced all four arms' 64,878 eligible forecasts, all 16,997 executed model orders across arms, and every registered probability and cash interval. A separate check verified all 200 calibration bins and 276,900 scheduled alert decisions. No 2022-onward price data were opened. Run `python -B run_study.py verify` for a read-only package check. The `replay` entry point requires a fresh sibling directory containing the study sources and protocol. [Verification receipt](VERIFICATION.json) · [Calibration readback](CALIBRATION_READBACK.json) · [Final manifest](DELIVERY.json)
