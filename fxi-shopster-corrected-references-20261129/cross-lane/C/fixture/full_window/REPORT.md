# Experiment 20 MACD readback through 20 December 2021

The original repeat-visit study used the DEMA main line at both visits. The independent reconstruction reproduced both visit clocks, their price and main-line changes, and the saved flag on **all 29,295 episode rows**. On the **1,107 primary forward** cases, substituting gap for main changes **199 flags**, with 109 added and 90 removed. The flag count rises from 130 to 149. [Original experiment](../../../../../fxi-track-c-math-policy-20261128/track-c/market_math_deep_20261129/20_repeat_visit/REPORT.md) · [Full row readback](VISITS.parquet)

The primary cohort uses the real-level 5m interior rows from 2018–21 and the published GBPUSD Bid-only view. Each visit uses four completed Bid closes and three intervening changes. Progress and oscillator change are signed toward the level and divided by the same lagged ADR14. The stronger-second condition is `m2 > 0 and m2 > m1`. The full flag also requires `p2 < p1`. The sensitivity computes DEMA9 of main on that same first-value-seeded and gap-reset series, then differences `main minus signal` over the original visit windows. [Calculation and support definitions](../REPORT.md) · [Primary and sensitivity counts](SUMMARY.csv)

| Primary forward view | Pairs | Main flags | Gap flags | Added / removed | Stronger-second changes | Opposite main/gap level signs, V1 / V2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EURUSD | 497 | 64 | 64 | 45 / 45 | 194 | 179 / 247 |
| GBPUSD Bid-only | 469 | 50 | 63 | 47 / 34 | 193 | 185 / 233 |
| USA500 | 31 | 6 | 4 | 2 / 4 | 10 | 16 / 9 |
| USTech | 110 | 10 | 18 | 15 / 7 | 53 | 49 / 58 |
| Total | 1,107 | 130 | 149 | 109 / 90 | 450 | 429 / 547 |

Changing the oscillator also reverses the sign of the three-bar change on **353 V1** and **285 V2** primary rows. The donor-swap flag changes on **203 of 1,098** matched rows. The shifted-level flag changes on **21 of 140** matched rows. Across both frames, the full archive has **9,741 real-level rows** and 19,554 shifted variants. The gap changes **11,323** stronger-second predicates and **5,077** flags across all 29,295 rows. Sign comparisons count strictly opposite signs. [Counts by market, clock, mode, shift and period](SUMMARY.csv)

## Published decisions and marks

The frozen head calls and archived paid marks reproduce all 4,286 local scored rows and the 124 USA500 transfer rows. The table shows the published HGB flag-head orders and the raw-flag shadow on focal rows with that archived head issued. The last column sums the known normal-bp marks on the changed raw-rule actions, with removals subtracted. Unpriced changes retain their count. [Economic readback](ECONOMIC_READBACK.csv)

| Primary forward view | Frozen HGB flag-head orders | Raw main / gap orders | Raw added / removed | Unpriced changes | Known gap-minus-main bp sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| EURUSD local | 47 | 59 / 60 | 43 / 42 | 4 | −76.11 |
| GBPUSD Bid-only local | 60 | 49 / 62 | 46 / 33 | 3 | +16.92 |
| USA500 transfer | 0 | 5 / 4 | 2 / 3 | 0 | −34.20 |
| USTech local | 1 | 10 / 17 | 14 / 7 | 0 | −260.14 |

The shadow uses the original published outcomes and support. It measures the effect of changing the raw predicate on those paths. The published learned-head results use the original main-line predictors. The canonical GBPUSD 5m interior view has four forward cases and no locally supported fit. USA500 has a separately published transfer cell and an unsupported local fit. [Forward support and actions](ECONOMIC_READBACK.csv)

## Source boundary

The extension added 6,295 native reconstructions and retained the first fixture's 23,000 reconstructions exactly. The largest absolute ADR-scaled operand difference in the extension was `4.50e-13`. Wholly pre-2022 paired groups supplied EURUSD, GBPUSD and USTech. USA500's final group straddles 2022. Its as-run 50-day dated tail reproduced **2,321** overlap minutes exactly and supplied **44,281** paired tail minutes. The receipt records the original and dated-source hashes, selected groups, and excluded boundary groups. [Earlier fixture](../DELIVERY.json) · [Full-window receipt](RESULT.json)

The previously verified donated 48-field triples at both exact visit clocks carry forward. That fixture also contains the independent raw comparison of the donated normalized main, signal and gap, the real sign-opposition witness and the synthetic first-value/gap-reset case. [Donated readback and synthetic fixture](../REPORT.md) · [Native witnesses](WITNESSES.csv)

Run `python -B extend_fixture.py verify` in this directory to recheck the full-window artifact and source hashes. [Delivery](DELIVERY.json)
