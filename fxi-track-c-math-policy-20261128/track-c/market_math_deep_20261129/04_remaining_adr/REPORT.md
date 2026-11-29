# Experiment 04 · Remaining favorable excursion

**Carry the USTech 5m ADR10 result forward as a narrow clean-excursion replication lead.** Adding session range divided by lagged ADR10 lowered the mean Brier loss across the 0.20, 0.25 and 0.30 ADR14 clean-close probes by **0.0000288** versus the matched ordinary model. The simultaneous 95% interval was **0.00000745 to 0.00005016**. The adverse-label interval was **0.00000042 to 0.00004058**, with gains in all four reused development years. This was the sole range, slot or feature-state arm that met the registered criterion on either primary endpoint. ADR14 and ADR20 remain unconfirmed on the deeper endpoints. [Primary comparisons](PRIMARY_INTERVALS.csv)

The ordinary USTech 5m classifier also beat the shrunk frequency baseline for quarter-ADR crossing by 0.000842 Brier, interval 0.000347 to 0.001337. Its adverse-label interval was 0.000180 to 0.001176. For USTech 15m, adding ADR14 gained 0.0000718 on resolved quarter-ADR crossings, interval −0.000201 to +0.000345. The strong comparator, explicit path semantics and joint ambiguity criteria narrow the earlier conditional range-scaling result. ADR14’s direct clean-distribution contrast against ADR10 on USTech 5m had a resolved interval of −0.0000452 to +0.0000054. [All paired contrasts](CONTRASTS.csv) · [Wave-one report](../../market_math_wave1_20261129/REPORT.md)

## Support and the path being forecast

Each row is a native completed bar and a named side, with a T+1 crossing instruction conditional on clear protection through the latency minute. Movement starts at the historical Ask or Bid fill in EURUSD and at the contemporaneous modeled CFD quote in USTech. Protection uses the preceding native bar’s adverse edge. The path ends at structural failure or its assigned deadline, with caps near session close. Forecasts cover all observable scaled decision bars, and the main matched comparison requires the complete scheduled range prefix and all three lagged rulers. A cancellation is a recorded zero for the opportunity and an unknown fill remains an uncertainty set. [Protocol](PROTOCOL.md) · [Availability by year](SUPPORT.csv)

| Market | Clock | Scheduled sided rows | Issued | Matched rows / days | Matched confirmed fills |
| --- | ---: | ---: | ---: | ---: | ---: |
| EURUSD | 5m | 587,202 | 533,578 | 217,096 / 767 | 171,139 |
| EURUSD | 15m | 194,370 | 173,662 | 71,610 / 655 | 62,255 |
| USTech | 5m | 150,150 | 142,676 | 138,168 / 907 | 104,689 |
| USTech | 15m | 48,750 | 46,286 | 44,858 / 907 | 38,138 |

Clean closes require at least 50% directional efficiency from the first liquidation opening through successive closes and at most 0.125 ADR14 adverse travel from the paid entry. Each threshold grades the highest qualifying completed minute close. The fixed adverse budget matches half of the middle probe and produces nested ordinal targets. This permits a later efficient close to qualify and differs from a first-close-only label with a probe-specific adverse cap. Crossing uses the admissible extrema and the final opening. Plain close requires survival through that completed minute. [Raw path examples](RAW_TRACES.csv) · [Threshold scores](SCORECARD.csv)

| Market | Clock | Definite crossing at .25 | Definite close at .25 | Definite clean at .20 / .25 / .30 |
| --- | ---: | ---: | ---: | ---: |
| EURUSD | 5m | 1.41% | 1.23% | 0.83% / 0.52% / 0.33% |
| EURUSD | 15m | 2.20% | 1.91% | 1.20% / 0.76% / 0.47% |
| USTech | 5m | 9.91% | 9.12% | 5.66% / 3.94% / 2.84% |
| USTech | 15m | 13.21% | 12.14% | 6.93% / 4.82% / 3.47% |

These are equal-session lower event rates across all matched rows, including cancellations. On EURUSD 5m, 2,253 of 217,096 matched rows have a definite clean quarter ADR and 2,534 are ambiguous. The corresponding row-weighted event interval is 1.04% to 2.21%. Equal session weighting gives 0.52% to 29.63% because sparse eligible sessions with unknown outcomes receive the same weight as densely observed sessions. The protocol keeps those sessions in the paired worst-label calculation. On USTech 5m the equal-session clean bounds are 3.94% to 4.36%. [Resolved and ambiguous denominators](SCORECARD.csv) · [All-label intervals](PRIMARY_INTERVALS.csv)

## Calibration, adverse travel and transfer

The retained USTech ADR10 model averaged 3.47% probability for a clean quarter ADR on matched clocks. Its forecasts on quiet and active clocks averaged 2.06% and 4.14%, versus definite rates of 2.58% and 4.56%. Quiet means trailing realized volatility at or below the earlier training median. In the first, middle and last session thirds, definite rates were 5.91%, 2.92% and 3.06%. The earlier calibration selected temperature 1.0 for both ADR10 and ordinary in this head. Underforecasting remains visible on the later sample. [Calibration bins](CALIBRATION.csv) · [2017 calibration choices](GATE_USTech_5.csv) · [Regime results](SCORECARD.csv)

| Market | Clock | Adverse ≥.125 ADR14 on fills | Excess close travel ≥.10 ADR14 on fills | Median observed failure / clean .25 witness |
| --- | ---: | ---: | ---: | ---: |
| EURUSD | 5m | 1.41%–31.20% | 31.02%–55.49% | 6m / 20m |
| EURUSD | 15m | 3.22%–31.99% | 44.40%–66.41% | 9m / 20m |
| USTech | 5m | 11.22%–18.67% | 55.40%–58.06% | 6m / 13m |
| USTech | 15m | 20.44%–27.98% | 68.73%–70.55% | 9m / 14m |

Time medians condition on their respective witnessed events. The nominal full window after fill was 59 minutes and the horizon shortened with remaining session time. Both path heads have their own earlier-only models and score tables. At the fixed deadline open, signed terminal-distance median errors were around 0.062–0.068 ADR14 for EURUSD and 0.171 ADR14 for USTech. Changes from adding the state inputs were small on each native cell. That separate target uses the exact deadline opening even when the structural path would have ended earlier. [Timing distributions](TIMING.csv) · [Adverse and chop calibration](SCORECARD.csv) · [Terminal loss](TERMINAL.csv)

The untouched model from the other market increased resolved clean-distribution loss on both 5m clocks. The ordinary donor penalty was 0.000902 in EURUSD and 0.001208 in USTech. On USTech, the donor ordinary penalty remained under all admitted labels. The transfer crosses different price series and market schedules within the inherited vendor setup. The modeled USTech quotes and overlapping native clock histories limit broader claims. [Transfer contrasts](CONTRASTS.csv)

The state arm joined the actual project MACD, MACD change, RADS level/gap and EMA174 distance, with native MACD gap and RADS slope. Exact market-minute-and-side matches covered the full matched cohort. EMA174 distance had zero finite support on USTech 15m and was left missing. The most concentrated limitation remains the EURUSD complete-range-prefix coverage. The inputs and model menu are recorded, together with conservative opening and quote-path ambiguity. These are historical forecast results on reused development dates. [Feature support](SUPPORT.csv) · [Issued forecast lock](FORECAST_LOCK.json)

## Reproduction and verification

Earlier label releases used the inherited purged 2013–16 training and 2017 rehearsal windows. The forward calls were sealed before generating 2018–21 outcomes through 20 December 2021. Both source readers’ decode receipts stayed before 2022. Independent logic reconstructed 132 raw sided paths, seven constructed boundary cases and all 72 simultaneous primary intervals. It rechecked lagged range denominators from source, complete range prefixes, exact indicator clock membership, and the paired worst-label assignments. [Registration](REGISTRATION.json) · [Verification](VERIFICATION.json)

In a new sibling experiment directory with the same relative source dependencies, run `python -B remaining_adr.py register`, run `remaining_adr.py paths MARKET prior` for each market, and fit each market-frame with `fit_remaining.py fit MARKET FRAME`. Run `fit_remaining.py lock` before `remaining_adr.py paths MARKET forward` for each market. Then run `score_remaining.py` and `verify_remaining.py`. The scripts use one compute thread and create outputs once. To check the delivered bytes, load and verify the delivery and subordinate JSON receipts with `remaining_adr.verify`. [Implementation](remaining_adr.py) · [Fitting](fit_remaining.py) · [Scoring](score_remaining.py) · [Independent readback](verify_remaining.py) · [Delivery receipt](DELIVERY.json)
