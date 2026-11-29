# Independent audit of the USTech recalibration and holding-time study

Both registered gates failed on the reused 2019–2021 development dates. The calibration test corrected forecasts of an either-direction 25 bp touch within 30 minutes. The holding test used the frozen HMA20 direction and original Taylor participation, with scheduled time exits from one common entry.

## Calibration

An independent numerical solve reproduced all 12 chronological intercepts within 1.36e−14 and all 196,496 corrected probabilities within 3.56e−15. It used only matured earlier-year resolved outcomes and equal total weight per represented date. The audit rebuilt 29,232 daily paired scores, 32 forecast-level rows, 320 fixed-decile reliability rows and all seven adverse simultaneous intervals. The 12,528 archived original-control day gains and the original annual Brier and log-loss levels also reconciled. [Calibration receipt](CALIBRATION_READBACK.json)

None of the four corrected arms cleared its positive simultaneous lower limit. The additive arm's adverse gain was +0.001855, with a 95% interval of [−0.000963, +0.004673]. Corrected Taylor underperformed corrected additive, sparse and random nomination in all three comparisons. Its adverse gains were −0.000339, −0.000111 and −0.000258, each with an upper limit below zero. The common calculation covered 49,124 forecasts on 696 represented dates, including 635 ambiguous labels.

The predecessor label Parquet has one row group containing 2018–2021. Year and maturity filters govern fit inputs. The immutable archive is a previously exposed input. The new holding-price reader accesses individually dated files after the economic call lock.

## Holding time

The audit independently generated all 43,129 common-clock calls on 731 dates and all 60 earlier-only activity thresholds. On the 4,156 eligible clocks in the first half hour, the archived volatility was unavailable and earlier Taylor participation filled those comparator strata. The Taylor and ordinary flags overlapped at 14,863 clocks.

The original daily cache supplied 1,462 hash-matched BID/ASK files and 129,387 requested opening slots. The audit reproduced 31,870 horizon marks, 8,150 accepted orders, 3,655 policy-session rows and 1,462 matched-hold session rows. It also checked the earlier 30-minute midpoint price arithmetic on 43,129 clocks and the 2,669 same-clock Taylor30 orders against the parent ledger. [Holding receipt](HOLD_READBACK.json)

| Registered observed-side contrast | Normal mean | Simultaneous 95% interval | Stress mean |
| --- | ---: | ---: | ---: |
| Taylor90 minus Taylor30, identical entry, bp per matched trade | +0.0394 | [−1.2901, +1.3689] | +0.0393 |
| Taylor90 minus Taylor30 book, bp per session | +2.8285 | [−4.7306, +10.3876] | +3.2420 |
| Taylor90 book minus cash, bp per session | −1.4790 | [−9.3814, +6.4234] | −1.9570 |
| Taylor90 book minus ordinary90, bp per session | +0.0510 | [−1.2405, +1.3424] | +0.0473 |

The three book comparisons identified all 731 sessions. Three of 15,425 identical-entry Taylor pairs lacked a required opening quote on 14 December 2021. The audit preserved the missing payoffs and reused no quote bodies dated 2022 or later.

## Reproduction

Run these commands from this audit directory. The final two scripts recheck the registered seals before reading their inputs and accept identical receipts on rerun.

```powershell
python -B audit_base.py
python -B verify_calibration.py
python -B verify_holding.py
```
