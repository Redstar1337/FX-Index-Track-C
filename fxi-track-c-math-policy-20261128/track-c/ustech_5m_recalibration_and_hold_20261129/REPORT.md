# USTech five-minute recalibration and holding time

**Neither change earned advancement.** Earlier-only calibration improved the average probability forecast, with the scoring gain concentrated in 2020. Taking the same HMA side for an extra hour added 0.04 basis points per priced signal. In the one-position simulation, fewer round trips reduced costs, and the 90-minute book still lost money. Both findings come from previously studied development dates.

The evaluation covered 2 January 2019 through 20 December 2021, a span of 1,084 calendar days and 731 scheduled cash sessions. The forecast comparison used 49,124 issued calls on 696 dates. The holding comparison retained the 59 scheduled five-minute decisions per session at which both exits would fit before the close. The 2018 records provided the first earlier reference for calibration and for the ordinary trading rule. This study used data through 20 December 2021. The 2024-onward reserve remains sealed. [Frozen protocol](PROTOCOL.md) · [Issued-clock verification](ROSTER_CHECK.json)

## Probability of a move

The event was a 25-basis-point move in either direction from the starting midpoint within 30 minutes. Each of the four models received the same one-parameter correction fitted to resolved labels from earlier years. On the 48,489 resolved calls, the equal-session average additive forecast increased from **36.18% to 41.38%**, against an observed **41.61%**. Its Brier loss fell from 0.157035 to 0.154265, and log loss fell from 0.479052 to 0.471528. The remaining 635 calls allowed both binary outcomes.

When each ambiguous outcome was assigned the value least favorable to the correction, the additive Brier gain was **+0.001855**, with a simultaneous 95% interval of **−0.000963 to +0.004673**. Its annual adverse gains were −0.001601 in 2019, +0.007415 in 2020 and −0.000101 in 2021. None of the four corrected models cleared zero at the lower limit. Corrected Taylor also missed all three comparisons with the equally corrected alternatives. Keep the frozen additive forecast as the reference. [Annual, pooled and model-specific results](calibration/REPORT.md)

## Return from holding the same side

Of 15,425 frozen Taylor alerts, 15,422 had the entry and both exit marks. The equal-session mean difference from holding 90 minutes instead of 30 was **+0.039 bp per matched trade**, with a simultaneous 95% interval of **−1.290 to +1.369**. A single missing opening quote at 16:36 UTC on 14 December 2021 left three comparisons unresolved. It was the entry for one signal, the 30-minute exit for another and the 90-minute exit for a third. All accepted orders in the one-position books were priced, covering all 731 scheduled dates. The same-entry sample permits overlapping signals. Each book holds at most one position at a time.

```text
One-position book       Trades   Win rate   Avg win/loss   Normal bp/session   Stress bp/session
Taylor, 30 minutes       2,669     47.77%          1.003              -4.307              -5.199
Taylor, 90 minutes       1,421     48.63%          1.020              -1.479              -1.957
Time/vol, 30 minutes     2,651     47.38%          1.021              -4.194              -5.080
Time/vol, 90 minutes     1,409     48.62%          1.019              -1.530              -2.004
Cash                        0          -              -               0.000               0.000
```

The 90-minute Taylor book improved on the 30-minute book by **2.828 bp per scheduled session** (simultaneous 95% interval −4.731 to +10.388). Signed gross movement actually fell from 2.136 to 1.944 bp per session. Spread and commission fell from 6.443 to 3.423 bp per session as the longer holding period reduced trade count. Against cash the 90-minute difference was −1.479 bp per session (−9.381 to +6.423). Its advantage over the 90-minute ordinary rule was +0.051 bp per session (−1.240 to +1.342). The ordinary rule selected 14,863 of the 15,425 Taylor alerts (96.36%). Earlier activity matched exactly within each side and half-hour stratum. In the first half-hour, the volatility feature was unavailable on all 4,156 eligible clocks, and both gates selected all of them.

Normal returns use the paired USTech CFD minute opens, buying at Ask and selling at Bid, with a modeled 0.305 index points of commission per side. Stress adds 0.125 points per side. The parent midpoint cost model also left both Taylor books below cash, at −2.714 and −0.656 bp per session. These simulations price historical quotes and do not observe broker fills or size. [Economic results and interval details](economics/ECONOMICS.json) · [Quote and legacy checks](economics/SOURCE_READBACK.json)

## Verification

The independent audit reproduced 12 calibration intercepts, 196,496 issued arm-level probabilities and seven simultaneous calibration intervals. It reconstructed 60 time-and-side cutoffs, 129,387 opening-quote slots from 1,462 dated Bid and Ask files, 8,150 accepted book orders and all four holding-time intervals under normal and stressed costs. All 43,129 common clocks reconciled to the archived 30-minute midpoint marks. The independent holding-time replay matched the earlier study's 2,669 paid 30-minute Taylor orders on the common schedule. [Independent audit and reproduction instructions](audit/AUDIT.md)

The calibration fit admitted only matured labels from earlier years. The archive stores 2018–21 labels in a single physical Parquet row group. The annual filters enforce which observations contribute to each fit. Both sets of results are development evidence, with their original date exposure preserved.
