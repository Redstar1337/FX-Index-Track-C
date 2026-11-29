# Experiment 13 · Prime ages and first-passage timing

**Park the exact prime-age mapping on the current evidence.** On the fixed 09:35 origin, true primes ranked first out of 50 sequences for USA500 and USTech. Both gains had simultaneous intervals spanning zero and fell to approximately zero when every five-minute interval received equal weight. The independently observed opening-range break produced no top rank. Ordinary price, barrier distance and recent volatility supplied the stable forecast gains. [Forecast comparisons](PAIRED_LOG_LOSS.csv) · [Placebo ranks](RANKS.csv)

## What the two clocks showed

Age began at zero either at the first complete 09:35 New York study close or at the first confirmed 5m close outside the completed 09:30–10:00 range. Every later 5m decision within the cap could receive a forecast. The outcome was the first sampled midpoint close to reach either symmetric boundary over the next five minutes. Each cell uses the same calls for the full ordinary model and the two-input prime addition. Positive gain means lower episode-weighted log loss. Intervals are simultaneous 95% shared-calendar-block estimates.

| Origin | Market | Graded days | Prime log-loss gain | 95% interval | Rank of 50 |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed 09:35 | EURUSD | 1,008 | −0.000167 | −0.000408 to +0.000073 | 50 |
| Fixed 09:35 | GBPUSD | 981 | −0.000100 | −0.000678 to +0.000479 | 48 |
| Fixed 09:35 | USA500 | 971 | +0.001767 | −0.001081 to +0.004616 | 1 |
| Fixed 09:35 | USTech | 971 | +0.002136 | −0.000103 to +0.004375 | 1 |
| Opening-range break | EURUSD | 978 | +0.000383 | −0.000131 to +0.000896 | 9 |
| Opening-range break | GBPUSD | 954 | +0.000272 | −0.000310 to +0.000853 | 29 |
| Opening-range break | USA500 | 901 | +0.000814 | −0.000922 to +0.002549 | 16 |
| Opening-range break | USTech | 885 | +0.000798 | −0.001218 to +0.002815 | 12 |

The fixed-clock USA500 ordinary log loss was 0.227178 and fell to 0.225411 with primes. The USTech scores were 0.290418 and 0.288282. Both episode-weighted gains had four positive years. USTech's annual gains were +0.001457, +0.000248, +0.006135 and +0.000680 in 2018–21 respectively. Interval-weighted gains were −0.000003 for USA500 and +0.000021 for USTech. The 2017 rehearsal put the exact sequence at ranks 41 and 42 respectively, with negative points in both. The repeated paths and dependence on episode weighting limit the two first-place ranks. The earlier screen's rank counts used a coarser grid and a different 19-placebo family. [Annual and interval-weighted scores](SCORES.csv) · [Earlier screen](../../market_math_wave1_20261129/SURROGATES_forward.csv)

## Placebos, Fibonacci ages and ordinary controls

The 49 placebos preserve counts and endpoints in age bands 0–29 and 30–63, the entire gap multiset, parity, counts divisible by three and the exact Fibonacci overlaps at ages 2, 3, 5 and 13. The largest difference in earlier exposure-weighted incidence within a matched band was 1.45 percentage points. Thirty-two ages differed in at least one possible placebo feature and eleven could differ in the indicator itself. Rank is descriptive over these matched alternatives. The initial three-band design admitted eleven alternatives. An arithmetic check before any market panel led to the two-band specification, which admitted 59 before the earlier-density selection. [Sequences and matching](SEQUENCES.json) · [Original protocol](PROTOCOL_INITIAL.md) · [Final protocol](PROTOCOL.md)

Controlling for the Fibonacci addition left both index ranks at first on the fixed clock and all eight primary intervals spanning zero. On fixed-clock USTech, the prime set with overlapping ages removed gained +0.000709, interval [+0.000011, +0.001407]. The one-slot earlier origin mapping also gained +0.001187, interval [+0.000040, +0.002334], with a negative interval-weighted point. Both lower bounds remained narrowly positive under the adverse missing-label assignment. The positive shifted-clock result weakens the case for exact alignment. Neither sensitivity cleared zero at the range-break origin. The overlap ages themselves had 27,456 graded intervals and 575 hits across views. [Missing-label bounds and overlap results](PAIRED_LOG_LOSS.csv) · [Age and indicator support](AGE_SUPPORT.csv)

The price and path model improved over the cubic age spline with modulo and session-clock controls by 0.04468 to 0.10742 log-loss units, with positive simultaneous lower limits in all eight cells. The common archived 5m MACD, MACD change, RADS and EMA174 features then supplied mixed incremental changes. The ordinary and mathematical fits used the same decision rows. Each sequence received the same two regularized coefficients on top of the frozen ordinary predictor. [Model scores](SCORES.csv) · [Fit support](FIT_SUPPORT.csv)

## Coverage and readback

Training used 1 January 2013 through 16 December 2016 (1,446 calendar days), followed by the purged 2017 rehearsal through 16 December (350 calendar days). The forecast lock preceded the outcome join for 1 January 2018 through 20 December 2021 (1,450 calendar days of reused development). The earlier-only widths were 25.26 bp EURUSD, 23.21 bp GBPUSD, 44.93 bp USA500 and 56.84 bp USTech.

Across 1,023 distinct forward New York dates with calls, the eight views produced 284,833 issued intervals, 284,065 graded intervals, 4,250 witnessed hits and 768 unresolved intervals where a gap appeared first. Another 2,638 ready episodes reached their full declared horizon without a hit. Calendar and origin failures remain on the roster. The two origins shared 91,786 market-specific UTC decisions while using their own barrier anchors. Even at age 63 every cell had between 128 and 515 graded intervals. [Episode and exclusion coverage](ORIGIN_COVERAGE.csv) · [Shared decision times](CROSS_ORIGIN_TIME.csv)

Sixteen raw traces reproduced the clock, the initial observed range where applicable, the price prefix, the first sampled touch and the archived momentum timestamp. On 3 January 2018 at USTech age 22, the largest elapsed move was 56.43177 bp against a 56.83531 bp boundary. The third minute after the decision first reached 58.25864 bp. Verification also rebuilt 32 scores and 49-placebo ranks and independently checked the four widths and every sequence's matching constraints. The 2022 reserve stayed closed. [Raw traces](RAW_TRACES.json) · [Verification](VERIFICATION.json)
