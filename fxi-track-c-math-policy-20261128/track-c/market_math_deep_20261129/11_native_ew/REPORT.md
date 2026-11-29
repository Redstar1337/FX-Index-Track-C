# 11 · Native Elliott Wave state on closed prefixes

The actual four-scenario engine supplied enough state to fit and grade a supervised model. Its native state failed to improve the matched same-anchor forecast, and the actual C-guide distances produced no repeatable gain over ordinary or shifted ratios. The result supports retaining the engine as a descriptive state source on these short historical prefixes. [Protocol](PROTOCOL.md) · [Matched forecast scores](PAIRED.csv)

## Native engine and forecast sample

The calendar selected 1,296 clocks without looking at market prices. The engine ran on 1,078 complete 24-bar prefixes and 70 complete 36-bar sensitivity prefixes. It completed all 1,148 runs without errors or timeouts. The median runtime was 0.25 seconds for the 24-bar histories and 1.21 seconds for the 36-bar histories. Exact UTC closes, decimal Bid candles and four scenario inventories are retained. A valid engine call could have no interval, family nominee or active guide. [Roster and coverage](COVERAGE.csv) · [Engine result lock](NATIVE_LOCK.json)

| Forward cell | Eligible clocks | Engine calls | Selected intervals | Active C clocks | Resolved sides |
| --- | ---: | ---: | ---: | ---: | ---: |
| EURUSD 5m off-quarter | 144 | 126 | 93 | 8 | 250 |
| EURUSD 15m | 144 | 105 | 68 | 8 | 208 |
| USTech 5m off-quarter | 144 | 142 | 106 | 13 | 277 |
| USTech 15m | 144 | 135 | 95 | 6 | 266 |

The earlier fit used 444 resolved clocks and 874 sides, including 36 clocks with active C. The reused 2018–21 development had 508 executable calls and 1,001 resolved H30 bracket sides. Twenty-seven clocks used the frozen completed-range fallback for missing ADR14. Inputs included ordinary price and archive momentum, then the exact native anchors, then native family/state, and finally native, ordinary or shifted guide distances. No 5m and 15m view repeated a decision timestamp within a market. [Fit coverage](FIT_COVERAGE.csv) · [Feature definitions and fit](MODEL_DESIGN.json) · [Known-at forecast lock](FORECAST_LOCK.json)

## Did the native state help?

Pooled logistic Brier deltas below are positive when the challenger improves on its comparator. Intervals are simultaneous 95% four-week intervals. The active developing C sample contained 68 resolved sides on 33 dates. [Annual and per-cell gains](PAIRED.csv)

| Matched pair | Population | Resolved gain | Adverse-label gain |
| --- | --- | ---: | ---: |
| Native all-state over the same-anchor model | All usable clocks | −0.01061 [−0.03223, +0.01101] | −0.01173 [−0.03330, +0.00984] |
| Native C distances over state alone | Prior active C | −0.02580 [−0.06643, +0.01483] | −0.02590 [−0.06531, +0.01351] |
| Native C distances over ordinary levels | Prior active C | +0.00282 [−0.00411, +0.00975] | +0.00269 [−0.00404, +0.00942] |
| Native C distances over shifted levels | Prior active C | −0.00070 [−0.00391, +0.00251] | −0.00085 [−0.00399, +0.00230] |

The shallow boosted model with native state had an all-clock gain of −0.00326 [−0.01325, +0.00672] against same-anchor geometry. Its three fitted guide variants split on zero guide fields and issued identical forecasts to the state-only fit. In the 39 forward same-clock 36-bar runs, the decision state changed on 17 clocks and the chosen physical anchors changed on 24. The price-only forecasts held their inputs fixed for that sensitivity. [Model bytes](MODELS.joblib) · [Left-bound state changes](LEFT36_STATES.csv) · [Left-bound scores](LEFT36_SCORES.csv)

## Guide transitions and priced choices

The engine issued 91 prior-close guide slots across 35 forward clocks with a right-supported B and one shared three-anchor basis. On the next closed candle, three native guides had a known touch before invalidation, 41 remained active, and 47 disappeared without a possible touch. Thirteen clocks showed a four-anchor ABC candidate in all four scenarios with the same first three anchors. On the 90 still-ahead slots common to all three level controls, ordinary, shifted and native levels had seven, two and three known first touches. These are watch outcomes on different level distances. [Prior-active touches](LEVEL_TOUCHES.csv) · [Appended engine transitions](GUIDE_TRANSITIONS.csv)

Forced-choice native versus ordinary changed two of 576 eligible forward choices, one on an active C clock. The simultaneous paired gain was +0.043 bp per session [−0.038, +0.124]. The frozen 2017 gate changed 13 choices, five on active C clocks, with one unknown difference and an interval crossing zero. The native forced and gated known levels were −1.541 and −1.000 bp per eligible clock. Both policies used the same sided opening, symmetric protection, monitoring and charges through H30. The index uses its modeled quote pad. [Economic levels](ECONOMICS.csv) · [Paired decisions and unknowns](PAIRED_BOOK.csv)

Four isolated native readbacks reproduced full result hashes, including the two source windows and the appended candle. The price replay independently matched 962 inherited paid-quote labels and rebuilt the active-guide Brier and changed-order subtotals. The 2022 reserve stayed closed. [Verification](VERIFICATION.json) · [Quote trace](QUOTE_TRACE.json) · [Reproduction](REPRODUCE.md)
