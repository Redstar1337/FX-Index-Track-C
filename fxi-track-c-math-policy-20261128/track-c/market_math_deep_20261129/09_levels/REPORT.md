# Experiment 09 · Fresh approaches to ordinary levels

Adding the name of a previous-day high or low, previous-week high or low, opening price or round level failed to improve three-way forecasts reliably over its continuous geometry. A restricted USTech 5m comparison favored real levels over shifted levels on resolved outcomes. The full distance-matched comparison and pessimistic treatment of ambiguous outcomes both included zero. The costed books showed no reliable lift over price or cash.

## What was observed

Across 980,472 scheduled development clocks, the engine confirmed 28,949 real first or rearmed visits and selected 26,569 focal clocks before pricing a reaction. Of the visits, 18,717 had an eligible shifted candidate from the same watch and 6,943 shared the contact and novelty conditions. The watch ledger retains noncontacts, missing-minute ordering and nonrearmed precursors. Fresh real watches produced 5,238 observed range overshoots in development. The only real opening-gap overshoot in the rehearsal-plus-development watch ledger was a nonrearmed USTech 5m round-level watch in 2017.

The matched substitute was selected at the preceding completed close with the same market, frame, family, side and quote context, and a pre-watch distance within 0.08 ADR. Its next bar could touch, overshoot, miss or remain unresolved. The tighter comparison required both lines to be visited by the decision and to agree on first/rearmed class. The outcome starts from the exact executable next opening and measures the first equal-risk continuation or rebound, or no decision by the common elapsed cap.

```text
Cell          Real visits    Distance-matched    Both touched,   Brier gain from adding the level name
                                                 same class      Resolved rows (95% interval)
EURUSD  5m        7,658           4,143                679       -0.000180 (-0.001814, +0.001454)
EURUSD 15m        6,869           3,752              1,147       -0.000357 (-0.001911, +0.001198)
GBPUSD  5m           91              75                  5       Unsupported earlier fit
GBPUSD 15m           81              65                  7       Unsupported earlier fit
USA500  5m          898             389                 94        0.000000 (identical predictions)
USA500 15m          701             310                127        0.000000 (identical predictions)
USTech  5m        7,666           6,107              2,677        0.000000 (identical predictions)
USTech 15m        4,985           3,876              2,207        0.000000 (identical predictions)
```

USTech 5m real versus shifted Brier gain was +0.009304 [0.000745, 0.017863] on 2,633 resolved stricter co-visits. The 44 ambiguous cases widened the pessimistic comparison to +0.006859 [−0.001705, 0.015422]. On all distance-matched visits, the resolved gain was +0.002671 [−0.003242, 0.008583]. GBPUSD had zero mature training examples under the canonical ruler and kept its observed visits as coverage rows. Native MACD/RADS were joined at exact closes. ADX14 was available on 8,039 earlier resolved EURUSD 5m rows and 1,695 USTech 5m rows, with no finite earlier index 15m rows. [Matched contrasts](MATCHED_CONTRASTS.csv) · [Forecast scores](FORECAST_SCORES.csv) · [Watch inventory](WATCH_COVERAGE.csv)

## Economic replay

The paired entry models saw the same focal watches and chose the larger strictly positive expected net. The reset, barrier, entry and release policy were held fixed. Quiet dates counted toward every book. In USTech 5m, the named model's full context and geometry inputs changed 1,600 intents versus price alone. The named book averaged −2.341 known bps per scheduled session, and its paired gain was −1.048 [−5.621, 3.525]. The USTech 5m matched named-versus-shifted book had −0.995 bps/session paired lift [−2.958, 0.969]. The positive point result was the broader USTech 15m all-close price-only book at +2.791 bps per session [−0.163, 5.746] versus cash. That same trained rule limited to real visits averaged +1.021 known bps per session. The broader denominator includes clocks outside the visit population. [Cost and annual activity](BOOK_SCORES.csv) · [Action differences and uncertainty](MATCHED_CONTRASTS.csv)

## Custody and verification

The readback checked 1,220,024 scheduled book clocks across rehearsal and development and traced 88 recorded visits against the original minute source. One EURUSD 5m case bound the prior week's high to its 19 January 2018 22:00 UTC release and found its first qualifying zone evidence in the 24 January 04:05 UTC source minute. It verified exact sided FX openings and modeled index costs where the sample paid off. Forecasts were frozen before joining the 2017 and 2018–21 outcomes. Evaluation ends 20 December 2021. The study used reused dates and modeled index execution. [Known and observed times](CONFIRMED_LEVEL_TIMES.csv) · [Readback](VERIFICATION.json)

Run `py -3.13 -B levels.py verify` here. For a full replay, copy the Python sources and protocol to a new sibling directory and run `py -3.13 -B levels.py run`. [Registered protocol](PROTOCOL.md) · [Delivery receipt](DELIVERY.json)
