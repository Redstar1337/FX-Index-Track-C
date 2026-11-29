# Experiment 01 · Setup-free entries and held exits

On 490,236 scheduled development clocks, the augmented long/short/pass model failed to clear both cash and the nonlinear price control in every market/frame cell. On 41,404 matched best-side entry attempts, the learned exit failed to improve fixed exits within the simultaneous intervals in every cell. The positive-score entry cohort produced the same conclusion on 3,145 matched attempts.

## Entry

The models saw 448,101 clocks with a usable completed bar and prior ADR14. The baseline used ordinary price, geometry, clock and cost inputs. The two increments added path structure and then archived native MACD, RADS and EMA. Each model issued both side values before any development payoffs were joined. The highest strictly positive value nominated an order and the fixed-exit book enforced one position. Figures below are net bps per scheduled session. The absolute column includes only known cash flows and counts quiet sessions. Each parenthesized range is a simultaneous 95% interval on dates with a resolved paired difference.

```text
Cell         Scheduled    Priced/unknown    Aug net   Stress   Aug minus price (95% interval)
EURUSD  5m     293,601           122 / 1     -0.091   -0.112    -0.098 (-0.354, +0.158)
EURUSD 15m      97,185           138 / 0     -0.397   -0.421    +0.324 (-0.762, +1.410)
USTech  5m      75,075         1,391 / 2     +0.900   +0.493    +3.398 (-1.608, +8.405)
USTech 15m      24,375         1,490 / 1     -0.401   -0.830    -1.192 (-4.077, +1.693)
```

The EURUSD 5m augmented model ranked the more profitable side correctly on 50.410% of the session-weighted observations. Its lift over the price HGB was 0.253 percentage points [0.083, 0.424], with positive annual point estimates in all four years. Structure alone was 50.406% and ridge was 50.684%. The USTech 5m known net was positive in 2018 (+6.278 bps/session) and negative in 2019–21. Its cash comparison was +0.798 bps/session [−3.481, +5.078] on complete paired dates. The purged 2017 rehearsal produced no simultaneously positive entry comparison versus both price and cash.

## Exit

The best-side cohort supplied research positions even when both entry values were negative. The 2015–17 held training entries used earlier-only entry forecasts for their own years. The development exit models were static. The state-only learner saw current net mark, age, excursions, distance and spread. The full learner added the contemporaneous augmented inputs and the previously issued entry value and margin. Each live position in the counterfactual began at the same entry quote. The early strategy used the first strictly positive learned improvement, with fixed exit priority and no additional entries after an early release.

```text
Cell          Matched      Known action    Full known   Full minus fixed    Unresolved
             attempts         pairs        bp/session    (95% interval)     differences
EURUSD  5m     11,339         102,137         -13.298    +0.414 (-0.531, +1.359)    56
EURUSD 15m     11,389          28,408         -12.837    -0.210 (-1.622, +1.201)    53
USTech  5m     10,432          56,224         -13.066    -0.919 (-4.623, +2.786)     7
USTech 15m      8,244          12,282          -5.914    -1.589 (-4.881, +1.703)     4
```

The full-versus-state-only intervals crossed zero in each primary cell. The positive-score cohort's EURUSD 5m absolute known payoff of +0.010 turned negative under stress (−0.011). The corresponding USTech 5m full exit stayed positive on the known subtotal (+0.503, stressed +0.095) and reduced the fixed-exit book by −0.397 bps/session [−2.173, +1.379]. The 2017 rehearsal had no positive simultaneous lower bound for a full exit over the fixed exit.

## Evidence and reproduction

- The per-year tables report quiet dates, pass/long/short intents, blocked entries, unknown marks, fixed and alternative held outcomes, stress, and paired known subtotals. Each held-EURUSD fill was priced from the crossed archive side. USTech marks used the frozen midpoint pads and explicit modeled fee. Contrasts use common four-week calendar blocks across cells. Differing unknowns are counted, and unresolved paired dates are excluded from the corresponding interval. [Entry books](ENTRY_BOOKS.csv) · [Held books](HELD_BOOKS.csv) · [Matched contrasts](MATCHED_CONTRASTS.csv)
- The source readback checked local feature prefixes after masking later minutes, reconstructed fixed settlements from minute rows on every scored matched position, and checked representative crossed entry and exit openings against the safe Tape. The study used the existing exact-time indicator archive with its native contiguity rules as recorded in the pre-score addendum. The calendar ends on 20 December 2021. [Feature source](FEATURE_SOURCE.md) · [Quote traces](QUOTE_TRACES.json) · [Verification](VERIFICATION.json)
- Earlier design and fitted bytes were sealed before grading. The first scoring pass stopped when the estimator rejected an empty other-year slice. The resumed executable supplies an empty prediction vector for a zero-row batch, with unchanged fits, feature sets, thresholds and pricing. An initial verifier command resolved the prior study's module by name. Its five possible output files still match the earlier manifest. The final entry point resolves the verifier by its exact local path. [Scoring recovery](SCORING_RUNTIME.json) · [Earlier packet custody](WAVE_INTEGRITY_CHECK.json)

For a read-only check of the delivered evidence, use `py -3.13 -B setup_free.py verify` in this directory. To reproduce in a new sibling directory, copy the executable sources, `PROTOCOL.md` and `FEATURE_SOURCE.md` and run `setup_free.py prepare`, `entry`, `exit`, `score` and `verify` in order. The readback uses the local immutable siblings and the same Python 3.13 environment. The two causal comparisons cover already studied development data, a one-step exit-value target and simulated economic results. [Frozen protocol](PROTOCOL.md) · [Delivery](DELIVERY.json)
