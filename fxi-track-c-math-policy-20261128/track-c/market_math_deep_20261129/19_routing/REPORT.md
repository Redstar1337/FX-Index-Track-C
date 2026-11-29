# Experiment 19 · Learned crossing, posting and passing

The earlier-only learned selector showed no reliable improvement over cash or the same-route-mix control on 6,138 scheduled EURUSD 5m development watches. Fixed passive posting improved on crossing among bounded broad probes, with negative known payoffs for both routes. The positive-entry subset did not reproduce that relative gain.

## Broad scheduled test

Six date-keyed probes per admitted NY17 session used the higher of the frozen long and short values. The side could be eligible even when both values were negative. The earlier broad roster had 3,060 probes, 2,941 causal candidates and 2,969 common bounded paths. Earlier lower-value averages were −1.169 bp for cross, −0.946 for post and zero for cash. Cash therefore became the fixed comparator, and post became the fixed physical comparator.

Development had 5,515 causal probes and 623 retained unavailable-side/ruler rows. There were 5,038 fully reconciled fixed-window tick paths and 5,264 with all activation minutes ordered. The fitted direct policy chose cross on 208, post on 385 and cash on 5,545 original watches. Values below are conditional, session-averaged pessimistic paired bps per watch. The bands are simultaneous 95% time-block intervals.

```text
Test                         Control     Mean       95% interval         Unbounded pairs
Learned cross/post/pass      Cash       -0.07876   (-0.16254, +0.00503)                 5
Learned cross/post/pass      Same mix   +0.02364   (-0.10096, +0.14824)                 9
Forced learned cross/post   Fixed post -0.11408   (-0.19405, -0.03411)                44
Forced learned cross/post   Same mix   -0.03569   (-0.12678, +0.05540)                68
Fixed post                   Fixed cross +0.18034  (+0.07023, +0.29046)               273
```

The direct selector's known subtotal per original watch ranged from −0.0788 to −0.0721 bp. Under an explicit ±50 bp sensitivity for each unbounded differing watch, the all-admitted comparison ranged from −0.1195 to −0.0313 bp/watch. The finite physical bound remains unresolved with those five watches. Applying the effective one-tick cost on each side changed the direct pessimistic point to −0.0930 [−0.1773, −0.0088]. Including the no-fill branch on every passive order without queue evidence gave −0.2318 [−0.3484, −0.1152]. One-live-instruction results followed the independent replay. The hurdle model's passive assured-fill Brier was 0.1861 on 5,311 resolved classifications and its route selection did not improve the direct rule. [Strategy books and yearly activity](ROUTE_BOOKS.csv) · [Paired intervals and unknown-payoff sensitivities](CONTRASTS.csv) · [Fit and calibration](FORECAST_METRICS.csv)

## What posting changed

On 3,819 broad paths with both routes priced and a single assured passive entry price under the quote-support rule, posting improved entry by 0.4105 bp on average. The common absolute bracket gave both filled routes the same exit. The nominal proportional fee saving was about 0.000002 bp on these paths. Posting also produced 1,508 timeout branches, 631 certain missed cross winners and 694 possible missed cross winners. Its known net bounds per original broad watch were [−1.0264, −0.9276] bp. Cross averaged −1.1980 known bp per original. The positive lower paired gain for post applies only to bounded route differences. Under ±50 bp on the 273 unbounded differences, the all-admitted post-versus-cross bound spans [−2.052, 2.494].

Of the 308 original positive intents, 303 had full ordered tick windows. The quote-supported passive rule filled on 232 and certainly missed 50 cross winners within that rule. Its conditional pessimistic difference versus cross was −0.435 [−1.890, 1.020] bp/watch. The learned selector's known subtotal was −0.362 bp per original positive watch. Its equal-session conditional comparison versus cash was +0.199 [−2.529, 2.927], which weights active dates equally and leaves two unbounded watches. The tick-inventory audit is reported separately from the diagnostic positive and broad unconditional populations. [Fill, time, fee and missed-winner attribution](SUPPORT_AND_ATTRIBUTION.csv)

## Execution and verification

Each route shared the as-of Bid/Ask box, absolute bracket, size normalization and expiry. Both order types waited a completed minute. Protective contact canceled an unfilled order or scheduled liquidation at the next opening for a live position. Ordered raw JForex quotes were used only after reconciliation to the opening event and all paired minute OHLC fields. The quoted-through and touch variants are simulated execution conditions with an explicit no-fill queue sensitivity. The run did not establish actual passive priority.

The readback reproduced all 10,692 frozen calls and 264 ordered-tick scenario replays at 88 clocks. Seven constructed cases checked unordered fill/protection, equality, expiry and missing marks. There were no observed pending M1 fill/protection-order collisions in the scored cohorts. The clock construction, one-instruction accounting, fee stress and unresolved counts remain in the delivered ledgers. No provider data was requested. The latest evaluation session is 20 December 2021. [Protocol](PROTOCOL.md) · [Readback](VERIFICATION.json) · [Delivery receipt](DELIVERY.json)

Run `py -3.13 -B routing.py verify` from this directory. To reproduce the fit and score, run `routing.py run` in a new sibling directory using the supplied Python files and protocol. The local pre-2022 archive and raw tick evidence must still match the recorded source hashes.
