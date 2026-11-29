# Track C · Can we capture a large, clean intraday leg?

**The moves existed frequently in the well-covered markets. This 60-minute range-break framework did not turn them into a dependable trading return.** The structural policy's known normal-cost subtotal was negative in all eight market/timeframe books and below the ordinary price/time/cost policy in all eight. No economic candidate qualified. Preserve the symmetric range forecast as a reference and keep the reserved years closed. [Opportunity and capture chart](LEG_OPPORTUNITY_AND_CAPTURE.png) · [Economic decisions](REGISTRY.csv) · [Opus results audit](OPUS_RESULTS.txt)

## How often a clean move was available

At every eligible completed 5m or 15m bar, the diagnostic tried both directions at the next scheduled opening. It preserved the original bar's protective extreme plus one instrument increment and cancelled invalidated orders. A **clean quarter-ADR move** required the exit-side minute close to travel 0.25 of the previous 14 sessions' average range from that attainable fill before the stop. Signed displacement had to cover at least half the total minute-close travel, with adverse movement no larger than 0.125 ADR before first passage. Fees were applied separately in the cash ledger. The 0.20 and 0.30 probes used the same proportional quality test. None was a take-profit instruction.

The table counts distinct 5m **sessions** with at least one certified starting time and side. A trader would have needed to choose that starting time and side before the movement.

```text
Market and range source       Qualified / eligible    0.20 ADR    0.25 ADR days (%)    0.30 ADR
EURUSD  paired NY17                  957 / 1,023         93.6%          790 (82.5%)       67.8%
GBPUSD  strict paired NY17             7 / 1,023        100.0%            6 (85.7%)       57.1%
GBPUSD  Bid-only sensitivity         958 / 1,023         89.6%          770 (80.4%)       64.7%
USA500  strict cash-session M1       185 /   975         84.9%          138 (74.6%)       61.6%
USTech  qualified cash H1/M1         927 /   975         92.1%          777 (83.8%)       73.0%
```

On the full eligible roster, the witnessed quarter-ADR events alone account for **77.2% of EURUSD sessions and 79.7% of USTech sessions**. For USA500, 138 witnessed days represent 14.2% of the 975 eligible dates. Its all-date range under the conservative latency policy is 138–932 possible clean days, so these data cannot establish whether most USA500 sessions offered the move. GBPUSD's seven primary dates lie in one four-week block and offer no defensible primary frequency interval. Its Bid-only range sensitivity uses paired FX execution. On 15m the primary counts were 695/957 EURUSD, 3/7 GBPUSD, 113/185 USA500 and 675/927 USTech. [Incidence, support and uncertainty](QUALIFIED_INCIDENCE.csv) · [Possible and definite bounds](ATLAS_CENSOR_BOUNDS.csv) · [Independent minute-level recount](INCIDENCE_VERIFICATION.json)

## Where the trading opportunity was lost

The structure froze the preceding complete 60-minute range and observed the first close outside each edge during the following block. From the original watch the model could enter with the break, fade it, wait for a separate retest/reclaim, or pass. The retest's original protective level was knowable at the reclaim. The one-position book reserved the instrument while an order was pending or a trade remained open. The denominator included quiet days, passes and missing outcomes.

Shopster's USTech example explains the choice of origin. On 2 January 2018 the buy after confirmation cost 16.90 points, or 0.431 ADR, more than the seed buy. A move of 0.25 ADR measured from the seed had already passed the later buyer. Each tested action therefore starts its own remaining-distance clock at its own sided fill. [Coordinator's worked example](../../../fxi-track-c-adr-design-discussion-20261129/COORDINATOR_NOTE.md)

These counts follow the **same broad clean days** through increasingly specific conditions. The final column additionally requires the selected fill and clean passage to fall inside the same retrospective directional segment. Its trade may have closed later. The segments were defined with a 0.10-ADR reversal solely for attribution.

```text
5m market / ruler       Any bar    Any registered   Model chose   Available with   Eventual net   Same physical
                         clean       action clean    clean action   one position      positive       leg match
EURUSD paired              790             381               17              17               9               8
GBPUSD paired                6               2                0               0               0               0
GBPUSD Bid-only            770             332               16              15               7               6
USA500 paired              138              37               12              10              10              10
USTech paired              777             243               66              52              36              29
```

On USTech 5m, **534 of 777 broad clean days had no registered action that captured such a move**. Among the remaining 243, the model selected a clean action on 66 days. Concurrent exposure reduced that to 52. Of those, 36 finished with at least one positive selected clean trade, and 29 met the same-leg matching requirement. The largest losses of opportunity occurred in the setup and action-selection stages. Across both USTech chart frames, 50 distinct physical legs had a matched clean touch and a positive eventual exit; three appeared on both frames. The stricter measure requiring a positive exit by the retrospective segment endpoint was zero across the primary books. An oracle pivot is unavailable as an exit decision. [Matched-day attribution](MISSED_DAY_ATTRIBUTION.csv) · [Unconditional stage counts](CAPTURE_FUNNEL.csv) · [Cross-frame union](UNIQUE_ACROSS_FRAMES.csv) · [GBPUSD sensitivity](GBP_BID_ONLY_MATCHES.csv)

## Realizable cash flows

The eight books scored **74,115 break watches** in previously used 2018–21 forward development. The structural model issued 7,507 non-overlapping instructions across the separately accounted books. There were 4,792 known fills, of which 4,691 had priced exits. Another 32 instructions had unresolved entry or pending status, bringing total unresolved instructions to **133**. There were 2,683 known nonfills. Counts across frames are not a combined portfolio.

Known net and gain over the simple price model are basis points per eligible session, including known cash days. The intervals cover the 16 primary cash and model comparisons simultaneously. They measure uncertainty in the known contribution. The missing payoffs remain unresolved.

```text
Market   Frame   Priced  Unresolved    Known net/session      95% interval vs cash     Gain vs price
EURUSD      5m      288           7              -0.826            -1.508 to -0.143             -0.155
EURUSD     15m      347          13              -1.228            -2.290 to -0.166             -0.150
GBPUSD      5m      300          15              -1.539            -2.965 to -0.112             -0.103
GBPUSD     15m      576          45              -0.916            -2.685 to +0.852             -0.301
USA500      5m      560          18              -0.723            -3.952 to +2.505             -0.901
USA500     15m      509          17              -1.645            -3.775 to +0.486             -2.252
USTech      5m    1,221           9              -0.225            -6.078 to +5.627             -0.303
USTech     15m      890           9              -1.750            -5.456 to +1.955             -0.303
```

Thirteen of the 16 primary intervals spanned zero, including all eight differences against the price model. The known USTech 5m book earned +1.573 midpoint bps per session before 0.992 bps of modeled spread/slippage and 0.807 bps of fees. The 587 priced USTech 5m shorts averaged +1.83 bps per trade, with positive means in two of four years; 634 longs averaged −2.04 bps. Under stress the known whole-policy subtotal was negative in every cell. The fifth-percentile net result for fully resolved sessions ranged from −12.6 to −67.5 bps across cells. [Complete economics by policy, year and side](ECONOMICS.csv) · [Cost reconciliation](COST_READBACK.csv) · [Missing-payoff tipping values and intervals](PRIMARY_CONTRASTS.csv)

When both the immediate break and the later reclaim filled, the median extra entry delay was 15 minutes on 5m and 30 minutes on 15m in each market. A common 60-minute endpoint and a common session endpoint isolate how much of the original opportunity remained when the entry changed. On live structural-policy positions, liquidating at the first held checkpoint improved the descriptive mean relative to EOD in five of eight cells and worsened it in three. There were 3,150 priced pairs out of 3,236 observable held states. None of the eight 2017 entry books met the preregistered support and simultaneous net/lift conditions for fitting a learned exit. The mechanical exit comparisons were completed on fixed fills. [Matched action timing](ACTION_TIMING.csv) · [Held comparisons](HELD_COMPARISONS.csv) · [Earlier gate](MONDAY_REHEARSAL_GATE.csv)

## What the forecasts learned

Structural inputs improved Brier score against the price-only probability model in **16 of 70** supported, multiplicity-adjusted comparisons. Fourteen concerned an ordinary favorable touch before stop. Two concerned a clean closing passage. Eleven of the 16 were overlapping EURUSD results. Thirteen of the 14 ordinary qualifiers also had lower point errors than the earlier training event rate. Treat these as related probability findings.

For example, the original EURUSD 5m break forecast estimated joint fill and ordinary quarter-ADR attainment. On 14,734 resolved labels, structural Brier error was **0.126702**, compared with **0.128558** for price-only and **0.133306** for the historical base rate. The paired improvement of 0.001857 had a simultaneous 95% interval of [0.001104, 0.002609] and was positive in every forward year. This ordinary-touch forecast is worth retaining as a benchmark for future entry research. It did not earn an executable entry.

The two clean qualifiers were USA500 forecasts conditional on a fade order already having filled. On 5m, the event occurred in **10 of 485** graded fills (2.06%) against a mean forecast of 10.12%. On 15m, it occurred in **16 of 450** (3.56%) against a mean forecast of 21.84%. Structural Brier errors of 0.03250 and 0.07746 improved on price-only but exceeded the simple training-rate errors of 0.02072 and 0.03430. Neither clean result supports a useful calibrated alert. [Designated contrasts](PROBABILITY_CONTRASTS.csv) · [Absolute errors, fill and conditional scores, adaptive and alternative rulers](PROBABILITY_SCORES.csv) · [Calibration](PROBABILITY_CALIBRATION.csv)

The supplementary entry experiment supplied the learned action model with earlier out-of-fold fill and attainment forecasts at fixed, common, instrument-specific or partially pooled state distances. **Zero of 30 supported configurations** qualified against both cash and the identical-sample structural learner across 60 comparisons. One GBPUSD 5m Bid-only common-scale comparison had a positive adjusted lower bound against the matched control, but 98 differing instructions were unresolved. The primary GBPUSD ADR model had zero core support, and the stricter earlier out-of-fold USA500 size comparison also lacked sufficient dates. Direct price-policy results remain available in all eight cells. [Auxiliary economics](AUXILIARY_ECONOMICS.csv) · [Paired comparisons](AUXILIARY_CONTRASTS.csv) · [Frozen scale map](SCALE_MAP.json)

## Trace, verification and decision

The preselected first qualified EURUSD 5m structural instruction was a fade of an upside break at 13:05 UTC on 24 January 2018. At that decision its predicted probability of a fill was 81.1%, of a filled ordinary quarter-ADR touch 9.26%, and of a filled clean quarter-ADR close 1.10%. It sold at 1.23514 with original protection at 1.23550. The measured exit yielded **−1.486 bps, or −0.510R**. The archive also contains a clearly labeled outcome-selected positive example for contrast. [Forecasts selected before settlement](ISSUED_EXAMPLES.csv) · [Outcomes](EXAMPLE_READBACK.csv) · [Long, short, failed and ambiguous earlier traces](TRACERS.csv)

The study spans 1 January 2013 through 20 December 2021 (3,276 calendar days), with forward development from 1 January 2018 through 20 December 2021 (1,450 days). The day/session calendars and paired quotes existed before this experiment. A cutoff after the current open session never supplied its own ADR. The primary FX calendar was NY17 and the index scale was the historical XNYS cash session. A missing day or unverified exception could make the following 14-session scale unavailable. FX uses actual historical Bid/Ask openings and commissions. USA500 and USTech use CFD signals with modeled MES/MNQ economics. The primary stop is monitored on the minute tape, and gap-through, uncertain intraminute triggers and a same-order standing-stop envelope are all exposed. The retained symmetric 15-minute band was measured only at exact original forecast clocks and remains a separate magnitude reference. [Calendar coverage](COVERAGE.csv) · [Path, risk, common-horizon and stop readback](PATH_PROFILES.csv) · [Matched symmetric forecasts](SYMMETRIC_REFERENCE.csv)

The independent verifier reconstructed 153,453 priced route payoffs, 20,887 one-position instructions, 685 minute-level route checks and every primary interval. An independent all-bar calculation reproduced the clean-event counts at five distances, and another readback reproduced all 70 designated probability intervals. Opus reviewed the design and implementation, caught source/mask and denominator interpretation risks, reviewed the pre-settlement corrections, and audited the final counts. The first build remains preserved after its pre-entry latency defect. [Execution verification](VERIFICATION.json) · [Probability verification](PROBABILITY_VERIFICATION.json) · [Opus dispositions](RESULTS_REVIEW.md) · [Reproduction map](REPRODUCE.md)

The evidence supports measuring attainable legs and retaining the EURUSD ordinary-touch benchmark. It does not establish a daily money-making rule, a universal directional pattern or a reason to open the 2022+ reserve. The largest observed shortfall was how often the registered setups and model actions identified the right starting point and side on days with a clean move.
