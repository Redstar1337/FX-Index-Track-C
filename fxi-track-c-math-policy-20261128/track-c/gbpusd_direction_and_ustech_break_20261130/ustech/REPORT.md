# USTech 5-minute fixed-break filter

**Stop this specification.** The frozen 10 bp movement score improved the known stressed subtotal by **0.311 bp per scheduled session** and **0.188 bp per priced trade** against the earlier activity-matched time-and-volatility gate. Every simultaneous stress interval crossed zero. [Protocol](PROTOCOL.md) · [Paired results](CONTRASTS.csv)

## Five books on the original break watches

The study covers 975 scheduled sessions in the 1,450 calendar days from 1 January 2018 through 20 December 2021. An issued movement score matched 3,519 of the 4,148 original watches at the exact decision minute. The other 629 followed the final forecast of their session. Those watches contributed to full-roster coverage and remained eligible for the unrestricted break only.

In the July–December 2017 selection phase, the score and ordinary gates each passed 38 of 366 supported original watches. The three time bands matched at 18/80, 15/161 and 5/125. The frozen gates later selected 1,471 versus 1,341 of the 3,519 common watches before capacity, or 41.8% versus 38.1%. They selected 1,310 watches in common. The matching calibrated the earlier workload, while development workloads were allowed to vary. [Clock coverage](COVERAGE.csv) · [Earlier thresholds](EARLIER_CALIBRATION.json)

```text
Book               Gate in   Issued   Priced  Nonfill  Unknown   Normal    Stress
                                                                    bp/session
Cash                     0        0        0        0        0   +0.000    +0.000
Break, all clocks    4,148    2,382    2,332       39       11   +1.514    +0.853
Break, common        3,519    2,160    2,116       33       11   +1.604    +1.003
Score gate           1,471    1,020    1,001       14        5   +2.479    +2.191
Ordinary gate        1,341      960      942       13        5   +2.152    +1.880
```

Both cost columns are known-payoff subtotals over all 975 sessions. The score and ordinary books had 401 and 420 sessions without an instruction, respectively. On priced trades, the score gate won 26.67% under stress with average winner size 3.04 times average loser size and net expectancy +2.134 bp. The ordinary gate won 26.22%, with a size ratio of 3.08 and expectancy +1.946 bp. The break books earned +0.356 and +0.462 bp per priced trade on full and common clocks, respectively. [Trade statistics](TRADE_SUMMARY.csv) · [Session books](DAILY_BOOKS.csv)

The books replayed the original T+1 instruction with minute-T latency cancellation, existing protection and original stop or session-flatten exit. Stress used the same fills and exits with additional modeled cost. The modeled round-trip costs were $2.72 normal and $3.22 stressed using the r2 MNQ proxy. Recomputing basis points from the recorded fill and exit marks matched to within 2e−15 bp. The unrestricted replay matched the published original counts and economics by year and pooled. [Execution and cost checks](VERIFICATION.json)

The score gate freed capacity for 53 instructions blocked by the common unchanged rule. Of those, 52 were priced and contributed +37.20 bp in total under stress. The score and ordinary books shared 905 priced trades. Under stress the 96 priced trades exclusive to the score gate contributed +260.17 bp, and the 37 exclusive to the ordinary gate contributed −42.70 bp. The difference was +302.86 bp across the 975 sessions. [Capacity](CAPACITY.csv) · [Cashflow reconciliation](CONTRASTS.csv)

## Paired stressed comparisons

```text
Score minus              Denominator       Known gain        Joint 95% interval
Cash                     Session               +2.191         [−3.122, +7.504]
Common break             Session               +1.188         [−0.803, +3.178]
Ordinary gate            Session               +0.311         [−0.612, +1.234]
Ordinary gate            Priced trade          +0.188         [−0.708, +1.084]
```

The intervals use the four-endpoint maximum statistic across 52 occupied four-week calendar blocks. The score book's stressed known return was negative in 2019 and 2021. Its stressed difference against the ordinary gate per priced trade was negative in 2018 and 2020. The unrestricted break is a full-clock reference. The score beat its known stressed subtotal by +1.338 bp per session. [Paired results](CONTRASTS.csv) · [Annual contrasts](YEARLY_CONTRASTS.csv)

The two gates shared the same five unresolved exits, so their unknown cashflows cancel in the per-session comparison. The per-priced denominators of 1,001 and 942 give those same unknowns different weights. Across the 970 jointly complete sessions, the stressed differences were +0.312 bp per session and +0.183 bp per priced trade. In the full-roster fixed-denominator sensitivity, a hypothetical ±50 bp bound on each unresolved exit gives +0.172 to +0.203 bp per priced trade before sampling uncertainty. The unresolved exits have no verified finite bound. The stressed score differences against cash and the common break also retain five and six unmatched unknowns, respectively. [Missing-payoff coefficients](UNRESOLVED_COEFFICIENTS.csv) · [Sensitivity](CONTRASTS.csv)

The protocol and scoring sources were sealed before locking the gate decisions. Settlement used only the preserved development route-0 payload. No provider was used and no 2022-or-later price or label bodies were opened. [Method receipt](METHOD_LOCK.json) · [Decision receipt](DECISION_LOCK.json) · [Scoring receipt](SCORE_LOCK.json)

After the decision lock, an independent replay reproduced all 4,148 development break paths from the archived paired CFD minute data, and verified the gate masks, books, capacity changes and paired intervals. The separate earlier source check also reconstructed the 1,002 original 2017 break paths. Earlier payoff values played no role in the gate calibration. [Independent verification](../verify_ustech/INDEPENDENT_RESULT.json) · [Raw replay](../verify_ustech/RAW_PATH_READBACK.json)
