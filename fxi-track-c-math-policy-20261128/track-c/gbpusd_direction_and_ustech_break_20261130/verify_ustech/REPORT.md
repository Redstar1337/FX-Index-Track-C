# Independent verification of the USTech fixed-break filter

**Stop this specification under the registered rule.** The independent replay reproduced all four stressed comparisons. Their simultaneous 95% intervals include zero. The strongest claim supported here is a positive known subtotal on reused development dates, with five unresolved exits in the score book and unequal realized activity against the ordinary gate.

## Forecast and activity

The frozen 10 bp movement score uses the sum of the two tail classes from the converged additive stack. A replay of the frozen components, feature matrix and temperature reproduced every supported development probability exactly. The cutoff of 0.6689034584438935 also reproduced exactly on the 7,808 supported selection-period clocks in 2017. The join uses the completed 5m minute T against the original break watch, with source features through T−1. Exactly 3,519 of 4,148 development watches had a score and the inputs for the ordinary gate. The remaining 629 were after their final daily forecast. [Source readback](SOURCE_READBACK.json)

The ordinary gate uses the earlier frozen time and trailing-volatility cell rates. It matched the score gate's 2017 selection-period admissions in all three session thirds, with 18, 15 and 5 admitted out of 80, 161 and 125 supported break watches. The two gates admitted 38 of 366 each and agreed on 34 admissions. Applying the frozen cutoffs in 2018–21 yielded 1,471 score and 1,341 ordinary admissions on the 3,519 supported watches, including 1,310 shared admissions. The score gate admitted more watches in each development year. The comparison matches earlier activity and has different realized activity, with 1,001 versus 942 priced trades. [Gate readback](GATE_READBACK.json)

## Original execution and supported books

Two identical reads of the pre-2022 projected CFD minute inputs returned records through 2021-12-20 23:59 UTC. Independent reconstruction matched all 1,002 original watches in 2017 and all 4,148 in 2018–21, including the Bid boundary, decision clock, signed protection, fill status, release, and normal and stressed payoff fields. The replay used the original midpoint pads of 0.375 index points per side, with $0.61 per leg at $2 per point, and added 0.125 points per leg in the stress field on the same orders. For example, the long on 2018-01-02 at parent 50496950 entered at 6492.075 and flattened at 6512.225. Its normal and stress payoffs were +30.0982 and +29.7126 bp. Parent 50537401 was a known latency cancellation and parent 50586721 was a known short fill with an unresolved exit. [Raw path readback](RAW_PATH_READBACK.json)

All books retain 975 scheduled sessions. Unknown exits are omitted from known subtotals and retain their session lock. The published original economics matched in the pooled sample and each year. Applying the score from the full watch roster freed 53 instructions blocked by the common break book, of which 52 priced. The ordinary gate freed 54, of which 52 priced. [Book summaries](BOOK_SUMMARIES.csv) · [Capacity readback](CAPACITY_READBACK.csv)

| Book | Issued | Priced | Known nonfills | Unresolved exits | Known normal bp/session | Known stress bp/session | Stress bp/priced trade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cash | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 | — |
| Full break | 2,382 | 2,332 | 39 | 11 | 1.5141 | 0.8526 | 0.3565 |
| Common break | 2,160 | 2,116 | 33 | 11 | 1.6038 | 1.0030 | 0.4622 |
| Score | 1,020 | 1,001 | 14 | 5 | 2.4788 | 2.1909 | 2.1340 |
| Ordinary | 960 | 942 | 13 | 5 | 2.1520 | 1.8803 | 1.9462 |

## Stressed differences

The four simultaneous intervals use 8,192 shared Rademacher draws over 52 consecutive 28-calendar-day blocks, anchored to 1 January 2018. The per-priced-trade contrast uses each book's pooled priced count. The reported missing-payoff sensitivity holds those observed denominators fixed.

| Score versus | Unit | Known difference | Simultaneous 95% interval |
| --- | --- | ---: | ---: |
| Cash | bp/scheduled session | +2.1909 | [−3.1219, +7.5038] |
| Common break | bp/scheduled session | +1.1879 | [−0.8025, +3.1783] |
| Ordinary | bp/scheduled session | +0.3106 | [−0.6125, +1.2337] |
| Ordinary | bp/priced trade | +0.1878 | [−0.7083, +1.0840] |

The five unresolved score and ordinary paths share parent IDs. Their payoffs cancel against ordinary per scheduled session. The different priced denominators leave five residual coefficients in the per-priced contrast, and the cash and common-break contrasts retain five and six nonzero coefficients, respectively. In the per-priced contrast the known point would reverse at a worst-case symmetric bound of about 600.45 bp per unresolved payoff. Restricting that comparison to the 970 sessions with both books resolved gives +0.1826 bp per priced trade. The registered stress gate fails on the simultaneous intervals. [Contrast readback](CONTRAST_READBACK.csv) · [Unresolved coefficients](UNRESOLVED_READBACK.csv)

The method and decisions were locked before this verifier loaded outcomes. The result reconciles 20,740 book-watch rows, 4,875 session-book rows, 60 trade summaries, 12 pooled contrasts, 48 yearly contrasts and 96 missing-payoff coefficient rows with the worker. The historic raw archive spans later years. The verifier restricted decoding to wholly pre-2022 row groups and filtered returned rows through 20 December 2021. Reserve rows, provider requests and new model fits each total zero. [Verification receipt](INDEPENDENT_RESULT.json)

Reproduce in this directory with `python -B source_readback.py`, `python -B independent_gate.py`, `python -B verify_results.py` and `python -B seal_delivery.py`.
