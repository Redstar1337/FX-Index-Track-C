# Experiment 14 · The critical-line mapping did not improve the full timing forecast

Adding the real and imaginary parts of the nominated zeta mapping cleared **zero of 32** local logistic and boosted full-distribution comparisons. Two local deadline gains survived the ordinary control, and both had stronger matched alternatives. The separately fitted high- and low-activity mixture supplied a usable stochastic comparison. The zeta gate improved neither marginal timing nor joint activity and timing in any of its four cells under the adjusted intervals. [Paired results](PAIRED.csv) · [Scores](SCORECARD.csv)

| Comparison | Zeta log-loss gain versus ordinary | Rank among 50 |
| --- | ---: | ---: |
| EURUSD 5m inputs, variance-time logistic, full timing | +0.000110 [−0.000300, 0.000519] | 1 |
| USA500 sampled 1m inputs, physical-time boosted, full timing | −0.000026 [−0.000511, 0.000459] | 1 |
| EURUSD 15m inputs, physical-time logistic, hit within 30m | +0.000051 [0.000004, 0.000098] | 6 |
| USA500 15m inputs, physical-time boosted, hit within 60m | +0.000302 [0.000189, 0.000415] | 30 |

The two first-place ranks illustrate the role of the ordinary comparator. EURUSD's interval-weighted hazard loss fell from 0.384291 to 0.384272 in the first case. USA500's interval-weighted hazard loss was 0.370177 versus 0.370178. For the 60-minute USA500 endpoint, a matched phase-scrambled pair beat the nominee by 0.001392 [0.000637, 0.002146], and both fixed perturbations also beat it. The exact 30-minute EURUSD mapping had weaker point scores than five matched functions, and the neighboring comparisons spanned zero. These deadline comparisons use the same locked forecasts on the same reused dates. [Interval weights](INTERVAL_WEIGHTS.csv) · [Deadline controls](DEADLINE_PAIRED.csv) · [Ranks](RANKS.csv)

## Transfer and stochastic mixture

The frozen EURUSD 5m source model gained on seven 15-minute deadline comparisons with its ordinary source counterpart. All 12 full-distribution transfer intervals and all eight sensitivities on distinct off-source decision times spanned zero. Every 15-minute transfer interval against the earlier-selected matched pair also spanned zero. The earlier search chose pair 21 for both model families from 49 alternatives in purged 2016. [Transfer results](PAIRED.csv) · [Matched deadline transfer](DEADLINE_PAIRED.csv) · [Earlier search](EARLIER_SEARCH.json)

The mixture first estimates whether the next hour's complete realized variance will exceed 1.25 times the previous hour's variance, then combines the two conditional first-passage distributions. The ordinary gate scored 2.41002 in USA500 marginal timing, versus 2.41325 for boosted and 2.41662 for logistic on the same exact bins. That is an unadjusted architecture comparison. Changing the gate to zeta gained about 0.000028 in EURUSD and 0.000027 in USTech timing, with both intervals spanning zero. The GBPUSD joint activity and time score worsened by 0.000075 [0.000013, 0.000136]. [Joint and marginal scores](SCORECARD.csv)

The earlier cumulative screen's 18-of-19 EURUSD and 13-of-19 USTech ranks also supplied uncertain gains over ordinary age. The earlier zero-ordinate Student-t model trailed the local price model in eight of eight cells. Spacing repulsion lost all 24 comparisons with constant, self-exciting and flexible reference hazards. The finite Euler-product variants also failed their matched controls. The new stochastic mixture concerns observed relative activity and a separately scored market endpoint. [Earlier cumulative results](../../market_math_wave1_20261129/REVIEWED_20.csv) · [Earlier stochastic constructions](../../stochastic_math/REPORT.md)

## Probability timeline and custody

| Year | Scheduled views | Issued forecasts | Exact first-bin or no-hit outcomes |
| --- | ---: | ---: | ---: |
| 2018 | 60,175 | 44,768 | 44,348 |
| 2019 | 60,271 | 45,329 | 44,859 |
| 2020 | 60,606 | 46,801 | 46,648 |
| 2021 through 20 December | 58,837 | 45,560 | 45,315 |
| **Total** | **239,889** | **182,458** | **181,170** |

The score includes 29,611 identified no-hit outcomes, 1,288 ambiguous first-bin views and 181,959, 181,809 and 181,892 resolved outcomes at 15, 30 and 60 minutes. It retains 57,431 scheduled views without a usable origin or barrier. The physical lattices share 42,198 paired timestamps with identical price coordinates and outcome masks. Four variance-clock cells grade those same underlying outcomes on their own age axis. Five issued views reached the variance-age cap. Ordinary and named hazard and timing scores are reported by age and observed risk support. [Coverage](COVERAGE.csv) · [Exact clock matches](CLOCK_MATCH.csv) · [Age scores](AGE_SCORES.csv)

At 15:50 UTC on 2 January 2018, the USTech ordinary logistic head assigned probabilities of 15.61%, 37.45% and 65.06% to reaching either 14.59-bps barrier by 15, 30 and 60 minutes. Its no-hit probability at 60 minutes was 34.94%. The source identified the first hit in minutes 26–30. This example was selected by the earliest supported call. [Example forecasts](PROBABILITY_EXAMPLES.json) · [Calibration](CALIBRATION.csv)

An independent Euler–Maclaurin continuation agreed with the complex critical-line library to 7.18×10⁻¹⁰ over the declared range, and cubic interpolation agreed to 1.69×10⁻¹⁰. The matched curves preserved the real/imaginary cross-spectrum to relative error below 5×10⁻¹⁶ on the uniform log-age grid. The scorer reproduced all 2,012 sealed forecast batches. Independent review rebuilt 32 raw timing masks and 32 paired score points. The 2022 reserve stayed closed. [Analytic verification](ANALYTIC_VERIFICATION.json) · [Independent readback](INDEPENDENT_READBACK.json) · [Protocol](PROTOCOL.md)
