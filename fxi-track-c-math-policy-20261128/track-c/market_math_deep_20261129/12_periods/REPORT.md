# Experiment 12 · Ordinary timing forecasts help in some cells. The named ratios remain unqualified.

The nominated π/e pair cleared the ordinary clock in one of 20 local logistic cells, USTech 5m with session variance time. The gain was 0.000408 log loss [0.000091, 0.000724], with a worst-case ambiguous-label point gain of 0.000281. The pair ranked seventh among 20 frequencies on that same clock. Both neighbors and both earlier-selected alternatives had lower loss by point estimate. On elapsed session time, every local linear π/e interval either included zero or favored the ordinary model. [Paired intervals](PAIRED.csv) · [Fixed library ranks](RANDOM_RANKS.csv)

| Comparison | Log-loss gain and pooled adjusted 95% interval |
| --- | ---: |
| EURUSD 5m elapsed, named pair versus ordinary | −0.026660 [−0.029516, −0.023805] |
| EURUSD 15m elapsed, ordinary Fourier and spline versus price/smooth age | +0.005766 [0.003591, 0.007942] |
| USTech 5m, ordinary session variance time versus ordinary elapsed session time on matching outcomes | +0.010617 [0.008253, 0.012981] |
| USTech 5m, ordinary last-break clock versus ordinary session clock on matching outcomes | +0.030185 [0.023721, 0.036649] |
| USA500 5m, named exponential rates versus ordinary | +0.0000020 [0.0000004, 0.0000035] |

The USTech clock comparisons use local refits on the histories available to their respective origins. The ordinary Fourier/spline controls improved 26 of 60 comparisons with the price and smooth-age model. The USA500 named-decay arm ranked sixth among 20, and the other three named-decay models lost to their clock baseline. The EURUSD-only earlier searches picked 45.05/39.21 minutes from the random band and 44.05/38.45 minutes from the uniform grid, versus the nominated 47.12/40.77. These findings support evaluating session and event context on its own merits. [Ordinary and origin controls](PAIRED.csv) · [Earlier-only searches](EARLIER_SEARCH.json)

## Boosted time features

Adding the nominated pair to the USTech 5m boosted model reduced log loss by 0.002321 [0.001814, 0.002828] over its ordinary boosted baseline. A follow-up covering all four 5m markets reused the same dates, frozen tree settings and 19 matched random pairs. One random pair gained 0.003341 [0.002522, 0.004160] against ordinary and beat the nominated pair by 0.001021 [0.000461, 0.001580]. The nominated model ranked ninth among 20 at USTech. The same-period shifted model also beat the ordinary booster, by 0.001125 [0.000466, 0.001784]. This sensitivity supports a flexible timing representation under shallow boosting. Its scores depend on the frequency coordinates presented to the tree. [Supplementary protocol](BOOST_SENSITIVITY_PROTOCOL.md) · [Matched boosted contrasts](BOOST_PAIRED.csv) · [Boosted ranks](BOOST_RANKS.csv)

## Clock and market transfer

There were 182,634 cross-lattice paired timestamps with identical quote anchors, barriers and maturity. The seven-minute sample includes additional exact minutes outside the five-minute lattice. On 37,777 resolved USTech off-lattice decisions, the frozen EURUSD π/e head beat its frozen ordinary source model by 0.01159 [0.00482, 0.01836]. The local USTech seven-minute ordinary forecast scored 0.59148 log loss on its full resolved lattice, compared with 0.65332 for the frozen transferred named head on that same full lattice. At 5m, the frozen named head also improved over its own source baseline on both index proxies while trailing the local ordinary models by over 0.03 log loss. Keep the improvement over a transferred source baseline separate from the absolute local comparison. [Exact overlaps](CLOCK_OVERLAP.csv) · [Forecast scores](SCORECARD.csv) · [Transfer intervals](PAIRED.csv)

## Numerical equivalences

For each frequency, a fixed origin shift multiplies the two sine/cosine columns by an orthogonal rotation. Applying its transpose to the fitted coefficient pair preserves the logits and the L2 penalty. The seven-minute shift changed logits by at most 6.03×10⁻¹⁴, and the stored probabilities were identical across all 20 cells. Two independent shifted refits reproduced the regularized objective within 6.02×10⁻¹². Their largest probability difference was 0.0000356 from solver tolerance. Re-expressing the 15-minute base in seconds changed the basis by at most 8.56×10⁻¹³. Exponential time constants and their equivalent half-lives agreed to 1.12×10⁻¹⁶. [Numerical readback](VERIFICATION.json) · [Declared frequencies](FREQUENCIES.json)

## Coverage and a historical probability

| Year | Scheduled views | Issued probabilities | Identified outcomes |
| --- | ---: | ---: | ---: |
| 2018 | 318,088 | 285,118 | 284,186 |
| 2019 | 318,608 | 289,267 | 288,385 |
| 2020 | 320,392 | 293,255 | 292,945 |
| 2021 through 20 December | 311,024 | 287,352 | 286,881 |
| **Total** | **1,268,112** | **1,154,992** | **1,152,397** |

There were 2,595 ambiguous issued views. USA500 accounted for 1,999 across its three clocks. Observed crosses resolved 537 more views with an incomplete future path. Each paired estimate includes bounds that allow either outcome for each ambiguous view. Losses average within session and then across sessions, with synchronized 28-day block uncertainty. Cross-clock, origin and endpoint copies share evidence. Each issued view had an exact archived feature timestamp, with indicator warmup gaps preserved. [Monthly support](MONTHLY_SUPPORT.csv) · [Probability calibration bins](CALIBRATION.csv)

At 15:00 UTC on 2 January 2018, the first supported USTech 5m example used anchor 6472.895 and an absolute barrier of 19.55 bps. The ordinary model gave a 29.99% probability of at least one crossing at a minute close within 15 minutes. The nominated period gave 29.93%. The completed window stayed inside. The example was selected from frozen forecasts by timestamp and input support. [Examples](PROBABILITY_EXAMPLES.json)

Earlier fits and 2017 calibration were locked before the 2018–21 outcome join. Safe tapes and source-prefix traces were verified for the four markets and three clock axes. The 2022 reserve stayed closed. [Protocol](PROTOCOL.md) · [Model and source checks](VERIFICATION.json) · [Reproduction](REPRODUCE.md)
