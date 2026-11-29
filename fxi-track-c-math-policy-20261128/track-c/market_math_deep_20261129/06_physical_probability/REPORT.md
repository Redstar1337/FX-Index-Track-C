# 06 · Physical double-barrier probability

An earlier-frozen Brownian mixture improved the matched learned forecast when used as an offset for several narrow and asymmetric barriers. The result held under adverse label assignments in EURUSD, GBPUSD Bid-only and USTech. The same advantage did not carry across all widths, sparse USA500, native NQ or daily bars. Treat the offset as a development lead for specific intraday geometries. [Protocol](PROTOCOL.md) · [Reference comparisons](PAIRED_PHYSICAL.csv) · [Native comparisons](PAIRED_NATIVE.csv)

## Matched learned forecasts

Each direct and residual XGBoost pair used the same inputs, labels, session weights and 40 boosting rounds. The residual started from a frozen, tempered probability vector from a two-regime physical variance mixture. The geometry-only residual improved Brier loss on 32 of 48 market, width and deadline cells with simultaneous lower bounds above zero on resolved paths. On adverse label assignments it still won 19 cells and lost four. The richer learner with returns, path and indicator context won 17 and lost two with the same ambiguity treatment. Adding that context to direct ML produced no positive adjusted lower limit under adverse labels. [Paired and annual results](PAIRED_PHYSICAL.csv) · [Features and fit](REGISTRATION.json)

| Market | Tight H60 paid sides | Tight H60 Brier gain | Equal 0.10 ADR H60 Brier gain |
| --- | ---: | ---: | ---: |
| EURUSD | 24,529 | +0.00350 [+0.00131, +0.00569] | +0.00724 [+0.00447, +0.01001] |
| GBPUSD Bid-only | 28,057 | +0.00287 [+0.00078, +0.00495] | +0.01057 [+0.00760, +0.01354] |
| USA500 | 1,772 | +0.00127 [−0.00345, +0.00598] | −0.00716 [−0.01276, −0.00157] |
| USTech | 7,415 | +0.00273 [+0.00085, +0.00460] | +0.00661 [+0.00461, +0.00862] |

The table compares the geometry residual to its direct peer under adverse assignments. Positive values favor the residual. Its tight H60 gain was positive in three years for each FX market and four for USTech. Tight geometry keeps a favorable 0.20 ADR distance and places a fixed failure level beyond the completed 5m liquidation extreme. The equal 0.20 ADR H30 offset result was inconclusive under adverse labels in EURUSD, GBPUSD and USTech. [Trade-side labels and scores by geometry](COVERAGE.csv) · [Simultaneous intervals](PAIRED_PHYSICAL.csv)

## The physical terms and calibration

At equal 0.20 ADR and H30, USTech's raw Brier fell from 0.44062 with flat variance to 0.42967 with clock-varying variance and 0.42604 with two variance regimes. Direct geometry scored 0.42542 and its offset counterpart 0.42519. Shrinking historical drift won no cell with a positive adjusted lower limit. The clock-varying model beat flat diffusion in 14 of 48 cells even under adverse labels. The mixture improved over that clock law in 14 adverse-label cells and lost 15. At EURUSD equal 0.20 ADR H30 it overpredicted contacts, with 85.39% predicted no-hit versus 90.47% observed, and lost to the earlier empirical table by 0.00937 Brier [0.00341, 0.01534] on resolved rows. [Physical comparisons](PAIRED_PHYSICAL.csv)

The USTech H30 equal-width no-hit rate was 64.05%. The flat diffusion estimated 57.52%, the mixture 62.25%, and direct geometry 66.18%. Their fixed-bin calibration errors for this event were 8.00, 3.62, and 2.54 percentage points. The geometry residual had 3.07 points of error and reduced nonmonotone cause curves from 194 to 18 among 9,730 issued equal-width curves. The physical curves remained monotone throughout this comparison. [Level and log scores](SCORES.csv) · [Calibration](CALIBRATION_SUMMARY.csv) · [Coherence by market and year](COHERENCE.csv)

## Native and next-session checks

Native NQ used its own earlier observed range and variance on 537 dates from 2018 through October 2020. On 5,636 resolved sides at equal 0.20 ADR H30, the mixture beat the time-changed diffusion by 0.00268 [+0.00079, +0.00457] under adverse labels with modeled pads, and 0.00275 [+0.00085, +0.00466] using trade prices. Both conventions also improved at H15 and H60. The unchanged USTech learned residual had no clear advantage over transferred direct ML in either convention. At H30 the independent padded NQ and CFD agreeing classes were 5,184 of 5,244 common known sides. Padded and unpadded native paths differed on 131 of 5,636 known sides. The continuous native source provides trade prints and uses an off-roll guard. [Native scores](PAIRED_NATIVE.csv) · [Source readback](VERIFICATION.json)

For the next-session check, all four markets' physical laws lost to earlier empirical frequencies for both the coarse first-barrier and terminal labels on resolved rows. USTech had 875 resolved barrier sessions and 42 daily paths admitting either first side. Its first-barrier Brier was 0.6464 physical versus 0.6210 empirical. Its 918 terminal labels yielded 0.6472 versus 0.6300. Daily bounds retained both possible first sides after an inside opening and dual contact. [Next-session scores](DAILY_SCORES.csv)

## Coverage and verification

Static fits used 2013–16, the rehearsal used purged 2017, and the reused development ran 1 January 2018 through 20 December 2021. GBPUSD's primary ruler supported zero training and seven development dates. Its separately qualified Bid-only variant supplied 988 paid-data training dates and 958 development dates with a ruler. USA500 had 100 paid-data fit dates and zero ruler-qualified rehearsal dates. The protocol kept all eligible decisions, absent quotes and ambiguous paths in the ledger. FX labels use paired sided quotes. Index labels use the inherited modeled reference pads. [Ruler and path coverage](COVERAGE.csv) · [Earlier fits](TRAINING.json)

The independent absorbing grid agreed with the bounded Brownian implementation to 0.000486 across 13 fixtures. Fifteen monotonicity and reflection sweeps passed. The source replay recovered 155,970 earlier wave equal-width labels exactly. Feature-prefix checks reproduced quotes and state on truncated source minutes, and model readback verified matched feature counts and rounds. Two logged UTC/scenario repairs occurred before any fit artifacts. The 2022 reserve stayed closed. [Solver audit](SOLVER_AUDIT.json) · [Quote replay](QUOTE_REPLAY.json) · [Readback](VERIFICATION.json) · [Reproduction](REPRODUCE.md)
