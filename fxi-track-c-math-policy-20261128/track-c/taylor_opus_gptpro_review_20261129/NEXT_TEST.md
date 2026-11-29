# Proposed first revisit: earlier-only recalibration

## One question

Can a simple adjustment to the probability level improve the frozen 25-bp, 30-minute USTech touch forecasts through changing years? The first target is reliable movement probabilities. Trading side, holding time and alert budget remain separate hypotheses. This card records Track C's proposed next test; no calibration model was fitted during the review.

## Inputs and method

Use the frozen four arms' keyed probabilities, the existing binary event bounds and the common eligibility mask from the Taylor package. Fit only an intercept in the equation logit(corrected p) = logit(original p) + intercept, separately and identically for all four arms. Fit on resolved clocks, giving each represented session total weight one, using labels whose maturity preceded the scoring year. Fix probability clipping and numerical tolerances before fitting. Use 2018 to predict 2019, 2018–19 to predict 2020, and 2018–20 to predict 2021 through 20 December. Fit no slope, thresholds, seasonal subdivisions or new base models. Retain the original forecasts alongside the corrected ones.

## Comparison and decision

Score ordinary binary Brier, within each session first, then equally over days. Keep all eligible forecasts and both admissible outcomes for uncertain paths. Show resolved, adverse and favorable gains, plus log loss, fixed-decile reliability, absolute forecast level, observed frequency and per-year coverage. Predeclare one family across the four corrected-versus-original comparisons and the three comparisons of corrected Taylor versus the equally corrected alternatives, using shared 28-calendar-day multipliers with 8,192 draws, seed 291129 and a simultaneous two-sided 95% interval. The additive arm is the default baseline. A correction earns further forecast validation only if its adverse lower bound clears zero. Taylor would need to clear all three corrected nomination controls for a claim specific to Taylor. Report effect sizes and intervals even on a failure. End the comparison after this specification.

The 2019–21 outcomes have already informed this research program and this proposal. This replay can screen the method. A subsequent independent claim needs a separately chosen, authorized date window. The USTech 2022–23 terminal-movement and grouped-alert results retain their own exposure history. 2024 onward remains sealed.

## Execution question to keep separate

A monotone recalibration and a comparably transformed threshold retain the ordering and decisions within each fold. For a future workload objective, bind an explicit contact budget, a past-only estimate of the score distribution, treatment of ties and an ordinary time/volatility control. For a future holding-time question, bind a matched entry roster that allows both horizons, the two paid endpoint conventions, one-position overlaps, costs, stressed costs, the eligible-day denominator and unresolved marks before calculating another return.
