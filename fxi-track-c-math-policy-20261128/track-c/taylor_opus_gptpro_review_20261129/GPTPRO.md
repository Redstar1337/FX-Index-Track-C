# GPT Pro review

## Verdict

Accept parking the claim of superior Taylor nomination. Prioritize calibration and a separate probability-coherence check. Both attachments are readable. Their supplied SHA-256 hashes match, the internal and external manifests are byte-identical, and all 39 listed member hashes match.

I checked the reported Brier difference directly:

0.154316544 − 0.154292326 = +0.000024218.

Its simultaneous interval, −0.000205 to +0.000254, includes zero; comparisons against sparse and random nomination also remain unresolved. This supports “no demonstrated advantage,” rather than equivalence or universal failure of interactions. (taylor/PROBABILITY_LEVELS.csv, PAIRED_INTERVALS.csv.)

## Interpretation and limitations

I found no demonstrated implementation error in the selected nomination, label or scoring code. The negative adverse-label intervals describe assignments deliberately unfavorable to Taylor; they do not establish its actual underperformance on unknown outcomes. The target is an either-direction 0.25% entry-price touch within 30 minutes. Quarter-ADR targets, terminal displacement and profit in a prechosen direction are different outcomes. (PROTOCOL.md, labels.py, grade.py.)

Stable contrast signs are credible residual patterns, but correlated market states and equal weighting of configurations can produce them without useful incremental logit-product effects. That is an alternative explanation for failure, not evidence that another nomination variant would succeed. (CANDIDATES.csv, learn.py.)

The clearest probability limitation is shared underprediction. Reconstructing Taylor’s all-issued mean from RELIABILITY.csv gives 37.8144%. Even assigning all 900 ambiguous cases as no-touch leaves 27,583/64,878 = 42.5152% observed events: at least 4.70 percentage points of pooled underprediction. Ambiguity alone cannot explain this. The calibration readback verifies arithmetic, not calibration; pooled calibration and equal-session losses also use different weights.

Economically, Taylor produced −0.865 bp/trade and −3.793 bp/session. However, the fixed HMA side exits after 30 minutes without taking profit at the predicted touch. Each arm’s frozen cutoff permits different participation. This is a valid comparison of those policies, but does not isolate gating value at matched activity. A stronger economic control would include ordinary time/volatility gating under the same earlier-set alert budget, side, exit and costs, alongside cash. (CASH_LEVELS.csv, CASH_INTERVALS.csv, grade.py.)

## Ranked revisits

1. Test one earlier-only calibration correction. The mechanism is shared probability drift or misspecification, a more substantial measured issue than nominee differences.

Use saved probabilities and label bounds for all four arms. Fit one session-weighted, intercept-only logistic correction using resolved 2018 outcomes for 2019; expand through 2019 for 2020 and through 2020 for 2021–20 December. Freeze base models. Compare each corrected arm against its original, and corrected Taylor against equally corrected additive, sparse and random controls.

Primary metric: equal-session paired Brier with adverse ambiguity bounds and simultaneous four-week intervals; log loss is secondary. Stop after this single specification: retain a correction only if its adverse lower bound exceeds zero; retain Taylor’s parked status unless it clears the equally corrected controls. This needs earlier-only calibrator fits, using saved calls and labels. A monotone correction does not itself create direction or improve an unchanged ranked trading policy.

2. Isolate coherence using existing hazard forecasts. This is a genuinely different question from nomination. In context/07_hazard/score.py, isotonic repair and rescaling affect joint log loss, while integrated Brier uses raw direct probabilities.

On saved 2018–20 December 2021 seven-deadline calls and coherent outcome masks, compare one fixed, jointly constrained, Brier-weighted projection with raw direct forecasts, existing isotonic-plus-rescaling, and the matched hazard. Preserve deadline weights, origins and ambiguity handling. This needs no model refit.

Support would be a material score improvement beyond the existing repair; negligible improvement ends the research branch. Ordinary convex projection is the strongest fair coherence comparator. Its mathematical squared-error improvement must not be presented as discovered alpha or a special SAT contribution.

## What to stop

Stop additional Taylor-selector sweeps, learned logical-penalty claims, and expanding the reward/risk geometry grid without new directional evidence. Preserve the confirmed 2022–23 terminal-movement result; keep the examined first-alert timing rule parked. Probability quality has not established tradable side or positive net expectancy. Any selected revision still needs later authorized independent confirmation; 2024 onward remains sealed.

Main missing artifact: the keyed per-call probability/outcome ledger, including ambiguity masks, needed for independent reaggregation.

Inspected: both manifests; Taylor report/protocol, candidate/nomination, probability/reliability, paired/cash and verification files; learn.py, labels.py, grade.py; reward/risk, confirmation, grouping, SAT and combinations reports; hazard report/protocol and selected scorer functions.
