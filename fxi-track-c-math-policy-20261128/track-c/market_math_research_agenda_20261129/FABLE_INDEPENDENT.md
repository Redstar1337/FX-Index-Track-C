File tools are disabled this session, so I can't persist session memory — everything is in the answer below instead.

---

# Track C advisory: a 16-experiment discriminating battery

## 1. Triage of the idea inventory

Before designing tests, each idea needs an honest classification, because the three classes are tested differently. A **mathematical identity** is true by construction and contains zero market information — it can only serve as a yardstick. An **empirical regularity** is documented across markets and eras but must be re-measured for your instruments and your cost structure. A **novel conjecture** has no causal anchor or literature support and gets exactly one cheap, pre-registered kill test.

| Idea | Class | Verdict |
|---|---|---|
| Signed-return autocorrelation ≈ 0; absolute-return autocorrelation strong | Regularity (well documented) | Keep — as a conditioning atlas, not a signal. At 1m, apparent negative autocorrelation is largely bid–ask bounce, an artifact that looks like a huge pre-cost edge and is actually the spread. |
| Prior-bar conditioning | Regularity candidate | Testable, but only against a volatility-only control — most "pattern" content is a volatility proxy. |
| Daily/weekly range vs ADR14/AWR14 | Regularity candidate | Your best live lead sits here. Fix the GBPUSD/USA500 sparsity by using the *continuous* fraction-of-range-used, not strict threshold events. |
| Fibonacci retracements/extensions | Conjecture | Your own result (shifted ratios changed 70 of 4,078 decisions) nearly closes this: the specific ratios are irrelevant; only the swing-zone logic could carry information. Test that instead. |
| Elliott waves, "causally confirmed" | Conjecture | Only salvageable as an interaction: geometry × a real causal anchor (news, session open). The anchor likely carries the signal; the wave count likely doesn't. Test the interaction, not the waves. |
| pi, e, ln, primes, zeta zeros | Conjecture, no causal mechanism | Prior studies gave no replicated edge. One terminal test against matched random constants, then retire — but keep the random-constant machinery as your standard placebo generator. That's genuinely valuable. |
| Black–Scholes-style probability of default | Mathematical identity | Excellent transfer, wrongly framed as an edge. Merton's distance-to-default is a first-passage probability of geometric Brownian motion; "probability of stop-out before target" is the same mathematics with the stop as the default barrier. It is the correct *null model* for every probability Track C produces. |
| SAT constraint approach | Method transfer, not a market hypothesis | Sound — but as infrastructure (enumerating the hypothesis space so the multiple-testing denominator is known), not as a rule-discovery engine, which would be an overfitting machine. |

## 2. The evaluation ladder (three distinct claims)

Every experiment reports at exactly one primary level; a signal must climb the ladder in order.

1. **Probability quality**: log loss / Brier score and reliability curves against two baselines — climatology (unconditional frequency) and the GBM first-passage identity. A feature has probability content only if it beats *both*.
2. **Directional skill**: AUC or hit rate against the drift-adjusted base rate. Calibrated probabilities can exist without direction (pure volatility information) — that is still useful for sizing and barrier geometry.
3. **Net strategy value**: expectancy after spread, slippage, swap/financing and turnover. Skill at 1m with edge smaller than cost has zero value; this level kills most fine-timeframe ideas and that is its job.

---

## 3. The experiment battery

Common scaffolding for all sixteen: features are computed strictly at decision time (timestamp-audited, no repainting swing points); the default target is a **triple-barrier first-passage label** — hit the favorable barrier at +a·ATR before the adverse barrier at −b·ATR within T bars, with timeout as an explicit third outcome (this handles stopping/censoring natively); validation is purged walk-forward with an embargo at least as long as the label horizon, because overlapping first-passage labels are serially dependent.

### Group A — Yardsticks (measurements, not strategies)

**1. Return-memory atlas.** *Class:* regularity measurement. *Observable:* last k signed returns and last k absolute returns per timeframe (1m, 5m, 15m, 1h, 4h, D) and per session. *Target:* next-bar sign and magnitude. *Control:* stationary-bootstrap bands (textbook ±1.96/√N bands are invalid under fat tails and volatility clustering); for signed autocorrelation, shuffle signs while holding absolute returns fixed. *Supports:* any timeframe/session cell where signed autocorrelation escapes the bootstrap band — that cell becomes a hunting ground. *Kills:* all cells inside bands — then no linear directional memory exists and later experiments must rely on nonlinear/state conditioning. *Level:* probability quality only. Flag any 1m "edge" against the half-spread before believing it.

**2. GBM first-passage calibration map (the Merton transfer).** *Class:* identity used as yardstick. *Observable:* decision-time volatility estimate (EWMA or ATR-based) plus barrier geometry. *Target:* realized triple-barrier outcomes and hit times. *Control:* the closed-form driftless-GBM probabilities themselves — e.g., for symmetric barriers the identity says the favorable-first probability is exactly ½ regardless of volatility; hit-time distributions follow inverse-Gaussian shapes. Simulate GBM paths driven by your own volatility estimates as the null world. *Supports:* stable, era-consistent calibration gaps in specific market/timeframe/session cells — the gap map tells every other experiment where to look. *Kills:* nothing can "fail" here, but if gaps are unstable between 2013–17 and 2018–21, that is program-level evidence that no stable deviation exists to exploit. *Level:* probability quality.

**3. Hazard-of-exit model (timing).** *Class:* regularity candidate. *Observable:* entry features plus bars elapsed in trade. *Target:* cause-specific hazards for target-hit vs stop-hit vs timeout (competing risks). *Control:* the inverse-Gaussian hazard implied by experiment 2's null. *Supports:* conditional hazards that diverge from the GBM null out-of-sample, which directly yields time-stop rules and answers the "timing" quarter of your question. *Kills:* elapsed time carrying no information beyond the barriers. *Level:* probability quality, then value via improved exits.

### Group B — Range-state conditioning (your strongest territory)

**4. ADR14 consumption, continuous form.** *Class:* regularity candidate. *Observable:* f = (today's high−low so far)/ADR14, price's position within today's range, time of day. *Target:* probability the day's range extends by at least x·ADR14 more (this is the **size** estimate), and favorable-first probability for symmetric barriers. *Controls:* two serious ones — (a) pair today's f with a random same-weekday day's outcome (breaks the link, keeps seasonality); (b) replace ADR14 with a stale-window ADR (computed from t−20 to t−6) and with ADR56 — if stale or long windows work equally well, the feature is generic volatility level, not recent range state, and "14" deserves no reverence. *Supports:* a monotone, calibrated f-to-continuation/reversal relation that holds in both development eras. *Kills:* flat or era-unstable relation. Continuous f plus hierarchical pooling (experiment 14) is the designed fix for sparse strict-ADR coverage on GBPUSD and USA500. *Level:* probability quality → value.

**5. AWR14 weekly analogue for swing.** Same design one level up: fraction of AWR14 consumed by each weekday, targeting whether the week's extreme is already in place and the direction of any extension relative to the weekly open, with weekday-matched shuffle as control. This is the natural engine for multi-session holds. Support/kill mirror experiment 4.

**6. Confirmation of the symmetric-range favorable-first lead.** *Class:* regularity candidate — your only currently-positive result, found on *reused* 2018–21 data, so it must be treated as hypothesis-generating until confirmed. *Design:* freeze the exact conditioning cells that improved; run them once, pre-registered, on 2013–17, which is quasi-fresh *for this specific hypothesis* if it was never evaluated there. *Control:* the GBM identity (symmetric barriers → ½), plus the neighboring cells you did *not* flag, as placebo cells — the flagged cells must beat their neighbors, not just ½. *Supports:* same-sign deviation from ½ of comparable magnitude. *Kills:* sign flip or shrinkage into the placebo-cell distribution — in which case the 2018–21 improvement was selection on reused data. *Level:* probability quality, with a pre-computed cost gate for value.

### Group C — Geometry and waves

**7. Prior-bar patterns vs volatility-only.** *Class:* regularity candidate. *Observable:* last 1–3 bars encoded in ATR units (body, wicks, close location, sign). *Target:* triple-barrier label. *Control:* a nested model using only the unsigned/volatility components of the same bars — the pattern claim survives only if sign geometry adds skill beyond volatility; plus the same encoder on amplitude-adjusted surrogate series. *Supports:* out-of-sample log-loss/AUC improvement over the volatility-only model surviving FDR. *Kills:* no increment — patterns were volatility in costume. *Level:* probability → direction.

**8. Retracement zones vs distance-matched random zones.** *Class:* conjecture, mostly pre-answered by your 70/4,078 result. *Observable:* price entering a fixed-rule, non-repainting band (38.2–61.8% of the last confirmed swing). *Target:* favorable-first toward swing resumption. *Control:* 200 placebo bands of identical width placed at retracement depths drawn uniformly from 15–85%, matched on distance-from-price and prevailing volatility; score the real band's percentile. Add round-number bands as a rival attractor. *Supports:* real band above the 95th percentile of placebos in at least two markets. *Kills:* median percentile — then retire Fibonacci as geometry and test whether bare swing logic (any pullback into the prior impulse) has content on its own. *Level:* direction.

**9. Elliott waves × causal anchor.** *Class:* conjecture. *Observable:* a mechanical zigzag wave state (fixed ATR threshold, no repaint) plus a binary flag: did a scheduled macro release or session open fall inside the impulse leg? *Target:* continuation probability. *Controls:* (a) same wave states on surrogate series (geometry placebo); (b) anchor flag reassigned to random non-event times (anchor placebo). *Supports:* a significant wave-by-anchor interaction out-of-sample that the anchor placebo destroys. *Kills:* geometry alone equals geometry-plus-anchor equals placebo. The likely and useful outcome is that the anchor carries everything — which converts "Elliott" spending into calendar spending. *Level:* direction.

### Group D — The number-theory tombstone

**10. Constants battery, one shot.** *Class:* conjecture family (pi, e, ln grids; prime-numbered bar counts; zeta-zero spacings mapped to time or price grids). Each member must first be written down as a decision-time observable — if it can't be, it isn't a hypothesis. *Target:* any standard label. *Control — the part worth doing well:* the identical construction with the constant replaced by matched randoms: primes vs random integer sets of equal counting density (Cramér-model sets); zeta-zero spacings vs both GUE-matched and Poisson spacings (if zeros beat Poisson but not GUE, the "signal" is spacing rigidity, not zeta); pi/e digits vs random digit streams. *Supports:* the real constant above the 95th percentile of its 100+ random twins in ≥2 markets and both development eras. *Kills:* anything less, and given your prior nulls, that is the expected outcome. Pre-register this as terminal: one budget, no second chances — and keep the matched-random generator as the lab's permanent placebo library. *Level:* probability quality.

### Group E — Causal anchors and sessions

**11. Scheduled events vs pure time-of-day.** *Class:* regularity (documented). *Observable:* time-to-next scheduled release and event class (NFP, CPI, FOMC, BoE/ECB), known days ahead. *Target:* probability of range expansion ≥ x·ADR14 within h hours; pre-event compression. *Control — the serious one:* a time-of-day-only seasonality model, because releases sit at fixed clock times and a naive event study merely rediscovers the intraday seasonal. The event model must beat the seasonal model specifically by separating event days from non-event days at the same clock time. *Supports:* calibrated expansion uplift out-of-sample. *Kills:* indistinguishable from seasonality. This experiment also supplies the anchor flags for experiment 9. *Level:* probability (volatility), with size content.

**12. Overnight/intraday decomposition for the indices.** *Class:* regularity (the overnight drift premium in US equity indices is documented but era-dependent). *Observable:* session clock only. *Target:* sign and size of close-to-open vs open-to-close segments for USA500 and USTech; conditioning rule for whether a swing position should be held through the night. *Controls:* calendar shuffle, and EURUSD as a structural placebo (no cash-session mechanism of the same kind). *Supports:* overnight premium that survives CFD financing, dividend adjustment and weekend gaps across both development eras. *Kills:* post-cost value ≤ 0 — note this is a value-level claim from the start, because financing directly offsets the premium. *Level:* net value.

### Group F — Transfer and pooling

**13. Timeframe transfer.** *Class:* structural question for the whole program. *Design:* train the experiment-4/6/7 models at 1h with all features in ATR-normalized units and barriers in volatility units; test zero-shot at 15m and 4h against natively trained twins. *Supports:* zero-shot retaining at least half of native skill — scale-invariance approximately holds, pooling across timeframes is justified, and small-sample daily models may borrow intraday strength. *Kills:* near-zero transfer — then each timeframe is its own market and every result must be re-established per timeframe (expensive but important to know early). Expect transfer to degrade near session boundaries, where clock time and volatility time diverge most.

**14. Cross-market pooling.** *Class:* structural. *Design:* one hierarchical (or market-embedding) model across EURUSD, GBPUSD, USA500, USTech vs four per-market models, evaluated specifically on the sparse cells (GBPUSD/USA500 strict range states). *Supports:* pooling wins where data are thin without losing where data are rich. *Kills:* pooling hurts everywhere — markets are idiosyncratic and sparsity must be solved by relaxing thresholds (continuous f) instead.

### Group G — Infrastructure experiments

**15. SAT-enumerated hypothesis registry.** *Class:* method transfer. *Design:* encode the Track C rule grammar as constraints; the solver enumerates all non-equivalent, non-contradictory, full-coverage rule sets *before any testing*, fixing the exact multiple-testing denominator N. Run all N on development data under FDR control; separately run the same grammar on surrogate data to get the null distribution of "survivor counts." *Supports:* real survivors significantly exceeding surrogate survivors — the grammar has content beyond chance. *Kills:* equal counts — the grammar is empty and no individually "significant" rule from it should be trusted. This converts the SAT idea from conjecture into the program's pre-registration backbone.

**16. Cost gate and minimum tradable timeframe.** *Class:* accounting, pre-registered so it can't be bent later. Fix a cost model per market (effective spread + slippage for EURUSD, the wider GBPUSD spread, index CFD spread + overnight financing + weekend gap treatment: a gap through a barrier fills at the open, not at the barrier — build this into the swing labels). For each surviving signal, compute breakeven edge per timeframe: required probability edge ≈ round-trip cost divided by barrier distance. *Supports/kills per signal:* require edge ≥ 2× cost. Expect this to eliminate nearly everything at 1m (barriers of a few pips against ~0.2–0.6 pip round-trip costs demand implausible probability edges) and to push the economic center of gravity to 15m-and-coarser and swing — consistent with your finding of no economic lead from early 5m/15m entries, which argues for spending effort on holding/exit (experiments 3, 5, 12) rather than entry refinement.

---

## 4. The first three experiments, ranked (all cheap, all on existing data)

1. **Confirm the symmetric-range favorable-first lead on 2013–17** (experiment 6). It is your only positive result, it was found on reused data, the confirmation is a single pre-registered run with placebo cells, and its outcome redirects the whole program either toward or away from range-state conditioning.
2. **Build the GBM first-passage calibration map** (experiment 2). Mostly closed-form, no fitting, and it is the yardstick every subsequent probability claim is measured against. It also honors the private-credit intuition in its correct role: the Merton machinery as null model, not signal.
3. **The return-memory atlas with bootstrap bands** (experiment 1). A few days of work; it tells you which timeframe/session cells can possibly support momentum or mean-reversion and flags the 1m bid-ask-bounce trap before it wastes anyone's time.

If morale or attention is being drained by the number-theory thread, the constants tombstone (experiment 10) is a legitimate fourth: cheap, terminal by design, and it leaves behind a reusable placebo library.

## 5. One coherent ML framework

A single pipeline, four heads, so probability, direction, size and timing are outputs of one system rather than four projects:

- **Data layer:** bars 1m–D; all price features in ATR units, all range features as fractions of ADR14/AWR14; session, weekday and calendar-event features; strict decision-time audit.
- **Label layer:** triple-barrier first-passage with volatility-scaled barriers; outcomes = favorable, adverse, timeout (censored), with gap-through-barrier fills at the open for swing labels.
- **Model layer, in escalation order:** climatology → GBM closed form (both are baselines, not models) → regularized logistic regression → gradient-boosted trees with monotonic constraints wherever the hypothesis implies monotonicity (e.g., more ADR consumed → lower extension probability). No deep networks until the tabular models show repeatable skill. Heads: P(favorable first) [probability + direction], quantiles of maximum favorable/adverse excursion [size], discrete-time competing-risk hazard [timing], P(timeout) [no-trade].
- **Validation layer:** purged walk-forward with embargo ≥ label horizon; era protocol — 2013–17 for development and the pre-registered confirmations above, 2018–21 explicitly marked "reused, hypothesis-generating only," 2022+ touched exactly once, at the end, by the survivors of the whole battery, with the survivor list written down before the run.
- **Multiplicity layer:** experiment 15's enumerated registry fixes the denominator; Benjamini–Hochberg FDR (q ≈ 0.10) across the battery's primary endpoints, one endpoint per experiment; deflated Sharpe ratio or a White/SPA reality check for any strategy-level claim.
- **Decision layer:** calibrated probability → capped fractional-Kelly size → experiment 16's cost gate → turnover gate.

## 6. The honest bottom line

Track C currently holds one live empirical lead (range-state/favorable-first), one excellent identity wrongly hoped to be an edge (the Merton transfer — promote it to official null model), one conjecture your own data has nearly killed (Fibonacci ratio values), one conjecture that reduces to calendar effects if it reduces to anything (Elliott), and a number-theory family whose best remaining contribution is as placebo machinery. The battery above is designed so that within roughly three cheap experiments you know whether the one live lead is real, and every later claim is measured against a null model you can derive with pen and paper.
