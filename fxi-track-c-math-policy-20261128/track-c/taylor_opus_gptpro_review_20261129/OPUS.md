# Opus review

Both hashes match: ZIP `74c60dde…f55c8`, sidecar `8b27a4b9…f4b5f`.

## 1. Verdict

**The claim is correctly stated and the park decision is right.** No error found. Taylor's +0.000024 Brier gain over additive sits inside −0.000205/+0.000254, and it is *negative* against both sparse (−0.000035) and random (−0.000037) nomination — the honest reading is that residual contrasts nominate no better than a coin draw from the same pool. Nothing in the labels, intervals or seals is mis-sold; the protocol itself pre-states the key caveat ("Reaching either barrier does not choose which side to trade").

**The decision-relevant limitation is that the experiment spent its power on the smallest term in the loss.** I recomputed the Brier decomposition from `RELIABILITY.csv`: arm C's calibration (reliability) component is **0.003808**, i.e. **157× the headline nomination gain**. A single logit intercept shift of **+0.338** cuts it to 0.000478 — removing 87% of it. Under-prediction is monotone across all ten deciles (0.0524→0.0667 at the bottom, 0.9419→0.9851 at the top) and all four years (37.77% mean vs 43.11% observed). This replicates: `context/reward_risk/REPORT.md` shows 48.60% forecast vs 54.05% observed on reach, the same ~5.4pp sign and size. That is a reproducible defect, not fold noise.

**It is economically live, not cosmetic.** The gate is a *fixed probability level* (0.47808 from 2017), so the drift pushed the "upper-decile" overlay to **24,888 / 64,878 = 38.4%** of eligible clocks (24.7% in 2019, 50.4% in 2020) against an intended 10%. The alert was ~4× too loose, and with one-position queueing the trades were then selected by arrival time, not conviction. That is why the cash diagnostic has almost no power to separate arms.

**The alternative explanation for the cash result is friction, not forecast quality.** From the stress delta (0.25 pts/round trip ⇒ 1.2219 bp/session ÷ 4.385 trades/session) I recover round-trip cost ≈ **1.516 bp/trade** (implied level ~8,972; per-year 1.99/1.83/1.34/0.96 bp tracks the index, a good internal check). So every arm has **positive gross expectancy** — A +0.444, B +0.697, C **+0.651**, D +0.732 bp — and loses only because friction is **2.3× the edge**. The side rule is the other half: 2,058 wins / 2,217 losses = 48.14%, ~2.4σ *below* coin flip, against reward_risk's 49.30% side ranker. Side selection is at chance in two independent studies.

## 2. Three worth the time

**R1 — Recalibrate, and make gates percentiles not levels.** *Mechanism:* a monotone map fixes 0.0038 of Brier and restores the intended participation rate. *Comparator:* the frozen uncalibrated arm on identical clocks. *First action:* fit a two-parameter Platt map `a + b·logit(p)` on **2017 reserved resolved clocks only**, apply unchanged to 2 Jan 2018 – 20 Dec 2021; report equal-session Brier, mean |fixed-decile gap|, and the realized flag rate at the recalibrated 90th-percentile gate. *Stopping rule:* adopt if mean |decile gap| falls from 5.34pp by ≥2.0pp with no year worse; retire the static map and move to an expanding-window variant otherwise. *Data:* already-saved calls and labels — **no refit**.

**R2 — Friction-first screen before any further economic study.** *Mechanism:* with edge/friction = 0.43, only horizon, bracket size, selectivity or execution can produce net expectancy. *Comparator:* the same frozen HMA20 side and flagged clocks at k ∈ {31, 61, 91, 181, 361} minutes. *Result:* support only if gross grows at least ~√(k/31) and some horizon's adverse lower bound vs cash clears zero; retire the directional overlay outright otherwise. *Data:* 2018–21 dev dates; needs **new longer-window path construction**, no earlier refits. Note reward_risk's 56-geometry search capped expiry at 60m, so >60m is genuinely unexplored.

**R3 — Keep the separable probability-coherence study parked.** `07_hazard` already shows integrated Brier of −0.000004 to −0.001850 for coherent-path versus matched direct models. The coherence route has already lost on its own metric; don't fund it.

## 3. Stop

- **Interaction nomination as a program** — not just Taylor. Three independent mechanisms have failed on the same additive control: prescribed products (exp 17, −0.000119), SAT clause relations (exp 15, −0.058 log loss), residual contrasts (now). All ~10⁻⁴ or worse against the additive stack's own +0.011511 over the best single family. USTech 5m/30min is additive in these six bits.
- **Any study that expects a two-sided touch probability to choose a side.** It is direction-free by construction; this is a different scientific question requiring signed competing-risk labels, and the one existing attempt got 49.30%.
- First-alert grouping as timing stays parked (−2.43pp, [−4.79, −0.06]).

Keep the distinction clean: movement *probability* is confirmed and improvable (+0.00921 on 2022–23); *side* is at chance; *net expectancy* is negative in four studies for an arithmetic reason.

**Missing artifact that most limits confidence:** the 2017 reserved-forecast calibration table (mean p and observed frequency on 2017 resolved clocks). 2017 was a low-volatility year; without it I cannot say whether a 2017-fit map corrects or under-corrects 2018–21 — that single table decides whether R1 is a one-day job or needs an expanding-window design. Contrary signal worth noting: the 0.10% alert *over*-predicts at the top (80.30% mean vs 75.34% observed), so the map must be fitted per target, not applied globally.

**Inspected:** manifest + sha256, `COMMON_BRIEF.md`, `README_GPTPRO_CONTEXT.md`, `taylor/REPORT.md`, `taylor/PROTOCOL.md`, `PAIRED_INTERVALS.csv`, `PROBABILITY_LEVELS.csv`, `RELIABILITY.csv`, `CASH_LEVELS.csv`, `CASH_INTERVALS.csv`, `FEATURE_SUPPORT.csv`, `NOMINATIONS.json`, and the reward_risk, 07_hazard, 15_sat, 17_combinations, move_confirmation and grouping reports. I did **not** open `CANDIDATES.csv`, `FOLD_CONTRASTS.csv`, `OOF_CELLS.csv`, `SPARSE_COEFFICIENTS.csv`, `VERIFICATION.json`, `CALIBRATION_READBACK.json` or the five `.py` files — so I take the contrast implementation and the readback on trust rather than confirming them.
