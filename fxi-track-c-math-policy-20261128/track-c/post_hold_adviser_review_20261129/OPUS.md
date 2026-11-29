# Opus review

Verified: ZIP and manifest SHA-256 match the brief exactly, and all 28 members' SHA-256 match `MANIFEST.json`. Read in place with a one-shot reader; no extraction, no 2024+ anything. Bodies of referenced child files (`GEOMETRY_SEARCH_2019.csv`, `DECISIONS.parquet`, `FROZEN_SETTINGS.json`, adr_leg `ECONOMICS.csv`) are not in the packet, as `README_GPTPRO_CONTEXT.md` states; their custody is fixed by the `source_deliveries` hashes.

---

# Recommendation

## 1. What to do first

**Test whether a side-agnostic breakout bracket, gated by the already-validated movement forecast, clears its round-trip friction — and pre-commit to closing the fixed-horizon direction if it does not.**

The decisive thing I found is not in any single report; it is arithmetic across four of them. Every losing book loses approximately its costs, and gross-of-cost expectancy per round trip is positive but too small:

| Book (USTech) | Trades/session | Gross bp/trade *(my derivation)* | Friction bp/trade |
|---|---:|---:|---:|
| adr_leg 5m structural **break** | 1.25 | **+1.26** (1.573 ÷ 1.25) | ~1.44 |
| latest Taylor 30m | 3.65 | +0.59 (2.136 ÷ 3.65) | 1.76 |
| latest Taylor 90m | 1.94 | +1.00 (1.944 ÷ 1.94) | 1.76 |
| 07_hazard fixed-60 | 4.75 | ≈0 (net −1.76 ≈ friction) | ~1.4 |

Two consequences follow, and both are new information for the decision:

- **Cutting trade count cannot fix this.** If gross/trade < friction, fewer trades drive net toward cash from below, never above. The holding study is the empirical confirmation: friction 6.443 → 3.423 bp/session, net −4.307 → −1.479, still below cash, and gross *movement* fell 2.136 → 1.944. Holding-time and exit variants are therefore closed on arithmetic, not just on evidence.
- **The only lever left is gross per round trip**, and the best gross in the corpus belongs to the one mechanism where *the market picks the side* — the break entry, +1.26 bp/trade, roughly double the HMA-side books. Direction has been at chance five separate ways (49.25%/49.30% in `historical/reward_risk`, 50.41% EURUSD and 0/4 cells in `agenda/01_setup_free` over 490,236 clocks, 0/30 in `20_repeat_visit`, refit-fragile "profitable short" in `historical/replication` with 285 USTech shorts at −4.284 bp). Stop trying to choose a side.

So the untested combination is: break-triggered entry (no side forecast, no learned action model) × the movement gate that **passed a pre-registered out-of-sample hurdle** (`historical/terminal`: +0.00921 Brier vs registered minimum 0.00374 on 35,020 forecasts in 2022–23).

**Closest failed predecessor:** the adr_leg auxiliary experiment — break policy plus learned *attainment* forecasts, 0/30 configurations. Mine differs in two ways that matter: it uses the *either-direction magnitude* forecast (the only one with out-of-sample validation) rather than attainment forecasts (whose signal is ~zero: `agenda/04_remaining_adr` gain 0.0000288, adverse lower bound +0.00000042), and it has **no learned action model**, so there is no selection channel.
**Closest successful predecessors:** `historical/terminal` (+0.00921, passed) and `agenda/08_events` (+0.17230 [0.09666, 0.24794]).

### Runner-up
**FOMC 14:00 window, same bracket.** Largest effect anywhere in the packet: USTech first five minutes average **30.40 bp on event dates vs 7.65 bp ordinary**, 14:05–14:25 range **40.49 vs 17.00 bp**, flag known by 09:45. But ~8 days/year and only 31 forward events; with per-event dispersion of ~30 bp the standard error is ~5 bp, so a null is near-certainly inconclusive. Keep it as a confirmatory special case, not the primary.

## 2. Specification (first choice)

- **Information at decision time:** quotes through the minute starting at T−1 only — the frozen model's exact information set, already reproduced in the terminal study. Frozen 2013–16 fit, 66.89% threshold selected on 2017. Nothing is fitted on the evaluation data.
- **Instrument and clock:** paired JForex USATECHIDXUSD CFD, minute opens, buy at Ask / sell at Bid, existing XNYS cash clock, the established 71 decisions per session (09:35–15:25 NY).
- **Action — one pre-registered geometry, no sweep.** Resting stop-entries at the T+1 opening midpoint ± 0.05 lagged ADR14; first touch fills, the other cancels; target +0.20 ADR14 from the fill; protective stop at the opposite entry level (0.10 ADR14 risk); expiry at the T+31 opening, matching the label horizon. One position at a time. *A sweep is forbidden:* `historical/reward_risk` searched 56 geometries, and its winner rested on 27 trades over 8 dates and then lost 1.37 bp/trade forward.
- **Trade set:** the **1,271 grouped first-in-run notifications** already sealed for 2022–23 (2.57/session, 35-minute separation ≥ the 30-minute horizon, so windows do not overlap by construction). This answers the question `historical/terminal` itself left open — "whether an alert this frequent is useful."
- **Matched ordinary control:** the identical bracket at the **6,288 already-built same-session, same-half-hour-band unflagged clocks** (`MATCHES.parquet`), plus cash, plus bracket-at-every-clock. The band-matched control is primary, because `historical/grouped` found alerts fire at *slightly worse* times than band neighbours (−2.43 pp [−4.79, −0.06]) — evidence against my own proposal, which is exactly why cash alone would be too weak a comparator.
- **Costs/overlap/missingness:** both legs cross on trigger; 0.375 pt aggression + 0.305 pt commission per side, stress +0.125; gap-through priced at the next opening. Block-bootstrap over the same 27 four-week blocks. All 494 full sessions enter the denominator including the 3 with no notification. Missingness in the existing ledger is negligible (1,271/1,271 and 6,287/6,288 resolved). The **one new missing-data channel is intraminute ordering** — both entry levels, or stop and target, touched inside one minute. Assign adversely and report the count.
- **Advance:** gross ≥ ~1.8 bp per round trip, net above cash with a positive simultaneous lower limit under normal costs, positive in both 2022 and 2023, and net ≥ the band-matched control. Then pre-register once and open 2024+ — one shot.
- **Stop:** net below cash at the point estimate under normal costs, or the adverse-assigned ambiguous-trigger share above ~10% of fills (uninformative), or the (bracket − cash) upper limit below zero. Then close the fixed-horizon target/stop direction, retain the movement forecast as a benchmark only, and treat a different payoff vehicle (where magnitude is priced directly) as the only remaining route.
- **Forecast-only status:** the gate's decision is binary — *arm the bracket this window or stay flat*. Note that no other decision is currently available to it: sizing or vetoing requires a profitable directional book, and every book in the packet is negative, so "use the movement risk to size" is worthless today. This test is the only way to attach a decision to a forecast that has otherwise passed everything asked of it.

### Earliest cheap check that can kill it — do this before anything else
A join of two **existing** completed-study ledgers, no new quote reads, no new exposure: take the adr_leg USTech 5m break book (1,221 priced trades, 2018–21) and split **gross** bp/trade by quintile of the frozen movement forecast at the same clocks. If the top quintile's gross is not materially above the pooled +1.26 bp and reaching ~1.8 bp, stop — the gate adds nothing to the only mechanism with positive gross, and nothing downstream can rescue it. A second line of the same check: report the triggered-then-target-before-stop rate against the break-even, which is **≈36%** nominal at 2:1 with ~1.6 bp friction and **≈42%** after the realized-payoff haircut measured twice in the packet (1.46× on nominal 2:1; 3.42× on nominal 6:1).

## 3. Inputs, exposure, and what I would stop

**Already exists** — frozen additive model and 66.89% threshold; the hashed 2022–23 issued-forecast file and 35,074-clock roster (494 sessions); `DECISIONS.parquet` (1,271 notifications) and `MATCHES.parquet` (6,288 controls), both independently reproduced; dated 2022–23 Bid/Ask minute files; lagged ADR14; the cost model; the one-position book simulator; the 27-block bootstrap. **No new vendor data, no new instrument, no options.**

**Needs proof before issuing** — (i) lagged ADR14 support on every notification date, since adr_leg warns a missing day or unverified exception can void the following 14-session scale; (ii) a written intraminute-ordering convention and its ambiguous share; (iii) full T+1…T+31 minute coverage including session-close curtailment. My ADR14 ≈ 180–200 bp figure is **inferred** from reward_risk's 17.26/11.85 bp winner/loser at 0.10/0.05 ADR — verify it from the ADR series before registering.

**Exposure and selection** — 2019 through 20 Dec 2021 and 2022–23 are all previously opened; the bracket endpoint is new but the paths are not blind, so a positive result here is **development-grade**, not confirmation. 2024+ is the only clean reserve and I did not touch it. The model and threshold were frozen before 2022, which is the one genuinely unexposed element.

**Label discipline** — four distinct labels are in play and must not be pooled: 25 bp intrahorizon touch in 30 min (latest), 10 bp absolute *terminal* move in 30 min (terminal, 2022–23), target-before-stop from a *paid chosen-side* entry (reward_risk / 04 / adr_leg), and my new one, target-before-stop from a *triggered breakout* fill. The first two are **availability** statements that allow round-trips; the last two are **signed-profit** statements. The abundance result — 79.7% of USTech sessions contained a clean quarter-ADR leg — is availability only; the same study shows 534 of 777 such days had no registered action at all, which is why I am changing the trigger family rather than the forecast.

**What I would stop now, independent of the above:** holding-time and learned-exit variants (closed by the arithmetic above plus 41,404 matched positions and +0.039 bp/trade [−1.290, +1.369]); side-selection search on this feature set; recalibration variants (the additive correction's adverse lower limit is −0.000963, negative in 2019 and 2021, with the entire gain concentrated in 2020 — `latest/calibration/ADVERSE_INTERVALS.csv` shows all four arms `adverse_lower_positive=False`); and nomination/named-mathematics work (Taylor +0.000024 [−0.000205, +0.000254]). I would also leave `07_hazard`'s off-quarter timing lead (+0.00324, +0.00321, adverse lower limits positive, confirmed on native NQ) parked as a *forecast* lead only — its own economic test lost 0.857 bp/session and the integrated gains are negative.

## Track B overlap to coordinate — three items

1. **Cash-opening band.** The confirmation schedule starts at 09:35 NY, inside Track B's frozen cash-opening study. I propose excluding 09:35–10:00 from my primary and reporting it separately. Independently justified: the latest study found the volatility feature unavailable on **all 4,156** first-half-hour eligible clocks, and `04_remaining_adr` shows the first session third behaves differently (definite clean rate 5.91% vs 2.92%/3.06%).
2. **Fed calendar.** My runner-up would read `fxi-owner-replay-and-fed-calendar-20261128/track-b`, which is B's directory, and B already owns the −0.72 bp/event FOMC continuation result. Settle ownership before that runs.
3. **S&P vs Nasdaq decomposition is B's** and I deliberately use no USA500 feature. Worth a note the other way: if B establishes that Nasdaq-specific movement is separable, the natural follow-up is whether the breakout's gross concentrates there — a Track B input to a Track C test, not a Track C action.

**Why not simply pause.** I considered recommending a stop outright; roughly thirty registered economic contrasts have failed and the honest prior is low. I did not, for one specific reason: the shortfall is quantified at ~0.2–0.6 bp per round trip against a mechanism whose gross is +1.26 bp, and the gate being proposed is the only forecast in the corpus that survived a pre-registered out-of-sample test. That is a narrow, named gap rather than an open-ended search — and the cheap check closes it in one ledger join either way. Frame this explicitly as the **designated last test** of the fixed-horizon direction, with the stop rule written down before it runs.
