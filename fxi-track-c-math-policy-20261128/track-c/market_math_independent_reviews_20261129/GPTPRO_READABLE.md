This text rendering was made from the saved reply. Selected text and table cells are laid out for reading. [Exact capture](GPTPRO_INDEPENDENT.aria.txt)

## Overall conclusion

Ahmed, retain the evidence for forecasting movement; no study yet establishes a profitable tight-stop entry/exit strategy. The most useful first step is to determine whether #17’s surviving additive forecast improves direction conditional on a large move, or mainly improves the probability that any large move occurs.

I read both attachments. Both supplied SHA-256 hashes match, and all 437 inventoried files verify. I reviewed all twenty reports, the Opus reviews, follow-ups, selected protocols/code and aggregate scorecards. Individual forecast rows and market tapes are omitted, so this is not an independent reconstruction of market paths.

### Classification of all twenty studies

“Retain” means a research candidate, not deployment approval.

| IDs | Current assessment |
| --- | --- |
| 01 | Entry/exit rules unqualified across 490,236 clocks and 41,404 matched exit-study positions. |
| 02–03 | Retain movement forecasting: unsigned scale improved 42/42 intraday comparisons; HAR beat EWMA in 8/8 cells for each span/volatility endpoint. Narrow midpoint direction findings remain economically unconfirmed. |
| 04 | Downgrade ADR10 to a minor diagnostic: clean-excursion Brier gain 0.0000288, adverse-label lower bound only 0.00000042. ADR14’s incremental signal failed. |
| 05 | Park incremental AWR14. Beating AWR10 at one checkpoint did not establish improvement over ordinary inputs. |
| 06 | Retain paid-entry barrier outcomes; downgrade the physical initialization advantage after capacity controls. |
| 07 | Retain narrow off-quarter 15-minute timing evidence. Integrated timing and learned expiry did not qualify. |
| 08 | Retain advance-known scheduled-event expansion forecasting, subject to calibration and calendar limitations. No directional trade demonstrated. |
| 09 | Park named-level signals: broader matched comparisons and economics failed. |
| 10–11 | Retain continuous swing geometry (6/8 cells). Park exact Fibonacci (0/56) and native EW specificity; EW had only 35 active-guide clocks. |
| 12–15 | Stop further searches around these named π/e, prime, zeta and SAT implementations. Ordinary or matched alternatives explain or outperform the apparent advantages. |
| 16 | Retain native 5m inputs for slower-clock magnitude forecasts. Coefficient transfer and size-matched directional pooling remain unqualified. |
| 17 | Retain additive forecast candidates in trained USTech and held EURUSD 15m. Extra interactions and tested payoff rules remain unqualified. |
| 18 | Retain observed carry-cost decomposition; total profitability is unresolved. |
| 19–20 | Park learned routing and the repeated-visit momentum flag. Relative posting savings do not establish profitability; the flag qualified in 0/30 primary comparisons. |
Sources: CURRENT/RESULTS_20.csv and the corresponding twenty numbered REPORT.md files. Paths below are relative to CURRENT/.

## What stronger controls changed

#06: At 160/320 rounds, zero of eight tight-H60 comparisons retained positive adverse-label gains for physical initialization. This establishes budget dependence. It does not establish actual harm throughout: only USA500/320 significantly favored direct learning on resolved outcomes. Other geometries lack this larger-budget check. Source: physical_capacity_review/REPORT.md.

#08: Reinstate the calendar finding after the prevalence correction, using +0.02939 Brier [0.01792, 0.04086] across 971 dates, rather than the balanced-sample +0.17230 headline. However, on announcement dates the richer model did not reliably beat earlier event frequencies. Its full-calendar USTech forecast underpredicted expansion by 14.53 percentage points. This forecasts crossing a frozen expansion threshold, not continuous move size or direction. Sources: event_calendar_review/REPORT.md, PAIRED_BRIER.csv.

#17: Convergence preserves additive gains of 0.011503/0.011170 in trained USTech 5m/15m. Withdraw the earlier claim of reliable interaction harm on held USTech 15m: its interval now crosses zero. Held USTech’s additive advantage is also inconclusive. The separate additive 5m payoff book remains −2.007 bp/session. Sources: stack_solver_review/REPORT.md, 17_combinations/BOOK_LEVELS.csv.

## Ranked next steps

### 1. First: decompose #17’s surviving forecast using its saved predictions

Why first: this is a cheap, discriminating check before further model development. The original USTech 5m price model forecast the quiet class at 51.65%, versus 42.53% observed; additive forecast 39.97%. Correcting movement prevalence is therefore a plausible contributor to its gain, although these averages cannot establish how much. Source: 17_combinations/FORECAST_SCORES.csv.

Population and clock: retain all 69,225 scheduled USTech 5m calls, including unsupported cases; 69,148 have graded outcomes across 975 sessions. Use the existing completed-bar inputs at decision T and the original T+1-to-T+31 midpoint target.

Target and benchmark: factor each three-class forecast into:

- m = p up + p down: probability of an absolute move of at least 10 bp.

- q = p up / m: probability of up conditional on that large move.

Decompose log loss using the original weights. Compare additive against the strongest single component and a hybrid retaining additive m but single-model q. This isolates additional directional information without fitting another model. Realized large moves must not become a hindsight entry filter.

Inference and decision: equal-weight sessions with shared 28-day blocks; retain missing-label bounds. Pursue directional replication only if the conditional-direction improvement survives that comparison. Otherwise retain a movement forecast and stop developing this stack as a side selector.

This is a used-date diagnostic, requiring saved per-call probabilities and labels omitted from this ZIP; no new market source is needed.

Strongest counterargument: even improved terminal direction can coexist with an early stop-out. The existing negative payoff book makes that economic objection substantial.

### 2. Conditional on that result: one executable target-before-stop study

Use USTech 5m signals with one declared MNQ execution contract, restricted to the cash session and prespecified hourly opportunities. Information comprises completed bars, lagged ADR14, current spread, volatility and confirmed geometry.

Fix 0.25 ADR14 from the actual paid fill as the primary target, the preceding completed bar’s adverse edge as structural protection, and a 60-minute/session-close expiry. Define admissible stop width beforehand; keep 0.20/0.30 as secondary sensitivities. Score target-first, stop-first and expiry with their actual cash flows. A “clean” maximum excursion is insufficient for this decision.

Benchmark against cash and an ordinary geometry/volatility model given comparable training capacity. Treat #10’s continuous geometry as a candidate input; its forecast improvement has not established economic lift. Sources: 06_physical_probability/PROTOCOL.md, 10_fibonacci/ECONOMIC_INTERVALS.csv.

Require chronological native Bid/Ask, contract identifiers, commissions and defensible latency/gap/slippage treatment. The supplied continuous NQ trade bars cannot establish MNQ execution. Enforce one position, preserve passes and unresolved obligations, and infer from session returns with calendar blocks.

Pursue only if the frozen policy beats both cash and the ordinary rule under costs and stress. Otherwise stop this entry design. Development replay is diagnostic; genuine replication requires non-overlapping, previously unexamined dates.

### 3. For swing research: complete the cost evidence before another model

Reprice #18’s existing GBPUSD three-session policy: the original 158 attempts, including 45 unresolved, initiated one hour before session close using its frozen causal side forecast.

The target is total financed net return; benchmarks are identical-entry always-hold, flatten/reopen and cash. Obtain dated instrument-specific financing, multi-night charging conventions and missing quote seams. Use origin-session returns with blocks covering overlapping positions.

The reported 2.923 bp/calendar-night is incremental headroom versus flattening—not demonstrated absolute profitability. Average signed gaps were −1.022 bp/position. Source: 18_swing/REPORT.md.

Stop further swing-model work if full costs consume the advantage or unresolved paths prevent a credible profitability conclusion. A positive result would justify a separately dated replication, not promotion.

## Alternative priority and reserve prerequisites

A plausible alternative is FOMC trading first. I defer it: 29/31 expansion events do not identify the profitable side or establish stop survival, and calendar increments were uncertain after the 14:05 response. A simple calendar-conditioned movement forecast remains worthwhile. Source: 08_events/REPORT.md.

Before any reserve or prospective evaluation, freeze the population, source, endpoint, model/calibration, action rule, costs, missing-data treatment, multiplicity family and stopping rule; determine sample size from independent sessions/events. Repeated 2018–21 analysis, another feed, and overlapping chart clocks remain diagnostics. No further search among the parked mathematical encodings warrants consuming reserve data.
