# Eighteen experiments for FX/index market mathematics

**Start with three decisions.** Can the earlier probability forecasts select a profitable side once initial protection is equal? Does current range consumption add anything after controlling for volatility, clock and location? Can a physical first-passage model calibrate target, stop and expiry probabilities better than a simple empirical table?

The first question builds on frozen early-entry cash flows. The other two give every later idea a fair benchmark. Track C, Fable and GPT Pro produced independent proposals before the A/B resources were integrated. The research inventory contains 18 distinct experiments and distinguishes what has been measured from what is proposed. [Experiment registry](EXPERIMENTS.csv) · [Independent proposals and A/B contribution](ADVISERS.md)

### What earns the next research budget

1. **Experiment 1, the probability-to-payoff gap.** Begin with the existing EURUSD and USTech 5m/15m ledgers, then add the genuinely new matched equal-risk task. The old USTech 5m forecast chose the successful side on 65.8% of clocks with exactly one retrospectively successful side. Simply choosing greater room to the stop scored 66.5%. This comparison isolates directional information from the extra room one side had to survive.
2. **Experiment 4, range remaining.** The local volatility band in Experiment 3 is an existing benchmark. The earlier-sample check found 40.8% of gradable EURUSD days and 38.8% of weeks exceeded their preceding 14-period average. Ask how much additional range remains at a tradable decision, given range used and time left. Compare with the identical model omitting the 14-period ratio.
3. **Experiment 6, the credit-inspired barrier model.** Use distance, volatility and time to estimate target first, stop first and neither. Test against the direct historical frequency at the same geometry and cost. It can earn a place as a calibrated yardstick even if trading on it fails.

Experiment 2's descriptive stage is complete. On 5m bars across all four markets the signed lag-one correlations lay between −0.052 and −0.007. Absolute-return correlations lay between +0.277 and +0.328. The intraday clock and volatility clustering both matter for interpreting the size result. These correlations carry no assumption that a trade can overcome spread and fees. [Measured facts and source support](FACTS.md) · [Facts chart](MARKET_FACTS.png)

### Common trading question

For each side of a completed chart bar, estimate fill probability, target-first/stop-first/no-hit probabilities, time to outcome, and conditional return quantiles from the attainable sided fill. Standardize the log distance to each boundary by forecast cumulative volatility over the known horizon. A physical diffusion, then a calibrated discrete-time hazard, then a small tree correction all compete against the same ordinary controls. The payoff model can choose long, short or pass once branch-wise costs are included. A geometric constant receives predictive credit only if replacing it with a comparable ordinary value changes a decision or improves a held-out forecast. [Mathematical framework, worked break-even example and execution rules](FRAMEWORK.md)

For the initial intraday packet, nominate 5m decisions and a common 60 elapsed-minute endpoint capped at session flatten, with 15m measured on the overlapping clocks. A proposed equal-geometry task uses symmetric log barriers sized from 0.20 ADR. The protected clean-path task retains its own known stop and 0.20/0.25/0.30 probes. For the swing packet nominate one-, three- and five-session outcomes, with five sessions as the primary holding horizon. These are design choices to freeze before scoring, and the 0.20–0.30 range remains an illustrative probe. At a daily decision ADR comes only from previously completed sessions. At an intraday decision any higher-timeframe context is as of the last complete bar.

## Priority experiments and forecasting baselines

**1. Can the clean probability identify the profitable side?**  
EURUSD and USTech 5m first, 15m transfer. Start with the four frozen early-entry forecast and cash ledgers. Attribute probability gains to movement, side, payoff if correct and execution costs. Then give both sides equal ex-ante target and stop widths on the same clocks, normalized by past volatility and priced from each actual sided fill.

Compare the old unequal-stop task, equal geometry, the model's own symmetric probabilities, a distance-only table and a price model. Match activity, holding horizon and costs. Score all clocks, then the net book. Advance direction only if it wins the equal-risk side test. Retain a movement-only result as a timing or risk forecast if cash utility fails. Measure paired net bps per eligible session under unchanged entries and exits, with equal-width directional loss as a separate diagnostic.

**2. Do prior bars predict signed returns or mainly their magnitude?**  
1m–1D on supported clocks. Fit lagged signed returns to terminal signed return and lagged absolute returns to magnitude. Test one frozen sequence of bodies, wicks and close locations against its aggregate return and variation.

Use midpoint and executable sides, time-of-session, volatility, and a same-lag direction model. Shuffle signs within matched regimes and shuffle sequence order while holding summary statistics fixed. Require chronological gain in direction or distributional loss after the clock controls. A magnitude-only gain advances the scale forecast. The completed lag-one census is descriptive. Measure signed-return sign log loss against the price and clock model. Report absolute-return error separately.

**3. What is the best ordinary range and volatility forecast?**  
Intraday sessions and daily/weekly components. Predict future range quantiles and realized variability from prior volatility, hour, and completed daily/weekly components. Compare log-scale and exponential-decay fits with rolling-window fits.

Use the existing symmetric local band, time-slot empirical quantiles and a comparable multi-horizon volatility regression. Keep the price units, horizon and tuning budgets identical. Retain the more accurate, calibrated band by interval score or quantile loss plus coverage. An equivalent log-base or half-life reparameterization earns no separate credit. Measure proper interval score of the central 80% range band and its empirical coverage.

**4. How much range remains after part of ADR14 is used?**  
NY17 FX and XNYS cash starts and intraday checkpoints. Use range-so-far / lagged ADR14, distance to each current extreme, time left and side. Predict further extension, terminal return and target-before-stop from the attainable fill. The 0.20, 0.25 and 0.30 ADR sizes are probes.

Compare the same time, location, volatility and spread without the ratio. Compare ADR14 with prespecified 10/20-session means and a rolling range percentile. Score quiet days too. Advance if the ratio improves remaining-range forecasts over the full ordinary control. Claim directional or economic value only on their separate scorecards. Measure Brier loss for a further one-sided 0.25 ADR ordinary passage before the known stop or horizon, on all registered clocks.

**5. Does AWR14 add information beyond daily range and weekday?**  
1h, 4h and 1D decisions with 1–5-session horizons. Use the last 14 complete trading weeks, elapsed weekdays and week-to-date extrema to forecast remaining weekly range and barrier passage. Grade weekly rows once before sampling intraday decisions.

Compare with ADR-only, daily/weekly volatility, same weekday and empirical weekly quantiles. Keep primary and alternate source views separate and use calendar-week inference. Retain only with enough independent weeks and incremental skill. Begin with EURUSD. GBPUSD Bid-only and USTech alternate rulers are explicitly separate sensitivities. Measure pinball loss for remaining weekly range at a predeclared upper quantile, evaluated once per eligible week and weekday checkpoint.

**6. Does a credit-style distance-to-barrier model calibrate?**  
5m and 15m first, then daily if source-supported. Compute upper/lower distance in expected-volatility units. Predict target first, stop first, neither by H and hit times using a finite-horizon diffusion under the physical measure. Compare terminal threshold probability separately.

Use zero drift, one predeclared shrinkage drift, matched empirical first-passage frequencies and a fat-tailed empirical-innovation path model. Apply identical observation and fill rules. A stable improvement over the same-input empirical geometry model earns modelling priority. Poor tail or timeout calibration leaves the diffusion as a diagnostic benchmark. Measure multiclass Brier loss for upper first, lower first or no hit by H on common risk geometry.

**7. Does learned event timing change a worthwhile decision?**  
Intraday and multi-session after the first-passage baseline. Fit discrete competing-risk hazards from distance, time elapsed without a hit, remaining time and volatility. Test signal expiry. Compare hold or exit only on entries that previously earned their gate.

Compare empirical cause-specific hazards and fixed-horizon probabilities on the same clocks. Compare actions on the same initial fills, protection and exposure. Grade failures, timeout and incomplete paths. Advance calibrated timing if it improves proper event-time scores. Advance an expiry or exit policy only if its paired net effect survives costs, missingness and multiplicity. Measure integrated event-time Brier score and the matched net value of an expiry decision.

## Events, price geometry and mathematical specificity

There is an empirical reason to test ordinary price levels first. Osler found clustering around round exchange rates in orders at a large FX bank. That supplies an ordinary comparator for any stronger claim about exact Fibonacci or wave levels. [Original FX order study](https://www.newyorkfed.org/research/staff_reports/sr125)

**8. Do scheduled releases or the opening gap change the forecast?**  
Before and after dated FX and index events. Use only the release time and event class published before a decision. Once trading reopens, use the observed gap. Forecast expansion, first barrier and tails.

Match weekday, clock, volatility, distance and spread to non-event dates. Use only point-in-time releases for any surprise variable. Compare a jump component with an equally flexible heavy-tailed control. Retain an event increment only with verifiable historical event clocks and conditional lift. A generic London/New York open effect belongs to the clock baseline. Measure Brier loss for a preregistered range expansion after a scheduled event, relative to matched non-event clocks.

**9. Do ordinary levels attract reversals or breakouts?**  
Intraday and swing with known day/week extrema. Measure signed distance and approach speed to pre-session highs/lows, last completed week levels and predeclared round quote increments. Issue a watch before contact and test touch, rejection and continuation.

Compare with shifted round grids and non-special levels matched on distance, age, volatility, zone width, touch count and clock. Reuse the same executable retest definition. Keep a level family if it beats ordinary location controls on new approaches and changes enough paid decisions. Report touches separately from tradable responses. Measure three-way loss for bounce first, continuation first or no decision by H after a recorded approach.

**10. Are exact Fibonacci ratios special?**  
Confirmed causal swing anchors, intraday then coarser. Map completed swing endpoints into continuous retracement and extension depth. Predeclare ratios such as 0.382, 0.618 and 1.618. Predict subsequent response at the first eligible visit.

Compare continuous swing depth, commercially salient round proportions, locally shifted ratios and distance/density-matched random grids. Freeze anchors, zone widths and selection before the move. A named-ratio claim requires superiority to the placebo distribution and adequate independent decision changes. Park a numerically indistinguishable grid. Measure paired outcome loss on the common approach roster, with a separate count and economic test of changed instructions.

**11. Does the Elliott wave state add value on the same anchors?**  
Native EW counts only after their recorded confirmation time. Use the pinned EW function and genuine as-of wave/leg state. Record when B or a pivot becomes available, a guide activates or retracts. Score future wave completion, barrier order and selected entries.

Compare ordinary alternating swing geometry on the identical anchors, wave state without named ratios, and shifted extensions on the same watch population. Compare coverage as well as different decisions. Retain wave state only if it adds over geometry on decisions it could actually influence. The earlier three-anchor projection test yielded 70 changed orders in 4,078 eligible clocks. Measure paired first-passage loss using the same anchor roster, with native/shifted changed decisions and dates.

**12. Do π or e select a special period or horizon?**  
Known session/event origin, fixed physical time or variance time. First use 2π for an ordinary session-phase encoding and exp for smooth memory. Separately nominate a period or decay ratio T/T₀ of π or e relative to one declared event scale T₀.

Compare cyclic splines, train-selected ordinary periods, neighboring ratios and random equal-bandwidth periods. Keep the two named ratios in one comparison family. Re-express time units without changing the answer. Keep the representation if useful. Credit a named constant only if its particular ratio repeatedly wins over ordinary and nearby choices with the same origin and search budget. Measure incremental first-passage loss over an ordinary periodic or decay basis on identical inputs.

**13. Do prime-numbered event ages carry excess timing information?**  
A declared causal event and a fixed base clock, portable across charts. Let n be the number of completed base intervals since confirmation. Add primality and distance from the previous prime to predict next-interval hazard. Record n before any future event.

Compare smooth age, parity, small moduli and sparse artificial sets matched on local density and spacing. Change display timeframe without changing the underlying base clock and test a prespecified origin placebo. Park unless prime features beat the age/volatility control and the matched artificial sets on sufficient independent episodes. No redefinition of n after scoring. Measure first-passage log loss relative to age/modulo controls and the distribution of matched sparse sequences.

**14. Is zeta structure useful on the critical line?**  
Same declared event age and base clock as the prime test. One proposed mapping is u = 12 + 4 ln(1+n). Compute Re ζ(½+iu) and Im ζ(½+iu) by valid analytic continuation. Forecast the same first-passage event. Fix the mapping before fitting.

Give ordinary Fourier features, smooth log-age splines and matched smooth random functions the same bandwidth and capacity. Perturb the origin once as a named sensitivity. If zero spacings are tested later, use rigidity-matched spectra as well as Poisson controls. Require reproducible improvement over ordinary functions of the same input and the placebo family. Failure parks this mapping. It gives no evidence for or against the Riemann hypothesis. Measure incremental event-time log loss over smooth functions of the same event age and matched spectra.

**15. Does a SAT-style combination of conditions add information?**  
A small vocabulary of already observable market states. Freeze predicates for trend, volatility, level state and admissible cost. Enumerate an explicitly bounded set of compatible clauses before testing. Forecast probabilities and pass decisions.

Compare logistic regression and a small tree on the same bits, an ordinary model fed the exact same clauses, and arity/frequency-matched shuffled constraints. Count every searched rule. Keep a repeatable accuracy improvement or a demonstrably simpler, equally accurate rule at matched coverage. The constraint idea is a new market transfer from Ahmed's SAT work. Measure probability log loss at matched coverage relative to ordinary models with the exact same clause activations.

## Combining evidence and trading across horizons

**16. Does the framework transfer between chart scales and markets?**  
1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h and 1D, plus held-back chart intervals. Apply frozen coefficients on common wall-clock decisions and horizons, then test partial pooling across markets. Compare the addition of completed higher-timeframe context separately.

Compare zero-refit transfer, native refits, local-only and pooled models with explicit market/frame effects. De-duplicate repeated targets and report native-risk, spread and event-prevalence shift. Retain only the transfers that improve or preserve calibration on supported cells. Sparse cells retain local uncertainty. Record omitted nonstandard intervals as transfer checks. Measure difference in proper forecast loss on common timestamp/horizon pairs, separately by transfer and native fit.

**17. Does a small combination beat its best component?**  
Only families whose ordinary comparison is understood. Nominate at most two interactions, for example signed trend × range consumption and approach geometry × volatility. Stack only earlier out-of-fold probabilities with a conditional payoff model.

Compare the strongest single family, the additive model and an ordinary capacity-matched interaction model. Leave each block out in turn. Keep all inputs, tuning allowances and calendars identical. Advance only if the combination changes useful decisions and improves paired net value or a predeclared forecast endpoint. Search across many post-hoc combinations supplies no such evidence. Measure net bps per eligible session and the preregistered proper-score endpoint versus the strongest additive control.

**18. Can a day forecast support a multi-session swing?**  
1h/4h decisions and 1D entries, one/three/five sessions. Forecast overnight gap, cumulative return, drawdown and target/stop order. Compare holding a frozen signal through closure with exiting and re-entering at observed quotes.

Use the same fill and risk, a simple daily momentum/volatility strategy, duration-matched controls, FX rollover and index contract/roll costs. Price through gaps at the first attainable quote, preserve unknown ordering. Keep a swing forecast if calibrated. Advance a trading rule only on a cost-supported instrument and dates with sufficient quote, financing and roll evidence. Measure net value of carrying versus flattening on the same fill, including costs. Score terminal return and gap calibration separately.

## How to classify the result

For each experiment freeze one main metric, horizon, comparison and unit of inference, then record all secondary variants. Compare probabilities by proper score and reliability, directions on common fixed-geometry clocks, and economics by net bps per eligible session under the same risk and holding budget. Preserve missing and ambiguous outcomes and report how adverse assignments could change the result. To advance a trading strategy, require decision changes, positive net performance against cash and the appropriate matched control, robustness to higher costs, and stability across time. Calibrated risk forecasts can be retained separately.

Use earlier chronological folds for model fitting, calibration and feature selection. Purge every overlapping label through maturity and split related assets on the same dates. A family of variants is one search whose attempts all count. Adjust the registered contrasts using calendar-block resampling across assets and clocks, with blocks appropriate to the longest exposure. Evaluate named constants against the full matched family of alternate constants or spectra. Record intervals, distinct decision-changing episodes and economic effect size. Mark insufficient power or quotes as inconclusive. Do not add variants after seeing their evaluation outcomes. Previously viewed 2018–2021 data can support development comparisons. A fresh confirmation requires a separate frozen release. The 2022+ reserve stays closed.

**Source readiness.** Shopster supplied a verified 8,939-row prior-session/weekly lookup. Primary earlier AWR14 availability is 209/260 weeks on EURUSD and 49/260 on USTech, with zero on GBPUSD and USA500. The separately identified GBPUSD Bid-only and USTech range-source views have 231 and 79 weeks with a known prior ruler. Gradeable current ranges and executable orders have additional requirements. FX broker carry history and native index roll/quote history are incomplete. Swing distribution forecasts can proceed on supported prices, and any cash-flow research must disclose these missing economic inputs. [Verified A/B package](../../../fxi-track-c-feature-handoff-20261129/HANDOFF.md) · [Track C intake receipt](COORDINATOR_INPUT_RECEIPT.json)

**Track C's recommended disposition today.** Retain volatility/range and clean-event probability as research benchmarks. Prioritize equal-risk direction, remaining range and finite-horizon barrier calibration. Give Fibonacci, EW and the named constants a small, predeclared identity test only where the matched controls differ. A usable intraday or swing trading strategy remains an outcome to demonstrate.
