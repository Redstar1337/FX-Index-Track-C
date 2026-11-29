# GPT Pro recommendation

## Recommendation

First, give the existing GBPUSD 3-minute directional forecast one bounded economic test. Stop extending the USTech Taylor/HMA route. This tests whether an already observed directional signal survives execution costs, without inventing another feature set or searching more holding periods.

Both attachments are readable, their supplied hashes match, and all 27 listed member hashes check out.

### Why this changes my priorities

The recalibration proposal did not earn advancement: its additive adverse Brier gain was +0.001855 [−0.000963, +0.004673], concentrated in 2020. The longer hold also failed. I checked its book improvement: 3.020 bp/session of cost savings minus 0.192 bp of lost gross movement equals +2.828 bp/session. Holding longer reduced turnover; it did not demonstrate better capture of sustained direction. (latest/REPORT.md, latest/audit/AUDIT.md, latest/calibration/ADVERSE_INTERVALS.csv.)

A distinct lead remains in GBPUSD direction, rather than either-direction movement. The pool trained without 3-minute inputs improved GBPUSD 3-minute Brier by 0.000602 against price-only, with a simultaneous lower limit of +0.000153, and also beat the seasonal prior. Annual gains were positive. Its economic value is explicitly untested. However, equal-sized training pools produced no reliable directional gains, so this does not establish a special advantage from transferring across timeframes. (agenda/16_transfer/REPORT.md.)

The closest failed predecessors are setup-free side selection and the stacked payoff models; they justify demanding an immediate cost test, rather than assuming a probability gain will pay. (agenda/01_setup_free/REPORT.md, agenda/17_combinations/REPORT.md.)

## First experiment: can the frozen GBPUSD forecast pay?

- Information and clocks: Recover the frozen held-3-minute model and its original scheduled GBPUSD calls. Use only completed inputs available at each decision: price returns, range, spread and supported native momentum fields. Verify the archived probability means “up,” and verify its feature cutoff before pricing any trade.

- One policy: Choose long above 0.5 and short below 0.5; ties pass. Restrict participation to the highest-confidence decile using one cutoff fixed from 2017 forecasts, without trying alternative cutoffs. Enter at the next minute’s opening and exit exactly 30 minutes later, within the admitted session. This creates an executable markout; it must not silently inherit a differently timed midpoint label.

- Target and period: Primary outcome is signed net return per scheduled session, supported by return per trade, average winner/loser, adverse excursion and drawdown. Evaluate 2018 through 20 December 2021, preserving its development status. This is an economic rejection test; a positive result alone would not establish detection of clean, sustained legs.

- Strong controls: Use the frozen ordinary price and seasonal forecasts, with the same earlier participation budget, execution rules and position capacity. Include cash. Compare same-clock signed markouts as well as the resulting books, so participation changes cannot masquerade as improved direction.

- Execution and support: Cross actual historical Bid/Ask, apply the inherited FX fee assumption and one fixed additional-cost stress. Permit one position at a time; retain blocked calls, zero-trade sessions and unavailable quotes. Do not treat the reported 458,014 graded observations across 1,000 sessions as independent trades. Use paired calendar-block inference and disclose unresolved payoff sensitivity. (agenda/16_transfer/REPORT.md.)

Advance only if stressed net expectancy exceeds cash and paired value exceeds the ordinary controls, with positive simultaneous lower bounds and no conclusion depending on unidentified payoffs. Stop this frozen policy if costs consume the edge or ordinary controls explain it. No threshold, horizon or feature sweep follows a failure.

The earliest cheap kill is recovery and reconciliation of the saved calls, probability meaning, clocks and paired quotes. Those artifacts are reported to exist but are absent from this aggregate packet. This test needs new payoff calculations from existing sources, not a new predictive-model fit.

## One runner-up

Audit historical availability of one genuine surprise input: US payroll first print minus consensus recorded before release, for EURUSD. This could test signed information remaining after the observable initial price response.

Scheduled FOMC expansion already succeeded, while simple continuation lost 0.72 bp/event. Surprise values were outside that study, and the source map documents only sparse payroll witnesses. Stop before fitting unless first prints, prior consensus, receipt timing and adequate event support can be verified. (agenda/08_events/REPORT.md, historical/calendar/REPORT.md, agenda/SOURCE_MAP.md.)

The 25 bp touch, confirmed 10 bp terminal move and paid target-before-stop results remain separate. Keep 2024 onward untouched. Cash-opening and Nasdaq-versus-S&P decomposition proposals overlap Track B and should be coordinated there.
