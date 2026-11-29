# Opus clarification

**(1)** A strictly increasing Platt map applied uniformly to later probabilities *and* to the 2017 boundary changes no flags: the rule is an ordering comparison, and both the weighted percentile and the timestamp tie-break are rank statistics, so they are invariant. So recalibration is a proper-score improvement only (Brier/log loss), and should be reported as such. If you want participation to respond to drift, make that a separate, explicitly time-adaptive rule — an expanding or rolling re-estimated percentile, or a fixed target participation rate — declared as policy, never inherited as a side effect of calibration.

**(2)** A 2017 fit requires generating the 2017 touch labels through the identical labeling pipeline and parameters as 2013–16/2018–21; absent that file there is no in-sample 2017 fit. The +0.338 must be labeled hindsight/oracle, an in-sample diagnostic ceiling, with an out-of-sample counterpart from leave-year-out or prequential fitting.

**(3)** No — it bounds, not retires. Same-forecast convex projection under Brier is weakly non-worsening by the Pythagorean property, so quantify violation mass and magnitude first, then the maximum Brier delta.

**Revised:** longer horizons first (only item that can move conclusions), recalibration/percentiles second, parking coherence third.
