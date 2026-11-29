# Track C handback · separate upside and downside on the next 15 minutes

**Keep the symmetric local band as the default for chart research.** Dividing the same width between upside and downside produced no multiplicity-adjusted improvement in combined excursion accuracy, terminal direction, first crossing or trading. Four narrower 5m results earned watch status. They concern the downside limit or the probability that a hypothetical trade would pay. None qualified as an executable edge. [Decision registry](REGISTRY.csv) · [All paired comparisons](CONTRASTS.csv)

## What merits recording

```text
Market   Input   Watch finding                         Principal score gain    Worst adjusted lower bound
EURUSD      5m   Three-way net-profit class                     +0.001892                      -0.002665
USA500      5m   Probability of a profitable short              +0.000880                      -0.000604
USTech      5m   Downside excursion width                       +0.001137                      -0.000939
USTech      5m   Probability of a profitable short              +0.001040                      -0.001092
```

The EURUSD figure is a log-loss reduction for long profitable, neither profitable or short profitable. The index probability figures are Brier-score reductions. Their principal comparator had the same local price inputs, signed history and estimated magnitude, with orientation removed. The downside-width figure is a reduction in normalized 0.90 pinball loss versus the retained symmetric width. All four were positive against all their registered controls in at least three of four years and beat the principal control on pointwise intervals. Each lost its statistical qualification after adjustment. The conservative missing-outcome point bounds remained positive for these four claims. [Annual rows](ANNUAL.csv) · [Side-specific probability scores](DIRECTION_SCORES.csv)

The first question worth replicating is whether separate excursion forecasts improve the estimated probability of a profitable short on both 5m indices. USTech's downside-width watch uses the same price paths as its short-probability watch. Its combined band gain was +0.000539 versus equal allocation and its adjusted interval included zero. On GBPUSD 5m the split worsened combined normalized loss by 0.002004, with a simultaneous gain interval of [−0.003761, −0.000247] after controlling the three study families at 5%. The split model's terminal-direction accuracy ranged from 48.6% to 52.2% across the eight cells. None of the terminal-direction comparisons met the registered watch rule. [Band scores](BAND_SCORES.csv) · [Terminal-direction comparison and chart](ASYMMETRIC_FORECAST.png)

## Long and short economics

The local split policy naturally issued 422 long and 364 short decisions across the eight cells. Both signs occurred in seven cells. It issued no EURUSD 15m shorts. All 364 shorts and 421 longs had priced exits; one USTech 5m long had an entry and an unresolved exit. Prices below are normal-cost cash flows in bps per priced order. Counts across frames share underlying opportunities.

```text
Market   Input   2017 active weeks     Forward longs    Net bps/long     Forward shorts    Net bps/short
                  long / short         ordered/priced                     ordered/priced
EURUSD      5m      1 / 0                   5/5              -5.228              1/1              -0.575
EURUSD     15m      1 / 0                   4/4             -11.965              0/0                  —
GBPUSD      5m     12 / 1                 30/30              -3.235              3/3              +1.216
GBPUSD     15m     13 / 0                 41/41              -1.780              3/3              -6.279
USA500      5m      0 / 0                 42/42             -11.516            41/41              +4.840
USA500     15m      0 / 0                 28/28             -15.061            13/13              +5.490
USTech      5m      1 / 1               141/140              -0.860          145/145              -0.894
USTech     15m      2 / 2               131/131              -2.867          158/158              -1.033
```

Only the two GBPUSD long cells passed the predeclared side-support and completeness conditions. Their net contributions were −0.0234 and −0.0176 bps per eligible opportunity at 5m and 15m respectively. The profitable-looking USA500 short observations had **zero natural rehearsal orders** on either timeframe. The USA500 2017 rehearsal itself had only 322 joint-supported clocks. The registered threshold remained unchanged. Positive short-profit probabilities and realized order returns address different questions. [Rehearsal support](REHEARSAL_SCORES.csv) · [Complete economic scorecard](ECONOMICS.csv) · [Hypothetical outcomes by side](SHADOW_SIDES.csv)

## Experiment and checks

All models use local earlier data. First-stage inputs for the decision heads were generated out of fold in 2015–16, with a ten-session purge for new surfaces. The decision heads were frozen for the 2017 rehearsal and then the 2018–21 forward period. Each split forecast allocates the same total width as the symmetric comparator on the same timestamp. Separate controls account for the decision slot, swapped orientation, direct price features, and the unsigned magnitude of the very same excursion heads. The analysis also repeats the allocation under a pooled symmetric head trained on the identical features. This is a local recipe comparison across previously used development years. [Protocol](PROTOCOL.md) · [Model details](METHODS.md)

The panel spans 1 January 2013 through 20 December 2021 inclusive, 3,276 calendar days. The forward read spans 1 January 2018 through 20 December 2021 inclusive, 1,450 calendar days. Of 32,176 eligible market/timeframe clocks, 29,296 had both chart histories, and 29,124 had complete future 15-minute paths. The two frames grade the same physical future. Each profitable-side probability uses paired hypothetical long and short outcomes, including abstentions. The policy used only information known at T, with a single T+1 opening and T+16 exit. FX uses observed sided quotes and fees. Index cash flows use CFD quote proxies and modeled MES/MNQ round trips. All market observations precede 2022. [Coverage](COVERAGE.csv) · [Action changes](ACTION_CHANGES.csv)

In the first sealed GBPUSD 15m example, the midpoint at 11:00 UTC on 3 January 2018 was 1.357575. The retained symmetric width was 7.305 bps per side. The split placed 7.325 bps above and 7.286 below, leaving the total intact. The probability of an upward close was 53.3%. Both expected net payoffs were negative and the policy stayed flat. The subsequent upper and lower excursions were 1.584 and 6.558 bps. [Original examples](EXAMPLES.json) · [Illustrated comparison](ASYMMETRIC_FORECAST.png)

Opus requested additional pre-settlement checks. Replacing the retained width with a replica using the new purges changed zero split-policy actions across all eight cells. The raw separate marginal heads beat the same-feature raw pooled quantile on average pinball loss in only one cell. The strongest conclusions are conditioned on the registered scoring budgets. [Supplemental specification](PRE_SETTLEMENT_ADDENDUM.md) · [Sensitivity results](REVIEW_SENSITIVITIES.csv)

An independent implementation checked real path labels and sided payoffs at 16,088 unique forward market/timestamps, 356 sampled history prefixes, all 179,160 rehearsal and forward policy decisions, all 520 simultaneous comparison intervals on the same 208 week blocks, and all 112 registered dispositions. The all-eligible side table also records priceable hypothetical returns on clocks where the model lacked sufficient history to forecast. [Verification](VERIFICATION.json) · [Purge and sensitivity verification](SUPPLEMENT_VERIFICATION.json) · [All-eligible hypothetical payoffs](ALL_ELIGIBLE_SHADOW.csv)

Opus reviewed the design, implementation and final interpretation. Against the closest control, the split changed 750 decisions. Seven switched directly between long and short, and 743 involved cash. Across the eight cells, the original local price model had the lowest terminal log loss six times and the symmetric model twice. [Opus findings and dispositions](OPUS_ACTIONS.md) · [Verified comparison counts](REVIEW_VERIFICATION.json)
