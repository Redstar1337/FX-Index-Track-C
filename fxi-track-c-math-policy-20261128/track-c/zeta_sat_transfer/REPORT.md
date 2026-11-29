# Track C handback · forecasting the next 15 minutes

**Keep the locally fitted range model for chart research.** It reduced the error of the nominal 80% path band in every market and both timeframes. Two mathematical refinements earned watch status on the original EURUSD 5m series. All seven market/timeframe transfers fell short of the registered criteria for a new method. The frozen source policies only went short or stayed flat. Their measured cash flows earned no after-cost lead, and two-sided trading value remains unresolved. [Reviewed potential registry](REVIEWED_POTENTIAL.csv) · [Matched comparisons and uncertainty](CONTRASTS.csv)

## What has potential

| Disposition | Finding |
| --- | --- |
| Keep as a range benchmark | A locally fitted regression using short-, medium- and longer-horizon price variability, momentum, price location, spread and session slot improved the 15-minute band in 8/8 cells and every forward year. The comparator already adapted to the last hour's observed volatility and decision slot. The incremental contribution belongs to the complete model. |
| Watch on EURUSD 5m | Adding the estimated relation between bar duration and typical move size reduced normalized band loss by 0.000143 versus the local benchmark. The improvement was positive in 4/4 years. Its pointwise 95% interval excluded zero; its multiplicity-adjusted lower bound was −0.000015. |
| Watch on EURUSD 5m | Applying an extra adjustment when recent volatility departed from its usual scaling relation improved variance loss by 0.000394 versus the simpler scale model. It met the nominal watch rule. Its weakest adjusted lower bound across controls was −0.000327. |
| Park the tested zeta waiting law | Its event-time log loss exceeded the flexible local hazard model's by 0.110–0.138 nats per complete forecast across the eight cells. Every adjusted interval favored the comparator. The fitted law puts its largest exact-minute mass at minute one. All 16 market/year modal crossing minutes were later. |
| Park the tested soft SAT and parity rules | Soft penalties improved 27-path log loss over the frozen source Markov baseline in all eight cells. The same unrestricted interactions beat soft penalties in all four FX cells, and target-local Markov models beat them in all four index cells. None of the 12 common- or native-horizon parity results exceeded its corresponding 95th-percentile shuffled-search result. |
| Park the tested zero-frequency filters | Signed, residualized zeta frequencies improved direction loss over the shifted frequencies in six of eight cells. The set of ordinary-frequency, decay and price controls did not support a frequency-specific finding. Their power features trailed shifted-frequency power on variance loss in all eight cells. |

Watch status refers to forward performance on later dates of the source series. It did not transfer to a new market or timeframe. The baseline's band gains retained positive point estimates under the recorded worst-case missing-outcome bounds. [Annual comparisons](ANNUAL.csv) · [Parity search controls](PARITY_NULL.csv) · [First-crossing distributions](FIRST_CROSS_MINUTES.csv)

## How well the chart band worked

The predicted band describes the largest absolute one-minute closing-midpoint excursion from the decision price during the next 15 minutes. Coverage measures how often the whole observed closing path stayed inside. The proper quantile score penalizes both missed paths and excessive width. Percentage improvements below are reductions in normalized quantile loss against the local current-volatility-and-slot benchmark. They are not trading returns.

```text
Market   Input     Complete clocks    Band score improvement    Actual coverage    Mean half-width
EURUSD      5m               3,954                     2.94%              81.4%           6.93 bps
EURUSD     15m               3,954                     2.92%              80.9%           6.82 bps
GBPUSD      5m               3,787                     2.96%              82.6%          10.08 bps
GBPUSD     15m               3,787                     3.39%              81.3%           9.85 bps
USA500      5m               2,948                     3.54%              78.4%          20.12 bps
USA500     15m               2,948                     3.99%              78.5%          20.02 bps
USTech      5m               3,873                     3.01%              78.0%          21.24 bps
USTech     15m               3,873                     3.06%              78.2%          21.25 bps
```

The range result rewards fitting each market from its own earlier history. With the EURUSD scale model frozen and transferred as-is, the observed band coverage on the index proxies rose to roughly 88–90%. Its variance forecasts lost to the local model in every transfer cell. The observed regularity concerns the value of a locally conditioned range estimate; the test supplies no universal rule for the next candle's sign. [Full scorecard](SCORECARD.csv)

## A forecast from the sealed file

At 11:00 UTC on 3 January 2018, the first jointly supported GBPUSD 15m example had a midpoint of 1.357575. The frozen scale model issued symmetric half-widths of 4.71, 6.67 and 7.92 bps through minutes 5, 10 and 15. At T the separate zeta model put 22.0% on an upper-first crossing, 21.0% on lower first and 57.0% on neither by minute 15, using a fixed 5.43-bps crossing band. The first lower crossing actually came in minute 11. The SAT model's most likely individual path was quiet/quiet/quiet at 7.27%. The initial example was selected from available inputs and sealed before the outcome join. [Chart](GBPUSD_FORECAST.png) · [Eight original forecasts](FORECAST_EXAMPLES.json)

Across complete windows, the residualized zero-frequency model called the 15-minute endpoint direction correctly on 48.3–51.0% of cases across cells. Local price/volatility classifiers achieved 50.3–52.8%. The soft SAT model's single most likely three-bar sequence matched all three realized categories on 4.3–5.7% of cases. A proper score evaluates probabilities across all 27 possible sequences; the exact-match percentages describe how uncertain a single drawn path would be. [Direction scores](SCORECARD.csv) · [Descriptive path accuracy](PATH_ACCURACY_READBACK.csv)

## What was tested

One source fit used earlier EURUSD 5m observations, with 4,069 supported core rows from 2013–16 and 1,030 supported observations for separate 2017 calibration. The variance, hazard, SAT, spectral, and economic mappings remained frozen through all four forward years and across targets. Target-local controls used their own earlier data. The forward period was 1 January 2018 through 20 December 2021 inclusive, 1,450 calendar days. The 5m and 15m charts predicted the same physical 15-minute path; separate three-bar 45-minute SAT diagnostics on 15m charts also produced no watch or lead. [Protocol](PROTOCOL.md) · [Model and decision details](DECISION_DETAILS.md) · [Forecast seal](FORWARD_SEAL.json)

The calendar supplied 32,176 market/timeframe opportunities across 16,088 distinct market/timestamps. Both histories were usable on 29,296 cell clocks, and 29,124 had fully observed 15-minute paths. Missing or invalid minutes before a crossing were treated as censored. Financial contributions use the entire eligible denominator, with common abstention when inputs were missing. Incomplete trades and conservative categorical-score bounds are reported separately. The index observations are paired CFD quotes with modeled normal MES/MNQ costs. All decoded market observations in this study precede 2022. [Coverage](COVERAGE.csv) · [Exclusion reasons](COVERAGE_REASONS.csv)

**Opus identified a one-sided economic test.** The 2017 source calibrations had a negative normalized intercept of approximately −0.0961. Across all 19 source policies in all eight cells, even the largest observed long estimate fell 0.834 bps short of its at-decision cost hurdle. The source policies issued zero longs. Target-local control policies did issue longs. The 32 registered candidate/cell economic comparisons measure short/flat behavior only, including directional market exposure. Long entries and two-sided profitability remain untested under this calibration. The reviewed registry explicitly marks that limitation without refitting the rules after scoring. [Action audit](ECONOMIC_ACTION_AUDIT.csv) · [Opus review and dispositions](OPUS_ACTIONS.md)

The largest after-cost point estimate among the four registered candidate policies was +0.0285 bps per eligible GBPUSD 15m opportunity for the zeta side rule. Its 42 short orders all had usable entry and exit quotes. The cash comparison's pointwise lower bound was −0.0133 bps and its adjusted lower bound −0.0547 bps. Some other cells have unresolved orders. Range accuracy and path scores are reported in their own units. [Economic comparisons](CONTRASTS.csv)

Every forecast was sealed before the forward labels were admitted. A separate computation checked raw source targets at 16,088 market/timestamps, rebuilt 356 sampled spectral prefixes, checked 732,400 model/action decisions and reproduced all 532 adjusted comparison intervals on the same prespecified draws across 208 shared ISO weeks. A closed-form calculation replayed 112 range model/cell fits and their 2017 band calibrations. A separate check reconstructed all 160 registered dispositions. Of 16 strong benchmark rows, one repeats the identical EURUSD 5m source/local fit. Six rows have variance-score gains that are vulnerable to arbitrary missing outcomes. All eight local chart-band gains retained a positive worst-case point estimate. These development years have been used for other research. The index transfers also change session. [Verification](VERIFICATION.json) · [Model replay](MODEL_REPLAY.json) · [Review checks](REVIEW_CLOSEOUT_CHECK.json)
