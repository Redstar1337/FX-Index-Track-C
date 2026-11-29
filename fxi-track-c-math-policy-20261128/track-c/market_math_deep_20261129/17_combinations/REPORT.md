# Experiment 17 · Adding components and interactions

The additive stack improved USTech's 30-minute probability forecasts over the strongest single component at both clocks. The prescribed interaction terms cleared the additive control in zero cells. They worsened USTech's held-clock forecasts. The separately trained payoff stack produced no reliable economic improvement over its additive control, either on the identical candidate openings or after enforcing one position. [Paired forecast scores](PAIRED_BRIER.csv) · [Paired books](PAIRED_ECONOMICS.csv)

## Common-target probability forecasts

Each component forecast the same three outcomes, at or below −10 bp, inside the band, and at or above +10 bp, on the midpoint move from the exact paired T+1 opening to T+31. The component families used price and volatility, archived MACD/RADS/EMA plus path, and geometry, time and a diffusion-scale proxy. The additive stack received the component log odds and the ordinary main effects. The full stack added signed trend × remaining range and approach × realized volatility. The nonlinear comparison used two data-chosen three-leaf tree indicators in place of those products. Both had 26 downstream features versus 24 for the additive stack.

The meta and expected-payoff fits used 46,736 and 35,618 strictly out-of-fold keys in the all-market and held fits respectively. Each 2014–16 component prediction used labels matured strictly before 17 December of the preceding year. Initial fitting ran from January 2013 through 16 December 2016 (1,446 calendar days). January–June 2017 supplied temperature calibration. The independent July 8–December 16 selection chose price and volatility as the strongest single family in both fits. Neither stage for the held fit received USA500 or 15m observations. [Chronological fits](FIRST_STAGE_CUTOFFS.csv) · [Rehearsal and capacity](REHEARSAL.json)

Positive gains indicate lower three-class Brier loss. These are simultaneous 95% intervals over shared calendar blocks.

| Market and clock | Forecast comparison | Graded observations | Brier gain | 95% interval |
| --- | --- | ---: | ---: | ---: |
| USTech 5m | Additive vs strongest single | 69,148 | +0.011511 | +0.006275 to +0.016747 |
| USTech 15m | Additive vs strongest single | 22,375 | +0.011203 | +0.003693 to +0.018713 |
| USTech 5m | Full vs additive | 69,148 | −0.000119 | −0.000264 to +0.000026 |
| USTech 15m | Full vs additive | 22,375 | −0.000110 | −0.000306 to +0.000086 |
| Held EURUSD 15m | Additive vs strongest single | 23,058 | +0.001038 | +0.000487 to +0.001589 |
| Held USTech 15m | Full vs additive | 22,375 | −0.000417 | −0.000719 to −0.000116 |

The positive additive contrasts held in each development year. USTech additive log-loss gains over the strongest single were +0.017776 at 5m and +0.017613 at 15m. The full stack also beat the single family in those three rows under adverse outcomes on its ungraded calls. In the joint USA500/15m holdout the full-versus-additive gain was +0.000077 [−0.000223, +0.000377]. On held USTech 15m the full stack beat the nonlinear model by +0.000631, while the additive stack outscored both. Neither removal comparison supplies reliable positive improvement. The repeated 5m/15m views shared 88,823 supported priced timestamps across markets. The held additive models' points were weaker than the fully trained counterparts on the same labels in all five held views. [Full ablations and annual scores](PAIRED_BRIER.csv) · [Same-time clocks](COMMON_TIMESTAMP.csv) · [Held vs fully trained](TRANSFER.csv)

## Expected payoff on identical openings

The separate ridge regressions learned each side's net bp from earlier paid outcomes on those same out-of-fold component predictions. The positive larger value chose long or short. Other cases passed. The selected single-family payoff model passed throughout the development book. The full stack changed 2,633 of 69,225 USTech 5m candidate instructions versus additive. It switched 2,246 passes into entry instructions and 387 instructions into passes before the one-position gate. The changes were participation decisions with zero opposite-side switches. No full-versus-additive candidate-value interval cleared zero.

The one-position book enforced the exact T+31 fixed mark and charged the crossed FX quote plus 0.5 bp per leg or the modeled CFD-midpoint aggression and contract fees. Every scheduled session enters the net subtotal. Stressed figures reuse the same decisions with extra per-leg friction. Simultaneous intervals for full minus additive use sessions with resolved paired differences.

| Market and clock | Full priced / unresolved | Full net bp/session | Full stressed bp/session | Full minus additive and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| EURUSD 5m | 1,134 / 1 | −1.448 | −1.640 | −0.231 [−0.802, +0.341] |
| GBPUSD 5m | 726 / 0 | −1.300 | −1.407 | +0.073 [−0.832, +0.979] |
| USA500 5m | 235 / 0 | +0.091 | −0.061 | +0.890 [−0.726, +2.506] |
| USTech 5m | 1,942 / 0 | −3.744 | −4.254 | −1.737 [−7.584, +4.110] |
| USTech 15m | 1,536 / 1 | −2.129 | −2.540 | −0.101 [−2.237, +2.034] |

USTech 5m additive was −2.007 bp per eligible session at normal cost despite its probability gain. Its 15m additive book was −1.991 bp. None of the thirteen market/clock/fit views had a reliably positive full-stack payoff versus cash or additive. The full FX books lost to cash in all fully trained FX cells on resolved paired dates. The candidate comparisons, activity, missing attempts and annual net traces are retained. [Book levels](BOOK_LEVELS.csv) · [Same-candidate controls](PAIRED_CANDIDATES.csv) · [Paired economics](PAIRED_ECONOMICS.csv)

## Custody

The forward window uses 1 January 2018 through 20 December 2021 (1,450 calendar days of reused development). It contained 375,624 scheduled native views on 283,716 distinct market/timestamp targets in the fully trained panel. There were 365,493 views with complete features and priced outcomes. The model seal precedes the forward label join. Verification reissued 216 archived component OOF forecasts, reconstructed 39 exact paired quote and model paths, and reconciled all 54,197 forward book attempts. The reserve stayed closed. [Coverage](COVERAGE.csv) · [Forecast seal](FORECAST_LOCK.json) · [Verification](VERIFICATION.json)

The original L-BFGS solver reached its 180-iteration cap in the fully trained additive, full, minus-approach and nonlinear probability heads and in all five held probability stacks. A warm continuation capped at 600 additional steps converged in 213–269 steps on the same earlier OOF inputs. The maximum penalized objective reduction was 0.0000008453. The largest standardized gradient fell from 0.0001133 to 0.000000122 across the fits. On 2017 feature-only inputs under the original temperatures, the fully trained additive and full heads moved at most 0.002849 and 0.001877 in calibrated probability. The largest change across all tested heads was 0.004970 and the largest mean absolute change was 0.000196. These shifts limit interpretation of very small incremental differences. The audit used only earlier outcomes in the OOF fitting objective and retained the sealed development forecasts. The separately fitted ridge payoff heads are independent of this probability optimization. [Earlier-only solver sensitivity](SOLVER_SENSITIVITY.csv) · [Audit receipt](SOLVER_SENSITIVITY.json)
