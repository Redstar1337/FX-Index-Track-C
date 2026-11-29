# Experiment 17 solver sensitivity

Continuing the L-BFGS solver preserved the additive forecast gains for stocked USTech 5m and 15m and held EURUSD 15m. Held USTech 15m was solver-sensitive. The original full stack lost to the additive stack by 0.000417 Brier, with a published simultaneous 95% interval for the gain of [−0.000719, −0.000116]. The converged gain was −0.000056 [−0.000291, +0.000179]. On the same 22,375 calls, the improvement in the full-versus-additive contrast was +0.000361 [+0.000254, +0.000469]. Every adjusted interval for converged full versus additive crossed zero. [Original readback](ORIGINAL_READBACK.csv) · [Paired scores](PAIRED.csv)

Positive gain means lower three-class Brier loss. Days receive equal weight. The displayed intervals share the 24-comparison family and the original 28-calendar-day multiplier procedure. The paired changes and exact 5m/15m shared-clock analysis are in the paired scores. [Absolute scores](EQUAL_DATE_BRIER.csv) · [Paired scores](PAIRED.csv)

| View | Contrast | Graded calls | Original gain | Continued gain and simultaneous 95% interval |
| --- | --- | ---: | ---: | ---: |
| Stocked USTech 5m | Additive vs best single | 69,148 | +0.011511 | +0.011503 [+0.006985, +0.016020] |
| Stocked USTech 5m | Full vs additive | 69,148 | −0.000119 | −0.000091 [−0.000214, +0.000032] |
| Stocked USTech 15m | Additive vs best single | 22,375 | +0.011203 | +0.011170 [+0.004689, +0.017651] |
| Stocked USTech 15m | Full vs additive | 22,375 | −0.000110 | −0.000062 [−0.000228, +0.000105] |
| Held USTech 15m | Additive vs best single | 22,375 | +0.002337 | +0.002019 [−0.004803, +0.008841] |
| Held USTech 15m | Full vs additive | 22,375 | −0.000417 | −0.000056 [−0.000291, +0.000179] |
| Held EURUSD 15m | Additive vs best single | 23,058 | +0.001038 | +0.001026 [+0.000546, +0.001505] |
| Held EURUSD 15m | Full vs additive | 23,058 | +0.000031 | −0.000006 [−0.000070, +0.000057] |

Held USTech 15m full-versus-additive gains moved from −0.000082, −0.000249, −0.000847 and −0.000488 in 2018–21 to +0.000048, −0.000039, −0.000258 and +0.000030. All four continued intervals included zero under the within-year correction. The positive additive intervals for both stocked USTech clocks persisted on the 22,375 shared timestamps. Across the four views, 137,011 of 137,604 scheduled calls issued forecasts and 55 issued calls lacked gradeable labels. The paired table gives adverse and favorable point bounds for those labels. The annual gain table carries pooled support counts, with counts by year in the absolute scores. [Annual gains](ANNUAL.csv) · [Absolute scores](EQUAL_DATE_BRIER.csv) · [Support and label bounds](PAIRED.csv)

The four capped refits reproduced the archived coefficients and forward probabilities exactly. The same 2014–16 out-of-fold rows and weights, 46,736 stocked and 35,618 held, gave convergence in 219–250 additional iterations with the original component distributions, temperatures and price/volatility peer fixed. The largest continued gradient was 4.4 × 10⁻⁸. Forecasts were sealed before the two archived 2018–21 label tables were opened. The comparison reuses the original development dates and grades. The 2022+ reserve remained unopened. [Frozen brief](BRIEF.md) · [Optimization](OPTIMIZER.csv) · [Probability readback](PROBABILITY_READBACK.csv) · [Forecast seal](FORECAST_LOCK.json) · [Score seal](SCORE_SEAL.json)

For reproduction, place this script and brief in a fresh sibling of `17_combinations`. Run `python -B -X utf8 -u review_solver.py issue` and then `python -B -X utf8 -u review_solver.py score`. [Script](review_solver.py)
