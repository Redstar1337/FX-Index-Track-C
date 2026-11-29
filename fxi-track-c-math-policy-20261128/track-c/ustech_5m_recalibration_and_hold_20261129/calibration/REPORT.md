# Earlier-only recalibration of USTech touch forecasts

This comparison scores the frozen 25 bp, 30-minute forecasts in previously exposed 2019–2021 development years. Each corrected call uses a separate earlier-only intercept for its own arm.

No intercept correction earned further forecast validation under the pooled adverse gate.
Corrected Taylor did not clear all three corrected controls.

Positive Brier gain favors the first method in each comparison. Intervals protect the seven pooled adverse comparisons.

| Comparison | Resolved | Adverse | Favorable | Simultaneous 95% interval | 2019 adverse | 2020 adverse | 2021 adverse |
|---|---:|---:|---:|---:|---:|---:|---:|
| A corrected vs A original | +0.002770 | +0.001855 | +0.003569 | [-0.000963, +0.004673] | -0.001601 | +0.007415 | -0.000101 |
| B corrected vs B original | +0.002656 | +0.001746 | +0.003449 | [-0.001029, +0.004520] | -0.001642 | +0.007237 | -0.000210 |
| C corrected vs C original | +0.002648 | +0.001739 | +0.003444 | [-0.001029, +0.004507] | -0.001624 | +0.007237 | -0.000247 |
| D corrected vs D original | +0.002697 | +0.001782 | +0.003499 | [-0.000997, +0.004561] | -0.001679 | +0.007329 | -0.000154 |
| C corrected vs A corrected | -0.000096 | -0.000339 | +0.000147 | [-0.000618, -0.000061] | -0.000204 | -0.000475 | -0.000340 |
| C corrected vs B corrected | -0.000021 | -0.000111 | +0.000065 | [-0.000201, -0.000020] | -0.000057 | -0.000144 | -0.000131 |
| C corrected vs D corrected | -0.000090 | -0.000258 | +0.000076 | [-0.000442, -0.000074] | -0.000140 | -0.000329 | -0.000303 |

## Absolute calibration

The pooled table gives resolved, equal-session means. `LEVELS.csv` includes annual values and losses over both possible label bounds. `RELIABILITY.csv` reports all ten fixed deciles even when a decile is empty.

| Arm | Forecast | Mean probability | Observed rate | Brier | Log loss |
|---|---|---:|---:|---:|---:|
| A | original | 0.361812 | 0.416055 | 0.157035 | 0.479052 |
| B | original | 0.362426 | 0.416055 | 0.156996 | 0.479180 |
| C | original | 0.362494 | 0.416055 | 0.157009 | 0.479213 |
| D | original | 0.362298 | 0.416055 | 0.156968 | 0.478943 |
| A | corrected | 0.413843 | 0.416055 | 0.154265 | 0.471528 |
| B | corrected | 0.413927 | 0.416055 | 0.154340 | 0.471836 |
| C | corrected | 0.413976 | 0.416055 | 0.154361 | 0.471884 |
| D | corrected | 0.414178 | 0.416055 | 0.154272 | 0.471569 |

## Coverage

| Period | Scheduled | Eligible | Resolved | Ambiguous | Eligible dates |
|---|---:|---:|---:|---:|---:|
| 2019–2021 | 51,901 | 49,124 | 48,489 | 635 | 696 |
| 2019 | 17,395 | 16,262 | 16,058 | 204 | 230 |
| 2020 | 17,537 | 16,002 | 15,739 | 263 | 227 |
| 2021 | 16,969 | 16,860 | 16,692 | 168 | 239 |

The baseline reproduced 12 archived annual arm rows and 12,528 archived day gains. `FITS.json` records learning support, cutoffs, shifts, clipping and residuals. `DAY_SCORES.parquet` retains each treatment and comparison on the session axis.
