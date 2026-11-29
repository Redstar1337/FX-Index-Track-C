# USTech 5-minute movement alert passed its 2022–23 confirmation

The frozen model improved the probability forecast for a USTech move of at least 0.10% in either direction over 30 minutes. On 35,020 graded forecasts, the gain over the price/volatility benchmark was 0.00921 binary Brier points. The registered minimum was 0.00374. Both benchmark comparisons also passed the test that assigned every missing outcome against the model. The decision is to retain the model for further movement-alert validation. [Registered protocol](../ustech_5m_move_confirmation_20261129/PROTOCOL.md) · [Score receipt](RESULTS_LOCK.json)

## Forecast accuracy

Each full session contributes equal weight. Positive gains indicate a lower mean squared probability error for the additive model. The 95% intervals in the last column cover the two adverse-label comparisons simultaneously, using 8,192 shared sign draws on 27 four-week calendar blocks. Favorable and resolved estimates have their own two-comparison interval families in the score table. [All estimates and intervals](INTERVALS.csv)

| Frozen comparator | Gain on graded forecasts | Gain with missing labels adverse | Gain with missing labels favorable | Simultaneous 95% interval, adverse |
| --- | ---: | ---: | ---: | ---: |
| Price and volatility | 0.00921 | 0.00914 | 0.00925 | 0.00695 to 0.01132 |
| Session time and trailing volatility | 0.00497 | 0.00490 | 0.00501 | 0.00204 to 0.00776 |

Mean Brier loss was 0.20312 for the additive model, 0.21233 for price/volatility and 0.20808 for session time/volatility. Against price/volatility, the gain was 0.01102 in 2022 and 0.00740 in 2023. Against time/volatility it was 0.00924 and 0.00066 respectively. In the earlier 2018–21 development study, the corresponding overall gains were 0.00748 and 0.00515 on 69,148 graded forecasts from 975 sessions. Those earlier dates informed candidate selection and the size hurdle. [Brier losses](BRIER.csv) · [Confirmation gains by year](GAIN_BY_YEAR.csv) · [Separate development comparison](HISTORICAL_COMPARISON.csv)

## What the alert meant

At the frozen 66.89% threshold, 75.34% of graded alerts saw the move, compared with 68.64% of all graded forecasts. The alert caught 17,971 of 24,036 moves and missed 6,065. It raised 5,883 false alerts. Nine flagged forecasts and four unflagged forecasts had unknown outcomes. Five-minute decisions generate overlapping 30-minute windows, so several successive alerts can refer to the same price move. [Alert counts for all three methods](ALERTS.csv)

| Year | Issued clocks flagged | Alerts per session | Event rate at all graded clocks | Event rate when flagged | Share of events caught |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2022 | 87.7% | 62.2 | 76.0% | 77.7% | 89.6% |
| 2023 | 48.3% | 34.3 | 61.2% | 71.0% | 56.1% |
| Both years | 68.1% | 48.3 | 68.6% | 75.3% | 74.8% |

The same additive threshold flagged 10.0% of clocks with equal-session weighting during its 2017 selection period. In confirmation, the average predicted probability was 72.21% against a realized 68.64%. In the 80–90% bin alone, 10,489 graded calls averaged 84.79% and realized 78.11%. At their own frozen thresholds, price/volatility and time/volatility had slightly higher alert hit rates of 76.56% and 76.06%, while catching smaller shares of events, 67.72% and 72.05%. [Fixed-bin calibration](RELIABILITY.csv) · [Calibration and frequency figure](CALIBRATION.png) · [Thresholds fitted in the earlier period](../ustech_5m_move_confirmation_20261129/FROZEN_SETTINGS.json)

## Source coverage and verification

The authorized period was 1 January 2022 through 31 December 2023 inclusive, 730 calendar days. The calendar was enumerated ahead of quote inspection. It retained 248 full sessions in 2022 and 246 in 2023, covering 104 weeks. It excluded 210 weekend days, 19 cash holidays, three early closes and four dates flagged by the inherited schedule. Every admitted session contributed 71 decisions from 09:35 through 15:25 New York time. Of 35,074 scheduled forecasts, 41 lacked a complete input bar and 13 of the 35,033 issued forecasts lacked a valid endpoint. [Full calendar](CONFIRMATION_ROSTER.csv) · [Daily coverage](DAILY_COVERAGE.csv) · [Weekly coverage](WEEKLY_COVERAGE.csv)

The reference instrument was the paired JForex USATECHIDXUSD CFD. Each forecast used quotes through the minute starting at T−1. The target compared exact paired opening midpoints at T+1 and T+31. Before confirmation, reconstruction from dated Bid and Ask files reproduced all 39 model inputs, both clock-support flags and all 16,967 previously issued forecasts on the 239 eligible dates from 1 January through 20 December 2021. Four physical source truncations also reproduced the earlier features. On confirmation, the full forecast file was hashed before grading. A separate integer-price decoder rechecked all 35,074 scheduled endpoint pairs with zero label differences. Independent score calculations matched all reported interval endpoints within 5 × 10⁻¹⁸. The 2024-onward price reserve stayed sealed. [Historical parity](PARITY_LOCK.json) · [Forecast lock](FORECAST_LOCK.json) · [Independent readback](VERIFICATION.json)

## Next decision

The next research question is whether an alert this frequent is useful. A prospective test could specify how many alerts per session Ahmed would act on, how to group repeated alerts during one move, and the relative costs of misses and false alarms. The 0.10% label counts either direction and allows reversals along the way. The separate trading question is whether a side selected at an actual fill reaches a favorable excursion before a tight protective stop, after costs. The 2022–23 results support the movement forecast. Direction, stop survival and trading profitability remain open questions.

To reproduce the sequence in a fresh sibling evidence directory, copy the six Python source files used for the analysis and the plotting file. Run `py -3.12 -B register.py` for the pinned calendar, then `python -B issue.py parity`, `python -B grade.py lock`, `python -B issue.py issue`, `python -B grade.py settle`, `python -B readback.py` and `python -B plot.py`. Each stage requires the preceding receipts and creates its outputs once. [Source snapshot bindings](DAILY_SOURCE_BINDINGS.csv) · [Package index](DELIVERY.json)
