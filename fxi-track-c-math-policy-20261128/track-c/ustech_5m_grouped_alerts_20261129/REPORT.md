# Grouped USTech alerts reduced interruptions and missed the timing criterion

Track C's decision is to park the first-alert rule as a way to time USTech moves. It cut the average number of notifications from 48.31 to 2.57 per full session and produced at least one on 491 of 494 sessions. After allowing for the frozen time/volatility forecast, the 30-minute move occurred less often at the first alert than at nearby comparison clocks. The adverse estimate was **−2.43 percentage points** with a 95% interval of **−4.79 to −0.06 points**. The result belongs to a secondary analysis of the already examined 2022–23 period. [Registered design](DESIGN.md) · [Track C decision recorded before Fable's results review](TRACK_C_DECISION.json)

## What a notification captured

The rule issued the first high-probability flag in each observed run, after at least 35 minutes since the last notification. A subsequent below-threshold observation re-armed the rule. As an example, the first eligible session, 3 January 2022, produced 26 raw flags. The grouping rule issued two notifications, at 09:40 and 11:50 New York time. All 1,271 selected windows had distinct endpoints and observed outcomes. There were **872 hits and 399 false alerts** for the event of a move of at least 0.10% in either direction between the exact T+1 and T+31 opening midpoints. [Decision ledger](DECISIONS.parquet) · [Alert counts by method and year](ALERT_COUNTS.csv)

| Notification rule | Notifications | Per full session | Share followed by the move | False per session |
| --- | ---: | ---: | ---: | ---: |
| All frozen additive flags | 23,863 | 48.31 | 75.34% | 11.91 |
| First in run, 35-minute minimum separation | 1,271 | 2.57 | 68.61% | 0.81 |
| Additive flag with a 35-minute cooldown only | 3,995 | 8.09 | 74.45% | 2.06 |
| First in run for the simple time/volatility forecast | 1,147 | 2.32 | 74.80% | 0.59 |

Hit rates count graded notifications. The four rules selected different timestamps. The primary and simple grouped rules shared 554 clocks. The primary rule's median was two notifications per session, its 90th percentile was four, and three sessions had none. The model itself assigned the first alerts an average probability of 71.66%, compared with 80.30% across all raw flags. The four-alert budget was Track C's provisional research choice. Ahmed's preferred budget remains unspecified. [Clock overlap](SELECTED_OVERLAP.csv) · [Daily notification counts](DAILY_FLOW.csv)

## Did the first alert find a better time?

Each notification was compared with the four or five other scheduled closes in its session's half-hour band. With every active session weighted equally, events occurred at 71.86% of notification clocks and 74.19% of comparison clocks. The simple model's corresponding probability estimates were 64.14% and 64.07%. Subtracting those simple-model probabilities before comparing gave a resolved timing difference of −2.41 points. The alert counts above weight each notification equally, which answers a different question. On average the comparison clocks came 7.4 minutes later than the notification. Their 30-minute windows can share many of the same price changes. The contrast describes timing relative to those clocks and does not identify why the difference arose. [Matched times](MATCHES.parquet) · [Weighted rates and year estimates](TIMING_LEVELS.csv)

| Treatment of missing outcomes | USTech timing difference | 95% interval, percentage points |
| --- | ---: | ---: |
| Resolved operands | −2.41 points | −4.77 to −0.04 |
| Adverse to the grouped rule, primary | −2.43 points | −4.79 to −0.06 |
| Favorable to the grouped rule | −2.39 points | −4.74 to −0.03 |

The primary difference was −2.03 points in 2022 and −2.83 in 2023. The overall interval uses 27 four-week calendar blocks on 491 active sessions. Its upper endpoint is close to zero. All 1,271 notifications and 6,287 of 6,288 comparison clocks had resolved operands. The full range of possible missing-data effects on the estimated difference was 0.041 percentage points. The evidence supports parking this specific timing rule. The earlier forecast-accuracy result for the model remains a separate finding. [Block intervals](TIMING_INTERVALS.csv) · [Pre-grading support check](PREGRADING_SUPPORT.json) · [Earlier movement forecast](../ustech_5m_move_confirmation_2022_2023_run_20261129/REPORT.md)

## How much activity the notifications covered

On a fixed schedule of 11 reference clocks per session, an earlier grouped notification was still active when **753 of 3,755** graded event windows began (20.1%). There were 3,002 event windows without an active alert and eight ungraded reference windows. This measures coverage at the start of a fixed reference window. The 68.61% hit rate measures outcomes on the alerts' own windows. Several windows can still belong to the same underlying price swing. [Fixed-grid coverage](GRID_COVERAGE.csv)

Of all raw high flags, 439 were new runs whose first clock fell inside the 35-minute exclusion and 22,153 were continuations. Those continuations contained 16,798 graded event clocks. The counts describe overlapping forecasts and cannot count independent market moves. This test used existing terminal-movement labels. A long or short return after a paid fill and a tight stop remains a separate question. [Raw flag accounting](RAW_FLAG_ACCOUNTING.csv)

## Verification and review

The code sealed the grouping decisions for all 35,074 scheduled clocks and the comparison sets before joining settlements. The separate verification implementation reconstructed every run, all 1,271 notifications, 6,288 comparison rows and 5,434 scheduled grid clocks. It independently reproduced the three uncertainty intervals, the counts for all four rules in both years and overall, and the parent's raw-flag results. Every data input came from the completed 2022–23 package. The 2024-onward price reserve remained sealed. [Notification lock](NOTIFICATION_LOCK.json) · [Verification](VERIFICATION.json)

Fable approved the exact design unchanged before scoring. Track C recorded its own disposition before sending the verified results and code for a second review. Fable independently reproduced the primary interval and agreed with parking the rule. Track C corrected the weighting of a missing-data figure in the advisory text. Fable confirmed the correction and withdrew its initial suggestion that the result establishes a worst-in-band rank. [Fable's reviews and Track C's disposition](FABLE_REVIEW.md) · [Package index](DELIVERY.json)
