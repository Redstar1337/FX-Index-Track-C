# Experiment 20 · Momentum and progress at a second approach

**The stronger-second-MACD, weaker-price-progress flag did not qualify.** None of the 30 primary contrasts cleared the registered simultaneous and adverse-label criteria. The EURUSD 5m HGB flag model improved Brier loss over price by **0.006516**, simultaneous 95% **[−0.003037, +0.016069]**. It lost **0.003722** to the matched first-visit swap on the same episodes. Adding the binary flag to the continuous paired model produced identical HGB probabilities in all three locally fitted 5m interior cells. The result preserves the earlier decision to park the flag. [Paired intervals](PRIMARY_INTERVALS.csv) · [Earlier two-visit result](../../market_math_wave1_20261129/REPORT.md)

## Support and what changed

Prior-day and prior-week extrema became available at their recorded completed closes. Each second visit uses its own complete three-change price and DEMA12−DEMA24 window after the first window and a witnessed out-of-zone release. Missing bars reset the episode. The strict sensitivity needs a deeper release before the second window. The overshoot sensitivity includes a through-level close or a qualifying contact wick while retaining the same disjoint-window rule. [Protocol](PROTOCOL.md) · [Annual support](SUPPORT.csv)

| 5m interior view | Episodes / unique-label episodes | Flags | Warm pairs / warm flags | Prior-week level pairs | Real/shift matched pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| EURUSD | 497 / 483 | 64 | 337 / 43 | 128 | 47 |
| GBPUSD canonical | 4 / 4 | 1 | 4 / 1 | 0 | 1 |
| GBPUSD Bid-only ruler | 469 / 461 | 50 | 338 / 34 | 111 | 65 |
| USA500 | 31 / 31 | 6 | 17 / 5 | 7 | 7 |
| USTech | 110 / 109 | 10 | 108 / 10 | 27 | 21 |

Across the four markets, using the separately identified Bid-only GBPUSD view yields 1,107 interior pairs and 130 flags. None of the canonical GBPUSD cells supported an earlier fit. USA500 had five donor-matched, resolved fitting rows at the primary clock. Its local fit remained unsupported. Earlier-only USTech models transferred to 31 USA500 episodes. HGB improved by 0.016322 Brier versus its transferred price arm and lost 0.009766 versus its swap arm on the 22 episodes with USA500 donors. The transferred HGB flag threshold issued zero orders. [Fit counts](FIT_USA500.csv) · [Frozen transfer addendum](PREFORWARD_TRANSFER.md) · [Transfer results](CONTRASTS.csv)

The actual pre-open quote prefix supplies 72 consecutive completed bars by the first measurement start on 108 of 110 USTech 5m interior episodes, including all 10 flags. None reaches that warmth entirely inside the cash session. EURUSD and GBPUSD Bid-only have 281 and 255 post-gap interior pairs. Each keeps both visits inside the new observed segment. The same-frame swap matches earlier-week first visits on the same level family, polarity and warmth, then compares first-window distance, price progress, volatility and elapsed fraction. In the shifted-level comparison, the first visit changed on 29 of 47 EURUSD co-pairs, 43 of 65 GBPUSD Bid-only co-pairs and 10 of 21 USTech co-pairs. USTech’s interior shifted sample provided 22 earlier resolved episodes, below the model floor. Its 5m overshoot matched-line result used 72 forward co-pairs. [Eligibility and oscillator support](SUPPORT.csv) · [Shifted-placebo scores](CONTRASTS.csv)

| View | 5m strict pairs / flags | 5m overshoot pairs / flags | 15m interior pairs / flags |
| --- | ---: | ---: | ---: |
| EURUSD | 459 / 61 | 236 / 20 | 300 / 31 |
| GBPUSD Bid-only ruler | 420 / 49 | 206 / 27 | 268 / 18 |
| USA500 | 31 / 6 | 33 / 4 | 9 / 1 |
| USTech | 108 / 10 | 151 / 16 | 33 / 1 |

Variants share many paths. The 15m visit windows span 45 minutes each on their native bars. The USTech 15m interior cell had 27 earlier resolved donor-matched labels and stayed below the 30-row linear floor. The 15m overshoot fit had 39 earlier rows. The ordinary inputs retain actual CFD Bid/Ask quote-feed volume and price state, shared ADX/path fields and the latest exact-clock project MACD/RADS in oscillator arms. FX stayed missing for volume because its paired source has no volume column. [5m and 15m scorecards](SCORECARD.csv) · [Calibration with label bounds](CALIBRATION.csv)

## Paid decisions

The aligned outcomes grade away-first, through-first or neither from the paid T2+1 opening at equal log-distance barriers. A quoted spread and normal fees enter both compared policies. The economic replay uses a single focal episode per clock, and the away-only threshold is set on 2017. Count-matching ranks on the price score within each year and approach side using no realized payoff. This isolates the effect of the selected observations at equal participation. [Cash decomposition](ECONOMICS.csv) · [Simultaneous net comparisons](ECONOMIC_INTERVALS.csv)

| 5m HGB view | Focal episodes | Flag-model orders | Normal known sum vs cash, bp | Changed vs count-matched price | Paired known sum, bp |
| --- | ---: | ---: | ---: | ---: | ---: |
| EURUSD | 473 | 47 | −33.82 | 32 | −39.10 |
| GBPUSD Bid-only ruler | 451 | 60 | −254.57 | 32 | −134.67 |
| USTech | 107 | 1 | −6.12 | 0 | 0.00 |

Each displayed delta was priced. Stress preserved the losses against cash. The simultaneous matched-price interval includes zero in both FX cells, and USTech’s one selected observation is identical to the count-matched price choice. The 5m transfer to USA500 issued no HGB orders. The costs and brackets evaluate overlapping opportunities and do not establish broker fill or portfolio performance. The index paths use modeled CFD quotes. [Paid results by mode and year](ECONOMICS.csv)

## Custody and readback

The local forecasts use fixed 2013–16 fitting, the purged 2017 action threshold and 2018–21 reused development through 20 December. Forecasts and the USA500 transfer were sealed before any new forward marks. The independent verifier reconstructed 144 real episode paths, including exact windows, resets and MACD state, and checked matched donor and shifted examples, all 30 primary intervals and 304 economic contrasts. One pre-fit noncontiguous-array compilation issue was resolved before feature outputs with both original bytes and the corresponding receipt preserved. A final aggregation issue used the DataFrame mode method in place of its column. The replacement finalizer verified the existing marked joins and used the original scoring functions and exact same frozen inputs. [Forecast lock](FORECAST_LOCK.json) · [Verification](VERIFICATION.json) · [Scoring receipt](SCORES.json)

To replay in a fresh sibling directory, run `python -B repeat_data.py register`, then `features MARKET` and `mark MARKET prior` for all four markets. Run `repeat_fit.py fit MARKET` for each, then `repeat_fit.py transfer` and `repeat_fit.py lock`. After `repeat_data.py mark MARKET forward` for each, run `repeat_finalize_scores.py` and `verify_repeat.py`. Source readers stayed in the pre-2022 reserve boundary. [Implementation](repeat_data.py) · [Delivery receipt](DELIVERY.json)
