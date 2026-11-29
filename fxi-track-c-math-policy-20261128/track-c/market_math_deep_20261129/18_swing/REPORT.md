# Experiment 18 · Multi-session forecasts and carry

Holding through three scheduled sessions saved quote-and-fee costs versus flattening and re-entering in both FX pairs. The matched index-proxy intervals crossed zero at the primary clock. The learned overnight choice showed no reliable advantage over always holding or the linear state control in the primary comparisons. Financing, dividends and contract roll are outside the measured component.

## Matched carry

The primary decision comes one hour before the origin session ends, using the sign of the frozen earlier fitted three-session forecast. The position opens at the next minute's exact opening. Every arm shares the entry crossing, size, direction, terminal date and one-position capacity schedule. Flattening crosses the final minute's opening and the next exact scheduled opening at each seam. The interval uses complete paired origin dates, including dates when the book made no attempt. The absolute arms are net of observed quote and modeled fee components on complete positions, with modeled quotes for index proxies. Break-even is the incremental carry cash flow divided by the matched elapsed calendar nights.

```text
                 Priced /     Hold vs flat per scheduled      Hold / flat bp     Elapsed    Break-even
Market           attempted    origin, bp (95% interval)       per known path      nights    bp/night
EURUSD             166/191    +1.175 (+0.722, +1.628)          -4.171 / -11.327      680       1.747
GBPUSD             113/158    +1.342 (+0.561, +2.123)         +10.178 /  -1.592      455       2.923
USA500             147/159    +2.495 (-3.739, +8.729)         +11.716 /  -5.053      632       3.900
USTech             145/155    +3.415 (-2.157, +8.988)          -3.456 / -26.774      623       5.427
```

EURUSD and GBPUSD's average signed midpoint gaps on the complete positions were −0.218 and −1.022 bp per position. Avoiding the extra crossings and fees contributed +7.374 and +12.791 bp, respectively. Their carry-versus-flat intervals also remained positive at both clocks in the one- and five-session variants. The primary unresolved groups were 25 EURUSD, 45 GBPUSD, 12 USA500 and 10 USTech attempts. The known advantage would net to zero if the unresolved EURUSD and GBPUSD attempts averaged −47.5 and −29.6 bp in paired differences, respectively. The GBPUSD absolute known component remains conditional on the omitted costs and missing paths. Calendar nights and elapsed hours are recorded separately.

The held models trained on 2015–17 positions whose entry decisions had already been issued by earlier models. For the primary EURUSD three-session book, the nonlinear rule beat flat by +0.882 bp per resolved origin [0.475, 1.289] but lagged hold-all by −0.293 [−0.498, −0.088]. The other three learned-versus-hold intervals and all learned-versus-linear intervals crossed zero. Across development cells and horizons, 4,827 positions were attempted and 4,299 had complete paths. The yearly and regime tables preserve regular FOMC dates, earlier-volatility regimes and multi-night boundaries. [Book scores](CARRY_SCORE.csv) · [Paired intervals](PAIRED_CONTRASTS.csv) · [Coverage](CARRY_COVERAGE.csv) · [Regimes](CARRY_REGIMES.csv)

## Forecasts

Three-session sign Brier differences between the rich and simple models crossed zero in every fitted cell. So did all three same-horizon held-out-name comparisons. The physically pre-cut AAPL, MSFT and HBI histories supplied 753 scored three-session dates per identity in 2018–20. All 244 scheduled 2021 origins per identity are retained as unsupported by that release. Equity prices are adjusted, with the retained permanent identity and 2020 raw/adjusted range witnessed.

The MSFT next-gap fit trained on the two other names improved Brier versus the local rich fit by 0.01951 [0.00207, 0.03695] on 755 dates. USTech's 60-minute-origin rich next-gap Brier gain was 0.02633 [0.01045, 0.04221] versus the linear price model and 0.00189 [−0.01051, 0.01428] versus the price-only tree. Three-session remaining adverse paths require complete observed extrema on every included scheduled session. At the 60-minute clock, support was 157 EURUSD, 90 GBPUSD, 246 USA500 and 542 USTech scored paths for each orientation. The scores and calibration tables retain the origin dates and label-specific denominators for all one-, three- and five-session targets. [Forecast scores](FORECAST_SCORE.csv) · [Gap calibration](GAP_CALIBRATION.csv) · [Label coverage](LABEL_COVERAGE.csv)

## Source readback

Readback independently prices the four competing cash-flow paths, pairs exact FX/CFD archive openings across closure, checks that unsupported seams end the scored path, and matches the point estimates to the sealed calls. The evaluation uses earlier-only models, reused 2018–21 data ending 20 December, paired FX sides and explicitly modeled index crossings. The US observations are forecast-only. The omitted cost is the net incremental overnight adjustment the measured quote-and-fee advantage could absorb. No broker funding/borrow, dividend schedule, contract roll or native future execution was measured. [Source traces](SOURCE_TRACES.json) · [Independent readback](VERIFICATION.json)

Run `py -3.13 -B swing.py verify` from this directory. The frozen rerun is `py -3.13 -B swing.py run` in a new sibling evidence directory with the code and protocol. [Protocol](PROTOCOL.md) · [Delivery receipt](DELIVERY.json)
