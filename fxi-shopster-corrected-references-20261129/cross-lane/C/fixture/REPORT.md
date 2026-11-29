# Experiment 20 MACD source fixture

Experiment 20 used **DEMA12 minus DEMA24 on completed Bid closes** at both approaches. The independent calculation reproduced the saved signed price and main-line changes, the first and second visit geometry, and every original flag on **23,000** directly verified episode rows. The largest absolute difference in the ADR-scaled price and oscillator changes was `4.27e-13`. [As-run implementation](../../../../fxi-track-c-math-policy-20261128/track-c/market_math_deep_20261129/20_repeat_visit/repeat_data.py) · [Source and output hashes](RESULT.json)

The audit covered **29,295 saved episode rows**, of which **9,741** used real levels. These counts include both timeframes and all three geometry modes, with the two shifted-level variants retained. Every saved row passed the stored visit-clock and flag identities. Direct reconstruction also recovered the four constituent closes at each visit. It decoded only wholly pre-2020 row groups. Two December 2019 USTech rows fell in the excluded straddling group. The saved 2020–21 rows and their donated features were checked from the sealed episode and feature tables. [Per-row readback](VISITS.parquet) · [Support detail](SUMMARY.csv)

## Definition and seed

Each exponential pass seeds its state from the first finite completed close in its observed segment. Two passes form `DEMA(x, n) = 2 × EMA(x, n) − EMA(EMA(x, n), n)`. The DEMA9 signal uses the resulting main line. The gap is main minus signal. Experiment 20 starts from at most 96 native bars before the session, and any missing one-minute constituent invalidates its native bar and resets the state. The 72-bar warm indicator applies at the start of the first measurement window. It is a separate recorded support state. [Registered definition](../../../../fxi-track-c-math-policy-20261128/track-c/market_math_deep_20261129/20_repeat_visit/PROTOCOL.md)

For each visit `Vi`, the code uses the closed timestamp and the bar three native intervals earlier. `mi = direction × (main[Vi] − main[Vi−3]) / ADR14`. Price progress `pi` uses the same signed difference and ruler on Bid closes. The approach sign is `+1` for highs and `−1` for lows. The flag requires `m2 > 0`, `m2 > m1` and `p2 < p1`. The diagnostic substitutes gap differences in those two oscillator operands on the original clocks. It retains the same prices, levels, and approach sides. [Paired operands](VISITS.parquet)

The synthetic case includes an explicit missing bar. On the first completed bar after that gap, main, signal and gap reset to zero. The bridge variant carries state and gives `−2.494026`, `−0.914120` and `−1.579906` at that same bar. The next valid one-point rise produces a reset main, signal and gap of `+0.130424`, `+0.046953` and `+0.083471`, checked by the closed-form step response. The EMA12–EMA26 with EMA9 examples show both first-value and SMA initialization. The latter first supports main on its 26th contiguous bar and signal on its 34th. [Synthetic values](SYNTHETIC.csv)

## Native signs and flags

Opposite signs below mean one strictly positive and one strictly negative level. The stronger-second column counts changes in `m2 > 0 and m2 > m1` before applying price progress.

| Market | Saved rows | Native rebuilds | Opposite main/gap sign V1 / V2 | Stronger-second changes | Flags added / removed |
| --- | ---: | ---: | ---: | ---: | ---: |
| EURUSD | 12,828 | 10,096 | 3,574 / 5,043 | 3,841 | 1,009 / 717 |
| GBPUSD, both views | 12,713 | 10,127 | 3,757 / 5,100 | 3,770 | 904 / 735 |
| USA500 | 507 | 269 | 107 / 135 | 123 | 34 / 30 |
| USTech | 3,247 | 2,508 | 1,077 / 1,310 | 1,042 | 272 / 214 |
| Total | 29,295 | 23,000 | 8,515 / 11,588 | 8,776 | 2,219 / 1,696 |

The original primary forward comparison has **1,107 real 5m interior pairs and 130 main-line flags** using the separately designated GBPUSD Bid-only view. The directly verified subset contains **576** pairs. It has **65 main flags and 69 gap flags**, with **51 additions and 47 removals**. Replacing the oscillator also changes 1,261 flags on 7,489 verified donor swaps and 319 flags on 1,706 verified shifted controls across the archive modes, frames and periods. The donor and shifted-line matches were independently recovered on every saved real row. [Cell counts](SUMMARY.csv)

At **2014-04-02 14:30 UTC**, USTech 5m episode 36 reached its first visit with main `−1.473069`, signal `−1.857504` and gap `+0.384434` index points. Its windows were 14:15–14:30 and 15:30–15:45 UTC. The saved main changes were `0.002901` and `0.003233` ADR, and the gap changes were `0.036020` and `0.006412` ADR. Price progress eased from `0.232917` to `0.035992` ADR. The main flag passes and the gap flag fails the stronger-second condition. [Historical witnesses](WITNESSES.csv)

## Donated 48-field tape

The donated tape uses the same Bid archive and a continuous, gap-aware history on its own native clock. All three oscillator fields are signed by side and divided by strict TR20. TR20 requires 20 observed adjacent true ranges, so its first support is at the 21st contiguous completed bar with a positive range. All 29,295 visit rows map to exact donated timestamps at both visits. The oscillator was finite on 25,419 V1 and 28,238 V2 row uses. The main and gap had opposite signs on 9,940 and 14,095 of those uses. The saved latest `project_macd` and `project_macd_change` matched their donated V2 values exactly. [Donated field definitions](../../../../fxi-track-b-cross-timeframe-20261126/run/04_development_tapes/USTech-5m/FIELDS.json) · [Independent field readback](RESULT.json)

The independent raw-prefix comparison covered **2,167,830** donated market-clock rows in the wholly pre-2020 groups. It reproduced the finite mask and the signed triples on **1,704,525** supported rows, with maximum absolute float32 error `1.20e-7`. At **2013-01-02 16:25 UTC** on USTech 5m, the archived long main was `−0.70652658`, signal `−0.72099257`, and gap `+0.01446595`. The independent computation used TR20 `3.7975` points and reproduced the signs and values. [Raw and archive witness](RESULT.json)

## Frozen actions and mark readback

All **4,286** local forward call/mark joins and the **124** USA500 transfer joins reproduced their scored tables. The labels use the same already-published away-first, through-first or neither path and preserve ambiguous masks. On the 5m interior HGB local cells, the published flag head placed **47** EURUSD, **60** GBPUSD Bid-only, and **one** USTech order. The transferred HGB flag head placed zero USA500 orders. [Original report](../../../../fxi-track-c-math-policy-20261128/track-c/market_math_deep_20261129/20_repeat_visit/REPORT.md) · [Decision and mark readback](ECONOMIC_READBACK.csv)

The raw-flag sensitivity uses only original focal rows with the archived flag head supported and both oscillator windows reconstructed. Its gap rule added/removed **20/19** EURUSD, **22/19** GBPUSD Bid-only, **1/2** USA500 transfer and **6/4** USTech actions. The resulting known normal-bp differences on those changed raw-rule actions were **−78.45**, **−10.50**, **−37.02** and **−154.91** respectively. The economic file retains known and uncertain labels, unpriced changes, and the archived learned action counts as distinct quantities. [Decision and mark readback](ECONOMIC_READBACK.csv)

Run `python -B macd_fixture.py verify` in this directory to recheck the fixture hashes, source files and Git-bound donated producer. [Delivery](DELIVERY.json)
