# Scheduled 14:00 Fed statement continuation

**Decision. Park the fixed USTech continuation rule.** All 31 scheduled events and their 31 ordinary controls priced in 2018–21. Following the first five-minute response earned **−0.72 bp per scheduled event after normal modeled MNQ costs**, against cash, and **+1.50 bp per event** against the ordinary rule. The simultaneous 95% bands were **[−9.04, +7.60]** and **[−7.88, +10.88]** bp. The ordinary reference itself averaged −2.22 bp. The support floor passed. The registered positive-benefit and leave-one-event requirements failed.

## Calendar and execution

The 09:45 New York calendar identified 70 regular 14:00 dates in 2013–21. Chronological prior counts were 7, 8, 8, 8 and 8, or 39 for 2013–17. Forward development counts were 8, 8, 7 and 8, or 31 for 2018–21. These are physical events shared across the four markets. The dated source establishes the expected time. The study has no measurements of actual release time, policy result or surprise sign.

```text
09:45 release-calendar disposition                     Dates
Advance-known regular 14:00                               70
Ordinary candidates after applying named exclusions     3211
  Of those, regular cash clock and open USTech           2139
Announced day with unknown time                            1
Known superseded March statement                           1
Outside-regular-calendar statement audit exclusions        4
All calendar dates                                      3287
```

January 30, 2013 is the unknown-time case. The March 15 notice superseded the scheduled March 18, 2020 statement before that day's 09:45 gate. The four outside-calendar statement dates excluded from the ordinary roster were October 11, 2019, and March 3, 15 and 23, 2020. These four exclusions use the separately archived audit. The control rule took the nearest unused ordinary session in the same year, weekday and New York UTC offset within 42 days, with earlier dates first on ties. Calendar eligibility alone assigned all 70 pairs. Every selected date was seven days away, including three later controls in forward development. All four markets used identical event and ordinary dates. The control comparison does not adjust for news from other sources or pre-event volatility.

The decision compares admitted paired midpoint closes of the 13:59 and 14:04 New York bar starts, requiring every minute in between. The information clock is 14:05. A rise issues a long, a fall issues a short, and a tie stays cash. Missing or invalid observation windows have a separate no-order state. The only opening attempt is the 14:06 paired opening and the only mark is the 14:25 paired **opening**. The original cash-session clock for each index and New York 17:00 FX session calendar admit this window on all 140 selected dates. Winter statement, decision, opening and mark map to 19:00, 19:05, 19:06 and 19:25 UTC. Summer maps to 18:00, 18:05, 18:06 and 18:25 UTC. Exact minute presence and completed closes govern the signal.

The prior-only winter tracer used February 1, 2017. Its scheduled flag was known at 14:45 UTC (09:45 New York). USTech bid/ask closes were 5137.983/5138.631 at the pre-response clock and 5139.247/5141.330 at the response close. The 19:06 UTC open was 5141.205/5142.131 and the 19:25 mark was 5151.583/5152.531. The midpoint response was +3.856 bp. The modeled long earned $20.778 before friction and $18.058 net on $10,284.086 of sided entry notional, or +17.559 bp. The matched ordinary January 25 trade was short and earned −$1.902 (−1.847 bp). The summer trace on July 26, 2017 verified the calendar and session clocks. [Clock and quote checkpoint](01_CLOCK_QUOTE_CHECKPOINT.json) · [Archived 2017 schedule](https://www.federalreserve.gov/newsevents/pressreleases/monetary20160628a.htm) · [Standing 14:00 rule](https://www.federalreserve.gov/newsevents/pressreleases/monetary20130313a.htm) · [March revision](https://www.federalreserve.gov/mediacenter/files/FOMCpresconf20200315.pdf)

The observed index quotes are CFD minute OHLC. Their stored increment was 0.001 index point and the underlying side-specific opening event times are unresolved within the minute. The futures proxy applies 0.125 spread and 0.250 slippage points per leg around the CFD midpoint, with $0.61 fees per leg. Normal all-in friction was $2.72 per modeled MNQ and $4.97 per modeled MES. FX uses the exact minute's first archived paired quote, with observed bid/ask for the side and a fee of 0.5 bp on each sided execution price. Observed FX prices lay on a 0.00001 grid. For the February 1 EURUSD long, buy 1.07783 and mark at bid 1.07657. The paired events occurred 7 ms and 209 ms into their respective minutes. Fee per base unit was $0.00010772 and net was −$0.00136772 per unit (−12.690 bp). All basis-point returns use sided entry notional.

## Forward development, 2018–21

Each book has 31 scheduled dates. Tried means an order was issued for the due minute. Entered means the exact opening was usable. Priced means a trade also had the exact mark. Net is known total divided by 31 dates. Costs are positive deductions and are in bp per date. An unsupported signal produces policy cash. An issued trade with missing mark stays unresolved.

```text
Market   Date type   Tried Entered Priced  Gross  Spread   Slip    Fee    Net     Net/trade
USTech   Scheduled      31      31     31  +0.766   0.274  0.547  0.668  -0.722       -0.722
USTech   Ordinary       31      31     31  -0.722   0.275  0.551  0.672  -2.220       -2.220
USA500   Scheduled      31      31     31  +2.273   0.775  1.550  0.757  -0.809       -0.809
USA500   Ordinary       29      29     28  +0.907   0.694  1.388  0.677  -1.852       -2.051
EURUSD   Scheduled      31      31     31  +4.100   0.287  0.000  1.000  +2.813       +2.813
EURUSD   Ordinary       30      30     30  +0.298   0.235  0.000  0.968  -0.904       -0.934
GBPUSD   Scheduled      28      28     28  +3.331   0.708  0.000  0.903  +1.720       +1.904
GBPUSD   Ordinary       29      29     29  +0.792   0.609  0.000  0.936  -0.753       -0.804
```

The two USTech intervals control jointly for its co-primary contrasts. The other shown intervals are marginal 95% estimates. All eight intervals also span zero under the shared simultaneous calculation in the result file. The 10,000 draws use the same physical event-week blocks within each year for all markets and contrasts. Event net is against cash, and lift subtracts the ordinary date's own signal rule, market by market. A strict pair requires complete signals, including genuine ties, and both exact quote clocks on both dates.

```text
Market   Strict dates     Event net   95% band          Paired lift    95% band
         Level / pair                    bp                               bp
USTech      31 / 31          -0.72    [-9.04, +7.60]        +1.50      [-7.88, +10.88]
USA500      31 / 28          -0.81    [-6.03, +4.46]        +0.98      [-5.42,  +7.57]
EURUSD      31 / 31          +2.81    [-1.02, +6.39]        +3.72      [-0.46,  +7.76]
GBPUSD      28 / 27          +1.72    [-1.62, +4.96]        +2.47      [-1.22,  +6.04]
```

USA500's ordinary quote on September 19, 2018 lacked the exact 14:25 mark after entry. Two other ordinary signals lacked a complete six-minute window. The +0.98 bp paired point is the known sum over all 31 dates and uses only 30 known payoff differences. The strict 28-pair average is −0.41 bp. For the single missing paired difference, the prior fifth- and 95th-percentile charges yield −0.57 and +2.47 bp per scheduled event respectively. A missing paired difference of −30.28 bp would make the result zero. The source offers no usable two-sided hard payoff bound. EURUSD ordinary had one tie. GBPUSD event dates had three incomplete signals, and ordinary dates had one incomplete signal and one tie. Those cash outcomes stayed in policy counts. The paired FX and primary USTech net differences had no unresolved payoffs. [Dated pair ledger](DATED_PAIRS.csv) · [Clock and quote coverage](QUOTE_AND_CLOCK_COVERAGE.csv)

## Movement and fragility

The means below describe observable midpoint windows. First move is absolute 13:59–14:04 close change. Already elapsed is the pre-response close to the 14:06 open, signed to the order side. Post-entry absolute move and signed continuation use exact 14:06 and 14:25 mids. The signed series require an issued side and the corresponding quote clocks.

```text
Market  First move bp  Already elapsed bp  Post-entry absolute bp  Signed continuation bp
        Fed  Ordinary  Fed      Ordinary   Fed         Ordinary   Fed        Ordinary
USTech  30.38    7.65  28.61        7.47   17.22           8.67   +0.77         -0.72
USA500  24.33    6.51  21.98        5.89   11.68           6.23   +2.27         +1.00
EURUSD  14.88    1.36  15.63        1.09    8.82           2.48   +4.10         +0.31
GBPUSD  13.45    1.57  14.23        1.54    8.95           3.37   +3.69         +0.85
```

USTech's response and subsequent movement were both greater on event dates. An average 28.61 signed bp had already passed by entry, including an average −1.80 bp gap between the signal close and entry in the signal direction. Median observed entry/mark spreads for scheduled events were 1.216/1.162 bp on USTech, 0.927/0.878 on USA500, 0.262/0.267 on EURUSD and 0.772/0.672 on GBPUSD. The economics table applies the stated modeled friction to index mids. EURUSD posted positive points for both contrasts in all four years and after every single-event omission, but the transfer uncertainty bands cross zero. GBPUSD absolute net was negative in 2019.

```text
USTech            2018       2019       2020       2021     Leave-one-event range
Event count          8          8          7          8
Net vs cash      -2.23      +3.84      -7.85      +2.46         -2.33 to +1.30
Paired lift      -7.81      +5.27      +3.06      +5.67         -0.03 to +3.81
```

Dropping June 19, 2019, the largest absolute contribution in each USTech contrast, gives +1.30 bp versus cash and +3.81 bp paired. Dropping September 18, 2019, gives −2.33 and −0.03 bp. Leave-one-week results are identical here because the forward event weeks each contain one event. The earlier 2013–17 USTech sample supported 35 of 39 event weeks for both contrasts. Its SD was 27.26 bp for event net and 33.07 bp for paired lift. At 31 event weeks the prior variance implies an 80%-power detectable effect of 15.67 bp versus cash and 19.01 bp versus ordinary, with the two-sided .025 per-contrast planning level. Prior support alone implied 27 weeks and detectable effects of 16.89 and 20.49 bp. These are planning scales under exchangeable week contributions within the planning approximation. The actual forward bands are reported separately. The experiment cannot resolve small effects reliably.

## Custody and verification

Calendar matching and the trading specification were sealed before forward scoring. Orders were frozen from completed observation windows before the forward opening and mark join. The tape loader projects the development tape through the cutoff. Decision code accesses the signal windows only. Archive identities were bound to canonical source `10e4cf1c032222a519db8f633043fbed235f8baf` and the clean inherited runner `482443ddc5774150d9b35dc48a8c557ed8c19cdc`. Price projections for this study ended before January 1, 2022.

An independent implementation reconstructed all 3,287 calendar rows and 70 matches, decoded the hashed original CFD day/side minute records directly, and independently projected just the selected FX archived minutes. It reproduced all 560 prior/forward decisions and valuations with separate rational cash arithmetic and zero reported rounding difference in the compared USD and bp fields. It rebuilt the power inputs, annual points, leave-one-date points and all eight uncertainty comparisons. [Frozen protocol](PROTOCOL.md) · [Economic ledger](MARKET_ECONOMICS.csv) · [Results](RESULTS.json) · [Independent verification](INDEPENDENT_VERIFICATION.json)
