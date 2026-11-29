# Track C handback · EURUSD mathematical forecasts and learned entries

**Park the tested Fibonacci entry.** Across 4,152 scheduled EURUSD five-minute decisions, the model took 120 trades and averaged −0.802 net bps per trade, or −0.0232 bps per opportunity. It lost after costs in all four forward-development years. Adding Fibonacci distances produced almost the same result as ordinary swing geometry. The observed gain over shifted levels was small enough that the uncertainty interval includes losses and gains. [Corrected scorecard](quote_precision/SCORECARD.csv) · [Paired comparisons](quote_precision/RESULT.json)

## What the models learned

Every model saw the same schedule and chose long, short or cash using expected net bps from earlier data. A trade crossed the observed spread, paid 0.5 bps commission per side on the actual transacted notional, and used the same evaluation exit. The 4,048 supported forecasts included 2,034 upward moves, 2,001 downward moves and 13 exact midpoint ties. Each arm stayed flat on all 98 clocks with missing history and six with ambiguous swings. Every selected order had a witnessed entry and exit. [Protocol](PROTOCOL.md) · [Coverage by year](quote_precision/COVERAGE.csv)

```text
                     Orders       Net bps per     Net bps per   Direction   Move error
Model                long/short    opportunity    priced trade   Brier loss      in bps
Price                    0/29          +0.0055         +0.783       0.249982       4.801
Plain swing              6/103         -0.0228         -0.870       0.250208       4.812
Shifted levels           3/111         -0.0292         -1.064       0.250256       4.813
Fibonacci levels         2/118         -0.0232         -0.802       0.250260       4.813
```

The Fibonacci trades earned +0.198 bps per trade after crossing the spread and before commissions. Average commission was 1.000 bps per trade. The plain price model also produced lower direction-probability loss and lower mean absolute error for movement size. The Fibonacci model took 118 shorts and two longs. These clocks provide little evidence about long entries from this rule.

```text
Absolute or paired result                 Net bps/opportunity    Simultaneous 95% interval
Fibonacci                                          -0.02318          [-0.06656, +0.02019]
Fibonacci minus price                              -0.02865          [-0.07202, +0.01473]
Fibonacci minus plain swing                        -0.00035          [-0.04372, +0.04303]
Fibonacci minus shifted levels                     +0.00603          [-0.03735, +0.04940]

Fibonacci by year        Scheduled     Trades     Net bps/opportunity
2018                         1,044         49                -0.03984
2019                         1,044         22                -0.03551
2020                         1,048         35                -0.01275
2021 through Dec 22          1,016         14                -0.00416
```

The intervals resample 208 calendar weeks together across arms. The registered advancement rule required positive simultaneous lower bounds and positive net performance in at least three forward years. The rule failed both conditions. The study measures independent opportunities under a fixed 30-minute comparison horizon. A learned held-position exit remains a separate research question. [Machine-readable annual differences](quote_precision/PAIRED.csv)

## A decision and its held-exit target

On 2 January 2018 at 09:00 UTC the first supported Fibonacci forecast stayed flat. At 10:00 UTC the same earlier-fitted model gave a 41.0% probability of an up move and an expected move of −1.24 bps. Its estimated net payoffs were −2.46 bps long and +0.023 bps short, so it sold. The first Bid at 10:01:00.507 was 1.20754. By 10:15, the last closed Ask was 1.20679 and the short's liquidation mark was +5.21 net bps. An exit decision then could buy the Ask at 1.20670 at 10:16:01.201 for +5.96 net bps. Holding until 10:31:00.474 bought the Ask at 1.20717 for +2.06 net bps. The held-position target, hold minus exit now on that same short, was −3.89 bps. Only the earlier price path was available when making the held decision. [Sealed call and held path](quote_precision/FORWARD_CALL.json) · [Earlier long and short training example](quote_precision/TRACER.md)

## Sources and scope

The market study ran from 1 January 2013 through 22 December 2021, 3,278 calendar days inclusive. The four annual forward folds span 1 January 2018 through 22 December 2021, 1,452 calendar days inclusive. Each weekday had four prespecified London decision hours. The 2021 endpoint keeps the last full decision day available from Parquet row groups containing exclusively pre-2022 observations. Source groups 0–336 were decoded. The experiment used EURUSD at 5m. GBPUSD, both index proxies and 15m retain separate research questions. [Source verification](quote_precision/SOURCE_VERIFICATION.json) · [Annual forecast seals](quote_precision/FORECAST_SEAL.json)

Ahmed's 28 November SAT report v1.0 and the complete archive matched their supplied hashes. All 18 experiment ZIPs matched the archive index. Experiments 15, 16 and 18 describe work on finite SAT instances. Soft relation penalties are a proposed continuation in that report. The trading predicates, penalty search, Fibonacci distances, prime lags and zeta-frequency transform are Track C proposals. The latter two transforms and their controls were computed on one known price prefix as a feasibility check. Their market payoffs and the SAT policy remain untested. [Source-to-feature map](FEATURE_CONTROL_MAP.md) · [Worked mathematical inputs](MATH_PREFIX.json) · [Owner filenames and full hashes](PICKUP.json)

**Verification and correction.** The initial implementation gave three exact quote-midpoint ties tiny signed changes. The corrected implementation grades direction and movement from integer EURUSD ticks and reproduces all 16,608 economic decisions with zero order changes. The initial run is preserved. A separate Track C implementation checked the training windows, model coefficients against their fitting equations, all scores and orders, weekly intervals and both held-exit targets. All six entry/early-exit/final quote records in the two worked cases matched the first tick of the stated minute in dated JForex CSVs. [Correction record](quote_precision/CHANGE.md) · [Verification receipt](VERIFICATION.json)
