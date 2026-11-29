# GBPUSD three-minute directional economics

**STOP.** The frozen policy was evaluated on 1,023 admitted NY17 development sessions from 2018 through 20 December 2021. The primary outcome is stressed net basis points per scheduled session.

```text
Book         Priced    Entry?   Exit?  Blocked  Normal bp/session  Stress bp/session  Stress bp/trade
cash              0         0       0        0            +0.0000            +0.0000                —
hold_clock   10,121         3       6   29,653           -15.7535           -17.2626          -1.7449
price        16,291         8      13   29,697           -25.4504           -27.8779          -1.7506
seasonal      6,346         0       1   39,450            -9.9180           -10.8618          -1.7510
```

Book sums retain every scheduled session. Entry and exit question marks are unpriced attempts, and the sums are known subtotals.

```text
Held clock minus    Complete   Stress bp/session    Simultaneous 95% CI    Unmatched own/control
cash                1,014/1,023      -17.3007 [ -20.0842,  -14.5173]           9/0     
price                 998/1,023      +10.6048 [  +8.0820,  +13.1276]           7/19    
seasonal            1,013/1,023       -6.4385 [ -10.0536,   -2.8233]           9/1     
```

The paired complete-date intervals use 28-day calendar blocks and a shared critical value of 2.2964. The full-roster known difference, complete-date normal comparisons, and missing-payoff tipping magnitudes are in [CONTRASTS.csv](CONTRASTS.csv).
The tape does not bound the unmatched payoffs. The complete-date intervals leave those payoffs unidentified.

```text
Same-clock control     Known comparisons     Shared side   Both gated   Both priced    Stress bp/known clock
price                   39,774/39,783       35,906      14,116         2,145                  +0.0684
seasonal                39,767/39,783       27,129       4,552           157                  +0.1415
```

The same-clock controls use their own signs at every held-clock gate call, independent of their own gate and capacity.

The held-clock book had 3,903 stressed wins and 6,218 losses. Its average win was +5.849 bp and its average loss -6.512 bp. Its mean adverse excursion was -7.130 bp across 10,007 priced trades with complete observed paths. Known daily stressed subtotals had an additive maximum drawdown of 17,679.66 bp.

The last decoded quote minute was 2021-12-20T12:49:00+00:00. The following mixed December 2021/January 2022 row group remained unopened. The inherited executable reference crosses paired minute openings and records a first quote timestamp. The archive does not observe actual order fills.

[Annual book results and risk](BOOK_SUMMARY.csv) · [Paired dated contrasts](DAILY_CONTRASTS.csv) · [Same-clock summaries](SAME_CLOCK_SUMMARY.csv) · [Frozen call cutoffs](CUTOFFS.json) · [Source custody](QUOTE_SOURCE.json) · [Result receipt](RESULT_LOCK.json)
