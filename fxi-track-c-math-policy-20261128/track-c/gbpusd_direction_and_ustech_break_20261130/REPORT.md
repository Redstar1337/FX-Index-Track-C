# GBPUSD direction and USTech breakout selection

**Stop both tested policies.** The GBPUSD forecast held a small advantage on direction at the same decision times. Its trades lost after spread and commission. The USTech breakout filter had positive known returns, but its advantage over an ordinary time-and-volatility filter was too uncertain to qualify. Four GPT-6.2 Sol workers at maximum reasoning ran and independently verified the two studies in parallel. [Registered design](PROTOCOL.md)

## GBPUSD 3-minute directional trades

The candidate traded the most confident tenth of its original 2017 forecasts using an earlier fixed boundary, then applied that boundary to 2018 through 20 December 2021. Each accepted trade crossed the actual Bid/Ask at T+1 and reversed at T+31. Across **1,023 scheduled NY17 sessions**, the candidate made **10,121 priced trades** and had nine unpriced instructions. Known signed midpoint movement added **1.85 bp per scheduled session**. Crossing cost 7.71 bp, commission 9.89 bp, and the additional stress cost 1.51 bp. The known net subtotal was **−15.75 bp/session at normal costs** and **−17.26 bp/session under stress**.

```text
GBPUSD stressed candidate minus       Complete sessions   Mean bp/session    Simultaneous 95% interval
Cash                                       1,014/1,023            -17.301             [-20.084, -14.517]
Price-only policy                            998/1,023            +10.605             [ +8.082, +13.128]
Historical session-rate policy             1,013/1,023             -6.438             [-10.054,  -2.823]
```

The price-only policy completed 16,291 trades. Both policies averaged roughly −1.75 stressed bp per priced trade. The candidate's benefit over price-only at identical decision times was only +0.068 bp per known comparison. Against the historical session-rate side it was +0.141 bp. The candidate won 3,903 of 10,121 priced trades under stress (38.6%). Its average winner was +5.85 bp, and its average loser was −6.51 bp. Pairwise intervals use jointly identified session comparisons; the missing payoffs on other dates remain unbounded. [GBPUSD results](gbpusd/REPORT.md) · [Independent verification](verify_gbpusd/VERIFICATION.json)

## USTech 5-minute fixed breakout

The original break chose the direction. The frozen 10 bp terminal-movement forecast chose whether to admit each watch. The ordinary filter used time of day and recent volatility. Each filter selected 38 of 366 eligible earlier watches, with 34 selections in common. During development the score selected **1,471 of 3,519** supported watches, and the ordinary filter selected **1,341**. The remaining 629 of the original 4,148 watches came after the last forecast each day. The one-position replay retained opportunities that became available when a filter skipped an earlier trade.

```text
USTech book                       Priced   Unknown   Normal bp/session   Stressed bp/session
Original fixed break               2,332        11              +1.514                +0.853
Fixed break, score hours only      2,116        11              +1.604                +1.003
Frozen movement filter             1,001         5              +2.479                +2.191
Ordinary time/volatility filter      942         5              +2.152                +1.880
```

These are known-payoff subtotals across all **975 scheduled cash sessions** with the original modeled index execution costs. The score filter gained **+0.311 stressed bp/session** over the ordinary filter, with a simultaneous 95% interval of **−0.612 to +1.234**. The same five unpriced outcomes occurred in both books and cancel for that comparison. Per priced trade, the gain was **+0.188 bp** with an interval of **−0.708 to +1.084**. Different trade counts leave uncertainty from the five missing exits in that comparison. The score filter won 26.67% of priced trades, with an average winner about 3.04 times its average loser. None of the four registered stressed lower limits cleared zero. This result closes the proposed progression from this filter to a new breakout bracket. [USTech results](ustech/REPORT.md) · [Independent raw replay](verify_ustech/REPORT.md)

## Evidence and limits

Both tests used previously studied development dates in the calendar window **1 January 2018 through 20 December 2021**, 1,450 calendar days inclusive. The GBPUSD verifier reproduced every scheduled book state and the interval calculations; a verifier-only integer conversion was corrected before any verification result was written. The final comparison agreed to floating-point precision. The USTech verifier reconstructed every one of the 4,148 development break paths. GBPUSD used historical paired quote openings. USTech reproduced the earlier CFD midpoint and modeled micro-futures execution charges. Neither study observed broker fills. No price or outcome dated 2022 or later was used. The research reserve begins **1 January 2023**. [Reserve correction](../post_hold_adviser_review_20261129_RESERVE.md)
