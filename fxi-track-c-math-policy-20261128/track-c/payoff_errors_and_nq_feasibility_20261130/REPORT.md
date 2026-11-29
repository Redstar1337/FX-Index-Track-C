# What the USTech trading decisions cost

**The movement-augmented policy needed 1.37 additional bp per priced trade to reach cash at normal costs, or 1.61 bp under stress.** Nine of its 16 losing trades had a profitable opposite side. On the other seven, either side lost. Wrong-side decisions accounted for the larger share of realized losses, and avoiding the seven both-losing entries would also have been enough to clear cash in this particular sample. The policy traded only 25 times on ten dates. A prospective signal for either type of correction still has to be demonstrated. [Booked economics](ECONOMICS.csv) · [Capacity-aware comparisons](COUNTERFACTUALS.csv)

The rule was fixed before this diagnostic. It used the earlier study’s selected 0.10 ADR14 target, 0.05 ADR14 stop and T+30 deadline, with a modeled paid entry at T+1. The window was 2 January 2020 through 20 December 2021, 719 calendar days and 486 scheduled cash sessions. Cash is zero. All economic results reuse the parent’s sided entry, next attainable liquidation opening, gaps, spread/aggression pad, commissions and uncertain-path treatment. [Protocol](PROTOCOL.md) · [Original reward/risk result](../ustech_5m_reward_risk_search_20261129/REPORT.md)

## The available actions

Of 34,506 scheduled closes, 33,148 were eligible and 33,137 had both normal-cost cash payoffs. The 11 incomplete pairs all received a pass from both frozen models. Among pairs with known cash payoffs, 2,132 had more than one possible first event on at least one side. Their cash returns were priced under the original observable liquidation rule, which did not require inventing the order of intraminute extremes.

| Net outcome at a decision | Paired clocks | Share | Augmented policy's actual trades |
| --- | ---: | ---: | --- |
| Long positive, short negative | 11,498 | 34.70% | 2 long, 5 short |
| Short positive, long negative | 10,693 | 32.27% | 7 short, 4 long |
| Both negative | 10,835 | 32.70% | 7 trades |
| Both positive | 111 | 0.33% | 0 trades |

There were no zero payoffs among the complete pairs at normal cost. The augmented model nominated only 29 trades. Four were blocked by occupied positions. It passed on 22,280 eligible, fully priced clocks on which at least one side would have paid. Those 30-minute windows overlap extensively. Their count describes missed choices in hindsight; it is not an attainable trade count or return. The ordinary rule nominated 34 and booked 30. [All counts by policy, year and cost](PAYOFF_CLASSES.csv)

## Choosing a side, weighted by what it was worth

Across all paired clocks, the augmented model ranked the better side correctly **49.30%** of the time under the parent’s equal-session weighting. Weight each decision additionally by the absolute difference between long and short net payoffs and the figure becomes **49.11%**. Ordinary scored **49.25%** and **49.07%**, respectively. The average absolute side difference was 16.74 bp. Choosing the weaker side cost the augmented ranking an average 8.52 bp per eligible paired clock versus perfect foresight. These averages describe alternative actions at overlapping clocks.

On its 25 actual entries, the augmented policy lost **104.51 bp** on the nine wrong-side losers and **85.03 bp** on the seven both-losing entries. Those are 55.1% and 44.9% of the 189.53 bp in realized losing trades. The nine winning trades contributed 155.36 bp. Holding the entry clocks fixed, choosing the better side where one side paid would have improved the 25 decisions by 281.37 bp, including the profits forgone on the opposite side. That number measures a hindsight shortfall; switching sides can also change when the position releases. The top losing trade accounted for 18.2% of total losses, the top three for 39.1%, and the top five for 55.7%. [Error attribution](ERRORS.csv) · [Concentration of side-ranking mistakes](CONCENTRATION.csv)

## What would have covered costs?

On the augmented book the signed midpoint movement totaled **−1.42 bp**. The modeled crossing/aggression charge added 18.06 bp of cost and commission added 14.69 bp, leaving **−34.17 bp** over 25 trades (−0.0703 bp per scheduled session). None of the 16 losing trades was positive at midpoint pricing. Under stress the deficit was **40.19 bp**, or 0.0827 bp per scheduled session. These are sums of normalized trade basis points, not compounded account returns.

```text
Augmented book               Trades   Wins       Net bp total    Net bp/trade
2020                             19      6             -42.98           -2.26
2021                              6      3              +8.81           +1.47
Both years, normal               25      9             -34.17           -1.37
Both years, stressed             25      9             -40.19           -1.61
```

The ordinary book lost 68.20 bp across 30 trades under normal costs. For the augmented rule, midpoint gains already fell short in 2020 and covered costs on only six trades in 2021. The observed 36% win rate would have needed to be about 40.7% at unchanged average wins and losses. A new model could change both sizes. On all eligible clocks its payoff-weighted side accuracy moved from 48.62% in 2020 to 49.74% in 2021. [Annual results and cost components](ECONOMICS.csv) · [Yearly error metrics](ERRORS.csv)

## One-position tests of the mistakes

The following tests give the policy future knowledge **only on its original nominated clocks**. Each alternative replays entry, side-specific release time, capacity, and subsequent nominations. These are diagnostic counterfactuals.

```text
Augmented nominations, normal costs             Priced trades    Net bp total    Gain vs original
Original actions                                           25          -34.17                   —
Choose the better side on nominations                      24         +254.36             +288.53
Pass when neither side pays                                18          +50.00              +84.18
Apply both corrections                                     19         +332.50             +366.68
```

The combined hindsight result under stress was +328.02 bp over the full period. Two different **single side flips**, each tested by itself with later orders replayed, would have erased the full sampled deficit at either cost level. Only one isolated pass erased it at normal costs, and none did under stress. The median single flip actually **lost another 6.97 bp** at normal costs. This puts a number on the distinction that matters: a new feature must identify the valuable changes **before entry**. An increase in raw accuracy can still make the book worse. [Single-decision edits](SINGLE_EDITS.csv) · [Replayed alternatives](COUNTERFACTUALS.csv)

## Decision

Prioritize genuinely new directional information over another holding-period or Taylor-feature search. Require after-cost improvement over cash and the matched ordinary policy, a lower payoff-weighted mistake rate and enough independent sessions to support the result. **Pause NQ signed-volume modeling for now.** The native tapes inspected contain unsigned minute bars. A provider documents suitable transaction fields, but a usable, timestamped contract-level extract was not verified in project custody. [NQ feasibility and pilot requirements](NQ_FEASIBILITY.md)

A movement-risk overlay remains a separate application if an independently specified strategy or real exposure and loss objective are supplied. Keep the base directions, average exposure, limits and costs matched against constant exposure and an ordinary volatility rule (including the existing symmetric range or HAR benchmark as appropriate). Track C’s previous USTech breakout-filter test already compared selective participation at a fixed breakout. It did not establish incremental economic value. This diagnostic makes no change to Track B’s opening-clock or S&P/Nasdaq work. [Previous breakout-filter result](../gbpusd_direction_and_ustech_break_20261130/REPORT.md)

The original 69,012 sided path rows supplied both counterfactual payoffs. Separate readback reproduced both frozen books, 36 ranking summaries, 324 signed-outcome cells and 476 counterfactual replays using the parent engine. No new model was fitted and no reserve prices were used. [Verification](VERIFICATION.json)

To reproduce, restore the parent reward/risk evidence listed in DESIGN_LOCK.json alongside its committed code. Run `python -B diagnose.py` and `python -B verify.py` in this directory. The separate NQ source check requires the original custody locations; its saved result records which files and schemas were inspected. [Parent release part](https://github.com/Redstar1337/FX-Index-Track-C/releases/download/research-evidence-2026-11-30/track-c--ustech_5m_reward_risk_search_20261129--01.zip)
