# USTech reward, risk and expected return

**Keep the movement score for forecasting the opportunity. Park the tested trading policies.** The score helped predict whether either a hypothetical long or short could reach the selected target before its stop or expiry. The side learner still ranked the better-paying direction at roughly chance, and its 25 priced trades lost an average of 1.37 bp each after normal costs. All 486 later scheduled sessions resolved for both learned policies. [Verified reach and side comparisons](reach/INTERVALS.csv) · [Economic books](economics/ECONOMICS.json)

## What the search chose

Ahmed's quarter-ADR example received the same treatment as the other six target distances. The search combined targets of 0.05–0.40 lagged ADR14 with three distance-based stops or the preceding completed bar's structural stop, and with 30- or 60-minute expiries. This gave 56 configurations. Each model could choose long, short or pass. Ordinary and augmented models shared the same geometry. The augmented model alone received the continuous movement probability. [Owner clarification](OWNER_AMENDMENT.md) · [Design](PROTOCOL.md) · [Model specification](learn/MODEL_SPEC.md)

The 2018 fit supplied the policies for the 2019 comparison. The ranking used the same 243 of 245 scheduled dates for every configuration. Five of 56 ordinary books had positive mean net returns on those common dates. The expected-return winner was supported by 27 trades on only eight dates. No positive configuration reached the predeclared support for a win-rate or payoff-ratio finalist (50 trades on 30 dates, including five wins and five losses). Raw leaders in those categories show the tradeoff.

```text
2019 criterion        Target ADR   Stop ADR   Expiry   Trades   Win rate   Avg win/loss   Net bp/session
Highest mean return      0.10        0.05       30m        27      51.9%         1.31x           +0.163
Highest payoff ratio     0.30        0.05       60m       279      16.8%         3.42x           -2.463
Highest win rate         0.05        0.20       60m     1,001      68.6%         0.32x           -8.045
```

The payoff leader earned about 28.61 bp on an average win and lost 8.38 bp on an average loss. It lost 232 of 279 trades. The hit-rate leader won 687 of 1,001 trades, but its losses averaged 20.43 bp against 6.49 bp for its wins. The fixed-side comparator frozen from 2019 chose cash. Only the expected-return finalist earned a later-date evaluation. [All 56 results](GEOMETRY_SEARCH_2019.csv) · [Reward/risk chart](REWARD_RISK_2019.png) · [Selection receipt](learn/2019_SELECTION.json)

## What held up on later dates

Evaluation covered 2 January 2020 through 20 December 2021, 719 calendar days. It used previously studied data. Of 34,506 scheduled closes across 486 full sessions, 33,148 closes on 467 sessions supported the movement score and both hypothetical sided inputs. The chosen setup was a 0.10 ADR target, 0.05 ADR stop and deadline 30 minutes after the decision (29 minutes after the scheduled entry unless session close curtailed it).

- **Reachability passed.** With either-side target outcomes adjudicated on 31,557 clocks, adding the score improved equal-session binary Brier loss by 0.000607. With all 1,591 ambiguous clocks assigned against the model, the gain was 0.000322, 95% interval 0.000191 to 0.000452. Both years favored the augmented forecast. Among resolved clocks, equal-session observed frequency was 54.05%, and the ordinary and augmented mean probabilities were 48.11% and 48.60%. The probability estimates still underpredicted how often one of the two sides could reach the target. [Score levels](reach/SCORES.csv)
- **Side selection fell short.** The model needs to choose a side before the fill. On the 33,137 clocks with both cash outcomes, the ordinary model ranked the better-paying side correctly 49.25% of the time after equal-session weighting. The augmented model scored 49.30%. Its adverse incremental gain was 0.045 percentage points, with a simultaneous 95% interval of −0.118 to +0.208 points. [Paired comparisons](reach/INTERVALS.csv)
- **Economics fell short.** The augmented rule took 9 winners and 16 losers. It realized a 1.46× payoff ratio on a nominal 2:1 bracket. Average net winner and loser sizes of 17.26 and 11.85 bp require about 40.7% wins to break even. It won 36%. The incremental return over ordinary was +0.070 bp per scheduled session, with a simultaneous 95% interval of −0.140 to +0.280. A 0.25-point increase in modeled round-trip friction weakened both books. [Session ledger](economics/SESSION_BOOKS.parquet) · [Order ledger](economics/ORDER_BOOKS.parquet)

```text
2020-21 policy   Priced   Trade dates   Win rate   Avg win/loss   Net bp/trade   Net bp/session   Stressed bp/session
Ordinary             30            12      33.3%         1.44x         -2.27           -0.140               -0.155
With move score      25            10      36.0%         1.46x         -1.37           -0.070               -0.083
Frozen cash           0             0         --            --            --            0.000                0.000
```

The 95% interval versus cash was −0.582 to +0.301 bp per scheduled session for ordinary and −0.335 to +0.194 for the augmented policy. Each took only six trades in 2021. The results identify a lack of evidence for advancing these policies. They leave other markets, entry evidence and execution approaches open. No reserve release follows. [Economic verification](audit/EVAL_INDEPENDENT_READBACK.json)

## Execution and independent verification

The overall roster runs from 2 January 2018 through 20 December 2021, 1,449 calendar days. It contains 69,225 scheduled five-minute closes on 975 sessions; 65,777 closes on 927 sessions had the frozen movement forecast and the required paired ADR inputs. The prices come from historical USTech CFD quotations with modeled aggression and contract fees. A completed-minute possible contact triggers an exit at the next exact liquidation opening; gaps and costs can change realized risk. Intraminute event ordering has explicit bounds. The 16 unpriced hypothetical later paths contributed no unidentified return to the learned books. Each always-long and always-short comparator had four unresolved sessions. [Input binding](inputs/INPUTS.json) · [Execution design](PROTOCOL.md)

Five GPT-6.2 Sol agents at maximum reasoning effort handled separate parts of the work. The model and action ledgers were sealed before the later price paths were opened. The independent audit reproduced all 69,012 later sided path records from the original dated Bid/Ask files, all 56 development rankings, both reachability fits, 31,677 issued orders across all six books and all primary intervals. The original economic JSON writer stopped on a NumPy boolean. Its serialization-only repair preserved the partial file and reproduced its entire 144,245-byte prefix. The frozen model, execution and scoring code hashes matched. The 2022-onward price reserve stayed closed for this study. [Call lock](EVAL_CALL_LOCK.json) · [Economic publication receipt](economics/ECONOMICS_LOCK.json) · [Independent audit](audit/AUDIT.md) · [Study manifest](DELIVERY.json)
