# Track C · Fibonacci entries across four markets and two timeframes

**Neither tested entry earned advancement.** Both the original Fibonacci rule and the rule using EW's wave projections had negative after-cost returns per eligible opportunity in every market and timeframe. Across 4,078 clocks with three confirmed EW anchors, shifting all three projection ratios by 1/16 changed the order decision just 70 times. All eight paired confidence intervals for native versus shifted EW ratios included zero. [Gate decisions](DECISIONS.csv) · [Paired intervals](INTERVALS.csv)

## After-cost results

Figures are net basis points per calendar-eligible opportunity, including cash decisions. The last column compares the EW rule with its shifted-ratio control on the identical opportunity roster. All selected entries and exits had usable prices. The 32,176 eligible market/timeframe clocks represent 16,088 distinct market/timestamp pairs observed at both bar sizes. [Complete scorecard](SCORECARD.csv) · [Year-by-year results](ANNUAL_CONTRASTS.csv)

```text
Market   Bars   Eligible  EW setups   Price     Generic Fib   EW Fib   EW minus shifted [joint 95%]
EURUSD     5m      4,144        488  +0.0055       -0.0232   -0.0732   +0.0009 [-0.0104, +0.0121]
EURUSD    15m      4,144        550  +0.0028       -0.0109   -0.0536   +0.0111 [-0.0102, +0.0323]
GBPUSD     5m      4,144        544  +0.0169       -0.0485   -0.1390   +0.0034 [-0.0100, +0.0167]
GBPUSD    15m      4,144        567  -0.0058       -0.0317   -0.1167   -0.0058 [-0.0327, +0.0212]
USA500     5m      3,900        354  -0.3169       -0.3415   -0.4684   -0.0353 [-0.1634, +0.0927]
USA500    15m      3,900        397  -0.2878       -0.4397   -0.5054   +0.0313 [-0.0331, +0.0957]
USTech     5m      3,900        545  -0.4780       -0.4273   -0.0523   -0.0164 [-0.0534, +0.0205]
USTech    15m      3,900        633  -0.2230       -0.4518   -0.4795   +0.0076 [-0.0437, +0.0589]
```

USTech 5m had the largest improvement over the generic Fibonacci rule, +0.3750 bps per opportunity. Its descriptive paired 95% interval ran from −0.0863 to +0.8772. On its 545 confirmed setups the EW method averaged +0.2694 bps, and the shifted-ratio control averaged +0.3870. The native levels changed only five decisions versus that control. The positive EW setup averages in USA500 15m (+0.6059 bps) and USTech 15m (+0.1513 bps) also trailed the geometry-only model on the same setups (+1.1109 and +0.6361 respectively). These conditional averages include abstentions on qualifying setups. [Setup-level actions and differences](EW_ACTION_CHANGES.csv) · [All controls and forecast errors](SCORECARD.csv)

GBPUSD 5m gave the clearest adverse comparison. The EW rule trailed the price-only model by 0.1559 bps per eligible opportunity, with a joint 95% interval of [−0.2884, −0.0234]. It was the only one of the 64 primary comparisons whose joint interval lay entirely on either side of zero. The registered tests therefore supplied no entry for learned-exit development. [Joint intervals](INTERVALS.csv)

## EW source and timing

The EW team approved borrowing its exact Fibonacci arithmetic for this historical FX/index study and supplied commit `f8013913a5e61c3895dd79706a03f0c01aa1365d`. The borrowed pivot reader waits for two later closed bars to confirm each wick. Track C selects the latest three unambiguous alternating pivot bars, with B inside the origin-to-A leg. EW's native `c_targets` then projects B + r × (A − origin) at r = 0.618, 1.000 and 1.236. The same plain-swing forecast handles clocks without a confirmed triple. This design tests EW's projection arithmetic with Track C's anchor selection. EW's separate four-scenario automatic counting engine has its own qualification process. [EW specification](EW_SPEC.md) · [Source and permission receipt](SOURCES.json) · [Borrowed arithmetic](ew_source/leg_fib.py)

For example, the USA500 15m prefix on 4 January 2018 identified 2728.370, 2721.070 and 2725.569 as origin, A and B. B's bar closed at 17:15 UTC. Its two-bar right support became available at 17:45, when the Bid close was 2725.069. At that close the native function returned downward C guides at 2721.0576, 2718.269 and 2716.5462. Every feature used at 17:45 can be reconstructed from the prefix ending at that close. [Source-bound example](FEATURE_SEAL_USA500.json)

## Markets, costs and verification

The design covers 1 January 2013 through 20 December 2021 inclusive, 3,276 calendar days. The annual forward-development window covers 1 January 2018 through 20 December 2021 inclusive, 1,450 calendar days. Four London decision hours apply to FX. Four regular New York cash-session times apply to the indices. Within a market both frames have identical decision and execution clocks. Their 13 closed bars cover 65 and 195 minutes respectively. A complete generic signal prefix was available on 29,410 eligible cell clocks. USA500 had the lowest coverage, 3,081 of 3,900 at 5m and 2,856 at 15m. Unsupported prefixes stayed in the denominator as flat. [Calendar and prefix coverage](COVERAGE.csv) · [Frozen protocol](PROTOCOL.md)

FX crosses the paired JForex opening quotes and pays normal fees on both sides. The USA500 and USTech studies use JForex CFD quotes and model MES and MNQ execution costs of $4.97 and $2.72 per round trip, respectively. Every arm uses the same exact-minute 30-minute holding period. Prior EURUSD 5m generic forecasts were reused on the common window. USA500's final 44,281 paired minutes came from the dated JForex cache after an exact 2,321-minute overlap check. All decoded market observations predate 2022. [Sources](SOURCES.json) · [USA500 reconstruction](FEATURE_SEAL_USA500.json)

Four expanding chronological folds produced 224 annual arm predictions. A second local calculation checked all 232,064 actions, reconstructed the 4,078 EW bases and exact price triples, and reproduced all 64 primary confidence intervals using the same 208 calendar weeks across markets and frames. The evidence applies to these sessions, features, policies and costs. [Verification](VERIFICATION.json) · [Study totals](RESULTS.json)
