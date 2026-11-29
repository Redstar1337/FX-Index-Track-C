"""Editorial register of the twenty executed studies, enriched with sealed worker receipts."""
from pathlib import Path
import csv,io,json
from batch_seal import ROOT
# Each item contains the actual tested scope, coordinator decision, key result and remaining limit.
RESULT={
1:("Setup-free boosted and ridge long/short/pass and earlier-fold hold/exit on four intraday cells","No economic qualification",
"490,236 scheduled clocks. No augmented cell cleared cash and the price baseline. No learned exit cleared fixed exit on 41,404 matched best-side positions.",
"Sided FX and modeled index execution. Missing instructions and previously studied development dates remain material."),
2:("Signed/unsigned return and ordered-bar prediction, two estimator families, four markets, 1m through daily","Retain volatility; narrow short-horizon direction lead",
"Unsigned scale improved all 42 intraday model/cell comparisons over clock/spread. USTech one-minute midpoint direction improved in both estimators. The 59-minute signed-size replication was inconclusive.",
"The USTech quote-cleared interval spanned zero. Adjacent admitted daily marks sometimes span intervening excluded sessions."),
3:("Central range intervals, symmetric excursion, intraday span and realized scale, daily/weekly equity and reference range","Retain symmetric corridor and multi-horizon volatility baseline",
"No alternative cleared the old normalized corridor. HAR beat EWMA in eight of eight intraday span/root-volatility cells. USTech daily HAR gain over trailing was 50.51 bps of interval score on 393 matched dates and 28.36 on 968 broad dates.",
"The broad USTech daily interval included zero. US equities comprise three fixed names. GCC next-session links are unavailable in the study span."),
4:("Distribution of remaining clean/crossing/closing favorable excursion, adverse travel, chop and passage time from paid entry","Narrow USTech 5m clean-range lead",
"Range divided by ADR10 improved the clean 0.20/0.25/0.30 ADR14 distribution by 0.0000288 Brier; adverse-label adjusted lower limit +0.00000042, four positive years.",
"This small local effect concerns attainable movement. ADR14 itself failed the incremental tests and donor models transferred poorly."),
5:("1h, 4h and daily weekly checkpoints, remaining 1/3/5 sessions and full-week expiry, four reference markets and supplemental sources","Park incremental AWR14",
"Zero AWR14-versus-ordinary primary gains survived. EURUSD third-session 1h AWR14 beat AWR10 on 60 weeks by 0.00209 ADR14 units of quantile loss.",
"The head-to-head ruler result did not clear the ordinary benchmark. Some local models lacked enough matched complete weeks."),
6:("Multi-width and asymmetric double-barrier physics, nonconstant volatility and a learned residual vs equal-input direct models","Retain the barrier endpoint; the tight H60 physical lead was budget-dependent",
"With 40 rounds the physical initialization won 19 of 48 adverse-label comparisons, losing four. On the same tight H60 paid entries at 160/320 rounds, zero of eight adverse gains were positive. Only USA500 at 320 rounds had a clear direct advantage on resolved rows.",
"The enlarged-budget comparison covers tight H60. GBPUSD used its separate Bid-only ruler. The learned native NQ transfer was inconclusive and daily physical laws lost to empirical frequencies."),
7:("Competing-risk timing on staggered intraday clocks, integrated deadlines and a matched learned-expiry action","Off-quarter timing lead only",
"USTech 15-minute Brier gains at the five- and ten-minute offsets were 0.00324 and 0.00321, including positive adverse-label lower limits. Native NQ source sensitivity confirmed the offset pattern.",
"The original quarter-hour interval crossed zero, integrated timing lost on the offsets, and learned expiry had no reliable net advantage."),
8:("Dated scheduled Fed announcements versus matched ordinary clocks, opening gaps and post-announcement response","Replicate advance-known range expansion",
"USTech expanded on 29/31 meetings and 9/31 controls in the first five minutes. Brier fell from 0.28028 to 0.10798, paired improvement 0.17230, interval 0.09666 to 0.24794.",
"On 971 admitted dates at natural prevalence the USTech calendar gain was 0.02939 [0.01792,0.04086], with an average underforecast of 14.53 percentage points. The richer model did not beat earlier event-day rates reliably on announcement dates alone."),
9:("First/rearmed visits to known day/week/open/round levels, same-reach shifts and setup-free matched economic policy","Park level names as an added signal",
"28,949 real visits over 980,472 scheduled development clocks. USTech 5m strict co-visits favored the real level by 0.00930 Brier on resolved paths, with uncertainty spanning zero under adverse assignments.",
"The broader distance-matched and costed comparisons failed. GBPUSD had no mature canonical-ruler training examples."),
10:("Exact Fibonacci levels versus continuous confirmed swings and shifted/ordinary/learned equal-reach grids, plus changed decisions","Retain ordinary swing geometry; park exact ratios",
"Continuous geometry improved six of eight model/market/frame cells. Exact placement cleared zero of 56 primary comparisons on 31,874 forward first-visit clocks.",
"Exact-versus-round placement changed at least 73 priced HGB actions per cell, and no economic contrast cleared its simultaneous interval."),
11:("Pinned native four-scenario EW engine on real closed prefixes, same-anchor levels and all-state/active-guide ML","Park native projection specificity",
"1,148 native prefix jobs. In development 35 guide-active clocks yielded 68 resolved sides. Exact vs ordinary gained 0.00282 Brier, interval -0.00411 to +0.00975.",
"Forced native-versus-ordinary side choice changed on two of 576 scheduled forward clocks. Prefix length affected selected anchors."),
12:("Angle, period and decay encodings on elapsed/break/variance clocks with ordinary, neighboring and matched-random models","Park exact pi/e periods; retain ordinary timing context",
"Boosted USTech elapsed-clock gain over ordinary was 0.00232 log loss; the named pair placed ninth of 20 in the matched boosting library. The variance-time L2 nominee placed seventh.",
"The boosted full-library check was a separately labeled follow-up on reused dates. Exact linear rotation and unit conversion preserved predictions."),
13:("Prime ages on fixed and observed range-break origins, smooth age/modulo plus price/indicator controls, 49 matched sequences","Park exact prime-age mapping",
"Fixed-origin primes ranked first of 50 for USA500 and USTech, yet none of eight primary intervals excluded zero. USTech equal-day gain 0.00214 fell to 0.000021 per interval.",
"Rank was sensitive to event origin and earlier calibration. One-slot-shift and overlap-removed alternatives could also improve."),
16:("Four markets at nine native clocks plus a held-out 10m grid, exact-target donors and same-size pools","Retain native 5m information on slower USTech timestamps",
"At 23,351 graded 15m timestamps the native 5m forecast of an absolute 10 bp move over 30 minutes gained 0.002135 Brier, interval 0.001025 to 0.003245.",
"Reusing coefficients on 15m inputs failed. Slower chart comparisons share market paths. Size-matched pooled direction and daily transfer were inconclusive."),
18:("Daily and multi-session forecasts on named equities and FX/index, plus matched overnight hold/flatten policies","Keep observed trading-cost decomposition; total carry unresolved",
"EURUSD and GBPUSD primary known hold-versus-flat increments could absorb 1.747 and 2.923 bps of extra cost per elapsed calendar night. Average signed gaps were negative in both.",
"Dated financing and dividend/roll terms were unavailable. The learned overnight choices failed to beat holding reliably; US stock forecasts end in 2020.")
}
RESULT.update({
14:("Critical-line complex zeta against ordinary time, 49 cross-spectrum-matched curves, alternative origins and stochastic activity mixtures",
"Park the named critical-line map and stochastic gate",
"Of 182,458 issued distributions, 181,170 had an exact outcome. Neither family cleared any of 32 full timing comparisons. Two narrow deadline gains ranked sixth and thirtieth of 50.",
"Deadline specificity reuses locked predictions on the same development data. A small rank against surrogates alone does not establish improvement over ordinary timing."),
15:("Finite soft conjunction and parity search, matched activation classifiers, 729 exact coefficient states and scrambled rule banks",
"Park the finite SAT-derived trading representation",
"Ordinary logistic probabilities on identical clause activations beat soft rules in each of four cells. The relation penalty beat 0 of 16 scrambled graphs. Regional search found the exhaustive optimum in 81 or 134 checks.",
"Graph agreement-frequency matches were approximate. Vectorized enumeration ran faster. The known net contributions were negative and the restricted finite search has no general complexity implication."),
17:("Earlier out-of-fold components stacked on the same 30-minute three-class return, two specified products, and separate paired one-position payoff models",
"Retain the additive forecast as a USTech replication candidate",
"The additive model beat the earlier-selected single family by 0.011511 and 0.011203 Brier at 5m and 15m. Both gains were positive in each development year. Interactions did not improve any registered cell reliably.",
"The additive 5m USTech book lost 2.007 known bp per session. Converged additive gains were 0.01150/0.01117. Convergence changed the held USTech 15m interaction result from significantly worse to inconclusive. Clock views overlap."),
19:("Frozen-side EURUSD crossing, one-bar posting or passing, broad and positive watches, tick-reconciled execution and unbounded payoff differences",
"Park the learned route selector and both fixed physical routes as a strategy",
"On 6,138 broad watches the conditional learned-policy gain versus earlier-best cash was -0.07876 bp per watch, interval -0.16254 to +0.00503, with five unbounded differences. The same-mix comparison also crossed zero.",
"Fixed posting beat crossing on bounded broad probes by 0.18034 bp, with 273 differences unbounded. Both absolute known payoffs were negative and the 308 positive watches failed to reproduce the relative gain."),
20:("Causal repeated approaches to ordinary prior levels with ZeroLag MACD, prior-visit swaps, shifted levels and a thresholded away trade",
"Park the stronger-second-momentum flag",
"Across four markets 130 of 1,107 interior 5m pairs were flagged using the separate GBPUSD Bid-only ruler. Zero of 30 primary comparisons qualified. Real pre-open history supported 108 of 110 USTech pairs.",
"The 5m local boosted policies had negative known payoffs. USA500 lacked earlier support for its own model and the unchanged USTech transfer placed zero orders there.")
})

def run():
    assert set(RESULT)==set(range(1,21))
    jobs={v["id"]:v for v in json.loads((ROOT/"ASSIGNMENTS.json").read_bytes())["experiments"]}
    rows=[]
    for i in sorted(jobs):
        a=json.loads((ROOT/"reviews"/f"{i:02d}_AUDIT.json").read_bytes());scope,decision,finding,limit=RESULT[i]
        rows.append(dict(id=i,batch=jobs[i]["batch"],experiment=jobs[i]["proposal"],implemented=scope,reviewed_disposition=decision,
            evidence=finding,limits=limit,report=a["directory"]+"/REPORT.md",delivery_sha256=a["delivery_sha256"]))
    s=io.StringIO(newline="");w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    p=ROOT/"RESULTS_20.csv";raw=s.getvalue().encode()
    if p.exists():assert p.read_bytes()==raw
    else:
        with p.open("xb") as f:f.write(raw)
if __name__=="__main__":run()
