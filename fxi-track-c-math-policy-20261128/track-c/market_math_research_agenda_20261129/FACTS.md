# What the existing FX/index data show

This is a descriptive check of 1 January 2013 through 31 December 2017, a 1,826-calendar-day period. The retained paired-minute data end before 2018. We measured close-to-close log returns on complete native intervals and realized Bid ranges on the previously verified session calendars. Every figure below is an earlier-sample observation. [Chart](MARKET_FACTS.png) · [Measurement design](FACT_CHECK_DESIGN.md) · [Independent readback](FACT_VERIFICATION.json)

## Direction and size

| Market | Consecutive 5m return pairs | Signed return correlation | Absolute return correlation | Consecutive nonzero returns with the same sign |
| --- | ---: | ---: | ---: | ---: |
| EURUSD | 360,126 | −0.035 | +0.306 | 48.0% |
| GBPUSD | 354,676 | −0.052 | +0.328 | 48.0% |
| USA500 | 69,029 | −0.015 | +0.277 | 48.7% |
| USTech | 83,133 | −0.007 | +0.299 | 48.7% |

At 60m the signed correlations were positive across all four markets, from +0.012 to +0.035. At 1D they ranged from −0.042 to +0.021. Absolute-return correlations were positive in all measured market/interval cells. Raw intraday magnitude correlation can include a pronounced time-of-day effect. A dedicated forecast test must challenge the local volatility model and the session clock. Even a predictable midpoint change must cover a sided fill, spread and fee. [EURUSD intervals](ACF_EURUSD.csv) · [GBPUSD](ACF_GBPUSD.csv) · [USA500](ACF_USA500.csv) · [USTech](ACF_USTech.csv) · [Andersen and Bollerslev on intraday seasonality](https://public.econ.duke.edu/~boller/Published_Papers/joef_97.pdf) · [Roll on serial dependence and trading costs](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1984.tb03897.x)

Each intraday pair required three adjacent complete bars in one session. The original XNYS cash day has only one complete four-hour bar, so the within-session four-hour correlation is unobservable here. This leaves other four-hour prediction designs available, such as issuing at the first four-hour close and forecasting to the cash close or a later session. That decision requires a separately specified horizon. The daily return is based on three consecutive scheduled closing quotes and includes moves across closures.

## Daily and weekly ranges

| Market | Daily range above ADR14 / gradable days | Eligible days | Weekly range above AWR14 / gradable weeks | Full calendar weeks |
| --- | ---: | ---: | ---: | ---: |
| EURUSD | 492 / 1,205 (40.8%) | 1,296 | 80 / 206 (38.8%) | 260 |
| GBPUSD | No gradable primary days | 1,296 | No gradable primary weeks | 260 |
| USA500 | 38 / 95 (40.0%) | 1,232 | No gradable primary weeks | 260 |
| USTech | 385 / 928 (41.5%) | 1,232 | 19 / 46 (41.3%) | 260 |

The EURUSD daily range had a median of 0.91 ADR and a 90th percentile of 1.54 ADR. The corresponding USTech values were 0.91 and 1.64 ADR. A majority of the measurable days finished within the average, and roughly four in ten exceeded it. An exceedance measures high minus low from the whole period. It says nothing by itself about which side will move next, how much remains from the current fill, or whether a reversal is imminent. Sparse or missing primary rulers limit inference, especially on USA500 and GBPUSD. [EURUSD range distribution](RANGES_EURUSD.csv) · [GBPUSD](RANGES_GBPUSD.csv) · [USA500](RANGES_USA500.csv) · [USTech](RANGES_USTech.csv)

The daily ruler uses the immediately preceding fourteen scheduled FX NY17 or XNYS cash sessions. Weekly range is maximum qualified daily high less minimum qualified daily low across the entire trading week. The weekly ruler uses the preceding fourteen consecutive complete trading weeks. Missing extrema invalidate the affected ruler. Each denominator also requires the current outcome. An independent integer-tick calculation reproduced every reported daily and weekly count.

Shopster's separately verified A/B lookup matched the four primary weekly denominators. For range research it also supplies a GBPUSD Bid-only series with 231 weeks of prior AWR14 and 229 gradeable current weeks. A USTech source view using complete cash-session extrema supplies 79 and 73 respectively while preserving the original mask on entry decisions. These coverage extensions do not change the primary measured fractions above. [A/B source views](../../../fxi-track-c-feature-handoff-20261129/COVERAGE.csv)

## What has survived a previous forecast test

- A locally fitted symmetric 15-minute range band improved band error in the four markets on 5m and 15m. It is the magnitude benchmark. Separate upside/downside range allocations and four refined 5m findings failed their complete replication comparisons. [Range study](../zeta_sat_transfer/REPORT.md) · [Independent-hours replication](../five_minute_replication/REPORT.md)
- At every completed 5m/15m close in EURUSD and USTech, the structural clean-move model improved all eight registered resolved-label probability comparisons. The missing-label assignment allowed the EURUSD gains over the earlier event rate to reverse. All twelve economic comparisons included zero. On USTech 5m the known +0.789 bps per eligible session became −0.746 when 2020 was omitted. [Early-entry experiment](../early_entry_windows_20261129/REPORT.md)
- On retrospectively resolved USTech 5m clocks with exactly one clean side, the full model ranked that side higher 65.8% of the time. Choosing the side with more room to its original stop achieved 66.5%. A stop-aware empirical model and a common-width directional task are essential controls. [Frozen side rankings](../early_entry_windows_20261129/SIDE_RANK_DESCRIPTIVE.csv)
- On 4,078 clocks with three causal EW anchors, moving all three projection ratios by 1/16 changed only 70 orders. All eight native-versus-shifted intervals crossed zero. The simple neutral GBM result was matched or slightly exceeded by an even-direction model with the historical unchanged-close rate. Earlier zeta waiting, prime constructions and SAT rules earned no replicated economic lead. [Fibonacci/EW comparison](../multi_market_ew/REPORT.md) · [Stochastic math](../stochastic_math/REPORT.md) · [Waiting and SAT](../zeta_sat_transfer/REPORT.md)
