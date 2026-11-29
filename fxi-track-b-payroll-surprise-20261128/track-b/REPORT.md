# Payrolls surprise · Track B handback

**Park the EURUSD study at feasibility.** The bounded audit reconstructed two exact Reuters/BLS pairs, one before 2018 and one in 2018–21. No reproducible survey cohort spans all four forward years. Independently, even a complete 48-release calendar has an estimated 80% minimum detectable effect of **8.76 net bp versus cash** and **12.33 net bp versus the price-only rule** under the central prior-data assumptions. Both exceed the registered 5 bp design target. The forward economic hypothesis remains untested. [Frozen protocol](PROTOCOL.md) · [Verified decision](05_DECISION.json)

## As-known sources

The ledger retains all 108 Employment Situation issues, including revised dates. The inherited proof establishes publication of 28 issue headers by 09:45 New York. The current body readback recovered 21 exact headline values and two rounded values within those 28. Four bodies had a digest mismatch and one headline format failed the exact parser. These rows retain the inherited publication clock and an unresolved exact value. The remaining 80 publications lack a qualifying time witness in this audit. The consensus search was bounded once the full-calendar power ceiling failed. The observed survey counts are verified examples. [Issued-date ledger](05_ISSUE_LEDGER.csv) · [Morning body replay](03_SOURCE_CENSUS.json) · [Recovery](03_ARCHIVE_READBACK.json)

| Issue year | Scheduled | Timely BLS issue header | Exact morning payroll value | Reuters forecast witnessed before release | Exact pairs |
|---|---:|---:|---:|---:|---:|
| 2013 | 12 | 0 | 0 | 0 | 0 |
| 2014 | 12 | 2 | 2 | 0 | 0 |
| 2015 | 12 | 1 | 1 | 1 | 1 |
| 2016 | 12 | 0 | 0 | 0 | 0 |
| 2017 | 12 | 2 | 1 | 0 | 0 |
| 2018 | 12 | 6 | 6 | 1 | 1 |
| 2019 | 12 | 2 | 2 | 0 | 0 |
| 2020 | 12 | 6 | 2 | 1 | 0 |
| 2021 | 12 | 9 | 7 | 0 | 0 |
| Total | 108 | 28 | 21 | 3 | 2 |

- **July 2, 2015.** Reuters' published survey was +230,000, with the article time at 00:59:59 New York. The June BLS first print was +223,000, witnessed by 09:20:19 after the scheduled 08:30 release. The surprise was −7,000. For the earlier quote mechanics, the first paired 09:46 event arrived at 09:46:00.008 and the 10:46 event at 10:46:00.833. A modeled long pays the 1.10837 Ask, marks at the 1.10985 Bid and nets +12.352 bp after 0.271 bp spread and 1.001 bp fee. This dated example verifies the input and execution clocks. [Reuters preview](https://finance.yahoo.com/news/u-hiring-seen-solid-june-045959258.html) · [Original BLS capture](https://web.archive.org/web/20150702132019id_/http://www.bls.gov/news.release/empsit.nr0.htm) · [Checkpoint](01_SOURCE_CLOCK_CHECKPOINT.json)
- **February 2, 2018.** Reuters' +180,000 forecast was public on January 31 at 14:33:34 New York. The exact January BLS headline was +200,000 at 08:30:36, for a +20,000 surprise. Four market timestamp keys were present. [Reuters preview](https://www.yahoo.com/news/u-private-payrolls-growth-maintains-144336781.html) · [Issuer's release](https://www.bls.gov/news.release/archives/empsit_02022018.htm) · [Source replay](03_SOURCE_CENSUS.json)
- **June 5, 2020.** Reuters' dated preview and a separate Forex Factory capture show −8,000,000 before release. The Forex Factory snapshot at 07:54:31 New York on June 4 had an empty actual cell. Its row supplies no named poll attribution. The BLS summary was public by 09:30:59 on June 5 and said +2.5 million. The first exact table captured in our search showed +2,509,000 at 10:59:33. The exact value remains unresolved at the 09:45 gate. [Reuters preview](https://www.brecorder.com/news/1001367/us-labour-market-stabilising-as-layoffs-abate) · [Pre-release calendar capture](https://web.archive.org/web/20200604115431id_/https://www.forexfactory.com/calendar?day=jun5.2020) · [BLS early summary](https://web.archive.org/web/20200605133059id_/https://www.bls.gov/news.release/empsit.nr0.htm) · [BLS later exact table](https://web.archive.org/web/20200605145933id_/https://www.bls.gov/news.release/empsit.t17.htm)

The bounded Forex Factory fallback returned one pre-release snapshot among five forecast-date probes, two post-release captures and two unavailable pointers. The April 2, 2021 Reuters copy reported its poll figure after the issue, which does not establish the forecast's pre-release version. Trading Economics documents historical calendar access with an API key. A bounded public demo request returned HTTP 410 and supplied no survey vintage. The audit used public sources and existing admitted material. [Archive index fallback](03_ARCHIVE_LOOKUP_FALLBACK.json) · [April 2021 publication](https://www.ksl.com/article/50138962/us-job-growth-accelerates-in-march-unemployment-rate-falls-to-60) · [Trading Economics documentation](https://docs.tradingeconomics.com/economic_calendar/point-in-time/)

## Power and price custody

The potential EURUSD test fixed the 09:45 decision and the 09:46–10:46 executable window. The cash comparator is zero. The price-only comparator would use the sign of the observed midpoint change between 08:29 and 09:44. All 60 earlier issues had usable past EURUSD quotes. The normal-cost inputs use the observed Bid/Ask plus 0.5 bp per execution leg. The prior scale is 21.65 bp for an equally mixed long/short scenario. For the paired difference, 25%, 50% and 100% of dates with opposite sides give planning dispersions of 21.56, 30.49 and 43.13 bp. The scenarios assume comparable prior dispersion and distinct release weeks. They do not estimate actual survey performance or policy disagreement. [Prior clock and power data](02_CLOCK_COVERAGE_AND_POWER.json)

| Forward denominator | Distinct weeks | Absolute vs cash MDE | Paired MDE, 25% opposite | Paired MDE, 50% opposite |
|---|---:|---:|---:|---:|
| All issued reports | 48 | 8.76 bp | 8.72 bp | 12.33 bp |
| Four exact timestamp keys present | 47 | 8.85 bp | 8.81 bp | 12.46 bp |
| Timely BLS header and four timestamp keys | 23 | 12.65 bp | 12.60 bp | 17.81 bp |

At the 5 bp target the normal approximation calls for 148 release weeks for the absolute contrast and 292 for the central paired contrast. At 10 bp the matched comparison still calls for 73 weeks under the central scenario. Dropping any one prior year left the full-calendar MDE at 8.18–9.34 bp absolute and 11.50–13.14 bp paired. The target is a predeclared study design choice. A small effect, or a larger effect centered in a different window, remains possible.

The independent check reconstructed all 108 release clocks, 60 earlier priced dates and 120 hypothetical sided earlier marks with zero economic field error. The forward projection read only minute timestamp keys, finding all four requested keys on 47 of 48 releases. All four were absent February 5, 2021. The reserved 2022+ period stayed outside the query. [Independent verification](04_INDEPENDENT_VERIFICATION.json)
