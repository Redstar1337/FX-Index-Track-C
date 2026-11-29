# FX and index market research — Track C

Track C studies whether information available at a decision can predict the size, timing or direction of an FX or index move, and whether a trader could capture it after spread, commission, missed fills and position limits. The main research markets are EURUSD, GBPUSD, USA500 and USTech.

This is Ahmed’s public research repository for cloud review. Track C owns the mathematical forecasts and learned entry and exit policies. Shopster coordinates source definitions and controls. Tracks A and B supply separate methodology and market-mechanism evidence.

**The most reproducible forecasting gains concern movement size and timing. The latest two tests did not establish an after-cost trading rule.** In the GBPUSD 3-minute test, the candidate’s known stressed return was −17.26 bp per scheduled session. In the USTech 5-minute test, using the frozen movement probability to filter a breakout gained +0.31 stressed bp per session over a comparable time-and-volatility filter, with a simultaneous 95% interval of −0.61 to +1.23. [Latest experiments and independent checks](fxi-track-c-math-policy-20261128/track-c/gbpusd_direction_and_ustech_break_20261130/REPORT.md)

The [payoff-and-error diagnostic](fxi-track-c-math-policy-20261128/track-c/payoff_errors_and_nq_feasibility_20261130/REPORT.md) examines 25 frozen USTech trades. Nine losing trades had a profitable opposite side, and seven lost on both sides. The historical signed NQ transaction input needed to test a new directional model has documented external sources, but no qualifying local extract was found. [NQ feasibility](fxi-track-c-math-policy-20261128/track-c/payoff_errors_and_nq_feasibility_20261130/NQ_FEASIBILITY.md)

## Where to start

| To understand | Read |
| --- | --- |
| The research sequence and what each of the 20 experiments found | [Study guide](RESEARCH_GUIDE.md) |
| The original mandate, feature definitions and causal decision trace | [Track C role](fxi-track-c-math-policy-20261128/ROLE.md), [feature and control map](fxi-track-c-math-policy-20261128/track-c/FEATURE_CONTROL_MAP.md), [worked trace](fxi-track-c-math-policy-20261128/track-c/TRACER.md) |
| Which adviser proposed each follow-up and why | [Opus, GPT Pro and Track C comparison](fxi-track-c-math-policy-20261128/track-c/post_hold_adviser_review_20261129/COMPARISON.md) |
| Where each study’s code, result and receipt live | [Study catalog](catalog/STUDIES.tsv), [file inventory](catalog/FILES.tsv) |
| Shared code, external sources and historical path assumptions | [Pinned dependencies](dependencies/README.md), [incoming research and custody](INCOMING.md) |

## Reviewing in ChatGPT Web

Share this public repository link with a cloud agent or upload the reader ZIP. The ZIP contains the research files at the release tag and a file manifest. For an individual forecast table, fitted model or trade ledger, the file inventory gives the ZIP part and member name. The release contains 46 computational evidence parts totaling 8,564,608,278 bytes. [Reader ZIP](https://github.com/Redstar1337/FX-Index-Track-C/releases/download/research-evidence-2026-11-30/gptpro_targeted_fx_index_track_c_20261130.zip) · [All release assets](https://github.com/Redstar1337/FX-Index-Track-C/releases/tag/research-evidence-2026-11-30) · [Asset inventory and SHA-256 values](catalog/RELEASES.json) · [Archive instructions](ARCHIVE.md)

You can give the cloud agent this prompt.

> Read README.md, RESEARCH_GUIDE.md and the latest paired-study report. Which results support forecasting the size, timing or direction of a move? Which trading decisions held up after costs? Cite the original study, market, clock, comparator, missing-data treatment and evaluation period for each conclusion.

## Date boundary

The research reserve begins **1 January 2023**. Two completed USTech studies previously scored 2022–23 for specific terminal-movement and grouped-alert questions. Their published summaries preserve that history. Their row-level outcomes are recorded by digest. The two latest economic tests used development data through 20 December 2021. [Owner’s reserve correction](fxi-track-c-math-policy-20261128/track-c/post_hold_adviser_review_20261129_RESERVE.md)
