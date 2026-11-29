# Reproduction and verification

Run `python -B verify_deep.py` in this directory for a read-only verification of the final handback. It checks the master manifest, every worker delivery and observed local file, all four batch receipts, the 20 result entries and the links in the main reports. The former first-wave manifest is checked independently. Verification reads hashes and report metadata; no model or order is run. [Verifier](verify_deep.py) · [Master manifest](DELIVERY.json)

**Where to start.** Each study directory has a prospectively written PROTOCOL.md, a REPORT.md, executable code and a DELIVERY.json. The individual reports link to model, label, score, control and verification artifacts. The four reviews record what the coordinator reproduced independently. Open the corresponding experiment report for exact local source paths and the original time and price basis. [Batch one](reviews/BATCH_1.md) · [Batch two](reviews/BATCH_2.md) · [Batch three](reviews/BATCH_3.md) · [Batch four](reviews/BATCH_4.md)

**Chronology.** The workers used the existing four FX/index source histories, known NY17 and XNYS session definitions and price prefixes with explicit maturity rules. Most static models used 2013–16 training, purged 2017 rehearsal and January 2018 through 20 December 2021 development. Individual protocols disclose narrower windows, rolled fits and sampling. The US equity input comprises three verified identity histories ending in 2020. Dated GCC same-session ranges are separately authorized. The GCC release has no legitimate next-session target in the study span. The 2022 reserve remains available to its owner. [Input map](SOURCE_MAP.md) · [Coordinator and regional receipts](COORDINATION.md)

**Common feature and price sources.** The exact-UTC lookup reads only the timestamp field from the historical Track B decision book and the separately hash-bound feature tensor. Its helper retains missing support. An independent audit recovered 160 raw return values over 20 market/clock cells. Additional completed-bar HMA path, ADX14 and TEMA789 features are available in shared_context, with reset rules and a streamed-oracle check. The native futures reader selects wholly pre-reserve NQ parquet groups and physically pre-cut ES/MES data. The worker and coordinator protocols distinguish native trade marks from sided quotes and modeled costs. The Elliott Wave source package is isolated from the other research modules to avoid Python import collisions. [Feature audit](PROJECT_FEATURE_AUDIT.json) · [Additional indicator receipt](shared_context/DELIVERY.json) · [Futures input audit](NATIVE_SOURCE_AUDIT.json) · [Elliott Wave source](EW_NATIVE_SOURCE.json)

**Research replays.** Use an independently owned new evidence location with the original relative-path layout, and retain the published sources and environment. Use Python with bytecode disabled and one numerical thread per worker by default. Data, fit, issued forecast, label join, scoring and verification are distinct stages in each packet. Earlier design or solver corrections remain observable in their packet. Some receipts contain publication timestamps; new receipts can have different times. For a numerical reproduction compare the stored forecasts, supports and scores. For a readback use the provided verifier and the following independent score checks.

```powershell
python -B check_batch_one.py 1 2 4 7 16
python -B check_batch_two.py 3 5 6 8 18
python -B check_batch_three.py 9 10 11 12 13
python -B check_batch_four.py 14 15 17 19 20
python -B audit_ew_native.py
python -B nested_receipts.py 1 2 3 4
python -B review_event_sample.py
python -B review_event_rates.py
python -B review_held_stack.py
python -B post_review_recount.py 6 8 17
python -B verify_supplements.py
```

The Opus review led to three additional checks of the original experiments. Each has its own design, frozen predictions, outcome readback and receipt in a new directory. The scored development sample was already known when these sensitivities were specified. Their reports give the exact sequence for reproducing a fit in a fresh evidence directory. [Barrier-model capacity](physical_capacity_review/REPORT.md) · [All-calendar event prevalence](event_calendar_review/REPORT.md) · [Stack solver convergence](stack_solver_review/REPORT.md)

Readbacks that write a result use already frozen inputs and check existing output bytes. The repository research sources were read-only throughout this wave. All experiment outputs belong to Track C. [Work assignments](ASSIGNMENTS.json) · [Review standard](REVIEW_STANDARD.md)
