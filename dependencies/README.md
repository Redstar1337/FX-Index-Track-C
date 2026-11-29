# Track C shared source

These snapshots preserve the code that the historical Track C scripts import from FX-Index-Research. [The manifest](manifest.json) gives each file's source path, Git commit, Git blob, SHA-256 and size. It records eager local imports and names the Track C scripts that enter the graph.

| Snapshot | Commit | Track C use |
| --- | --- | --- |
| [Shared FX framework](fx-index-shared-10e4cf1c/) | `10e4cf1c032222a519db8f633043fbed235f8baf` | Quote normalization, futures cost definitions, Shopster schedule and replay arithmetic, ADX, RADS, EMA174 and HMA path helpers |
| [Track B cross-timeframe](track-b-cross-timeframe-482443dd/) | `482443ddc5774150d9b35dc48a8c557ed8c19cdc` | USTech Taylor study's exact quote reader and local feature helpers, plus their calendar and bar-source imports |

The 87 shared files and 81 cross-timeframe files retain their paths within each snapshot. The graph is larger than the direct imports because the original research modules import study and diagnostic modules when loaded. The shared snapshot also preserves three Shopster source files used for byte comparisons in Track C's registration.

Shopster loads its seven package files from the historical `framework/gcc-pm/source/FX/rd/shopster/` namespace. That part of the verified handoff traces back to framework commit `13bc784f04f51c3abe1f4d7b809a52b77931ab69`. The manifest records the handoff's underlying path and blob for each included file. Two parity copies under `framework/fx-baselines/` document the same source provenance.

The pinned FX trees and referenced Ewaves paths had no license files in the reviewed scope. Access and reuse follow the original private-source permissions.

## Reading and using the snapshots

Source inspection and byte verification work from a clone. Resolve each `export_path` in the manifest relative to this directory and compare its SHA-256. For an original Git object comparison, use `git hash-object --no-filters` on the file and compare with `git_blob`.

Both snapshots expose a package named `fx_index`. For isolated helper work, put just the needed snapshot root on Python's module search path in a fresh process. The archived code uses Python 3.12 and imports NumPy, pandas, PyArrow, Numba, SciPy, scikit-learn, threadpoolctl, Matplotlib and Pillow through the preserved graph. The Track B graph also imports python-dateutil. Historical environment pins, where available, are in the individual study receipts. The bundle's verification was static and checked source bytes and import paths.

Most research and readback scripts use absolute Windows paths or climb out of their packet directories to find sibling evidence. Examples include `H:/FX-Index-Research`, `H:/FX-Index-Research-worktrees/fxi-track-b-cross-timeframe-20261126`, `H:/FX-Index-Research-evidence` and `E:/Ewaves`. Several compare an original checkout's HEAD or hash original input receipts. Those checks require access to the historical checkout or an equivalent custody-approved Git snapshot, the exact receipts and the pinned inputs. GitHub access alone supports source inspection and hash verification.

The full Track B feature builder invokes the inherited Dynamic sleeve roster. Its GCC source files and larger framework manifests are local pointers in the manifest. The Taylor study's narrower source calls use local DEMA, lag, rolling, age, slope and division helpers. Optional full-sleeve diagnostics and model-zoo branches also reference separate local source and results.

## Read-only source and evidence pointers

| Dependency | Location or source |
| --- | --- |
| EW pivot inventory, Fibonacci arithmetic and native count dependencies | Ewaves pinned private clone at `f8013913a5e61c3895dd79706a03f0c01aa1365d`. The manifest records both historical layouts for the shared arithmetic and the full 53-path native reference set. [Exact source links](EWAVES_SOURCES.md) |
| Track B historical feature snapshots | `fxi-track-b-cross-timeframe-20261126/run/DELIVERY.json` and `04_development_tapes/` in the original evidence root. `project_features.py` binds the delivery receipt and each partition's clock and field data. |
| Shopster depth and tick helpers | `fxi-track-a-limit-depth-20261128/track-a/depth_quotes.py`, `depth_common.py` and `fxi-next-both-tracks-20261127/track-a/tick_source.py`. These paths are for the historical EURUSD routing study. Its quotes and exact tick witnesses come from local custody. |
| Shopster MACD check and optional indicators | `fxi-shopster-corrected-references-20261129/cross-lane/shared-fixture/check_export.py` and `fxi-shopster-feature-action-selection-20261128/features.py` under the evidence root. Their content hashes are in the manifest. |
| Track C session rulers | `fxi-track-c-feature-handoff-20261129/` holds the delivery receipt, build and check scripts and the local lookup used by the historical joins. |
| Historical calendars and quote archives | Track B's cash-close calendar roster, the dated event calendar, JForex custody and receipt-bound FX/CFD minute tapes are listed under `local_custody` in the manifest. Preserve the original instrument and price role during any reread. |
| Native futures, regional equities and owner references | The native trade and quote collections, the US identity receipts, the GCC regional projection and original owner/SAT materials have separate custodians. Track C's adapters and method records identify their historical use. |

Every historical rerun depends on the original run's cutoff, source-view and custody requirements. The current Track C reserve begins 1 January 2023. Earlier studies with a 2022 fence retain that fence in their archived code.
