# Read and verify the archive

The [study catalog](catalog/STUDIES.tsv) lists the reports and receipts. The [file inventory](catalog/FILES.tsv) records each evidence path, its storage location, its byte size and its hash where one is available. The repository preserves original filenames and report text, including references to the Windows evidence paths used for the historical runs.

| Inventory class | How to use the entry |
| --- | --- |
| `git` | Open `git_path` directly in the repository. |
| `release` | Download `asset_name` from the public release. The corresponding `zip_member` is the exact file inside it. |
| `bound_reserve` | Use the published study results and the original digest. These entries identify protected outcome or fine-grained source files. |
| `bound_external` | Use the named original owner, source version or digest. This includes the owner’s two SAT intake files and separately owned Elliott Wave source. |
| `excluded_operational` | These entries identify browser transport records or runtime bookkeeping. Research recommendations and their verification receipts are available in the corresponding study. |

The catalog accounts for 3,740 evidence and source entries. It records 2,275 directly in Git, 1,377 in release parts, 15 protected files by digest, 57 separately owned inputs or borrowed source files by reference, and 16 operational files omitted from the publication. Five operational entries have no previously published digest. Separate indexes cover the shared dependency snapshots, original adviser packets, and inbound coordinator material. [Publication and remote checks](catalog/PUBLICATION.json) · [Original adviser packets](adviser-packets/INDEX.json) · [Shared source manifest](dependencies/manifest.json) · [Inbound source guide](INCOMING.md)

## Download a study’s large files

The reader ZIP contains the research tree at the release tag plus a manifest. Open it directly for a review. To inspect a specific large ledger, model or feature table, find its part in the file inventory. Each part is an ordinary ZIP with original member paths and a public download link.

The following commands download and verify the latest two economic studies’ large files. Run them from the repository root with curl and Python 3.11 or later.

```sh
curl --fail --location --create-dirs --output .release-downloads/track-c--gbpusd_direction_and_ustech_break_20261130--01.zip "https://github.com/Redstar1337/FX-Index-Track-C/releases/download/research-evidence-2026-11-30/track-c--gbpusd_direction_and_ustech_break_20261130--01.zip"
python tools/verify_asset.py .release-downloads/track-c--gbpusd_direction_and_ustech_break_20261130--01.zip
```

The verifier checks the outer ZIP and each member against [the release catalog](catalog/RELEASES.json). To reconstruct a study directory, extract its verified parts into a working copy that already contains the Git files. The adjacent historical delivery receipts identify the expected source files. Several historical jobs also require external source data and original Windows paths. The [dependency guide](dependencies/README.md) identifies those assumptions.
