# Reproduce experiment 11

`python -B verify.py` checks all published stage hashes and independently rebuilds the primary matched scores. It reruns four closed prefixes in an isolated native worker, with one single-thread process. It also compares 962 scoped labels from the earlier quote replay.

Copy these Python scripts and the protocol into a fresh sibling directory with identical upstream source links. The stages create outputs once. The native stage launches up to three isolated single-thread workers, writes completed records incrementally and leaves timeouts visible. Use the local Python 3.13 environment and its installed numerical packages. [Native input map](../EW_SOURCE_USE.md)

```powershell
python -B pre.py
python -B native.py primary
python -B study.py fit
python -B study.py issue
python -B study.py grade
python -B watch.py input
python -B native.py append
python -B watch.py readback
python -B score.py
python -B verify.py record
```

The 24-bar, 36-bar and appended 25-bar states have separate job keys and share only the registered clock where applicable. The forecast lock precedes the forward label and adjacent guide grades. The release can be created after reviewing the replay report with `python -B release.py`.
