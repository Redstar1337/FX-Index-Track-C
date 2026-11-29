# Reproduce experiment 07

From this directory, run `python -B verify.py` for hash checks and independent reconstructions of the +15-minute score and the paired learned-expiry versus fixed-60 subtotal. It reads the sealed artifact call and label columns without fitting or opening quote archives. [Readback](VERIFICATION.json)

Run the following in a fresh sibling of this directory with the same upstream references. Copy only the scripts and `PROTOCOL.md`. All output stages create files once. Use the local Python 3.13 environment with NumPy, pandas, PyArrow, Numba and scikit-learn. Each process restricts numerical and Arrow workers to one.

```powershell
python -B run.py register
python -B run.py fit
python -B issue.py
python -B run.py forward
python -B score.py
python -B prefix_audit.py
python -B verify.py record
```

`issue.py` fixes an audit-only duplicate named side column detected after fitting. The earlier fit receipt and code remain retained byte-for-byte. The pre-outcome repair receipt binds the issuing code. [Fit lock](FIT_LOCK.json) · [Issuance repair](ISSUE_REPAIR.json) · [Forecast lock](FORECAST_LOCK.json)

`prefix_audit.py` uses the pinned Track B feature source from the existing `fxi-track-b-cross-timeframe-20261126` worktree. It rebuilds the stored indicator values using the cutoff-safe quote reader. Report prose reflects the published run. After producing and checking the report for a replay, run `python -B release.py` to bind the replay's distinct artifacts.
