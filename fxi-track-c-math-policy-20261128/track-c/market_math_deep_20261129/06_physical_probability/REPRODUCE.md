# Reproduce experiment 06

Run `python -B verify.py` here for the published artifact hashes, model round counts, and an independent same-shape score reconstruction. The verification reads sealed forecasts and labels without fitting or reopening source prices.

For a replay, copy the Python files and `PROTOCOL.md` into a fresh sibling directory with the same parent source links. Use Python 3.13, NumPy, pandas, SciPy, PyArrow, Numba and XGBoost 3.2. Each script uses a single numerical worker. The stages create evidence once.

```powershell
python -B experiment.py register
python -B -c 'import experiment as e; e.seal("PRE_FIT_FIX.json", ["REGISTRATION.json","staged.py"], forward_targets_joined=0, fit_artifacts_before_fix=0, reason="Pandas rejected adding a UTC integer to an int16 elapsed-minute series.")'
python -B staged_v2.py fit
python -B staged_v2.py issue
python -B staged_v2.py grade
python -B score.py
python -B daily.py
python -B verify.py record
```

Two pre-fit repairs preserve the original registered bytes. The first uses relative int16 minutes and restores UTC minutes as int64. The second filters scenario eligibility after assignment so empty tight-bracket cases cannot generate null keys. The final fit, issue and grade receipts bind both repairs. [First repair](PRE_FIT_FIX.json) · [Second repair](PRE_FIT_FIX_V2.json)

After verifying a replay and preparing its report, run `python -B release.py` for its separate delivery receipt.
