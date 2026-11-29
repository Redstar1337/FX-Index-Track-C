# Reproduce experiment 15

`python -B verify.py` checks the published hashes, all 1,470 grammar truth tables, a separate 729-assignment scalar oracle, the selected actual 2016 objectives and paired development scores. It reads four cutoff-safe source examples and does not refit the models.

Copy the Python scripts and protocol into a fresh sibling directory with the same parent and verified owner-source paths. Use the local Python 3.13 environment with NumPy, pandas, PyArrow, SciPy and scikit-learn. Output stages create the files once and use one compute thread.

```powershell
python -B study.py register
python -B study.py fit
python -B study.py issue
python -B study.py grade
python -B score.py
python -B verify.py record
```

The fits receive 2013–16 outcomes. The purged rehearsal sets a 2017 cutoff before the 2018–21 outcomes join. Prepare a report for the fresh result and run `python -B release.py` to bind that run's separate receipt.
