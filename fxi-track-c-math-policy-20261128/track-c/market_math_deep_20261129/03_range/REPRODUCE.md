# Reproduce experiment 03

Use a fresh sibling directory under the same Track C parent. Copy PROTOCOL.md, FEATURES.md and the four Python scripts. Preserve the source and prior-evidence paths listed in SOURCE_PINS.json. The scripts refuse to replace locked outputs. All fitting, scoring and readback use one numerical thread.

```powershell
python -B -X utf8 range_fit.py register
python -B -X utf8 -u range_fit.py issue
python -B -X utf8 range_score.py register
python -B -X utf8 range_fit.py lock
python -B -X utf8 -u range_score.py score
python -B -X utf8 verify.py
```

CALL files contain decision and maturity, support and forecast quantiles. LABEL files bind outcomes after forecast lock. TRAIN receipts state earlier sample sizes and achieved calibration. SCORECARD contains per-period and pooled regime metrics. PAIRED records gains, intervals and adverse missing outcomes. The project tape and source scope appear in the prefix and custody receipts.
