# Reproduce experiment 12

Copy PROTOCOL.md, FEATURES.md, BOOST_SENSITIVITY_PROTOCOL.md and the Python files into a fresh sibling at the same source depth under the Track C parent. Keep the archived inputs listed in SOURCE_PINS.json. The fit and score stages write new immutable output files.

```powershell
python -B -X utf8 period_data.py register
python -B -X utf8 -u period_data.py prepare
python -B -X utf8 period_models.py register
python -B -X utf8 -u period_models.py issue
python -B -X utf8 period_score.py register
python -B -X utf8 period_models.py lock
python -B -X utf8 -u period_score.py score
python -B -X utf8 -u verify.py
python -B -X utf8 boost_controls.py register
python -B -X utf8 -u boost_controls.py issue
python -B -X utf8 -u boost_controls.py score
```

The FEATURE files carry realized labels only for 2013–16 fitting and purged 2017 calibration. The EARLIER_SEARCH receipt stores every 2016 loss and the four selected candidates. CALLS files contain unlabelled forward probabilities, including the exact rotated counterpart and, on session clocks, the frozen source transfer. LABELS files store the physical target and observation support after forecast lock. The numerical proof is in each TRAIN receipt and consolidated by the verification. BOOST files give the separately registered, same-history boosted sensitivity.
