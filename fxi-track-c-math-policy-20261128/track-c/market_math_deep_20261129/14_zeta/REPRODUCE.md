# Reproduce experiment 14

Copy PROTOCOL.md, DEADLINE_CONTROL_NOTE.md and the Python files into a fresh sibling at the same source depth under the Track C parent. SOURCE_PINS.json identifies the required earlier evidence and safe quote and feature readers. Each stage writes new immutable outputs. All models and scoring stages use one numerical thread.

```powershell
python -B -X utf8 zeta_inputs.py register
python -B -X utf8 -u zeta_inputs.py prepare
python -B -X utf8 zeta_models.py register
python -B -X utf8 -u zeta_models.py issue
python -B -X utf8 zeta_score.py register
python -B -X utf8 zeta_models.py lock
python -B -X utf8 -u zeta_score.py score
python -B -X utf8 -u verify.py
python -B -X utf8 -u deadline_controls.py
python -B -X utf8 -u age_scores.py
```

The EPISODES files include only training and rehearsal outcomes. The CALLS, BASE and FIT files jointly encode every frozen timing distribution. HASHES files show the digest of each materialized float32 distribution, while forward LABELS give the compatible-bin masks after the lock. The score scripts verify the forecast hashes as they regenerate the probabilities. The deadline and age extensions read the same sealed forecasts and outcomes.
