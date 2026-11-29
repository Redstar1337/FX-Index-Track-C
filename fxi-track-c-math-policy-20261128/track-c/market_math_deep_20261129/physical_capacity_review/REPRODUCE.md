# Reproduce the experiment 06 capacity check

Run `python -B verify.py` in this directory to verify the artifacts, the original 40-round tree prefix and the primary adjusted comparison points. The readback also verifies label coherence through 15, 30 and 60 minutes using a separate state transition implementation.

For a fresh replay, copy the scripts and protocol into a sibling directory with the same immutable experiment 06 evidence. Use the original Python 3.13 and XGBoost 3.2 environment. All computation uses one numerical thread. The stages write files once.

```powershell
python -B capacity.py register
python -B capacity.py run
python -B score.py
python -B verify.py record
```

The run stage validates every archived geometry-head call before fitting. It preserves the 40-round boosters and writes tight H60 snapshots of both extended heads. The score stage joins pinned outcome masks only after the prediction lock. With a replay report in place, `python -B release.py` creates a distinct receipt.
