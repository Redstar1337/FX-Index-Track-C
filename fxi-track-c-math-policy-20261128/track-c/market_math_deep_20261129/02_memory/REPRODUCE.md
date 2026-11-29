# Reproduce and read back experiment 02

The four source tapes are opened by the earlier safe Tape class. INPUTS.json ties the script to the fixed roster, prior results, feature-axis reference and indicators. SOURCE files report the archive bytes pinned, Parquet row groups decoded and latest decoded minute. For USA500 the reader also records the verified raw daily tail and the overlap check. PREFIX files provide one physical decision per market and frame, contrasting the full output with the historical prefix through the same closed candle.

In a fresh copy of this experiment directory at the same depth under the Track C evidence root, retain the source assets and copy PROTOCOL.md, FEATURES.md, SCORE_ADDENDUM.md and the four Python scripts. The following commands register and issue on 2013–17 before scoring and verifying the 2018–21 calls. Each process uses one numerical thread. The scripts refuse to replace observed artifact files. 

```powershell
python -B -X utf8 memory_fit.py register
python -B -X utf8 -u memory_fit.py issue all
python -B -X utf8 memory_score.py register
python -B -X utf8 memory_fit.py lock
python -B -X utf8 -u memory_score.py score
python -B -X utf8 memory_verify.py
```

The retained attempt_01_prelabel holds the partial first numerical run. The scorer_preflight copy holds the initial score implementation sealed before the pooled calendar admission-count detail was restricted to 2018–21. The terminal seals identify the active implementation and exactly the rows scored.
