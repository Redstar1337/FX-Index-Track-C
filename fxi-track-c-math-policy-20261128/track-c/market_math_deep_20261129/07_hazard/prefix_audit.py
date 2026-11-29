"""Read back the five inherited momentum values from a source-minute prefix."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import run as r
import numpy as np
import pandas as pd

WORKTREE = Path("H:/FX-Index-Research-worktrees/fxi-track-b-cross-timeframe-20261126/fx_index")
FEATURE_SHA = "b3ce56f4af26eaaff262c8ce1ce1dbd6f611a8ef4044694c1d126c0ebc34b255"
SOURCE_SHA = "f3f71ac2da5acbd9895b8ce56c3433728d90dae46f0b6777bbb8757328259ce8"


def float_or_none(x):
    return float(x) if np.isfinite(x) else None


def audit():
    import fx_index

    fx_index.__path__.insert(0, str(WORKTREE))
    features = importlib.import_module("fx_index.track_b_features")
    source = importlib.import_module("fx_index.track_b_sources")
    assert r.sha(features.__file__) == FEATURE_SHA
    assert r.sha(source.__file__) == SOURCE_SHA
    r.verify("FORECAST_LOCK.json")
    tape = r.wave.source.Tape("USTech")
    mins = tape.index.to_numpy() // 60000
    calls = r.read_parquet(r.ROOT / "CALLS_USTech.parquet", columns=["decision", "issued", "native_match", "side", "offset"],
                          filters=[("year", "==", 2018), ("offset", "==", 0), ("side", "==", 1)])
    calls = calls[calls.issued & calls.native_match]
    first_day = int(pd.Timestamp("2018-02-01", tz="UTC").timestamp() // 60)
    candidate = calls[calls.decision.ge(first_day)].decision.to_numpy(dtype=np.int64)
    wanted = r.project.MOMENTUM
    archive, _ = r.project.lookup("USTech", 5, candidate, 1, wanted)
    values = archive.to_numpy()
    scored = np.flatnonzero(np.isfinite(values).all(axis=1))
    assert len(scored)
    cases = []
    for idx in (int(scored[0]), int(scored[-1])):
        t = int(candidate[idx])
        # A seven-day prefix contains the current continuous feature history.
        # Start before a wall-clock interruption so current states are independent of the slice boundary.
        first = np.searchsorted(mins, t - 7 * 1440)
        stop = np.searchsorted(mins, t)
        extra = np.searchsorted(mins, t + 60)

        def calculate(limit):
            grid = mins[first:limit]
            bounded_prices = {name: v[first:limit] for name, v in tape.x.items() if name.startswith(("bid", "ask"))}
            view = SimpleNamespace(clock=grid, prices=bounded_prices)
            bars = source.complete_bars(view, 5)
            i = np.searchsorted(bars.decision, t)
            assert bars.decision[i] == t
            assert (bars.decision[1:i + 1] - bars.decision[:i] > 5).any()
            fields = features.raw_blocks(bars, 5, compact=True)
            return np.array([fields[name][i] for name in wanted], dtype="float32"), len(bars.close)

        prefix, n = calculate(stop)
        appended, plus = calculate(extra)
        np.testing.assert_array_equal(prefix, appended)
        np.testing.assert_allclose(prefix, values[idx], rtol=0, atol=2e-7, equal_nan=True)
        cases.append({"decision_utc_minute": t, "last_admitted_minute_before_decision": int(mins[stop - 1]),
                      "completed_prefix_bars": n, "appended_bars": plus - n,
                      "stored": dict(zip(wanted, map(float_or_none, values[idx]), strict=True)),
                      "rebuilt": dict(zip(wanted, map(float_or_none, prefix), strict=True)),
                      "unchanged_after_append": True})
    r.write_json("INDICATOR_PREFIX.json", {"market": "USTech", "frame": 5, "feature_source_sha256": FEATURE_SHA,
                                          "clock_source_sha256": SOURCE_SHA, "cases": cases})
    print(cases)


if __name__ == "__main__":
    audit()
