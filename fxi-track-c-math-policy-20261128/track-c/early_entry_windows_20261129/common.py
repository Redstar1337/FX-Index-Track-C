"""Bindings for the Track C all-bar early-entry study."""
from datetime import datetime, timezone
from pathlib import Path
import os
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "adr_leg_experiment_20261129_r2"
sys.path.insert(0, str(OLD))
import leg_sources as old
import numpy as np
import pandas as pd
from bind_inputs import digest, load, save, put
from panel_market import save_csv, save_frame
from leg_models import cutoff

MARKETS = ("EURUSD", "USTech")
FRAMES = (5, 15)
OLD_DIGEST = "8379540887602ae781b5cf6f91b8cde38d3843dc6ab1551f441d28035cb0f40a"
KEY = ["date_id", "t", "side"]


def bound(name):
    manifest = load(OLD / "DELIVERY.json")
    path = OLD / name
    assert digest(path) == manifest["files"][name], str(path)
    return path


def seal(name, files, **extra):
    path = ROOT / name
    obj = {"files": {str(p): digest(ROOT / p) for p in files}, **extra}
    if path.exists():
        prev = load(path)
        prev.pop("utc")
        if prev != obj:
            raise ValueError(f"Changed receipt {name}")
    else:
        save(path, {**obj, "utc": datetime.now(timezone.utc).isoformat()})


def verify(name):
    obj = load(ROOT / name)
    for path, expected in obj["files"].items():
        assert digest(ROOT / path) == expected, (name, path)
    return obj


def roster(market, phase=None):
    rows = pd.read_parquet(bound(f"SESSIONS_{market}.parquet"))
    rows = rows[rows.admitted].sort_values("date_id")
    if phase == "train":
        rows = rows[rows.year <= 2016]
    elif phase == "gate":
        rows = rows[rows.year == 2017]
    elif phase == "forward":
        rows = rows[rows.year >= 2018]
    assert rows.year.max() < 2022
    return rows.reset_index(drop=True)


def review(stage, shard, run):
    folder = Path("E:/Python 3.12/tmp") / f"claude-opus-{shard}-runs" / run
    detail = load(folder / "summary.json")
    assert detail["run_id"] == run and detail["exit_code"] == 0 and detail["terminal_reason"] == "completed"
    raw = folder / "result.txt"
    reply = raw.read_text("utf-8-sig")
    try:
        reply = reply.encode("cp437").decode("utf-8")
    except UnicodeError:
        pass
    target = ROOT / f"OPUS_{stage}.txt"
    put(target, (reply.rstrip() + "\n").encode())
    save(ROOT / f"REVIEW_{stage}.json", {"run": run, "shard": shard, "model": detail["model"],
         "stage": stage, "raw_sha256": digest(raw), "normalized_sha256": digest(target),
         "terminal_reason": detail["terminal_reason"], "finished": detail["finished_at"]})


if __name__ == "__main__":
    review(*sys.argv[1:])
