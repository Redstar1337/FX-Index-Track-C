"""File bindings for the Track C USTech grouping study."""
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
import json
import os
import pandas as pd

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "ustech_5m_move_confirmation_2022_2023_run_20261129"
FREEZE = ROOT.parent / "ustech_5m_move_confirmation_20261129" / "FROZEN_SETTINGS.json"
PARENT_SHA = "2f1e6bdf86e62f79933458a904f4637fa1c66a83802f41f68eab77b2a13d2236"
SETTINGS_SHA = "433a8e4a4b0366d207e20fdfe2fd3c1140168f2e5a05a3b484a1767f01a01038"
PRIMARY = "grouped"
METHODS = ["raw","grouped","cooldown","simple_grouped"]


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def check(path, expected):
    if sha(path)!=expected:
        raise ValueError(f"File changed: {path}")


def source(name):
    check(PARENT/"DELIVERY.json",PARENT_SHA)
    if name not in ["FORECASTS.parquet","SETTLEMENT.parquet","CONFIRMATION_ROSTER.csv","ALERTS.csv","RESULTS_LOCK.json"]:
        raise ValueError(name)
    p=PARENT/name
    check(p,read(PARENT/"DELIVERY.json")["files"][name])
    return p


def write_json(name, obj):
    with (ROOT/name).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def seal(name, files, **facts):
    write_json(name,{"utc":datetime.now(timezone.utc).isoformat(),
                     "files":{k:sha(ROOT/k) for k in files},**facts})


def verify(name):
    lock=read(ROOT/name)
    for k,h in lock["files"].items():
        check(ROOT/k,h)
    return lock


def parquet(name, frame):
    with (ROOT/name).open("xb") as f:
        frame.to_parquet(f,index=False,compression="zstd")


def csv(name, frame):
    with (ROOT/name).open("x",encoding="utf-8",newline="") as f:
        frame.to_csv(f,index=False,lineterminator="\n",float_format="%.17g")
