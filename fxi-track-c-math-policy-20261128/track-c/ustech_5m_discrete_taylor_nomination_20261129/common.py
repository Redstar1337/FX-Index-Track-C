"""Immutable local files and common study settings."""
from datetime import datetime, timezone
from pathlib import Path
from hashlib import file_digest
import json
import os
for k in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[k]="1"

ROOT=Path(__file__).resolve().parent
LANE=ROOT.parent
EV=LANE.parent.parent
REPO=Path("H:/FX-Index-Research")
NATIVE=Path("H:/FX-Index-Research-worktrees/fxi-track-b-cross-timeframe-20261126")
FIXTURE=EV/"fxi-shopster-corrected-references-20261129/cross-lane/shared-fixture"
DEEP=LANE/"market_math_deep_20261129"
BASE17=DEEP/"17_combinations"
R2=LANE/"adr_leg_experiment_20261129_r2"
RAW=REPO/"data/raw/jforex-cache/USATECHIDXUSD"
BITS=list("ABCDEF")
CONTEXT=["elapsed_sin","elapsed_cos","log_vol","spread_bps"]
ARMS=["A","B","C","D"]
SNAP="b0afd14e261b00f6abe160f4c4a5d579d04356049c7bec6d2477cd40b2f51144"


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def pin(path, expected):
    if sha(path)!=expected:
        raise ValueError(f"Source digest mismatch at {path}")
    return path


def read(path):
    return json.loads(Path(path).read_bytes())


def jout(name,obj):
    with (ROOT/name).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def csvout(name,frame):
    with (ROOT/name).open("x",encoding="utf-8",newline="") as f:
        frame.to_csv(f,index=False,lineterminator="\n",float_format="%.17g")


def pqout(name,frame):
    with (ROOT/name).open("xb") as f:
        frame.to_parquet(f,index=False,compression="zstd")


def seal(name,files,**facts):
    jout(name,{"utc":datetime.now(timezone.utc).isoformat(),"files":{f:sha(ROOT/f) for f in files},**facts})


def verify(name):
    obj=read(ROOT/name)
    for f,h in obj["files"].items():
        pin(ROOT/f,h)
    return obj
