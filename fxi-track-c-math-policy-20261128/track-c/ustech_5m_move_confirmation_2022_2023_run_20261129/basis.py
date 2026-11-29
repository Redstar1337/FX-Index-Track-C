"""Immutable local receipts and the single-study paths."""
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path
import json
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
ROOT = Path(__file__).resolve().parent
LANE = ROOT.parent
PRE = LANE / "ustech_5m_move_confirmation_20261129"
DEEP = LANE / "market_math_deep_20261129"
MODEL = DEEP / "17_combinations"
B_SOURCE = Path("H:/FX-Index-Research-worktrees/fxi-track-b-cross-timeframe-20261126")
REPO = Path("H:/FX-Index-Research")
RAW = REPO / "data/raw/jforex-cache/USATECHIDXUSD"
XNYS_HASH = "baa39f07163abafcf2800b69edc5d920c3db0a64f8bbb30dc7d522883d0b5bd7"
SNAPSHOT_HASH = "b0afd14e261b00f6abe160f4c4a5d579d04356049c7bec6d2477cd40b2f51144"
PRE_HASH = "06236f5bb8ddc5ebef6dfa2215c246f448b691c2532cba46cf51b10226cc3732"
FROZEN_HASH = "433a8e4a4b0366d207e20fdfe2fd3c1140168f2e5a05a3b484a1767f01a01038"
LABEL_START, LABEL_END = "2022-01-01", "2024-01-01"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch on {path}")


def read(path):
    return json.loads(Path(path).read_bytes())


def json_file(name, obj):
    with (ROOT / name).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def csv_file(name, frame):
    with (ROOT / name).open("x", encoding="utf-8", newline="") as f:
        frame.to_csv(f, index=False, lineterminator="\n", float_format="%.17g")


def parquet_file(name, frame):
    with (ROOT / name).open("xb") as f:
        frame.to_parquet(f, index=False, compression="zstd")


def seal(name, names, **facts):
    for file in names:
        if not (ROOT / file).is_file():
            raise FileNotFoundError(file)
    json_file(name, {"utc": datetime.now(timezone.utc).isoformat(),
                     "files": {p: digest(ROOT / p) for p in names}, **facts})


def verify(name):
    data = read(ROOT / name)
    for p, expected in data["files"].items():
        check(ROOT / p, expected)
    return data
