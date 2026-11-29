"""Frozen source identities and immutable study receipts."""

from datetime import datetime, timezone
from hashlib import file_digest
from io import BytesIO
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

HERE = Path(__file__).resolve().parent
LANE = HERE.parents[1]
ADR_DIR = "adr_leg_experiment_20261129_r2"
SOLVER_DIR = "market_math_deep_20261129/stack_solver_review"
STACK_DIR = "market_math_deep_20261129/17_combinations"
TERMINAL_DIR = "ustech_5m_move_confirmation_20261129"
ADVISER_DIR = "post_hold_adviser_review_20261129"

CALLS = f"{ADR_DIR}/CALL_USTech_5.parquet"
PARENTS = f"{ADR_DIR}/PARENTS_USTech_5.parquet"
SESSIONS = f"{ADR_DIR}/SESSIONS_USTech.parquet"
SETTLEMENT = f"{ADR_DIR}/FORWARD_USTech_5.parquet"
ECONOMICS = f"{ADR_DIR}/ECONOMICS.csv"
PREFIXES = f"{STACK_DIR}/PREFIX_USTech.parquet"
FORECASTS = f"{SOLVER_DIR}/FORECASTS.parquet"
HEADS = f"{SOLVER_DIR}/NUMERICAL_HEADS.joblib"
STACK = f"{STACK_DIR}/MODELS.joblib"
SUPPORT = f"{ADVISER_DIR}/BREAK_CLOCK_SUPPORT.json"
SETTINGS = f"{TERMINAL_DIR}/FROZEN_SETTINGS.json"
THRESHOLD = 0.6689034584438935


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def require_hash(path, expected):
    observed = digest(path)
    if observed != expected:
        raise ValueError(f"Hash mismatch for {path}: {observed} != {expected}")


def write_bytes(name, raw):
    path = HERE / name
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Preserved output differs: {path}")
        return
    with path.open("xb") as handle:
        handle.write(raw)


def write_json(name, record):
    write_bytes(name, (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def write_csv(name, frame):
    write_bytes(name, frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode())


def write_parquet(name, frame):
    stream = BytesIO()
    frame.to_parquet(stream, index=False)
    write_bytes(name, stream.getvalue())


def seal(name, names, **facts):
    record = {"files": {key: digest(HERE / key) for key in names}, **facts}
    path = HERE / name
    if path.exists():
        current = read_json(path)
        current.pop("created_utc")
        if current != record:
            raise ValueError(f"Preserved receipt differs: {path}")
        return
    write_json(name, {"created_utc": datetime.now(timezone.utc).isoformat(), **record})


def verify_seal(name):
    record = read_json(HERE / name)
    for key, expected in record["files"].items():
        require_hash(HERE / key, expected)
    return record


def source_bindings():
    delivery_name = f"{ADR_DIR}/DELIVERY.json"
    trust = {
        delivery_name: "8379540887602ae781b5cf6f91b8cde38d3843dc6ab1551f441d28035cb0f40a",
        SETTINGS: "433a8e4a4b0366d207e20fdfe2fd3c1140168f2e5a05a3b484a1767f01a01038",
        SUPPORT: "b8fd51c472496f6559bc9f5bca14c36311583b79e7ff7a05b94d28ca110faf27",
        f"{TERMINAL_DIR}/freeze.py": "c92c8bad40519cdcd45ab82a072af201d2c466d30fa62f3bf2f8b1295678c3dc",
    }
    for name, expected in trust.items():
        require_hash(LANE / name, expected)
    original = read_json(LANE / delivery_name)["files"]
    settings = read_json(LANE / SETTINGS)
    assert settings["alert_boundaries"]["additive"] == THRESHOLD
    support = read_json(LANE / SUPPORT)
    prior_name = f"{ADR_DIR}/PRIOR_SEAL_USTech.json"
    forward_name = f"{ADR_DIR}/FORWARD_SEAL_USTech.json"
    for name in (prior_name, forward_name):
        trust[name] = original[Path(name).name]
        require_hash(LANE / name, trust[name])
    prior = read_json(LANE / prior_name)["files"]
    forward = read_json(LANE / forward_name)["files"]
    for name in (CALLS, PARENTS, SESSIONS, ECONOMICS,
                 f"{ADR_DIR}/ledger.py", f"{ADR_DIR}/leg_sources.py", f"{ADR_DIR}/leg_models.py",
                 f"{ADR_DIR}/leg_watch.py", f"{ADR_DIR}/leg_paths.py"):
        trust[name] = original[Path(name).name]
    for name in (PARENTS, SESSIONS):
        assert trust[name] == prior[Path(name).name]
    trust.update({name: settings["inputs"][name] for name in (
        PREFIXES, FORECASTS, STACK, HEADS, f"{STACK_DIR}/fit_combinations.py", f"{STACK_DIR}/build_combinations.py",
        f"{SOLVER_DIR}/FORECAST_LOCK.json", "market_math_deep_20261129/project_features.py",
    )})
    assert trust[CALLS] == support["sources"][Path(CALLS).name]
    assert trust[FORECASTS] == support["sources"][Path(FORECASTS).name]
    outcome = original[Path(SETTLEMENT).name]
    assert outcome == forward[Path(SETTLEMENT).name]
    for name, expected in trust.items():
        require_hash(LANE / name, expected)
    return {"inputs": trust, "settlement_expected_unread": {SETTLEMENT: outcome}}
