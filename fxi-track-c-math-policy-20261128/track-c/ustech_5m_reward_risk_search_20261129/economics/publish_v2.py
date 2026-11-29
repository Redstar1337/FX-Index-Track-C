"""Publish the original locked calculation after repairing one JSON scalar type."""

import json
from pathlib import Path

import numpy as np

import score
from evidence import simultaneous_intervals
from packet import check, read, seal, sha, verify


CALL_HASH = "f0251c95a62081dec4935cc3d39dc03cb1cb1982df3416eb239a539e4fb24ff2"
PARTIAL_HASH = "fdcae6b82938b032699386514080f256def0619a73808e496c6947772d609079"
PARTIAL = score.HERE / "ECONOMICS_SERIALIZATION_FAILED.partial"
LOCKED_CODE = ("replay.py", "evidence.py", "score.py", "fixture_checks.py")


def native_bool(value):
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"Unexpected non-JSON value of type {type(value).__name__}")


def encode(payload):
    return (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False, default=native_bool) + "\n").encode("utf-8")


def check_nonconstant_fixture():
    dates = np.datetime64("2020-01-02", "D").astype(np.int64) + np.array([0, 1, 28, 29, 56, 57, 84, 85])
    differences = np.array([8.0, 8.1, 7.9, 8.2, 7.8, 8.5, 8.7, 8.4])
    supported = simultaneous_intervals(dates, {"computed": differences})
    lower = supported["intervals"]["computed"]["lower_bps"]
    gate = lower > 0
    if not isinstance(gate, np.bool_) or not gate:
        raise AssertionError("nonconstant fixture must exercise the NumPy boolean failure branch")
    repaired = json.loads(encode({"inference": supported, "gate": gate}))
    if repaired["inference"] != supported or repaired["gate"] is not True:
        raise AssertionError("serialization changed fixture economics")


def check_code():
    check(score.CALL_LOCK, CALL_HASH)
    bound_files = read(score.CALL_LOCK)["files"]
    bindings = {score.relative(score.HERE / name): bound_files[score.relative(score.HERE / name)] for name in LOCKED_CODE}
    for path, digest in bindings.items():
        check(score.ROOT / path, digest)
    return bindings


def publish_report(path, data):
    if path != score.ECONOMICS:
        raise ValueError("serialization repair applies to the economic summary only")
    payload = encode(data)
    if not payload.startswith(PARTIAL.read_bytes()):
        raise ValueError("repaired output differs from the original calculation before the failed flag")
    with path.open("xb") as stream:
        stream.write(payload)


def seal_repair(name, paths, **more):
    if name != score.relative(score.RESULTS_LOCK):
        raise ValueError("unexpected economic evidence seal target")
    bindings = check_code()
    check(PARTIAL, PARTIAL_HASH)
    seal(name, [*paths, PARTIAL, Path(__file__).resolve(), score.HERE / "fixture_checks.py"],
         serialization_repair={"repaired_scalar": "numpy.bool_", "original_partial_sha256": PARTIAL_HASH,
                               "unchanged_output_prefix_bytes": PARTIAL.stat().st_size,
                               "original_code_hashes_unchanged": bindings, "nonconstant_interval_fixture_passed": True},
         **more)


def main():
    check_code()
    check_nonconstant_fixture()
    if not PARTIAL.exists():
        if score.RESULTS_LOCK.exists() or score.SESSIONS.exists() or score.ORDERS.exists():
            raise FileExistsError("cannot reconcile partial economic output with published artifacts")
        check(score.ECONOMICS, PARTIAL_HASH)
        score.ECONOMICS.rename(PARTIAL)
    check(PARTIAL, PARTIAL_HASH)
    score.json_out = publish_report
    score.seal = seal_repair
    score.main()
    check_code()
    verify(score.RESULTS_LOCK)
    if not score.ECONOMICS.read_bytes().startswith(PARTIAL.read_bytes()):
        raise ValueError("saved report does not retain the exact original output prefix")
    print(f"Verified {PARTIAL.stat().st_size:,} original economic-output bytes and repair scope. Summary SHA-256 {sha(score.ECONOMICS)}")


if __name__ == "__main__":
    main()
