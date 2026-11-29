"""Bind the independent USTech verification artifacts and their worker locks."""

from source_readback import HERE, RUN, digest, pin, read_json, write_json

FILES = (
    "REPORT.md", "source_readback.py", "independent_gate.py", "raw_replay.py", "book_audit.py", "verify_results.py",
    "seal_delivery.py", "SOURCE_READBACK.json", "GATE_READBACK.json", "INDEPENDENT_CALLS.csv",
    "RAW_PATH_READBACK.json", "INDEPENDENT_RESULT.json", "BOOK_SUMMARIES.csv", "CAPACITY_READBACK.csv",
    "CONTRAST_READBACK.csv", "UNRESOLVED_READBACK.csv",
)


def main():
    result = read_json(HERE / "INDEPENDENT_RESULT.json")
    raw = read_json(HERE / "RAW_PATH_READBACK.json")
    assert result["reserve_rows_used"] == result["providers_accessed"] == result["fits_run"] == 0
    assert result["disposition"] == "stop_this_specification" and not result["stress_gate_passed"]
    assert raw["mechanical_parity"]["2018_2021"]["watches_and_original_route_rows"] == 4148
    assert raw["source"]["reserve_bodies_read"] == 0 and not raw["source"]["whole_mixed_archive_hashed"]
    worker_locks = {}
    for stage in ("method", "decision", "score"):
        path = RUN / "ustech" / f"{stage.upper()}_LOCK.json"
        worker_locks[path.relative_to(RUN).as_posix()] = pin(path, result[f"worker_{stage}_lock_sha256"])
    files = {name: pin(HERE / name, digest(HERE / name)) for name in FILES}
    write_json(HERE / "DELIVERY.json", {
        "subject": "Independent source-to-book verification of the USTech 5-minute fixed-break filter",
        "disposition": result["disposition"],
        "window": ["2018-01-01", "2021-12-20"],
        "files": files,
        "worker_locks": worker_locks,
    })
    print(digest(HERE / "DELIVERY.json"))


if __name__ == "__main__":
    main()
