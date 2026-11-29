"""Read back the frozen roster against the separately published source records."""

from collections import Counter
from csv import DictReader
from datetime import date
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
TRACK = ROOT.parent.parent
SOURCES = TRACK / "market_math_deep_20261129"
ORDINARY = (
    "return5", "return15", "volatility30", "prior_position", "current_range_bps",
    "prior_range_bps", "spread_bps", "elapsed_sin", "elapsed_cos", "mid_decision",
)


def verify_hashes(root, files):
    for name, expected in files.items():
        with (root / name).open("rb") as source:
            assert file_digest(source, "sha256").hexdigest() == expected, name


def schedule():
    epoch = date(1970, 1, 1)
    with (SOURCES / "17_combinations/CALENDAR_USTech.csv").open(encoding="utf-8", newline="") as stream:
        for row in DictReader(stream):
            day = date.fromisoformat(row["session"])
            if row["clock_supported"] != "True" or not date(2018, 1, 1) <= day <= date(2021, 12, 20):
                continue
            start, stop = int(row["ny_start"]), int(row["ny_end"])
            day_id = int(row["date_id"])
            assert day_id == (day - epoch).days and stop - start == 390
            for offset in range(5, 356, 5):
                yield (day_id, start + offset), (str(day), day.year, offset, stop)


def ordinates():
    records = pq.read_table(
        SOURCES / "17_combinations/PREFIX_USTech.parquet",
        columns=["date_id", "t", "feature_supported", "last_source_start_minute", *ORDINARY],
        use_threads=False,
        filters=[("frame", "=", 5), ("stage", "=", "forward")],
    ).to_pylist()
    assert all(row["last_source_start_minute"] == row["t"] - 1 for row in records)
    index = {(row["date_id"], row["t"]): row for row in records}
    assert len(index) == len(records)
    return index


def adr_records():
    records = pq.read_table(
        SOURCES / "04_remaining_adr/ISSUED_USTech_5.parquet",
        columns=["date_id", "decision_minute", "side", "t", "issued", "adr"],
        use_threads=False,
    ).to_pylist()
    index = {(row["date_id"], row["decision_minute"], row["side"]): row for row in records}
    assert len(index) == len(records)
    return index


def probabilities():
    file = pq.ParquetFile(SOURCES / "stack_solver_review/FORECASTS.parquet")
    identity = file.read(columns=["market", "scope", "frame"], use_threads=False).to_pydict()
    target_rows = [i for i, key in enumerate(zip(*identity.values(), strict=True)) if key == ("USTech", "stocked", 5)]
    assert target_rows == list(range(69_225))
    names = [f"{head}_p{cls}" for head in ("converged_additive", "best_single") for cls in range(3)]
    records = next(file.iter_batches(batch_size=len(target_rows), columns=["date_id", "t", *names], use_threads=False))
    index = {(row.pop("date_id"), row.pop("t")): row for row in records.to_pylist()}
    assert len(index) == len(target_rows)
    return index


def readback():
    receipt = json.loads((ROOT / "INPUTS.json").read_text(encoding="utf-8"))
    verify_hashes(ROOT, receipt["files"])
    verify_hashes(TRACK, receipt["source_files"])
    actual = pq.read_table(ROOT / "PREFIX.parquet", use_threads=False)
    assert actual.column_names == receipt["columns"]
    schedule_rows = sorted(schedule(), key=lambda item: item[0][1])
    expected_ordinary = ordinates()
    sided_adr = adr_records()
    scores = probabilities()
    assert set(scores) == set(expected_ordinary) == {key for key, _ in schedule_rows}
    eligible_dates = set()
    year_counts = Counter()
    assignment = Counter()

    for row, (key, axes) in zip(actual.to_pylist(), schedule_rows, strict=True):
        day, decision = key
        assert (row["date_id"], row["t"]) == key
        assert tuple(row[name] for name in ("date", "year", "offset", "session_end")) == axes
        ordinary = expected_ordinary[key]
        assert all(row[name] == ordinary[name] for name in ("feature_supported", *ORDINARY))
        long_adr, short_adr = (sided_adr[day, decision, side] for side in (1, -1))
        assert long_adr["t"] == short_adr["t"] == row["offset"]
        assert long_adr["adr"] == short_adr["adr"] == row["adr"]
        assert long_adr["issued"] == short_adr["issued"] == row["adr_issued"]
        p = scores[key]
        valid = all(value is not None and isfinite(value) for value in p.values())
        assert valid == row["feature_supported"] == row["forecast_valid"]
        if valid:
            assert row["p_move"] == p["converged_additive_p0"] + p["converged_additive_p2"]
            assert row["p_price"] == p["best_single_p0"] + p["best_single_p2"]
            assert row["p_price_up_minus_down"] == p["best_single_p2"] - p["best_single_p0"]
            for head in ("converged_additive", "best_single"):
                values = [p[f"{head}_p{cls}"] for cls in range(3)]
                assert all(0 <= value <= 1 for value in values) and abs(sum(values) - 1) <= 1e-12
        else:
            assert all(value is None for value in p.values())
            assert row["p_move"] is row["p_price"] is row["p_price_up_minus_down"] is None
        eligible = valid and long_adr["issued"] and short_adr["issued"]
        assert row["eligible"] == eligible
        assignment["eligible" if eligible else "adr_missing" if valid else "forecast_missing"] += 1
        if eligible:
            assert isfinite(row["adr"]) and row["adr"] > 0
            eligible_dates.add(day)
            year_counts[row["year"]] += 1

    assert actual.num_rows == receipt["scheduled_rows"] == 69_225
    assert len({key[0] for key, _ in schedule_rows}) == receipt["scheduled_dates"] == 975
    assert assignment == Counter(eligible=65_777, adr_missing=3_394, forecast_missing=54)
    assert assignment["eligible"] == receipt["eligible_rows"]
    assert len(eligible_dates) == receipt["eligible_dates"] == 927
    assert dict(sorted(year_counts.items())) == {int(year): n for year, n in receipt["eligible_rows_by_year"].items()}
    times = actual["t"].to_numpy()
    reserve = (date(2022, 1, 1) - date(1970, 1, 1)).days * 1_440
    assert np.all(np.diff(times) > 0) and times[-1] < reserve
    assert (times[0], times[-1]) == (receipt["first_t"], receipt["last_t"])
    verify_hashes(TRACK, receipt["source_files"])
    print(json.dumps({"verified_rows": actual.num_rows, "scheduled_dates": 975, "eligible_dates": len(eligible_dates), **assignment}))


if __name__ == "__main__":
    readback()
