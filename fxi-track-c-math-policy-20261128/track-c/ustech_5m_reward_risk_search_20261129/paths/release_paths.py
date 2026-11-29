"""Materialize only the signed bracket paths authorized by the immutable gates."""

import argparse
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from bind_source import DATE0, HERE, PACKET, SCHEDULE, YEAR_LAST, SourceYear, check, digest, document
from brackets import (
    CANCELLED, ENTRY_UNKNOWN, EXIT_UNKNOWN, GRID, INT_FIELDS, PRICED, REAL_FIELDS,
    REASON_NAMES, STATUS_NAMES, UNAVAILABLE, day_brackets, geometry_inputs,
)


PREFIX_COLUMNS = ("date", "date_id", "year", "t", "offset", "session_end", "eligible", "adr")
INPUTS = PACKET / "inputs/INPUTS.json"
PREFIX = PACKET / "inputs/PREFIX.parquet"
DESIGN = PACKET / "DESIGN_LOCK.json"
CODE_LOCK = PACKET / "PATH_CODE_LOCK.json"
EVAL_CALL = PACKET / "EVAL_CALL_LOCK.json"
CODE = tuple(HERE / leaf for leaf in ("brackets.py", "bind_source.py", "release_paths.py", "path_fixtures.py", "FIXTURES.json"))
TIME_FIELDS = {"entry_t", "expiry_t", "release_t", "event_t", "event_gap_t", "settlement_gap_t"}


def portable(path):
    return path.relative_to(PACKET).as_posix()


def verify(receipt, directory):
    obj = document(receipt)
    for name, expected in obj["files"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError(f"Receipt points outside its evidence root: {receipt.name} {name}")
        check(path, expected)
    return obj


def gates(year):
    design = verify(DESIGN, PACKET)
    if not design["design_sha256"] or portable(INPUTS) not in design["files"]:
        raise ValueError("Design lock does not bind the frozen prefixes")
    locks = (DESIGN, INPUTS, PREFIX)
    missing_code = {portable(path) for path in CODE}.difference(design["files"])
    if missing_code:
        extra = verify(CODE_LOCK, PACKET)
        if DESIGN.name not in extra["files"] or missing_code.difference(extra["files"]):
            raise ValueError("Path code lock does not bind the design and staged implementation")
        locks += (CODE_LOCK,)
    inputs = verify(INPUTS, INPUTS.parent)
    if inputs["market"] != "USTech" or inputs["frame_minutes"] != 5:
        raise ValueError("Unexpected prefix study")
    if inputs["outcome_files_read"] != 0 or PREFIX.name not in inputs["files"]:
        raise ValueError("Missing forecast-only prefix binding")
    if year < 2020:
        return tuple(range(len(GRID))), locks, design
    calls = verify(EVAL_CALL, PACKET)
    ids = calls["selected_config_ids"]
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 3
            or any(type(i) is not int or i < 0 or i >= len(GRID) for i in ids)
            or ids != sorted(set(ids))):
        raise ValueError("Evaluation call lock does not provide a unique sorted selected configuration union")
    if not calls["files"]:
        raise ValueError("Evaluation call lock has no forecast binding")
    return tuple(ids), (*locks, EVAL_CALL), design


def prefix(year):
    p = pd.read_parquet(PREFIX, columns=PREFIX_COLUMNS, filters=[("year", "=", year)], use_threads=False)
    if p.empty or p.duplicated(["date_id", "t"]).any() or not p.year.eq(year).all():
        raise ValueError("Missing, duplicated, or phase-mismatched prefix clocks")
    if not pd.MultiIndex.from_frame(p[["date_id", "t"]]).is_monotonic_increasing:
        raise ValueError("Prefix clocks lack canonical chronology")
    if (p.date.max() > YEAR_LAST[year] or not p.offset.between(5, 355).all() or (p.offset % 5).any()
            or (p.session_end != p.t - p.offset + 390).any() or not p.t.floordiv(1440).eq(p.date_id).all()):
        raise ValueError("Prefix clocks differ from the frozen cash grid")
    return p


def check_day(p, session):
    if not session.admitted or p.date.nunique() != 1 or p.date.iloc[0] != session.session:
        raise ValueError("Prefix contains a non-admitted or mismatched cash session")
    start, end = int(session.open_minute), int(session.close_minute)
    if int(session.flatten_minute) != end - 1 or not p.t.eq(start + p.offset).all() or not p.session_end.eq(end).all():
        raise ValueError("Prefix clocks differ from the original admitted session")
    if p.eligible.any():
        if not np.isfinite(session.adr) or session.adr <= 0:
            raise ValueError("Eligible prefix lacks a qualified ADR14 on the original schedule")
        np.testing.assert_allclose(p.adr[p.eligible], session.adr, rtol=0., atol=1e-9)
    return start, end


def table_for(p, ex, start, end, ids, geometry, year):
    ready = p.eligible.to_numpy(bool)
    adr = float(p.adr[p.eligible].iloc[0]) if ready.any() else np.nan
    offsets = p.offset.to_numpy(np.int32)
    i, r = day_brackets(ex, offsets, ready, adr, geometry)
    status = i[:, 0]
    step = 2 * len(ids)
    mismatch = (status != UNAVAILABLE) != np.repeat(ready, step)
    if mismatch.any():
        row = int(np.flatnonzero(mismatch)[0])
        raise ValueError(f"As-of eligibility differs from the cash tape at {p.date.iloc[0]} offset {offsets[row // step]}")
    priced = status == PRICED
    cancelled = status == CANCELLED
    unresolved = (status == ENTRY_UNKNOWN) | (status == EXIT_UNKNOWN)
    if (not np.array_equal(np.isfinite(r[:, 8]), priced | cancelled)
            or not np.array_equal(np.isfinite(r[:, 9]), priced | cancelled)
            or not np.array_equal(np.isfinite(r[:, 1]), priced)
            or not np.array_equal(np.isfinite(r[:, 0]), priced | (status == EXIT_UNKNOWN))
            or np.any((i[priced, 4] < i[priced, 2]) | (i[priced, 4] > i[priced, 3]))
            or not np.all(i[unresolved, 4] == end - start - 1)
            or not np.array_equal(i[cancelled, 4], i[cancelled, 2])
            or not (r[cancelled, 6:10] == 0.).all()
            or not (r[priced, 9] < r[priced, 8]).all()
            or np.any(r[:, 12] > r[:, 13])):
        raise ValueError(f"Internal path validation failed on {p.date.iloc[0]}")

    n = len(p)
    sides = np.repeat(np.array([-1, 1], dtype=np.int8), len(ids))
    configs = np.tile(np.array(ids, dtype=np.uint8), 2)
    data = {
        "date_id": np.full(n * step, p.date_id.iloc[0], dtype=np.int32),
        "year": np.full(n * step, year, dtype=np.int16),
        "t": np.repeat(p.t.to_numpy(np.int32), step),
        "side": np.tile(sides, n),
        "config_id": np.tile(configs, n),
    }
    for j, name in enumerate(INT_FIELDS):
        values = i[:, j]
        data[name] = np.where(values < 0, -1, values + start) if name in TIME_FIELDS else values.astype(np.uint8)
    data.update({name: r[:, j] for j, name in enumerate(REAL_FIELDS)})
    return pa.table(data), np.bincount(status, minlength=len(STATUS_NAMES)), np.bincount(i[:, 1], minlength=len(REASON_NAMES))


def write_year(year, ids, staged):
    p = prefix(year)
    source = SourceYear(year)
    cols = ["session", "date_id", "open_minute", "close_minute", "flatten_minute", "admitted", "adr"]
    schedule = pd.read_parquet(SCHEDULE, columns=cols, filters=[("year", "=", year)], use_threads=False).set_index("date_id")
    if not schedule.index.is_unique:
        raise ValueError("Duplicate original cash sessions")
    totals = np.zeros(len(STATUS_NAMES), dtype=np.int64)
    reasons = np.zeros(len(REASON_NAMES), dtype=np.int64)
    sizes = 0
    geometry = geometry_inputs(ids)
    writer = None
    try:
        for date_id, group in p.groupby("date_id", sort=False):
            session = schedule.loc[date_id]
            start, end = check_day(group, session)
            day = date.fromisoformat(session.session)
            if (day - DATE0).days != date_id:
                raise ValueError("UTC day key differs from session date")
            ex = source.day(day, start, end)
            table, status_counts, reason_counts = table_for(group, ex, start, end, ids, geometry, year)
            if writer is None:
                writer = pq.ParquetWriter(staged, table.schema, compression="zstd", use_dictionary=True)
            writer.write_table(table)
            sizes += len(table)
            totals += status_counts
            reasons += reason_counts
    finally:
        if writer is not None:
            writer.close()

    footer = pq.ParquetFile(staged).metadata
    expected = len(p) * 2 * len(ids)
    if footer.num_rows != sizes or sizes != expected or totals.sum() != sizes or footer.num_row_groups != p.date_id.nunique():
        raise ValueError("Settlement table has incomplete clock/side/config coverage")
    if totals[UNAVAILABLE] != (~p.eligible).sum() * 2 * len(ids):
        raise ValueError("Settlement table has incorrect as-of support")
    return {
        "phase": "train" if year < 2020 else "evaluation",
        "year": year,
        "config_ids": list(ids),
        "config_geometry": {str(i): dict(zip(("target_adr14", "stop_adr14", "expiry_minutes"), GRID[i])) for i in ids},
        "clock_first": int(p.t.iloc[0]),
        "clock_last": int(p.t.iloc[-1]),
        "session_first": p.date.iloc[0],
        "session_last": p.date.iloc[-1],
        "sessions": int(p.date_id.nunique()),
        "clocks": len(p),
        "eligible_clocks": int(p.eligible.sum()),
        "rows": sizes,
        "status_counts": dict(zip(STATUS_NAMES, map(int, totals))),
        "reason_counts": dict(zip(REASON_NAMES, map(int, reasons))),
        "source": source.receipt(),
    }


def release(year):
    ids, locks, design = gates(year)
    output = HERE / f"PATHS_{year}.parquet"
    receipt = output.with_suffix(".json")
    if receipt.exists():
        old = verify(receipt, PACKET)
        if old["year"] != year or old["config_ids"] != list(ids) or portable(output) not in old["files"]:
            raise ValueError(f"Existing path receipt does not match authorized scope: {receipt.name}")
        print(year, old["rows"], "verified existing path seal", flush=True)
        return

    staged = HERE / f".PATHS_{year}.{os.getpid()}.parquet"
    with staged.open("xb"):
        pass
    try:
        metadata = write_year(year, ids, staged)
        sha = digest(staged)
        if output.exists():
            check(output, sha)
        else:
            os.link(staged, output)
        files = {portable(path): digest(path) for path in (*locks, *CODE)}
        files[portable(output)] = sha
        payload = {"files": files, "design_sha256": design["design_sha256"], **metadata,
                   "sealed_utc": datetime.now(timezone.utc).isoformat()}
        with receipt.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        verify(receipt, PACKET)
        print(year, metadata["rows"], metadata["status_counts"], sha, flush=True)
    finally:
        staged.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, choices=tuple(YEAR_LAST), nargs="+")
    options = parser.parse_args()
    if len(set(options.years)) != len(options.years) or len({year < 2020 for year in options.years}) != 1:
        parser.error("Use distinct years in a single phase")
    for requested in sorted(options.years):
        release(requested)
