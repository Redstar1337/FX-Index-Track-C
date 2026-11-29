"""Bounded reads from the existing paired development tick archives."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


WINDOWS = ("2014-02-10", "2017-02-13", "2021-02-08")
RETEST_WINDOWS = ("2015-05-11", "2018-05-14", "2020-05-11")
DRIVE_WINDOWS = ("2016-05-09", "2019-05-13", "2021-05-10")
HEADER = b"Time (UTC),Ask,Bid,AskVolume,BidVolume"
UNIT = 100_000
PIP = 10
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
MILLISECOND = timedelta(milliseconds=1)


def utc(value: str) -> datetime:
    return datetime.fromisoformat(value[:10].replace(".", "-") + value[10:]).replace(tzinfo=timezone.utc)


def timestamp(stamp_ms: int) -> datetime:
    return EPOCH + int(stamp_ms) * MILLISECOND


def price(value: bytes) -> int:
    whole, _, fraction = value.partition(b".")
    if len(fraction) > 5:
        raise ValueError("Quote exceeds five decimal places")
    return int(whole) * UNIT + int(fraction.ljust(5, b"0"))


def _seek_row(stream, start: int, end: int, target: bytes) -> int:
    """Find the first complete CSV line beginning at or after the clock."""
    while end - start > 65_536:
        middle = (start + end) // 2
        stream.seek(middle - 1)
        stream.readline()
        row_start = stream.tell()
        if row_start >= end:
            raise ValueError("Unexpected unbounded tick record")
        row = stream.readline()
        if row[:23] < target:
            start = stream.tell()
        else:
            end = row_start
    stream.seek(start)
    while stream.tell() < end:
        row_start = stream.tell()
        if stream.readline()[:23] >= target:
            return row_start
    return end


def _clock_key(value: datetime) -> bytes:
    return value.strftime("%Y.%m.%d %H:%M:%S.000").encode("ascii")


@dataclass(frozen=True)
class DevelopmentSource:
    path: Path
    copy_sha256: str
    prefix_sha256: str
    byte_limit: int
    size: int

    def window(self, week: str) -> tuple[np.ndarray, dict]:
        if week not in (*WINDOWS, *RETEST_WINDOWS, *DRIVE_WINDOWS):
            raise ValueError("Window is absent from the fixed pilot roster")
        start = utc(week)
        end = start + timedelta(days=5)
        stat = self.path.stat()
        if stat.st_size != self.size:
            raise ValueError("Tick file size differs from its custody receipt")
        with self.path.open("rb") as stream:
            if stream.readline().rstrip(b"\r\n") != HEADER:
                raise ValueError("Unexpected paired tick header")
            first_row = stream.tell()
            lower = _seek_row(stream, first_row, self.byte_limit, _clock_key(start))
            upper = _seek_row(stream, lower, self.byte_limit, _clock_key(end))
            stream.seek(lower)
            raw = stream.read(upper - lower)
            stream.seek(lower)
            if len(raw) != upper - lower or stream.read(upper - lower) != raw:
                raise ValueError("Source bytes changed during the bounded read")
        current = self.path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
            raise ValueError("Tick source changed during the bounded read")
        def decode(row):
            clock, offer, bid, _, _ = row.split(b",")
            stamp = (utc(clock.decode("ascii")) - EPOCH) // MILLISECOND
            return stamp, price(bid), price(offer)
        ticks = np.array([decode(row) for row in raw.splitlines()], dtype=np.int64)
        if ticks.ndim != 2 or ticks[0, 0] < (start - EPOCH) // MILLISECOND or ticks[-1, 0] >= (end - EPOCH) // MILLISECOND:
            raise ValueError(f"Empty or off-window source slice starting {week}")
        if np.any(np.diff(ticks[:, 0]) < 0) or np.any(ticks[:, 1] <= 0) or np.any(ticks[:, 2] < ticks[:, 1]):
            raise ValueError("Unordered source or crossed prices")
        return ticks, {"week": week, "byte_start": lower, "byte_end_exclusive": upper,
                       "sha256": sha256(raw).hexdigest(), "quotes": len(ticks),
                       "first_utc": timestamp(ticks[0, 0]).isoformat(), "last_utc": timestamp(ticks[-1, 0]).isoformat()}


def open_source(data: Path, pair: str) -> DevelopmentSource:
    if pair not in ("GBPUSD", "EURUSD"):
        raise ValueError("Only the paired FX archives support this tick pilot")
    receipt = data / "derived/shopster/shopster-paired-m1-development-20261122" / f"manifest-{pair}.json"
    bound = json.loads(receipt.read_bytes())["source"]
    name = f"{pair}_Ticks_2013.01.01_2025.12.31.csv"
    source = (data / "raw/jforex-ticks" / name).resolve()
    with (data / "_custody/raw-exports.receipt.jsonl").open(encoding="utf-8-sig") as stream:
        records = [json.loads(line) for line in stream if name in line]
    row, = [record for record in records if record["status"] == "verified_copy"
            and Path(record["destination"]).resolve() == source]
    if bound["file_size_bytes"] != row["bytes"] or bound["utc_cutoff_exclusive"] != "2023-01-01T00:00:00+00:00":
        raise ValueError("Inconsistent migration and development receipts")
    return DevelopmentSource(source, row["sha256"].lower(), bound["prefix_sha256"],
                             bound["byte_end_exclusive"], row["bytes"])
