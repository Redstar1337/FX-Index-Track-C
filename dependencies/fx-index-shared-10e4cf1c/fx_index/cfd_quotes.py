"""Normalize paired minutes from the two archived JForex CFD cache snapshots."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re


PROXIES = {"ES": "USA500IDXUSD", "NQ": "USATECHIDXUSD"}
BEGIN = datetime(2012, 1, 1, tzinfo=timezone.utc)
END = datetime(2023, 1, 1, tzinfo=timezone.utc)
POINT = .01
TICK = .001
SIDES = ("bid", "ask")
PRICES = ("open", "high", "low", "close")
COLUMNS = ("minute_ms", *(f"{side}_{price}" for side in SIDES for price in PRICES))
_DAILY = re.compile(r"(\d{4})/(\d{2})/(\d{2})/(BID|ASK)_candles_min_1\.bi5")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def decode_day(raw: bytes):
    import numpy as np

    # The local minute cache stores an uncompressed slot for every UTC minute.
    dtype = np.dtype([(name, ">i4") for name in ("seconds", "open", "close", "low", "high")]
                     + [("volume", ">f4")])
    if len(raw) != 1440 * dtype.itemsize:
        raise ValueError("invalid size for a daily JForex minute cache file")
    values = np.frombuffer(raw, dtype=dtype)
    if not np.array_equal(values["seconds"], np.arange(0, 86400, 60)):
        raise ValueError("invalid positions on the UTC minute grid")
    volume = values["volume"]
    if np.any(~np.isfinite(volume) | (volume < 0)):
        raise ValueError("invalid cache volume")
    active = volume > 0
    for price in ("open", "close"):
        if np.any(active & ((values["low"] <= 0) | (values[price] < values["low"]) |
                            (values[price] > values["high"]))):
            raise ValueError("invalid active cache candle")
    return values


def _read_side(source: Path, record: dict):
    path = source / record["path"]
    raw = path.read_bytes()
    if len(raw) != record["bytes"] or sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"cache bytes differ from the snapshot for {record['path']}")
    return decode_day(raw)


def _days(snapshot: dict) -> dict:
    days = defaultdict(dict)
    for item in snapshot["files"]:
        match = _DAILY.fullmatch(item["path"])
        if match is None:
            raise ValueError("unexpected file in the CFD minute snapshot")
        year, month, day, side = match.groups()
        value = date(int(year), int(month) + 1, int(day))
        if not BEGIN.date() <= value < END.date():
            continue
        side = side.lower()
        if side in days[value]:
            raise ValueError(f"duplicate minute source on {value} for {side}")
        days[value][side] = item
    return days


def normalize(symbol: str, source: Path, output: Path) -> dict:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    vendor = PROXIES[symbol]
    snapshot = (source / "SNAPSHOT.json").read_bytes()
    custody = json.loads(snapshot)
    if custody["symbol"] != vendor or custody["type"] != "index CFD":
        raise ValueError("snapshot instrument differs from the requested project proxy")
    days = _days(custody)
    one_side_dates = []
    blocks = []
    by_year = defaultdict(Counter)
    for day, roles in sorted(days.items()):
        counts = by_year[day.year]
        if roles.keys() != set(SIDES):
            one_side_dates.append(day.isoformat())
            counts["one_side_days"] += 1
            continue
        bid, ask = (_read_side(source, roles[side]) for side in SIDES)
        active_bid, active_ask = bid["volume"] > 0, ask["volume"] > 0
        paired = active_bid & active_ask
        uncrossed = (ask["open"] >= bid["open"]) & (ask["close"] >= bid["close"])
        keep = paired & uncrossed
        counts.update({"paired_file_days": 1, "usable_minutes": int(np.count_nonzero(keep)),
                       "zero_volume_both_minutes": int(np.count_nonzero(~(active_bid | active_ask))),
                       "one_side_active_minutes": int(np.count_nonzero(active_bid ^ active_ask)),
                       "crossed_minutes": int(np.count_nonzero(paired & ~uncrossed)),
                       "equal_open_minutes": int(np.count_nonzero(keep & (bid["open"] == ask["open"])))})
        if not keep.any():
            continue
        midnight = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
        minutes = int(midnight.timestamp()) * 1000 + bid["seconds"][keep].astype("int64") * 1000
        columns = {"minute_ms": minutes}
        for side, quote in zip(SIDES, (bid, ask), strict=True):
            columns.update({f"{side}_{key}": quote[key][keep].astype("float64") / 1000 for key in PRICES})
            columns[f"{side}_volume"] = quote["volume"][keep].astype("float32")
        blocks.append(pa.table(columns))
    if not blocks:
        raise ValueError("no usable paired CFD minutes in the development window")
    table = pa.concat_tables(blocks)
    output.mkdir(exist_ok=True)
    archive = output / f"bars-{symbol}.parquet"
    with archive.open("xb") as stream:
        pq.write_table(table, stream, compression="zstd", row_group_size=100_000)
    if _digest(source / "SNAPSHOT.json") != sha256(snapshot).hexdigest():
        raise ValueError("snapshot manifest changed during normalization")
    record = {"symbol": symbol, "source_symbol": vendor, "scope": "development", "source_kind": "CFD",
              "start": BEGIN.isoformat(), "end_exclusive": END.isoformat(),
              "snapshot_sha256": sha256(snapshot).hexdigest(),
              "archive": {"file": archive.name, "sha256": _digest(archive), "size_bytes": archive.stat().st_size},
              "first_minute": datetime.fromtimestamp(table["minute_ms"][0].as_py() / 1000, tz=timezone.utc).isoformat(),
              "last_minute": datetime.fromtimestamp(table["minute_ms"][-1].as_py() / 1000, tz=timezone.utc).isoformat(),
              "usable_minutes": table.num_rows, "by_year": by_year, "one_side_dates": one_side_dates,
              "quote_scale": 1000, "point": POINT, "stored_increment": TICK,
              "opening_evidence": "side-specific minute OHLC open with unknown quote-event time",
              "raw_format": "UTC day with a zero-based month, 1440 uncompressed big-endian 24-byte records"}
    with (output / f"manifest-{symbol}.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    return record


def binding(symbol: str, source: Path) -> dict:
    receipt = source.with_name(f"manifest-{symbol}.json").read_bytes()
    raw = json.loads(receipt)
    archive = raw["archive"]
    if (raw["symbol"] != symbol or raw["source_symbol"] != PROXIES[symbol]
            or raw["source_kind"] != "CFD" or raw["scope"] != "development"
            or raw["start"] != BEGIN.isoformat() or raw["end_exclusive"] != END.isoformat()
            or archive["file"] != source.name or archive["size_bytes"] != source.stat().st_size
            or archive["sha256"] != _digest(source)):
        raise ValueError("input does not match its paired CFD minute receipt")
    return {"archive_sha256": archive["sha256"], "source_receipt_sha256": sha256(receipt).hexdigest(),
            "source_snapshot_sha256": raw["snapshot_sha256"], "source_symbol": raw["source_symbol"],
            "source_kind": raw["source_kind"], "opening_evidence": raw["opening_evidence"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True, choices=PROXIES)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = normalize(args.symbol, args.snapshot, args.out)
    print(result["source_symbol"], result["usable_minutes"], result["first_minute"], result["last_minute"])


if __name__ == "__main__":
    main()
