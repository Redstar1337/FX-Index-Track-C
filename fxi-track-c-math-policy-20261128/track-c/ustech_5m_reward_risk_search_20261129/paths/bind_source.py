"""Phase-isolated reads of the original USTech daily CFD minute source."""

from datetime import date, datetime, timezone
from hashlib import file_digest
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
PACKET = HERE.parent
LANE = PACKET.parent
R2 = LANE / "adr_leg_experiment_20261129_r2"
EW = LANE / "multi_market_ew"
REPO = Path("H:/FX-Index-Research")
RAW = REPO / "data/raw/jforex-cache/USATECHIDXUSD"
SCHEDULE = R2 / "SESSIONS_USTech.parquet"
NORM = REPO / "fx_index/cfd_quotes.py"
NORMALIZER_REV = "10e4cf1c032222a519db8f633043fbed235f8baf"
R2_DELIVERY = "8379540887602ae781b5cf6f91b8cde38d3843dc6ab1551f441d28035cb0f40a"
NORMALIZER = "0e0df1ef9cadd0809c2212cd9efaab6c01f2275a25c2ce99cdc749e1ce2946d0"
EW_BIND = "3ae6078cbd17927a313472838e1003d6e64361adc2ea12ac1c47b35e4c5ff752"
YEAR_LAST = {2018: "2018-12-31", 2019: "2019-12-31", 2020: "2020-12-31", 2021: "2021-12-20"}
DATE0 = date(1970, 1, 1)
MINUTE_MS = 60_000
DAY_MS = 1440 * MINUTE_MS
QUOTE_COLUMNS = tuple(f"{side}_{field}" for side in ("bid", "ask")
                      for field in ("open", "high", "low", "close", "volume"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"Source hash mismatch: {path}")
    return actual


def document(path):
    return json.loads(path.read_bytes())


def millis(day):
    return (day - DATE0).days * DAY_MS


def stamp(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()


class DayTape:
    """Fields consumed by the inherited signed market_day projection."""

    market = "USTech"

    def __init__(self, frame):
        self.index = frame.index
        self.x = {name: frame[name].to_numpy() for name in QUOTE_COLUMNS}
        x = self.x
        valid = (x["bid_open"] <= x["ask_open"]) & (x["bid_close"] <= x["ask_close"])
        for side in ("bid", "ask"):
            o, h, low, c = (x[f"{side}_{name}"] for name in ("open", "high", "low", "close"))
            valid &= (low > 0) & (low <= np.minimum(c, o)) & (h >= np.maximum(c, o)) & np.isfinite(h)
        self.valid = valid & (x["bid_volume"] > 0) & (x["ask_volume"] > 0)


class SourceYear:
    """Read raw dated files only for this year under the already verified gate."""

    def __init__(self, year):
        self.year = year
        self.last = date.fromisoformat(YEAR_LAST[year])
        self.source_hashes = {}
        self.raw_files = {}
        self.dates = []
        self.overlap_rows = 0
        self.overlap_days = 0
        for path, expected in (
            (R2 / "DELIVERY.json", R2_DELIVERY),
            (NORM, NORMALIZER),
            (EW / "bind_inputs.py", EW_BIND),
        ):
            self.source_hashes[path.as_posix()] = check(path, expected)
        delivery = document(R2 / "DELIVERY.json")["files"]
        for path in (R2 / "leg_sources.py", R2 / "SOURCES.json", SCHEDULE):
            self.source_hashes[path.as_posix()] = check(path, delivery[path.name])
        r2_sources = document(R2 / "SOURCES.json")
        for path in (EW / "panel_market.py", EW / "SOURCES.json"):
            self.source_hashes[path.as_posix()] = check(path, r2_sources[str(path)])

        pinned = document(EW / "SOURCES.json")["archives"]["USTech"]
        self.archive_path = Path(pinned["archive"])
        self.archive_sha = pinned["sha256"]
        manifest_path = Path(pinned["manifest"])
        self.source_hashes[manifest_path.as_posix()] = check(manifest_path, pinned["manifest_sha256"])
        manifest = document(manifest_path)
        if manifest["source_symbol"] != RAW.name or manifest["archive"]["sha256"] != self.archive_sha:
            raise ValueError("USTech archive and snapshot identity differ")
        if self.archive_path.stat().st_size != manifest["archive"]["size_bytes"]:
            raise ValueError("Normalized archive size differs from its manifest")
        snapshot_path = RAW / "SNAPSHOT.json"
        self.source_hashes[snapshot_path.as_posix()] = check(snapshot_path, manifest["snapshot_sha256"])
        snapshot = document(snapshot_path)
        if snapshot["symbol"] != RAW.name or snapshot["type"] != "index CFD":
            raise ValueError("Unexpected USTech raw snapshot")

        sys.path.insert(0, str(R2))
        self.reader = import_module("leg_sources")
        self.normalizer = import_module("fx_index.cfd_quotes")
        if Path(self.reader.__file__).resolve() != (R2 / "leg_sources.py").resolve():
            raise RuntimeError("Wrong inherited projection module")
        if Path(self.normalizer.__file__).resolve() != NORM.resolve():
            raise RuntimeError("Wrong inherited normalization module")
        if self.reader.numbers("USTech") != (.25, .375, 0., .305):
            raise ValueError("Unexpected USTech execution inputs")
        self.raw_days = self.normalizer._days(snapshot)
        self.archive_frame, self.archive_groups = self._safe_archive()

    def _safe_archive(self):
        archive = pq.ParquetFile(self.archive_path)
        key = archive.schema.names.index("minute_ms")
        start, end = millis(date(self.year, 1, 1)), millis(self.last) + DAY_MS
        selected = []
        for i in range(archive.num_row_groups):
            group = archive.metadata.row_group(i)
            stats = group.column(key).statistics
            if stats is None or not stats.has_min_max:
                raise ValueError("Cannot prove archive row group falls in the authorized phase")
            if start <= stats.min <= stats.max < end:
                selected.append({"i": i, "min_ms": stats.min, "max_ms": stats.max, "rows": group.num_rows})
        if not selected:
            raise ValueError("No phase-safe normalized archive groups for comparison")
        group_ids = [group["i"] for group in selected]
        if group_ids != list(range(group_ids[0], group_ids[-1] + 1)):
            raise ValueError("Phase-safe normalized groups are not contiguous")
        table = archive.read_row_groups(group_ids, columns=("minute_ms", *QUOTE_COLUMNS), use_threads=False)
        frame = table.to_pandas().set_index("minute_ms", verify_integrity=True)
        if not frame.index.is_monotonic_increasing or not start <= frame.index[0] <= frame.index[-1] < end:
            raise ValueError("Normalized body exceeds the authorized phase")
        if (frame.index[0], frame.index[-1]) != (selected[0]["min_ms"], selected[-1]["max_ms"]):
            raise ValueError("Normalized archive body differs from the recorded footer envelope")
        return frame, selected

    def _raw_frame(self, day):
        roles = self.raw_days.get(day, {})
        if roles.keys() != {"bid", "ask"}:
            return pd.DataFrame({name: np.empty(0, dtype=np.float32 if name.endswith("_volume") else np.float64)
                                 for name in QUOTE_COLUMNS}, index=pd.Index([], dtype=np.int64, name="minute_ms"))
        bid, ask = (self.normalizer._read_side(RAW, roles[side]) for side in ("bid", "ask"))
        for value in roles.values():
            self.raw_files[value["path"]] = value["sha256"]
        keep = ((bid["volume"] > 0) & (ask["volume"] > 0)
                & (ask["open"] >= bid["open"]) & (ask["close"] >= bid["close"]))
        times = millis(day) + bid["seconds"][keep].astype(np.int64) * 1000
        values = {}
        for side, candles in (("bid", bid), ("ask", ask)):
            for field in ("open", "high", "low", "close"):
                values[f"{side}_{field}"] = candles[field][keep].astype(np.float64) / 1000
            values[f"{side}_volume"] = candles["volume"][keep].astype(np.float32)
        return pd.DataFrame(values, index=pd.Index(times, name="minute_ms"))

    def day(self, day, start, end):
        if day.year != self.year or day > self.last or day <= (self.dates[-1] if self.dates else DATE0):
            raise ValueError("Requested session falls outside its authorized ordered phase")
        lo, hi = millis(day), millis(day) + DAY_MS - 1
        if not lo <= start * MINUTE_MS < end * MINUTE_MS <= hi + 1:
            raise ValueError("Cash session does not fit its UTC daily source files")
        frame = self._raw_frame(day)
        self.dates.append(day)
        shared_start = max(lo, self.archive_frame.index[0])
        shared_end = min(hi, self.archive_frame.index[-1])
        if shared_start <= shared_end:
            raw = frame.loc[shared_start:shared_end]
            normalized = self.archive_frame.loc[shared_start:shared_end]
            pd.testing.assert_frame_equal(raw, normalized, check_exact=True)
            self.overlap_days += 1
            self.overlap_rows += len(raw)
        if frame.empty:
            return np.full((2, end - start, 7), np.nan)
        return self.reader.market_day(DayTape(frame), start, end)[1]

    def receipt(self):
        if not self.dates or not self.overlap_rows:
            raise ValueError("Missing required raw-to-normalized minute parity evidence")
        return {
            "normalizer_commit": NORMALIZER_REV,
            "bound_inputs": self.source_hashes,
            "raw_snapshot_directory": RAW.as_posix(),
            "raw_file_sha256": self.raw_files,
            "raw_source_date_first": self.dates[0].isoformat(),
            "raw_source_date_last": self.dates[-1].isoformat(),
            "raw_source_dates": len(self.dates),
            "parity_archive": self.archive_path.as_posix(),
            "parity_archive_published_sha256": self.archive_sha,
            "parity_archive_row_groups": self.archive_groups,
            "parity_latest_decoded_utc": stamp(self.archive_groups[-1]["max_ms"]),
            "parity_exact_days": self.overlap_days,
            "parity_exact_minute_rows": self.overlap_rows,
        }
