"""Freeze the chronological activity comparator and both decision-time calls."""

from datetime import datetime, timezone
from hashlib import file_digest
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT = ROOT.parent / "ustech_5m_discrete_taylor_nomination_20261129"
PARENT_HASH = "1523e43b8e0dbbf880d7c2f0d7a294372dede313113ccc25b45eabde510eabff"
DESIGN = ROOT / "DESIGN_LOCK.json"
PROTOCOL = ROOT / "PROTOCOL.md"
NATIVE = Path("H:/FX-Index-Research-worktrees/fxi-track-b-cross-timeframe-20261126")
SNAPSHOT = Path("H:/FX-Index-Research/data/raw/jforex-cache/USATECHIDXUSD/SNAPSHOT.json")
METHOD = HERE / "ECON_METHOD_LOCK.json"
CALL_LOCK = HERE / "ECON_CALL_LOCK.json"
CALLS = HERE / "ECON_CALLS.parquet"
ACTIVITY = HERE / "GATE_ACTIVITY.json"
LAST_DATE = np.datetime64("2021-12-20", "D").astype(int)
KEY = ["date_id", "t"]
YEARS = (2019, 2020, 2021)
CODE_NAMES = ("gate.py", "settle.py", "economics.py", "checks.py")
PARENT_NAMES = ("PREFIX_LOCK.json", "common.py", "source.py", "learn.py", "grade.py", "ASOF_DAY_BINDINGS.json",
                "PREFIX.parquet", "FORECASTS.parquet", "FORWARD_LABELS.parquet", "ORDERS.parquet")


def sha(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Digest mismatch: {path}")


def read(path):
    return json.loads(Path(path).read_bytes())


def json_out(path, payload):
    def native(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value))

    body = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False, default=native) + "\n"
    with path.open("xb") as stream:
        stream.write(body.encode("utf-8"))


def parquet_out(path, frame):
    with path.open("xb") as stream:
        frame.to_parquet(stream, compression="zstd", index=False)


def seal(path, paths, **facts):
    json_out(path, {"utc": datetime.now(timezone.utc).isoformat(),
                    "files": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}, **facts})


def verify(path):
    receipt = read(path)
    for rel, expected in receipt["files"].items():
        actual = (ROOT / rel).resolve()
        if not actual.is_relative_to(ROOT.resolve()):
            raise ValueError(f"Unexpected receipt path {rel}")
        check(actual, expected)
    return receipt


def source_declarations():
    """Bind parent custody and source-only code without opening a payoff body."""
    check(PARENT / "DELIVERY.json", PARENT_HASH)
    parent = read(PARENT / "DELIVERY.json")["files"]
    for name in ("PREFIX_LOCK.json", "common.py", "source.py", "learn.py", "grade.py", "ASOF_DAY_BINDINGS.json"):
        check(PARENT / name, parent[name])
    sources = read(PARENT / "PREFIX_LOCK.json")["sources"]
    check(SNAPSHOT, sources["snapshot"])
    for rel, expected in sources["native_files"].items():
        check(NATIVE / rel, expected)
    archive_code = ROOT.parent / "market_math_deep_20261129/project_features.py"
    check(archive_code, sources["archive_module"])
    return {"parent_delivery_sha256": PARENT_HASH,
            "parent_files": {name: parent[name] for name in PARENT_NAMES},
            "raw_snapshot": str(SNAPSHOT), "raw_snapshot_sha256": sources["snapshot"],
            "native_commit": sources["native_commit"], "native_files": sources["native_files"],
            "archive_feature_module_sha256": sources["archive_module"],
            "source_kind": "paired side-specific JForex USATECHIDXUSD minute candle openings",
            "raw_access": "parent Snapshot.day; calendar-date lookups only, 2019 through 2021-12-20",
            "opening_support": "both volume fields positive and pair admitted by parent reader; strictly positive bid and spread"}


def parent_module(name):
    sys.path.insert(0, str(PARENT))
    module = import_module(name)
    if Path(module.__file__).resolve() != (PARENT / f"{name}.py").resolve():
        raise ValueError(f"Wrong inherited module {name}")
    return module


def parent_table(name, columns, first_year, expected):
    """Fence the archived table by footer before checking or reading any body."""
    path = PARENT / name
    file = pq.ParquetFile(path)
    date_col = file.schema.names.index("date_id")
    for i in range(file.num_row_groups):
        bounds = file.metadata.row_group(i).column(date_col).statistics
        if bounds is None or not bounds.has_min_max or bounds.max > LAST_DATE:
            raise ValueError(f"Unproven date ceiling for {path.name} group {i}")
    check(path, expected)
    frame = pd.read_parquet(path, columns=columns, filters=[("year", ">=", first_year), ("year", "<=", 2021)],
                            use_threads=False)
    check(path, expected)
    if frame.empty or frame.date_id.max() > LAST_DATE:
        raise ValueError(f"Unexpected table scope for {path.name}")
    return frame


def canonical_calls(prefix, forecasts, timestamp_hash):
    clocks = prefix.merge(forecasts, on=[*KEY, "year"], validate="one_to_one", how="outer", suffixes=("", "_parent"))
    clocks = clocks.sort_values("t", ignore_index=True)
    for field in ("session_end", "side", "eligible"):
        if not np.array_equal(clocks[field], clocks[f"{field}_parent"]):
            raise ValueError(f"Parent prefix and forecast disagree on {field}")
    if (clocks.duplicated(KEY).any() or len(clocks) != 69_225
            or not clocks.groupby("date_id").size().eq(71).all()
            or np.any(clocks.t.to_numpy() // 1440 != clocks.date_id)
            or not np.all(clocks.last_source_start_minute == clocks.t - 1)
            or not np.all(clocks.session_end - clocks.t + clocks.offset == 390)
            or not np.array_equal(clocks.offset, np.tile(np.arange(5, 356, 5), 975))):
        raise ValueError("Wrong archived clock axis or formation minute")
    clocks = clocks.loc[clocks.t + 91 < clocks.session_end].copy().reset_index(drop=True)
    if len(clocks) != 57_525 or not clocks.groupby("date_id").size().eq(59).all():
        raise ValueError("Common cash clock must retain first 59 closes on each of 975 dates")
    clocks["six_bit_eligible"] = clocks.eligible
    clocks["eligible"] = clocks.eligible & clocks.side.ne(0)
    clocks["taylor_flag"] = clocks.eligible & clocks.C_flag
    clocks["half_hour"] = (clocks.offset - 1) // 30
    clocks["timestamp_hash"] = timestamp_hash(clocks.t.to_numpy())
    if not clocks.timestamp_hash.is_unique or clocks.timestamp_hash.dtype != np.uint64:
        raise ValueError("Expected unique unsigned parent timestamp hashes")
    return clocks[[*KEY, "year", "offset", "session_end", "last_source_start_minute", "side", "six_bit_eligible",
                   "eligible", "C_flag", "taylor_flag", "half_hour", "log_vol", "timestamp_hash"]]


def ranking_values(frame):
    vol = frame.log_vol.to_numpy(dtype=float)
    return np.where(np.isfinite(vol), vol, -np.inf), frame.timestamp_hash.to_numpy(dtype=np.uint64)


def freeze_cutoff(reference):
    n = len(reference)
    k = int(reference.taylor_flag.sum())
    if k == 0:
        return "none", None, None
    if k == n:
        return "all", None, None
    score, stamp = ranking_values(reference)
    selected = np.lexsort((stamp, score))[-k]
    return "cutoff", float(score[selected]), int(stamp[selected])


def apply_cutoff(frame, rule):
    selection, cutoff, stamp = rule
    if selection != "cutoff":
        return np.full(len(frame), selection == "all", dtype=bool)
    scores, stamps = ranking_values(frame)
    return (scores > cutoff) | ((scores == cutoff) & (stamps >= np.uint64(stamp)))


def freeze_ordinary(clocks):
    evaluation = clocks[clocks.year.isin(YEARS)].copy()
    evaluation["ordinary_flag"] = False
    detail = []
    for year in YEARS:
        previous = clocks[(clocks.year >= 2018) & (clocks.year < year) & clocks.eligible]
        for side in (-1, 1):
            for half_hour in range(10):
                same_side = previous[previous.side == side]
                local = same_side[same_side.half_hour == half_hour]
                reference, source = local, "stratum"
                if local.empty:
                    reference, source = same_side, "side"
                if reference.empty:
                    reference, source = previous, "pooled"
                current = evaluation[(evaluation.year == year) & (evaluation.side == side)
                                     & (evaluation.half_hour == half_hour) & evaluation.eligible]
                rule = freeze_cutoff(reference)
                if int(apply_cutoff(reference, rule).sum()) != int(reference.taylor_flag.sum()):
                    raise ValueError("Earlier comparator participation did not match its Taylor reference count")
                active = apply_cutoff(current, rule)
                evaluation.loc[current.index, "ordinary_flag"] = active
                overlap = int(np.count_nonzero(active & current.taylor_flag))
                mode, threshold, stamp = rule
                detail.append({"year": year, "side": side, "half_hour": half_hour, "reference": source,
                               "reference_eligible": len(reference), "reference_taylor": int(reference.taylor_flag.sum()),
                               "mode": mode, "score_cutoff": threshold if threshold is not None and np.isfinite(threshold) else None,
                               "cutoff_vol_is_nonfinite": threshold == -np.inf, "timestamp_hash_cutoff": stamp,
                               "forward_eligible": len(current), "forward_taylor": int(current.taylor_flag.sum()),
                               "forward_ordinary": int(active.sum()), "forward_overlap": overlap,
                               "forward_only_taylor": int(current.taylor_flag.sum()) - overlap,
                               "forward_only_ordinary": int(active.sum()) - overlap})
    return evaluation.reset_index(drop=True), detail


def freeze():
    if CALL_LOCK.exists():
        verify(CALL_LOCK)
        print(f"Verified {CALL_LOCK.name} {sha(CALL_LOCK)}", flush=True)
        return
    if CALLS.exists() or ACTIVITY.exists():
        raise FileExistsError("Economic decision output exists without its seal")
    design = verify(DESIGN)
    if design["first_score_year"] != 2019 or design["last_permitted_date"] != "2021-12-20":
        raise ValueError("Unexpected registered economic chronology")
    declarations = source_declarations()
    if METHOD.exists():
        receipt = verify(METHOD)
        if receipt["sources"] != declarations:
            raise ValueError("Existing economic method binds different source declarations")
    else:
        seal(METHOD, [DESIGN, PROTOCOL, *(HERE / name for name in CODE_NAMES)], sources=declarations,
             primary_comparisons=4, first_budget_year=2018, scored_years=YEARS,
             settlement_or_payoff_bodies_read=0)
    files = declarations["parent_files"]
    shared = [*KEY, "year", "session_end", "side", "eligible"]
    prefix = parent_table("PREFIX.parquet", [*shared, "offset", "log_vol", "last_source_start_minute"], 2018,
                          files["PREFIX.parquet"])
    forecasts = parent_table("FORECASTS.parquet", [*shared, "C_flag"], 2018, files["FORECASTS.parquet"])
    clocks = canonical_calls(prefix, forecasts, parent_module("learn").hashes)
    calls, detail = freeze_ordinary(clocks)
    if len(calls) != 43_129 or calls.date_id.nunique() != 731:
        raise ValueError("Missing registered evaluation sessions")
    parquet_out(CALLS, calls)
    activity = []
    for year, frame in clocks.groupby("year", sort=True):
        current = calls[calls.year == year]
        activity.append({"year": int(year), "sessions": int(frame.date_id.nunique()), "clocks": len(frame),
                         "eligible": int(frame.eligible.sum()), "taylor": int(frame.taylor_flag.sum()),
                         "ordinary": int(current.ordinary_flag.sum()) if len(current) else None,
                         "overlap": int((current.taylor_flag & current.ordinary_flag).sum()) if len(current) else None})
    json_out(ACTIVITY, {"years": activity, "gate_strata": detail})
    seal(CALL_LOCK, [METHOD, CALLS, ACTIVITY], economic_rows=len(calls), sessions=int(calls.date_id.nunique()),
         new_returns_read=0, parent_fit_or_alert_recalculated=False)
    verify(CALL_LOCK)
    print(f"Sealed {METHOD.name} {sha(METHOD)} and {CALL_LOCK.name} {sha(CALL_LOCK)}", flush=True)


if __name__ == "__main__":
    freeze()
