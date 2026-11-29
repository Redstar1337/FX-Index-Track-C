"""Freeze one historical GBPUSD policy and its price-free calls."""

from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
TRACK = ROOT.parents[1]
TRANSFER = TRACK / "market_math_deep_20261129" / "16_transfer"
CALENDAR_ROOT = TRACK / "adr_leg_experiment_20261129_r2"
REVIEW = TRACK / "post_hold_adviser_review_20261129"
QUOTES = Path("H:/FX-Index-Research/data/derived/shopster/shopster-paired-m1-development-20261122")
CALLS = TRANSFER / "CALLS_GBPUSD_3.parquet"
CALENDAR = CALENDAR_ROOT / "SESSIONS_GBPUSD.parquet"
MANIFEST = QUOTES / "manifest-GBPUSD.json"
ARCHIVE = QUOTES / "bars-GBPUSD.parquet"
ARCHIVE_SIZE = 124498629
PUBLISHED_ARCHIVE_SHA256 = "bc197013084c59034bcba12bedde557e4f38cbf1cb6322415e98ed9d6d652fab"
INPUT_PINS = {
    TRANSFER / "PROTOCOL.md": "72fb92bf84bd85aea46f89247898866109e8054c06f34a37a82adb02ec0aa1f7",
    TRANSFER / "build_transfer.py": "2a079391a006c5d0caf8740b108b05e4ca39df46500ef9d6fa686c11b8c6ab03",
    TRANSFER / "fit_transfer.py": "6639142336507d7e1ef79df9b0863ad94c6b1c28a57d9ba58633fb77071984f0",
    TRANSFER / "FORECAST_LOCK.json": "4722041c40bf3104eb9d1b40792eab08805c9ee23a2c9f9adabf239168bf6dd1",
    TRANSFER / "SOURCE_GBPUSD.json": "ee90f9ef6b560ef7c65378bbfb225cf3a001dafb9ff52d81bd9132bea2185b3b",
    TRANSFER / "DELIVERY.json": "0ff7315ae63ff4d3da12830623e8cc51ff4bd0663df1add48b66a6317fe3cbea",
    CALLS: "38f2f317b85e9b491b9ee2e7eaa34b49eb43cd87958d328aa5879f448ba5cf23",
    CALENDAR_ROOT / "DELIVERY.json": "8379540887602ae781b5cf6f91b8cde38d3843dc6ab1551f441d28035cb0f40a",
    CALENDAR: "9a77f03e43051afef34fab1ba119ef596715e88f63b77cb44a8c1e27637bd30a",
    CALENDAR_ROOT / "leg_sources.py": "7f5b4feb26810a9a8d4f0215109917be001e878218ebe8cff5a5179e2cdc1865",
    TRACK / "multi_market_ew" / "SOURCES.json": "204bf7247ccd48efe5fd638b3466efe5aae19dfe963943cf2edc1c09ee7b4fff",
    TRACK / "multi_market_ew" / "panel_market.py": "745b5fb1cb01bcf8e8c473a31a8fb339b3510fdf764f41e2936ecf984dc5adcb",
    MANIFEST: "3c91274ae2bcafbd793d2b40af198ea8bd0574e229d6bf00829a1ee6ba03daae",
}
MODELS = ("hold_clock", "price", "seasonal")
PROBS = [f"up__{arm}" for arm in MODELS]
SEED = 291129
MIN_MS = 60_000
FEE = 0.00005
STRESS = 0.00001


def minute(value):
    return int(pd.Timestamp(value, tz="UTC").timestamp()) // 60


START_2017 = minute("2017-01-01")
CUT_2017 = minute("2017-12-17")
START_2018 = minute("2018-01-01")
STOP = minute("2021-12-21")
RESERVE = minute("2022-01-01")


def sha(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def utc():
    return datetime.now(timezone.utc).isoformat()


def put_json(path, obj):
    with path.open("xb") as stream:
        stream.write((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def table(path, data):
    stage = path.with_suffix(path.suffix + ".partial")
    if path.exists() or stage.exists():
        raise FileExistsError(path)
    if path.suffix == ".parquet":
        arrow = pa.Table.from_pandas(data, preserve_index=False, nthreads=1)
        pq.write_table(arrow, stage, compression="zstd", row_group_size=65_536)
    else:
        data.to_csv(stage, index=False, lineterminator="\n", float_format="%.17g")
    stage.rename(path)


def checked(files):
    for path, expected in files.items():
        if sha(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def seal(name, files, **metadata):
    put_json(ROOT / name, {"utc": utc(), "files": {str(p): sha(p) for p in files}, **metadata})


def verify(name):
    receipt = load(ROOT / name)
    checked(receipt["files"])
    return receipt


def register(shared_protocol):
    checked(INPUT_PINS)
    assert load(TRANSFER / "FORECAST_LOCK.json")["files"][CALLS.name] == INPUT_PINS[CALLS]
    assert load(CALENDAR_ROOT / "DELIVERY.json")["files"][CALENDAR.name] == INPUT_PINS[CALENDAR]
    adviser = load(REVIEW / "GBPUSD_READBACK.json")
    assert adviser["calls_sha256"] == INPUT_PINS[CALLS]
    assert adviser["source_delivery_sha256"] == INPUT_PINS[TRANSFER / "DELIVERY.json"]
    source = load(TRACK / "multi_market_ew" / "SOURCES.json")["archives"]["GBPUSD"]
    assert Path(source["archive"]) == ARCHIVE and source["sha256"] == PUBLISHED_ARCHIVE_SHA256
    assert source["manifest_sha256"] == INPUT_PINS[MANIFEST]
    archive = load(MANIFEST)["archive"]
    assert (archive["file"], archive["sha256"], archive["size_bytes"]) == (
        ARCHIVE.name, PUBLISHED_ARCHIVE_SHA256, ARCHIVE_SIZE
    )
    assert ARCHIVE.stat().st_size == ARCHIVE_SIZE
    method = [ROOT / "DESIGN.md", ROOT / "freeze_calls.py", ROOT / "settle.py", shared_protocol.resolve()]
    adviser_files = [REVIEW / name for name in ("GPTPRO.md", "COMPARISON.md", "GBPUSD_READBACK.json")]
    seal("DESIGN_LOCK.json", [*method, *INPUT_PINS, *adviser_files],
         development_price_rows_opened=0, new_outcomes_scored=0,
         probability_columns=PROBS, latest_analysis_session="2021-12-20", do_not_decode_from="2022-01-01",
         owner_reserve_from="2023-01-01",
         quote_reference={"publisher_sha256": PUBLISHED_ARCHIVE_SHA256, "bytes": ARCHIVE_SIZE,
                          "whole_archive_hash_read": False})


def get_calendar():
    columns = ["session", "date_id", "year", "open_minute", "close_minute", "flatten_minute",
               "admitted", "calendar_status"]
    days = pq.read_table(CALENDAR, columns=columns, use_threads=False).to_pandas()
    assert days.session.is_unique and days.session.is_monotonic_increasing
    assert days.session.iloc[-1] == "2021-12-20"
    inscribed = pd.to_datetime(days.session).to_numpy(dtype="datetime64[D]").astype(np.int64)
    assert days.date_id.eq(inscribed).all()
    assert days.year.eq(days.session.str[:4].astype(int)).all()
    assert days.loc[days.admitted, "flatten_minute"].eq(days.loc[days.admitted, "close_minute"] - 1).all()
    assert days.admitted.eq(days.calendar_status.isin(["ordinary", "documented_early_close"])).all()
    days = days.loc[days.year.ge(2017)].copy().reset_index(drop=True)
    days["phase"] = np.where(days.year.eq(2017), "rehearsal", "development")
    return days


def original_grid(days):
    rows = []
    for day in days.loc[days.admitted].itertuples(index=False):
        t = np.arange(day.open_minute + 3, day.close_minute - 29, 3, dtype=np.int64)
        keep = (t >= START_2017) & (t < STOP) & ((t >= START_2018) | (t + 30 < CUT_2017))
        t = t[keep]
        rows.append(pd.DataFrame({"t": t, "u": t + 30, "date_id": day.date_id,
                                  "session_elapsed": t - day.open_minute}))
    return pd.concat(rows, ignore_index=True)


def splitmix(t):
    """Unsigned SplitMix64 after the additive seed, with intentional 64-bit wraparound."""
    x = np.asarray(t, dtype=np.uint64) + np.uint64(SEED) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def select(calls, base, rehearsal, arm):
    p = calls[f"up__{arm}"].to_numpy(np.float64)
    confidence = np.abs(p - .5)
    clock = calls.t.to_numpy(np.int64)
    tie = calls.tie_key.to_numpy(np.uint64)
    rankable = np.flatnonzero(rehearsal & (confidence > 0))
    target = (int(rehearsal.sum()) + 9) // 10
    take = min(target, len(rankable))
    if not target:
        raise ValueError("Empty common rehearsal roster")
    if take < target:
        selected = base & (confidence > 0)
        return selected, {"target": target, "eligible": int(rehearsal.sum()),
                          "nonneutral": take, "selected": take, "cutoff": {"mode": "all_nonneutral"}}
    rank = np.lexsort((clock[rankable], tie[rankable], confidence[rankable]))
    k = rankable[rank[-take]]
    at_cutoff = (confidence == confidence[k]) & ((tie > tie[k]) | ((tie == tie[k]) & (clock >= clock[k])))
    selected = base & ((confidence > confidence[k]) | at_cutoff)
    assert np.count_nonzero(selected & rehearsal) == take
    return selected, {"target": target, "eligible": int(rehearsal.sum()), "nonneutral": len(rankable),
                      "selected": take, "cutoff": {"confidence": confidence[k], "hash": int(tie[k]),
                                                     "t": int(clock[k]), "probability": p[k]},
                      "threshold_confidence_ties_in_eligible_2017": int((rehearsal & (confidence == confidence[k])).sum())}


def freeze():
    verify("DESIGN_LOCK.json")
    days = get_calendar()
    columns = ["t", "u", "date_id", "complete", "session_elapsed", *PROBS]
    calls = pq.read_table(CALLS, columns=columns, use_threads=False).to_pandas()
    checked({CALLS: INPUT_PINS[CALLS], CALENDAR: INPUT_PINS[CALENDAR]})
    keys = ["t", "u", "date_id", "session_elapsed"]
    pd.testing.assert_frame_equal(calls[keys], original_grid(days)[keys], check_dtype=False)
    assert calls.t.is_unique and calls.t.is_monotonic_increasing
    p = calls[PROBS].to_numpy(np.float64)
    finite = np.isfinite(p)
    assert ((p[finite] > 0) & (p[finite] < 1)).all()
    assert (finite == calls.complete.to_numpy()[:, None]).all()
    calls = calls.merge(days[["session", "date_id", "year", "open_minute", "close_minute", "phase"]],
                        on="date_id", validate="many_to_one")
    calls["last_feature_source_minute"] = calls.t - 1
    calls["entry_minute"] = calls.t + 1
    calls["exit_minute"] = calls.t + 31
    calls["exit_in_session"] = calls.exit_minute.lt(calls.close_minute)
    calls["common_forecast"] = finite.all(axis=1)
    calls["tie_key"] = splitmix(calls.t)
    base = (calls.common_forecast & calls.exit_in_session).to_numpy()
    rehearsal = base & calls.phase.eq("rehearsal").to_numpy() & calls.exit_minute.lt(CUT_2017).to_numpy()
    cutoff = {}
    for arm in MODELS:
        pred = calls[f"up__{arm}"].to_numpy(np.float64)
        side = np.select([pred > .5, pred < .5], [1, -1], default=0).astype(np.int8)
        chosen, cutoff[arm] = select(calls, base, rehearsal, arm)
        assert (side[chosen] != 0).all()
        calls[f"direction__{arm}"] = side
        calls[f"gate__{arm}"] = chosen
    days["original_clocks"] = days.date_id.map(calls.groupby("date_id").size()).fillna(0).astype(int)
    days["development_denominator"] = days.admitted & days.phase.eq("development")
    assert days.loc[days.development_denominator, "original_clocks"].gt(0).all()
    roster = calls.assign(in_session_common=base).groupby("year").agg(
        scheduled=("t", "size"), represented_sessions=("date_id", "nunique"),
        common_forecast=("common_forecast", "sum"), in_session_common=("in_session_common", "sum"),
        **{f"selected_{arm}": (f"gate__{arm}", "sum") for arm in MODELS},
    )
    readback = load(REVIEW / "GBPUSD_READBACK.json")["by_year"]
    for year, r in roster.iterrows():
        assert r.scheduled == readback[str(year)]["scheduled"]
        assert r.common_forecast == readback[str(year)]["all_three_forecasts_available"]
    names = ["PRE_OUTCOME_CALLS.parquet", "CALENDAR.csv", "CUTOFFS.json"]
    table(ROOT / names[0], calls)
    table(ROOT / names[1], days)
    put_json(ROOT / names[2], {"phase": "purged 2017", "rule": "inclusive confidence, unsigned SplitMix64, and timestamp boundary",
                              "cutoffs": cutoff, "by_year": json.loads(roster.to_json(orient="index"))})
    seal("CALL_LOCK.json", [ROOT / name for name in ["DESIGN_LOCK.json", *names]],
         development_price_rows_opened=0, new_outcomes_scored=0, development_sessions=int(days.development_denominator.sum()),
         development_clocks=int(calls.phase.eq("development").sum()), rehearsal_gating_clocks=int(rehearsal.sum()))


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "register" and len(sys.argv) == 3:
        register(Path(sys.argv[2]))
    elif command == "freeze" and len(sys.argv) == 2:
        freeze()
    else:
        raise SystemExit("Use 'register <shared protocol path>' or 'freeze'.")
